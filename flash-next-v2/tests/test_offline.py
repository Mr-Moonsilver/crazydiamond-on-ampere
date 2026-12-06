"""Comprehensive offline CPU verification suite for flash-next-v2.

Tests profile validation across TP1/TP2/TP4/TP2xPP2/TP8, live AST/flag verification
against pinned upstream vLLM (b338d2085f), plugin hooks, arch-aware SM splitting,
and multi-rank PrefillLaneConnector + PrefillLaneWorkerExtension simulation.
"""

from __future__ import annotations

import ast
import ctypes
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flash_next import plugin
from flash_next.prefill_lane.connector import (
    KVConnectorRole,
    PrefillLaneConnector,
    PrefillLaneWorkerMetadata,
    extract_prefill_lane_extra_config,
)
from flash_next.prefill_lane.gpu_comm import (
    DedicatedNcclTpCommunicator,
    ensure_prefill_workspace_lane,
    install_thread_local_tp_router,
    use_prefill_tp_comm,
)
from flash_next.prefill_lane.gpu_executor import GpuPrefillChunkExecutor
from flash_next.prefill_lane.green_ctx import GreenContextError, GreenContextPair
from flash_next.prefill_lane.scheduler_state import (
    ChunkDispatch,
    JobState,
    PrefillLanePolicy,
    PrefillLaneScheduler,
)
from flash_next.prefill_lane.split_graphs import SplitDecodeGraphRouter
from flash_next.prefill_lane.topology import (
    NoOpStageTransport,
    NoOpTpCommunicator,
    RingStageTransport,
    TopologySpec,
    build_stage_transport,
)
from flash_next.prefill_lane.worker_ext import (
    PrefillLaneWorkerExtension,
    find_prefill_lane_connector,
)
from flash_next.profile import (
    ServeProfile,
    load_profile,
    resolve_sm_split,
    sm_alignment_for_capability,
)

def _discover_upstream_vllm() -> Path:
    env_dir = os.environ.get("VLLM_UPSTREAM_DIR")
    if env_dir:
        return Path(env_dir)
    spec = importlib.util.find_spec("vllm")
    if spec is not None and spec.submodule_search_locations:
        return Path(next(iter(spec.submodule_search_locations)))
    return Path("/nonexistent-vllm-upstream")


UPSTREAM_VLLM = _discover_upstream_vllm()
MODEL_CFG_PATH = Path(os.environ.get("FLASH_TEST_MODEL_CONFIG", "/nonexistent-model-config.json"))


class TestProfilesAndTopology(unittest.TestCase):
    def test_builtin_profiles_render_and_validate(self) -> None:
        model_cfg = json.loads(MODEL_CFG_PATH.read_text()) if MODEL_CFG_PATH.is_file() else None
        for name in ("tp2-qwen4-35b.json", "tp4-qwen4.json", "tp2pp2-3090.json"):
            prof = load_profile(ROOT / "profiles" / name)
            rendered = prof.render(model_config=model_cfg, device_sms=82, compute_capability=(8, 6))
            argv = rendered["argv"]
            self.assertNotIn("--mamba-cache-mode", argv)
            self.assertIn("--tensor-parallel-size", argv)
            self.assertIn("--worker-extension-cls", argv)
            self.assertIn("--kv-transfer-config", argv)
            kt = json.loads(argv[argv.index("--kv-transfer-config") + 1])
            if prof.kv_tier == "hisparse":
                self.assertEqual(kt["kv_connector"], "MultiConnector")
                names = [c["kv_connector"] for c in kt["kv_connector_extra_config"]["connectors"]]
                self.assertEqual(names, ["HiSparseConnector", "PrefillLaneConnector"])
            else:
                self.assertEqual(kt["kv_connector"], "PrefillLaneConnector")

    def test_topology_and_mtp_matrix(self) -> None:
        model_cfg = json.loads(MODEL_CFG_PATH.read_text()) if MODEL_CFG_PATH.is_file() else None
        for tp, pp, part in ((1, 1, ()), (2, 1, ()), (4, 1, ()), (2, 2, (24, 24)), (8, 1, ())):
            for mtp in (False, True):
                for tier in ("gpu_resident", "hisparse"):
                    prof = ServeProfile(
                        name=f"tp{tp}-pp{pp}-mtp{int(mtp)}-{tier}",
                        model="/model/test",
                        tp=tp,
                        pp=pp,
                        pp_layer_partition=part,
                        kv_tier=tier,
                        hisparse_host_pool_gib=16.0 if tier == "hisparse" else None,
                        mtp_enabled=mtp,
                        prefill_lane_enabled=True,
                    )
                    res = prof.render(model_config=model_cfg)
                    self.assertEqual(res["derived"]["world_size"], tp * pp)
                    self.assertEqual(res["derived"]["plugin_hooks_active"]["pp_mtp_own_embed"], pp > 1 and mtp)
                    self.assertEqual("--speculative-config" in res["argv"], mtp)
                    if pp > 1 and mtp:
                        self.assertEqual(res["env"].get("FLASH_PP_MTP_OWN_EMBED"), "1")
                    else:
                        self.assertNotIn("FLASH_PP_MTP_OWN_EMBED", res["env"])

    def test_profile_rejects_invalid_combinations(self) -> None:
        with self.assertRaises(ValueError):
            ServeProfile(name="bad-pp1-part", model="/m", tp=2, pp=1, pp_layer_partition=(24, 24)).validate()
        with self.assertRaises(ValueError):
            ServeProfile(name="bad-hisparse", model="/m", kv_tier="hisparse", hisparse_host_pool_gib=None).validate()
        with self.assertRaises(ValueError):
            ServeProfile(name="bad-resident-hs", model="/m", kv_tier="gpu_resident", hisparse_host_pool_gib=8.0).validate()
        with self.assertRaises(ValueError):
            ServeProfile(name="bad-unit", model="/m", block_size=1008, prefix_match_unit=176).validate()
        with self.assertRaises(ValueError):
            ServeProfile(name="bad-tp3", model="/m", tp=3).validate(
                model_config={"num_attention_heads": 24, "num_key_value_heads": 2}
            )

    def test_cli_overrides_and_effective_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "effective.json"
            prof = load_profile(
                ROOT / "profiles" / "tp2-qwen4-35b.json",
                overrides=["mtp_enabled=true", "prefill_lane_decode_sm_fraction=0.4", "tp=4"],
            )
            self.assertTrue(prof.mtp_enabled)
            self.assertEqual(prof.tp, 4)
            self.assertAlmostEqual(prof.prefill_lane_decode_sm_fraction, 0.4)
            rc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "flash_next.profile",
                    "--profile",
                    str(ROOT / "profiles" / "tp2-qwen4-35b.json"),
                    "--set",
                    "mtp_enabled=true",
                    "--device-sms",
                    "132",
                    "--compute-cap",
                    "9.0",
                    "--effective-out",
                    str(out),
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(rc.returncode, 0)
            eff = json.loads(out.read_text())
            self.assertEqual(eff["derived"]["resolved_sm_splits"]["alignment"], 8)
            dc, pc = eff["derived"]["resolved_sm_splits"]["overlap"]
            self.assertEqual(dc % 8, 0)
            self.assertEqual(dc + pc, 132)


class TestArchAwareGreenContext(unittest.TestCase):
    def test_sm_alignment_across_architectures(self) -> None:
        # RTX 3090 (sm_86, 82 SMs, align 2)
        self.assertEqual(sm_alignment_for_capability(8, 6), 2)
        dc, pc = resolve_sm_split(82, 0.50, (8, 6))
        self.assertEqual((dc, pc), (40, 42))
        # L40S (sm_89, 142 SMs, align 2)
        dc, pc = resolve_sm_split(142, 0.50, (8, 9))
        self.assertEqual(dc + pc, 142)
        self.assertEqual(dc % 2, 0)
        # H100 (sm_90, 132 SMs, align 8) — legacy code crashed on 42 % 8 != 0!
        self.assertEqual(sm_alignment_for_capability(9, 0), 8)
        dc, pc = resolve_sm_split(132, 0.50, (9, 0))
        self.assertEqual(dc % 8, 0)
        self.assertEqual(dc + pc, 132)
        # B200 (sm_100, 148 SMs, align 8)
        dc, pc = resolve_sm_split(148, 0.30, (10, 0))
        self.assertEqual(dc % 8, 0)
        self.assertEqual(dc + pc, 148)

    def test_green_context_pair_teardown_order(self) -> None:
        events: list[str] = []

        class FakeLib:
            def s5_decode_aux_create(self, _h, out):
                out._obj.value = 101
                events.append("create_daux")
                return 0

            def s5_prefill_aux_create(self, _h, out):
                out._obj.value = 202
                events.append("create_paux")
                return 0

            def s5_decode_aux_destroy(self, _h, tok):
                events.append(f"destroy_daux:{tok.value}")
                return 0

            def s5_prefill_aux_destroy(self, _h, tok):
                events.append(f"destroy_paux:{tok.value}")
                return 0

            def s5_close(self, _h):
                events.append("close")
                return 0

        pair = GreenContextPair(FakeLib(), ctypes.c_void_p(1), split=SimpleNamespace())  # type: ignore[arg-type]
        self.assertEqual(pair.create_decode_aux_stream(), 101)
        self.assertEqual(pair.create_prefill_aux_stream(), 202)
        pair.close()
        self.assertEqual(events, ["create_daux", "create_paux", "destroy_daux:101", "destroy_paux:202", "close"])

    def test_cuda_source_abi_and_build_script(self) -> None:
        cu = (ROOT / "flash_next/native/flash_green_ctx.cu").read_text()
        for sym in (
            "s5_abi",
            "s5_device_info",
            "s5_create",
            "s5_decode_aux_create",
            "s5_decode_stream_check",
            "s5_decode_aux_destroy",
            "s5_prefill_aux_create",
            "s5_prefill_stream_check",
            "s5_prefill_aux_destroy",
            "s5_close",
            "s5_probe",
            "s5_pci_bus_id",
            "s5_runtime",
        ):
            self.assertIn(f'extern "C" int {sym}(', cu)
        sh = ROOT / "flash_next/native/build_green_helper.sh"
        subprocess.run(["bash", "-n", str(sh)], check=True)
        sh_text = sh.read_text()
        for arch in ("sm_86", "sm_89", "sm_90", "compute_90"):
            self.assertIn(arch, sh_text)


class TestUpstreamContractAlignment(unittest.TestCase):
    @unittest.skipUnless(UPSTREAM_VLLM.is_dir(), "vllm-upstream checkout not present")
    def test_every_emitted_cli_flag_exists_in_upstream(self) -> None:
        corpus = ""
        for sub in ("engine/arg_utils.py", "entrypoints/common/cli_args.py", "entrypoints/openai/cli_args.py"):
            p = UPSTREAM_VLLM / sub
            if p.is_file():
                corpus += "\n" + p.read_text(encoding="utf-8", errors="ignore")
        for p in (UPSTREAM_VLLM / "config").glob("*.py"):
            corpus += "\n" + p.read_text(encoding="utf-8", errors="ignore")

        all_flags: set[str] = set()
        for name in ("tp2-qwen4-35b.json", "tp4-qwen4.json", "tp2pp2-3090.json"):
            for mtp in ("false", "true"):
                prof = load_profile(ROOT / "profiles" / name, [f"mtp_enabled={mtp}"])
                for tok in prof.render()["argv"]:
                    if tok.startswith("--"):
                        all_flags.add(tok)

        for flag in sorted(all_flags):
            base = flag.removeprefix("--no-").removeprefix("--")
            under = base.replace("-", "_")
            found = (flag in corpus) or (f"--{base}" in corpus) or (f"{under}:" in corpus) or (f"{under} =" in corpus)
            self.assertTrue(found, f"CLI flag {flag} not found in upstream vLLM b338d2085f")

    @unittest.skipUnless(UPSTREAM_VLLM.is_dir(), "vllm-upstream checkout not present")
    def test_upstream_ast_symbols_match_plugin_and_connector(self) -> None:
        # 1. Qwen4ExpMTP exists in qwen4_exp/nvidia/mtp.py
        mtp_tree = ast.parse((UPSTREAM_VLLM / "models/qwen4_exp/nvidia/mtp.py").read_text())
        mtp_classes = {n.name for n in mtp_tree.body if isinstance(n, ast.ClassDef)}
        self.assertIn("Qwen4ExpMTP", mtp_classes)

        # 2. Anthropic serving methods exist with matching arity (upstream renamed _convert_content_block -> _convert_block)
        anth_tree = ast.parse((UPSTREAM_VLLM / "entrypoints/anthropic/serving.py").read_text())
        methods: dict[str, int] = {}
        for node in ast.walk(anth_tree):
            if isinstance(node, ast.FunctionDef) and node.name in ("_convert_block", "_convert_user_tool_result"):
                methods[node.name] = len(node.args.args)
        self.assertEqual(methods.get("_convert_block"), 7)
        self.assertEqual(methods.get("_convert_user_tool_result"), 3)

        # 3. KVConnectorBase_V1 methods overridden by PrefillLaneConnector exist upstream
        base_tree = ast.parse((UPSTREAM_VLLM / "distributed/kv_transfer/kv_connector/v1/base.py").read_text())
        base_methods = {n.name for n in ast.walk(base_tree) if isinstance(n, ast.FunctionDef)}
        for m in (
            "supports_transfer_polling",
            "may_load_async",
            "get_num_new_matched_tokens",
            "update_state_after_alloc",
            "build_connector_meta",
            "update_connector_output",
            "request_finished",
            "request_finished_all_groups",
            "register_kv_caches",
            "start_load_kv",
            "wait_for_layer_load",
            "save_kv_layer",
            "wait_for_save",
            "get_finished",
        ):
            self.assertIn(m, base_methods)

        # 4. Worker extension lifecycle hooks exist in worker_base.py
        wb = (UPSTREAM_VLLM / "v1/worker/worker_base.py").read_text()
        self.assertIn("init_worker_extension", wb)
        self.assertIn("destroy_worker_extension", wb)


class TestPluginHooks(unittest.TestCase):
    def test_anthropic_embeds_hook_direct_and_tool_result(self) -> None:
        class DummyAnthropicServing:
            @classmethod
            def _convert_block(cls, block, role, content_parts, tool_calls, reasoning_parts, openai_messages):
                content_parts.append({"type": "orig", "block": block.type})

            @classmethod
            def _convert_user_tool_result(cls, block, openai_messages):
                openai_messages.append({"role": "tool", "tool_call_id": block.tool_use_id, "content": block.content})

        mod = SimpleNamespace(AnthropicServingMessages=DummyAnthropicServing)
        self.assertTrue(plugin._patch_anthropic_external_embeds(mod))
        # Idempotent second call
        self.assertFalse(plugin._patch_anthropic_external_embeds(mod))

        parts: list = []
        msgs: list = []
        embed_payload = {"type": "image_embeds", "image_embeds": {"image_embeds": "AAA", "image_grid_thw": [1, 2, 2]}}
        blk = SimpleNamespace(type="image", source={"type": "flash_next_embeds", "content": embed_payload})
        DummyAnthropicServing._convert_block(blk, "user", parts, [], [], msgs)
        self.assertEqual(parts, [embed_payload])

        tool_blk = SimpleNamespace(
            tool_use_id="call_1",
            content=[
                {"type": "text", "text": "ok"},
                {"type": "image", "source": {"type": "flash_next_embeds", "content": embed_payload}},
            ],
        )
        DummyAnthropicServing._convert_user_tool_result(tool_blk, msgs)
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["content"], [{"type": "text", "text": "ok"}])
        self.assertEqual(msgs[1], {"role": "user", "content": [embed_payload]})


class TestPrefillLaneSimulation(unittest.TestCase):
    def test_yield_priority_and_cancellation_fence(self) -> None:
        sched = PrefillLaneScheduler(PrefillLanePolicy(min_tokens=1000, chunk_tokens=2000, yield_max_new_tokens=4000))
        # Below min_tokens -> stays on regular path
        self.assertEqual(sched.eligible_tokens(500, 0), 0)
        # Long fresh prompt (10001 -> target 10000, leaving final token for vLLM)
        n_fresh = sched.eligible_tokens(10001, 0)
        self.assertEqual(n_fresh, 10000)
        j_fresh = sched.register("fresh-1", 10001, 0, n_fresh, (1, 2, 3))

        # Returning short append turn (50000 cached + 2501 new -> 2500 lane tokens <= yield_max_new_tokens)
        n_app = sched.eligible_tokens(52501, 50000)
        self.assertEqual(n_app, 2500)
        j_app = sched.register("append-1", 52501, 50000, n_app, (10, 11))

        # Short append must preempt fresh bulk prompt
        d1 = sched.plan_dispatches()
        self.assertEqual(len(d1), 1)
        self.assertEqual(d1[0].req_id, "append-1")
        self.assertEqual(d1[0].num_tokens, 2000)
        self.assertFalse(d1[0].is_final_chunk)

        # Cancel append-1 mid-flight -> must defer block free!
        self.assertTrue(sched.cancel("append-1"))
        self.assertEqual(j_app.state, JobState.CANCELLING)

        # Stale receipt with wrong generation is ignored
        sched.on_chunk_complete("append-1", j_app.generation - 1, 52000, ok=True)
        self.assertEqual(j_app.state, JobState.CANCELLING)

        # Matching drain receipt releases deferred free
        sched.on_chunk_complete("append-1", j_app.generation, 52000, ok=True)
        recving, freed = sched.take_finished()
        self.assertEqual(recving, set())
        self.assertEqual(freed, {"append-1"})

        # Now fresh-1 runs cleanly to completion
        pos = 0
        while pos < 10000:
            ds = sched.plan_dispatches()
            self.assertEqual(len(ds), 1)
            self.assertEqual(ds[0].req_id, "fresh-1")
            pos = ds[0].start_token + ds[0].num_tokens
            sched.on_chunk_complete("fresh-1", j_fresh.generation, pos, ok=True)
        recving, freed = sched.take_finished()
        self.assertEqual(recving, {"fresh-1"})
        self.assertEqual(freed, set())

    def test_multi_topology_connector_and_worker_ext(self) -> None:
        # Exercise TP1xPP1, TP2xPP1, TP4xPP1, TP2xPP2, and TP2xPP3 (N-stage ring!)
        for tp, pp in ((1, 1), (2, 1), (4, 1), (2, 2), (2, 3)):
            vllm_cfg = SimpleNamespace(
                parallel_config=SimpleNamespace(
                    tensor_parallel_size=tp,
                    pipeline_parallel_size=pp,
                    enable_expert_parallel=(tp * pp > 1),
                ),
                kv_transfer_config=SimpleNamespace(
                    kv_connector_extra_config={"min_tokens": 1024, "chunk_tokens": 2048}
                ),
                compilation_config=SimpleNamespace(cudagraph_capture_sizes=[1, 2, 4, 8, 12]),
            )
            sched_conn = PrefillLaneConnector(vllm_cfg, KVConnectorRole.SCHEDULER)
            work_conn = PrefillLaneConnector(vllm_cfg, KVConnectorRole.WORKER)

            executed: list[tuple[int, int, str, int]] = []
            tc = self

            class FakeWorker(PrefillLaneWorkerExtension):
                def __init__(self, tr: int, pr: int) -> None:
                    self.vllm_config = vllm_cfg
                    self.device = SimpleNamespace(type="cpu")
                    self.local_rank = pr * tp + tr
                    self._test_tp_rank = tr
                    self._test_pp_rank = pr

                    def _run(chunk, topo, st, comm):
                        if topo.has_pp:
                            tc.assertIsInstance(st, RingStageTransport)
                        else:
                            tc.assertIsInstance(st, NoOpStageTransport)
                        tc.assertIsInstance(comm, NoOpTpCommunicator)
                        executed.append((topo.tp_rank, topo.pp_rank, chunk.req_id, chunk.num_tokens))
                        return True

                    self._test_chunk_fn = _run

            workers = [FakeWorker(tr, pr) for pr in range(pp) for tr in range(tp)]
            for w in workers:
                w.init_worker_extension()
                st = w.flash_prefill_lane_status()
                self.assertEqual(st["tp_size"], tp)
                self.assertEqual(st["pp_size"], pp)
                self.assertEqual(st["capture_sizes"], (1, 2, 4, 8, 12))  # Not hardcoded to 8!

            # Attach worker 0 to worker connector and run a 4097-token prompt (2 chunks of 2048)
            work_conn.attach_worker_extension(workers[0])
            req = SimpleNamespace(request_id=f"req-{tp}x{pp}", num_prompt_tokens=4097, num_computed_tokens=0)
            self.assertTrue(sched_conn.may_load_async(req))
            n_match, is_async = sched_conn.get_num_new_matched_tokens(req, 0)
            self.assertEqual((n_match, is_async), (4096, True))
            sched_conn.update_state_after_alloc(req, [[0, 1, 2, 3]], n_match)

            finished_recving: set[str] = set()
            for _ in range(2):
                meta = sched_conn.build_connector_meta(None)
                work_conn.bind_connector_metadata(meta)
                work_conn.start_load_kv(None)
                deadline = time.monotonic() + 2.0
                receipts: list[dict] = []
                while not receipts and time.monotonic() < deadline:
                    receipts = workers[0].poll_completed_chunks()
                    if not receipts:
                        time.sleep(0.005)
                self.assertEqual(len(receipts), 1)
                self.assertTrue(receipts[0]["ok"])
                sched_conn.update_connector_output(
                    SimpleNamespace(kv_connector_worker_meta=SimpleNamespace(receipts=receipts))
                )
                _, done_r = sched_conn.get_finished(set())
                if done_r:
                    finished_recving |= done_r
            self.assertEqual(finished_recving, {f"req-{tp}x{pp}"})
            for w in workers:
                w.destroy_worker_extension()


class TestStage2BGpuSeamsOffline(unittest.TestCase):
    @unittest.skipUnless(UPSTREAM_VLLM.is_dir(), "vllm-upstream checkout not present")
    def test_upstream_stage2b_ast_contracts(self) -> None:
        # 1. InputBatch kwargs in gpu_executor.py must match upstream b338d2085f InputBatch fields 1-for-1.
        ib_tree = ast.parse((UPSTREAM_VLLM / "v1/worker/gpu/input_batch.py").read_text())
        ib_cls = next(n for n in ib_tree.body if isinstance(n, ast.ClassDef) and n.name == "InputBatch")
        upstream_fields: dict[str, bool] = {}  # field_name -> has_default
        for stmt in ib_cls.body:
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                upstream_fields[stmt.target.id] = stmt.value is not None

        exec_tree = ast.parse((ROOT / "flash_next/prefill_lane/gpu_executor.py").read_text())
        ib_calls = [
            n
            for n in ast.walk(exec_tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "InputBatch"
        ]
        self.assertEqual(len(ib_calls), 1)
        passed_kwargs = {kw.arg for kw in ib_calls[0].keywords if kw.arg is not None}
        unknown = passed_kwargs - set(upstream_fields)
        missing = {f for f, has_default in upstream_fields.items() if not has_default} - passed_kwargs
        self.assertEqual(unknown, set(), f"Unknown InputBatch kwargs: {unknown}")
        self.assertEqual(missing, set(), f"Missing required InputBatch kwargs: {missing}")

        # 2. CudaGraphManager.capture accepts `stream`, ModelCudaGraphManager defines `run_fullgraph`.
        cg_tree = ast.parse((UPSTREAM_VLLM / "v1/worker/gpu/cudagraph_utils.py").read_text())
        cg_cls = next(n for n in cg_tree.body if isinstance(n, ast.ClassDef) and n.name == "CudaGraphManager")
        cap_fn = next(n for n in cg_cls.body if isinstance(n, ast.FunctionDef) and n.name == "capture")
        cap_args = [a.arg for a in cap_fn.args.args]
        self.assertIn("stream", cap_args)
        mcg_cls = next(n for n in cg_tree.body if isinstance(n, ast.ClassDef) and n.name == "ModelCudaGraphManager")
        mcg_methods = {n.name for n in mcg_cls.body if isinstance(n, ast.FunctionDef)}
        self.assertIn("run_fullgraph", mcg_methods)
        self.assertIn("capture", mcg_methods)

        # 3. PyNcclCommunicator supports all_reduce / send / recv.
        nccl_tree = ast.parse((UPSTREAM_VLLM / "distributed/device_communicators/pynccl.py").read_text())
        nccl_cls = next(n for n in nccl_tree.body if isinstance(n, ast.ClassDef) and n.name == "PyNcclCommunicator")
        nccl_methods = {n.name for n in nccl_cls.body if isinstance(n, ast.FunctionDef)}
        for m in ("all_reduce", "send", "recv"):
            self.assertIn(m, nccl_methods)

        # 4. MultiConnector forwards build_connector_worker_meta, on_kv_cache_ready, reset_capture_state.
        mc_tree = ast.parse((UPSTREAM_VLLM / "distributed/kv_transfer/kv_connector/v1/multi_connector.py").read_text())
        mc_cls = next(n for n in mc_tree.body if isinstance(n, ast.ClassDef) and n.name == "MultiConnector")
        mc_methods = {n.name for n in mc_cls.body if isinstance(n, ast.FunctionDef)}
        for m in ("build_connector_worker_meta", "on_kv_cache_ready", "reset_capture_state", "get_transfer_results"):
            self.assertIn(m, mc_methods)

        # 5. supports_transfer_polling is a @property on PrefillLaneConnector just like KVConnectorBase_V1.
        self.assertIsInstance(getattr(PrefillLaneConnector, "supports_transfer_polling"), property)

    def test_multiconnector_config_extraction_and_auto_attach(self) -> None:
        # Render hisparse + prefill_lane profile -> MultiConnector config
        prof = load_profile(ROOT / "profiles/tp2pp2-3090.json")
        argv = prof.render()["argv"]
        kt_dict = json.loads(argv[argv.index("--kv-transfer-config") + 1])
        vllm_cfg = SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=2, pipeline_parallel_size=2, enable_expert_parallel=False),
            kv_transfer_config=SimpleNamespace(**kt_dict),
            compilation_config=SimpleNamespace(cudagraph_capture_sizes=[1, 2, 4]),
        )
        extracted = extract_prefill_lane_extra_config(vllm_cfg)
        self.assertEqual(extracted["min_tokens"], prof.prefill_lane_min_tokens)
        self.assertEqual(extracted["chunk_tokens"], prof.prefill_lane_chunk_tokens)
        self.assertEqual(extracted["decode_sm_fraction"], prof.prefill_lane_decode_sm_fraction)

        # Lifecycle order: worker_ext initializes BEFORE PrefillLaneConnector is created!
        class FakeRunner:
            def __init__(self) -> None:
                self.cudagraph_manager = None

        class FakeWorker(PrefillLaneWorkerExtension):
            def __init__(self) -> None:
                self.vllm_config = vllm_cfg
                self.device = SimpleNamespace(type="cpu")
                self.local_rank = 0
                self._test_tp_rank = 0
                self._test_pp_rank = 0
                self.model_runner = FakeRunner()

        w = FakeWorker()
        w.init_worker_extension()
        try:
            # Connector constructed later auto-discovers worker_ext via process-local registry
            work_conn = PrefillLaneConnector(vllm_cfg, KVConnectorRole.WORKER)
            self.assertIs(work_conn._worker_ext, w)

            # Nested inside MultiConnector-shaped wrapper -> find_prefill_lane_connector finds it
            fake_multi = SimpleNamespace(sub_connectors=[SimpleNamespace(), work_conn])
            self.assertIs(find_prefill_lane_connector(fake_multi), work_conn)

            # Once cudagraph_manager appears, on_kv_cache_ready installs SplitDecodeGraphRouter
            w.model_runner.cudagraph_manager = SimpleNamespace(graphs={}, pool=None, run_fullgraph=lambda d: f"full:{d}")
            work_conn.on_kv_cache_ready()
            self.assertTrue(w._prefill_lane.graph_router.installed)
        finally:
            w.destroy_worker_extension()

    def test_thread_local_tp_router_isolation(self) -> None:
        import threading

        calls: list[tuple[str, Any, Any]] = []

        class FakeDevComm:
            def all_reduce(self, x: Any) -> Any:
                calls.append(("decode", x, None))
                return f"decode:{x}"

        class FakeDedicatedNccl:
            def all_reduce(self, x: Any, stream: Any = None) -> Any:
                calls.append(("prefill", x, stream))
                return f"prefill:{x}"

        tp_group = SimpleNamespace(device_communicator=FakeDevComm())
        self.assertTrue(install_thread_local_tp_router(tp_group))
        self.assertFalse(install_thread_local_tp_router(tp_group))  # Idempotent

        ded = DedicatedNcclTpCommunicator(FakeDedicatedNccl(), stream="s-default")
        barrier = threading.Barrier(2)
        bg_results: list[Any] = []

        def _prefill_thread() -> None:
            with use_prefill_tp_comm(ded, stream="s-prefill"):
                barrier.wait()
                for i in range(10):
                    bg_results.append(tp_group.device_communicator.all_reduce(f"p{i}"))
                barrier.wait()

        t = threading.Thread(target=_prefill_thread)
        t.start()
        barrier.wait()
        fg_results = [tp_group.device_communicator.all_reduce(f"d{i}") for i in range(10)]
        barrier.wait()
        t.join(timeout=5.0)

        self.assertEqual(fg_results, [f"decode:d{i}" for i in range(10)])
        self.assertEqual(bg_results, [f"prefill:p{i}" for i in range(10)])
        self.assertTrue(all(s == "s-prefill" for kind, _, s in calls if kind == "prefill"))
        # After exiting context, thread is back on decode path
        self.assertEqual(tp_group.device_communicator.all_reduce("after"), "decode:after")

    def test_split_decode_graph_router_and_profiling_guard(self) -> None:
        log: list[str] = []

        class FakeGraph:
            def __init__(self, label: str) -> None:
                self.label = label

            def replay(self) -> None:
                log.append(self.label)

        class FakeModelCGMgr:
            def __init__(self, max_full: int | None = None) -> None:
                self.graphs: dict[str, Any] = {"b1": FakeGraph("full-b1"), "b4": FakeGraph("full-b4")}
                self.pool = "orig-pool"
                self._max_full_descs_to_capture = max_full

            def run_fullgraph(self, desc: str) -> tuple[str, list[str]]:
                self.graphs[desc].replay()
                # Simulate MTP (hidden_states, aux_hidden_states) return value!
                return (f"hs:{desc}", [f"aux:{desc}"])

        runner = SimpleNamespace(
            device=SimpleNamespace(type="cpu"),
            vllm_config=SimpleNamespace(compilation_config=SimpleNamespace(cudagraph_capture_sizes=[1, 4])),
            cudagraph_manager=FakeModelCGMgr(max_full=2),  # profile_only run!
        )
        router = SplitDecodeGraphRouter(runner, decode_stream=None)
        self.assertTrue(router.install())
        router.register_split_graphs({"b1": FakeGraph("split-b1")})

        # Idle -> full bank; return tuple preserved!
        self.assertEqual(runner.cudagraph_manager.run_fullgraph("b1"), ("hs:b1", ["aux:b1"]))
        self.assertEqual(log[-1], "full-b1")

        # Overlap active -> split bank for b1, fallback to full bank for uncaptured b4
        router.set_overlap_active(True)
        self.assertEqual(runner.cudagraph_manager.run_fullgraph("b1"), ("hs:b1", ["aux:b1"]))
        self.assertEqual(log[-1], "split-b1")
        self.assertEqual(runner.cudagraph_manager.run_fullgraph("b4"), ("hs:b4", ["aux:b4"]))
        self.assertEqual(log[-1], "full-b4")

        # Simulate upstream replacing cudagraph_manager after profile_only teardown
        runner.cudagraph_manager = FakeModelCGMgr(max_full=None)
        self.assertFalse(router.installed)
        self.assertTrue(router.install())
        self.assertTrue(router.installed)
        self.assertEqual(runner.cudagraph_manager.run_fullgraph("b1"), ("hs:b1", ["aux:b1"]))
        self.assertEqual(log[-1], "split-b1")
        router.uninstall()
        self.assertFalse(router.installed)

    def test_worker_metadata_aggregation_and_receipt_flow(self) -> None:
        m1 = PrefillLaneWorkerMetadata(receipts=({"req_id": "r1", "generation": 1, "end_token": 2048, "ok": True},))
        m2 = PrefillLaneWorkerMetadata(receipts=({"req_id": "r1", "generation": 1, "end_token": 4096, "ok": True},))
        agg = m1.aggregate(m2)
        self.assertEqual(len(agg.receipts), 2)
        self.assertEqual([r["end_token"] for r in agg.receipts], [2048, 4096])

        # Exercise PrefillLaneConnector.get_finished -> build_connector_worker_meta -> update_connector_output
        vllm_cfg = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(kv_connector_extra_config={"min_tokens": 1024, "chunk_tokens": 2048})
        )
        sched_c = PrefillLaneConnector(vllm_cfg, KVConnectorRole.SCHEDULER)
        work_c = PrefillLaneConnector(vllm_cfg, KVConnectorRole.WORKER)
        self.assertFalse(work_c.supports_transfer_polling)

        req = SimpleNamespace(
            request_id="r-meta", num_prompt_tokens=4097, num_computed_tokens=0, prompt_token_ids=list(range(4097))
        )
        n_match, _ = sched_c.get_num_new_matched_tokens(req, 0)
        sched_c.update_state_after_alloc(req, [[0, 1]], n_match)
        meta1 = sched_c.build_connector_meta(None)
        self.assertEqual(len(meta1.dispatches), 1)
        self.assertEqual(len(meta1.dispatches[0].token_ids), 2048)

        # Fake worker ext returning chunk 1 receipt
        work_c.attach_worker_extension(
            SimpleNamespace(
                bind_kv_caches=lambda kv: None,
                poll_completed_chunks=lambda: [
                    {"req_id": "r-meta", "generation": 1, "end_token": 2048, "is_final_chunk": False, "cancelled": False, "ok": True}
                ],
            )
        )
        s_done, r_done = work_c.get_finished(set())
        self.assertIsNone(s_done)
        self.assertIsNone(r_done)
        wmeta = work_c.build_connector_worker_meta()
        self.assertIsNotNone(wmeta)
        self.assertEqual(len(wmeta.receipts), 1)
        # Second call without new completions returns None
        self.assertIsNone(work_c.build_connector_worker_meta())
        sched_c.update_connector_output(SimpleNamespace(kv_connector_worker_meta=wmeta))
        # Chunk 2 is now dispatched starting at 2048
        meta2 = sched_c.build_connector_meta(None)
        self.assertEqual(meta2.dispatches[0].start_token, 2048)
        self.assertTrue(meta2.dispatches[0].is_final_chunk)

    def test_failed_chunk_never_wakes_as_valid_kv_and_preserves_hma_groups(self) -> None:
        vllm_cfg = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(kv_connector_extra_config={"min_tokens": 1024, "chunk_tokens": 2048})
        )
        sched_c = PrefillLaneConnector(vllm_cfg, KVConnectorRole.SCHEDULER)
        work_c = PrefillLaneConnector(vllm_cfg, KVConnectorRole.WORKER)

        # Two HMA groups (e.g. attention group 0 + GDN/Mamba group 1)
        req = SimpleNamespace(
            request_id="r-hma-fail", num_prompt_tokens=2049, num_computed_tokens=0, prompt_token_ids=list(range(2049))
        )
        n_match, _ = sched_c.get_num_new_matched_tokens(req, 0)
        sched_c.update_state_after_alloc(req, ([10, 11], [90, 91]), n_match)
        meta = sched_c.build_connector_meta(None)
        self.assertEqual(meta.dispatches[0].block_ids, (10, 11))
        self.assertEqual(meta.dispatches[0].block_ids_by_group, ((10, 11), (90, 91)))

        # Final chunk fails (ok=False) -> MUST report in failed_recving, NEVER finished_recving!
        work_c.attach_worker_extension(
            SimpleNamespace(
                bind_kv_caches=lambda kv: None,
                poll_completed_chunks=lambda: [
                    {"req_id": "r-hma-fail", "generation": 1, "end_token": 2048, "is_final_chunk": True, "cancelled": False, "ok": False}
                ],
            )
        )
        res_w = work_c.get_transfer_results(set())
        self.assertEqual(res_w.finished_recving, set())
        self.assertEqual(res_w.failed_recving, {"r-hma-fail"})

        wmeta = work_c.build_connector_worker_meta()
        sched_c.update_connector_output(SimpleNamespace(kv_connector_worker_meta=wmeta))
        res_s = sched_c.get_transfer_results(set())
        self.assertEqual(res_s.finished_recving, set())
        self.assertEqual(res_s.failed_recving, {"r-hma-fail"})

    def test_pp_ring_stage_transport_with_buffers(self) -> None:
        sent: list[tuple[int, int, Any, Any]] = []
        recvd: list[tuple[int, int, Any, Any]] = []

        def _send(dst: int, tag: int, payload: Any, stream: Any) -> None:
            sent.append((dst, tag, payload, stream))

        def _recv(src: int, tag: int, stream: Any, buffers: Any = None) -> Any:
            recvd.append((src, tag, stream, buffers))
            return buffers

        t0 = TopologySpec(tp_size=2, pp_size=3, tp_rank=0, pp_rank=0)
        t1 = TopologySpec(tp_size=2, pp_size=3, tp_rank=0, pp_rank=1)
        t2 = TopologySpec(tp_size=2, pp_size=3, tp_rank=0, pp_rank=2)
        st0 = RingStageTransport(t0, send_fn=_send, recv_fn=_recv)
        st1 = RingStageTransport(t1, send_fn=_send, recv_fn=_recv)
        st2 = RingStageTransport(t2, send_fn=_send, recv_fn=_recv)

        self.assertIsNone(st0.recv_prev(7, stream="s0", buffers="buf0"))
        st0.send_next(7, "act0", stream="s0")
        self.assertEqual(st1.recv_prev(7, stream="s1", buffers="buf1"), "buf1")
        st1.send_next(7, "act1", stream="s1")
        self.assertEqual(st2.recv_prev(7, stream="s2", buffers="buf2"), "buf2")
        st2.send_next(7, "act2", stream="s2")  # Last stage -> no-op

        self.assertEqual(sent, [(1, 7, "act0", "s0"), (2, 7, "act1", "s1")])
        self.assertEqual(recvd, [(0, 7, "s1", "buf1"), (1, 7, "s2", "buf2")])

    def test_workspace_lane_extension_in_place(self) -> None:
        import types

        fake_mgr = SimpleNamespace(
            _num_lanes=1,
            _num_ubatches=2,
            _current_workspaces=["ws_u0_l0", "ws_u1_l0"],
            _persistent_resources=[{"k": 0}, {"k": 1}],
            _retained=[("r0", 0), ("r1", 0)],
            _locked=False,
        )
        fake_mgr.is_locked = lambda: fake_mgr._locked

        fake_ws_mod = types.ModuleType("vllm.v1.worker.workspace")
        fake_ws_mod.is_workspace_manager_initialized = lambda: True  # type: ignore[attr-defined]
        fake_ws_mod.current_workspace_manager = lambda: fake_mgr  # type: ignore[attr-defined]

        saved = {k: sys.modules.get(k) for k in ("vllm", "vllm.v1", "vllm.v1.worker", "vllm.v1.worker.workspace")}
        try:
            for name in ("vllm", "vllm.v1", "vllm.v1.worker"):
                sys.modules.setdefault(name, types.ModuleType(name))
            sys.modules["vllm.v1.worker.workspace"] = fake_ws_mod
            lane = ensure_prefill_workspace_lane()
            self.assertEqual(lane, 1)
            self.assertEqual(fake_mgr._num_lanes, 2)
            # Slot layout preserves (u=0,l=0) at index 0 and (u=1,l=0) at index 2!
            self.assertEqual(fake_mgr._current_workspaces, ["ws_u0_l0", None, "ws_u1_l0", None])
            self.assertEqual(fake_mgr._persistent_resources, [{"k": 0}, {}, {"k": 1}, {}])
            fake_mgr._locked = True
            with self.assertRaises(RuntimeError):
                ensure_prefill_workspace_lane()
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_gpu_executor_validation_and_packaging(self) -> None:
        topo = TopologySpec(tp_size=2, pp_size=1, tp_rank=0, pp_rank=0)
        ex = GpuPrefillChunkExecutor(runner=SimpleNamespace(), topology=topo, max_chunk_tokens=16)
        # Missing token_ids
        with self.assertRaises(ValueError):
            ex.execute_chunk(ChunkDispatch("r1", 1, 0, 4, (0,), False, ()), topo, NoOpStageTransport(), NoOpTpCommunicator())
        # Length mismatch
        with self.assertRaises(ValueError):
            ex.execute_chunk(ChunkDispatch("r1", 1, 0, 4, (0,), False, (1, 2)), topo, NoOpStageTransport(), NoOpTpCommunicator())
        # Exceeds max_chunk_tokens
        with self.assertRaises(ValueError):
            ex.execute_chunk(
                ChunkDispatch("r1", 1, 0, 32, (0,), False, tuple(range(32))), topo, NoOpStageTransport(), NoOpTpCommunicator()
            )

        # Compile every Python file in flash-next-v2 and verify Dockerfile + pyproject.toml
        import py_compile

        for py_file in sorted((ROOT / "flash_next").rglob("*.py")):
            py_compile.compile(str(py_file), doraise=True)
        pyproject = (ROOT / "pyproject.toml").read_text()
        self.assertIn('[project.entry-points."vllm.general_plugins"]', pyproject)
        self.assertIn('flash_next = "flash_next.plugin:register"', pyproject)
        dockerfile_path = ROOT / "docker/Dockerfile"
        if dockerfile_path.is_file():
            dockerfile = dockerfile_path.read_text()
            self.assertIn("build_green_helper.sh", dockerfile)
            self.assertIn("unittest discover", dockerfile)


if __name__ == "__main__":
    unittest.main()
