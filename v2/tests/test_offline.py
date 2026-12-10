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
from flash_next.prefill_lane.gpu_executor import (
    GpuPrefillChunkExecutor,
    install_thread_local_mamba_state_isolation,
    use_prefill_mamba_isolation,
)
from flash_next.prefill_lane.green_ctx import GreenContextError, GreenContextPair
from flash_next.prefill_lane.ple_private import (
    install_thread_local_ple_router,
    use_prefill_ple_staged,
)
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
    sibling = ROOT.parent / "vllm-upstream" / "vllm"
    if sibling.is_dir():
        return sibling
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
                tiers = ("gpu_resident",) if pp > 1 else ("gpu_resident", "hisparse")
                for tier in tiers:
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
        # HiSparse + PP > 1 is supported via FLASH_HISPARSE_ALLOW_PP=1.
        hs_pp2 = ServeProfile(
            name="ok-hisparse-pp2", model="/m", tp=2, pp=2, kv_tier="hisparse", hisparse_host_pool_gib=16.0
        ).render()
        self.assertEqual(hs_pp2["env"].get("FLASH_HISPARSE_ALLOW_PP"), "1")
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
        sched.on_chunk_complete("append-1", j_app.generation - 1, 52000, ok=True, rank=0)
        self.assertEqual(j_app.state, JobState.CANCELLING)

        # Matching drain receipt releases deferred free
        sched.on_chunk_complete("append-1", j_app.generation, 52000, ok=True, rank=0)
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
            sched.on_chunk_complete("fresh-1", j_fresh.generation, pos, ok=True, rank=0)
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
            seen_receipts = 0
            for _ in range(5):
                if finished_recving:
                    break
                meta = sched_conn.build_connector_meta(None)
                work_conn.bind_connector_metadata(meta)
                work_conn.start_load_kv(None)
                receipts: list[dict] = []
                if meta.dispatches:
                    deadline = time.monotonic() + 2.0
                    while not receipts and time.monotonic() < deadline:
                        receipts = workers[0].poll_completed_chunks()
                        if not receipts:
                            time.sleep(0.005)
                    self.assertGreaterEqual(len(receipts), 1)
                    self.assertTrue(all(r["ok"] for r in receipts))
                    seen_receipts += len(receipts)
                tr = work_conn.get_transfer_results(set())
                kv_out = SimpleNamespace(
                    finished_sending=tr.finished_sending or None,
                    finished_recving=tr.finished_recving or None,
                    failed_recving=set(tr.failed_recving),
                    kv_connector_worker_meta=SimpleNamespace(receipts=receipts),
                )
                sched_conn.update_connector_output(kv_out)
                if kv_out.finished_recving:
                    finished_recving |= kv_out.finished_recving
            self.assertEqual(seen_receipts, 2)
            self.assertEqual(finished_recving, {f"req-{tp}x{pp}"})
            self.assertFalse(sched_conn.scheduler._jobs)
            self.assertFalse(sched_conn._awaiting_done_ack)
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
        # Render hisparse + prefill_lane profile (TP4xPP1) -> MultiConnector config
        prof = load_profile(ROOT / "profiles/tp4-qwen4.json", overrides=["kv_tier=hisparse", "hisparse_host_pool_gib=16.0"])
        argv = prof.render()["argv"]
        kt_dict = json.loads(argv[argv.index("--kv-transfer-config") + 1])
        vllm_cfg = SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=4, pipeline_parallel_size=1, enable_expert_parallel=False),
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
                    {"req_id": "r-meta", "generation": 1, "end_token": 2048, "rank": 0, "is_final_chunk": False, "cancelled": False, "ok": True}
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
        # Chunk 2 is now dispatched starting at 2048 with last 16 PLE prefix tokens
        meta2 = sched_c.build_connector_meta(None)
        self.assertEqual(meta2.dispatches[0].start_token, 2048)
        self.assertTrue(meta2.dispatches[0].is_final_chunk)
        self.assertEqual(meta2.dispatches[0].ple_prefix_tokens, tuple(range(2032, 2048)))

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

        # Final chunk fails (ok=False) -> worker sends receipt only (no raw KVOutputAggregator
        # emit); scheduler broadcasts failed_acks on the next step so all workers emit lockstep
        # finished_recving + failed_recving into KVOutputAggregator.
        work_c.attach_worker_extension(
            SimpleNamespace(
                bind_kv_caches=lambda kv: None,
                cancel_prefill=lambda rid: None,
                submit_prefill_chunk=lambda c: None,
                set_overlap_active=lambda a: None,
                poll_completed_chunks=lambda: [
                    {"req_id": "r-hma-fail", "generation": 1, "end_token": 2048, "rank": 0, "is_final_chunk": True, "cancelled": False, "ok": False}
                ],
            )
        )
        res_w1 = work_c.get_transfer_results(set())
        self.assertEqual((res_w1.finished_sending, res_w1.finished_recving, res_w1.failed_recving), (set(), set(), set()))
        wmeta1 = work_c.build_connector_worker_meta()
        kv_out1 = SimpleNamespace(
            finished_sending=None, finished_recving=None, failed_recving=set(), kv_connector_worker_meta=wmeta1
        )
        sched_c.update_connector_output(kv_out1)
        self.assertIsNone(kv_out1.finished_recving)
        self.assertFalse(sched_c.scheduler._jobs)

        meta_ack = sched_c.build_connector_meta(None)
        self.assertEqual(meta_ack.failed_acks, ("r-hma-fail",))
        work_c.attach_worker_extension(
            SimpleNamespace(
                bind_kv_caches=lambda kv: None,
                cancel_prefill=lambda rid: None,
                submit_prefill_chunk=lambda c: None,
                set_overlap_active=lambda a: None,
                poll_completed_chunks=lambda: [],
            )
        )
        work_c.bind_connector_metadata(meta_ack)
        work_c.start_load_kv(None)
        res_w2 = work_c.get_transfer_results(set())
        self.assertEqual(res_w2.finished_recving, {"r-hma-fail"})
        self.assertEqual(res_w2.failed_recving, {"r-hma-fail"})
        kv_out2 = SimpleNamespace(
            finished_sending=None,
            finished_recving=set(res_w2.finished_recving),
            failed_recving=set(res_w2.failed_recving),
            kv_connector_worker_meta=work_c.build_connector_worker_meta(),
        )
        sched_c.update_connector_output(kv_out2)
        self.assertEqual(kv_out2.finished_recving, {"r-hma-fail"})
        self.assertIsNone(kv_out2.finished_sending)
        self.assertFalse(sched_c._awaiting_failed_ack)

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

    def test_ple_and_mamba_thread_local_isolation_and_block_alignment(self) -> None:
        import threading

        # 1. Thread-local PLE staged_rows isolation (decode vs prefill concurrently)
        class FakePleEmb:
            def staged_rows(self, num_tokens: int) -> str:
                return f"decode_rows:{num_tokens}"

        self.assertTrue(install_thread_local_ple_router(FakePleEmb))
        self.assertFalse(install_thread_local_ple_router(FakePleEmb))
        emb = FakePleEmb()
        barrier = threading.Barrier(2)
        bg_out: list[Any] = []

        def _bg_ple() -> None:
            with use_prefill_ple_staged({id(emb): [10, 20, 30, 40]}):
                barrier.wait()
                bg_out.append(emb.staged_rows(3))
                barrier.wait()

        t = threading.Thread(target=_bg_ple)
        t.start()
        barrier.wait()
        fg_out = emb.staged_rows(2)
        barrier.wait()
        t.join(timeout=5.0)
        self.assertEqual(fg_out, "decode_rows:2")
        self.assertEqual(bg_out, [[10, 20, 30]])

        # 2. Thread-local Mamba/GDN mamba_aligned_state_indices isolation
        class FakeGdnBuilder:
            def __init__(self) -> None:
                self.mamba_aligned_state_indices = "decode_slot_buf"

        b = FakeGdnBuilder()
        cur = b.__dict__["mamba_aligned_state_indices"]
        self.assertTrue(install_thread_local_mamba_state_isolation(FakeGdnBuilder))
        b.__dict__["_flash_decode_mamba_aligned_state_indices"] = cur
        self.assertEqual(b.mamba_aligned_state_indices, "decode_slot_buf")
        with use_prefill_mamba_isolation():
            self.assertIsNone(b.mamba_aligned_state_indices)
            b.mamba_aligned_state_indices = "ignored_on_prefill"
        self.assertEqual(b.mamba_aligned_state_indices, "decode_slot_buf")

        # 3. Mamba block-aligned chunking (block_align_tokens=1600)
        sched = PrefillLaneScheduler(
            PrefillLanePolicy(min_tokens=1000, chunk_tokens=3344, block_align_tokens=1600)
        )
        sched.register("r-align", 5001, 0, 5000, (1, 2, 3, 4), tuple(range(5001)))
        seen_ranges: list[tuple[int, int]] = []
        pos = 0
        while pos < 5000:
            ds = sched.plan_dispatches()
            self.assertEqual(len(ds), 1)
            d = ds[0]
            seen_ranges.append((d.start_token, d.start_token + d.num_tokens))
            # Never crosses a 1600-token Mamba block boundary inside one chunk!
            self.assertEqual(d.start_token // 1600, (d.start_token + d.num_tokens - 1) // 1600)
            pos = d.start_token + d.num_tokens
            sched.on_chunk_complete("r-align", d.generation, pos, ok=True, rank=0)
        self.assertEqual(seen_ranges, [(0, 1600), (1600, 3200), (3200, 4800), (4800, 5000)])

    def test_multi_worker_chunk_barrier_and_prefill_persistent_workspace(self) -> None:
        # 1. Multi-worker (TP2xPP2, world_size=4) receipt barrier prevents premature/duplicate dispatch.
        sched = PrefillLaneScheduler(
            PrefillLanePolicy(min_tokens=1000, chunk_tokens=1600, block_align_tokens=1600),
            expected_workers=4,
        )
        job = sched.register("r-pp2", 4001, 0, 4000, (1, 2, 3), tuple(range(4001)))
        d0 = sched.plan_dispatches()
        self.assertEqual([(d.start_token, d.num_tokens) for d in d0], [(0, 1600)])
        # First 3 workers complete chunk 0 -> chunk 1 MUST NOT dispatch yet.
        for r in range(3):
            sched.on_chunk_complete("r-pp2", job.generation, 1600, ok=True, rank=r)
            self.assertEqual(sched.plan_dispatches(), [])
        # 4th worker completes chunk 0 -> chunk 1 dispatches cleanly.
        sched.on_chunk_complete("r-pp2", job.generation, 1600, ok=True, rank=3)
        d1 = sched.plan_dispatches()
        self.assertEqual([(d.start_token, d.num_tokens) for d in d1], [(1600, 1600)])
        # Late/stale receipt for old end_token=1600 MUST NOT disturb in-flight chunk 1 (end_token=3200).
        sched.on_chunk_complete("r-pp2", job.generation, 1600, ok=True, rank=0)
        self.assertEqual(sched.plan_dispatches(), [])
        self.assertEqual(job.inflight_end, 3200)
        # Cancel mid-flight -> blocks stay deferred until all 4 workers report drain.
        self.assertTrue(sched.cancel("r-pp2"))
        for r in range(3):
            sched.on_chunk_complete("r-pp2", job.generation, 3200, ok=True, rank=r)
            self.assertEqual(sched.take_finished(), (set(), set()))
        sched.on_chunk_complete("r-pp2", job.generation, 3200, ok=True, rank=3)
        self.assertEqual(sched.take_finished(), (set(), {"r-pp2"}))

        # 2. Locked WorkspaceManager: lane 1 allows lazy persistent init while lane 0 stays locked.
        from contextvars import ContextVar
        import types
        from flash_next.prefill_lane.gpu_comm import ensure_prefill_workspace_lane

        lane_var: ContextVar[int] = ContextVar("test_ws_lane", default=0)

        class FakeWsMgr:
            def __init__(self) -> None:
                self._num_lanes = 1
                self._num_ubatches = 1
                self._current_workspaces: list[Any] = [None]
                self._persistent_resources: list[dict[Any, Any]] = [{}]
                self._retained: list[Any] = [None]
                self._locked = False

            def is_locked(self) -> bool:
                return self._locked

            def _get_workspace_id(self) -> int:
                return lane_var.get()

            def get_persistent_resource(self, key: Any, factory: Any) -> Any:
                res = self._persistent_resources[self._get_workspace_id()]
                if key not in res:
                    if self._locked:
                        raise AssertionError("locked")
                    res[key] = factory()
                return res[key]

        fake_mgr = FakeWsMgr()
        fake_mod = types.ModuleType("vllm.v1.worker.workspace")
        fake_mod._workspace_lane = lane_var  # type: ignore[attr-defined]
        fake_mod.current_workspace_manager = lambda: fake_mgr  # type: ignore[attr-defined]
        fake_mod.is_workspace_manager_initialized = lambda: True  # type: ignore[attr-defined]
        saved = {k: sys.modules.get(k) for k in ("vllm", "vllm.v1", "vllm.v1.worker", "vllm.v1.worker.workspace")}
        try:
            for pkg in ("vllm", "vllm.v1", "vllm.v1.worker"):
                if pkg not in sys.modules:
                    sys.modules[pkg] = types.ModuleType(pkg)
            sys.modules["vllm.v1.worker.workspace"] = fake_mod
            lane = ensure_prefill_workspace_lane()
            self.assertEqual(lane, 1)
            fake_mgr._locked = True
            # Lane 0 stays strictly locked.
            with self.assertRaises(AssertionError):
                fake_mgr.get_persistent_resource(("marlin_locks", "s0"), lambda: "bad")
            # Lane 1 initializes once and caches cleanly.
            tok = lane_var.set(1)
            try:
                calls = [0]

                def _mk() -> str:
                    calls[0] += 1
                    return "marlin_lock_buf"

                self.assertEqual(fake_mgr.get_persistent_resource(("marlin_locks", "s1"), _mk), "marlin_lock_buf")
                self.assertEqual(fake_mgr.get_persistent_resource(("marlin_locks", "s1"), _mk), "marlin_lock_buf")
                self.assertEqual(calls[0], 1)
            finally:
                lane_var.reset(tok)
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_ple_prefetch_sync_and_topk_buffer_thread_local_isolation(self) -> None:
        import threading
        from flash_next.prefill_lane.ple_private import (
            _PLE_TLS,
            install_thread_local_buffer_router,
            install_thread_local_ple_prefetch_router,
        )

        class FakePinnedEmb:
            supports_prefetch = True

            def __init__(self) -> None:
                self.sync_calls = 0

            def sync_lookup(self, ngram_ids: Any) -> Any:
                self.sync_calls += 1

                class _FakeT:
                    def flatten(self, _d: int) -> str:
                        return f"sync:{ngram_ids}"

                return _FakeT()

        class FakeNgramMod:
            use_sequence_parallel = False

            def __init__(self) -> None:
                self.ngram_embedding = FakePinnedEmb()
                self.prefetch_calls = 0

            def compute_ngram_ids(self, ids: Any, _qsl: Any, _ctx: Any) -> str:
                return f"ids:{ids}"

            def start_prefetch(self, *_args: Any) -> str:
                self.prefetch_calls += 1
                return "decode_prefetch"

            def forward(self, _h: Any, ids: Any, _qsl: Any, _ctx: Any) -> str:
                return f"decode_finalize:{ids}"

        class FakeQsaLayer:
            def __init__(self) -> None:
                self.topk_indices_buffer = "decode_1024_buf"

        self.assertTrue(install_thread_local_ple_prefetch_router(FakeNgramMod))
        self.assertFalse(install_thread_local_ple_prefetch_router(FakeNgramMod))
        ple = FakeNgramMod()
        qsa = FakeQsaLayer()
        qsa.__dict__["_flash_decode_topk_indices_buffer"] = qsa.__dict__["topk_indices_buffer"]
        self.assertTrue(install_thread_local_buffer_router(FakeQsaLayer, "topk_indices_buffer", "topk_buf"))

        barrier = threading.Barrier(2)
        bg: dict[str, Any] = {}

        def _bg() -> None:
            _PLE_TLS.prefill_sync_prefetch = True
            _PLE_TLS.topk_buf = "prefill_3344_buf"
            try:
                barrier.wait()
                bg["start"] = ple.start_prefetch(1600)
                bg["fwd"] = ple.forward(None, 1600, None, None)
                bg["topk"] = qsa.topk_indices_buffer
                barrier.wait()
            finally:
                _PLE_TLS.prefill_sync_prefetch = False
                delattr(_PLE_TLS, "topk_buf")

        t = threading.Thread(target=_bg)
        t.start()
        barrier.wait()
        fg_start = ple.start_prefetch(16)
        fg_fwd = ple.forward(None, 16, None, None)
        fg_topk = qsa.topk_indices_buffer
        barrier.wait()
        t.join(timeout=5.0)

        self.assertEqual(fg_start, "decode_prefetch")
        self.assertEqual(fg_fwd, "decode_finalize:16")
        self.assertEqual(fg_topk, "decode_1024_buf")
        self.assertEqual(ple.prefetch_calls, 1)
        self.assertIsNone(bg["start"])
        self.assertEqual(bg["fwd"], "sync:ids:1600")
        self.assertEqual(bg["topk"], "prefill_3344_buf")
        self.assertEqual(ple.ngram_embedding.sync_calls, 1)

    def test_mamba_boundary_copy_copies_both_conv_and_ssm_state(self) -> None:
        import types
        from flash_next.prefill_lane.gpu_executor import _copy_mamba_boundary_state
        from flash_next.prefill_lane.scheduler_state import ChunkDispatch

        class FakeSlot:
            def __init__(self, val: int) -> None:
                self.val = val

            def copy_(self, other: "FakeSlot") -> None:
                self.val = other.val

        class FakeStateBuf:
            def __init__(self, vals: list[int]) -> None:
                self.slots = [FakeSlot(v) for v in vals]

            def numel(self) -> int:
                return len(self.slots)

            def __getitem__(self, idx: int) -> FakeSlot:
                return self.slots[idx]

        class FakeMambaSpec:
            pass

        conv_state = FakeStateBuf([0, 11, 22, 0])
        ssm_state = FakeStateBuf([0, 101, 202, 0])
        layer = SimpleNamespace(kv_cache=(conv_state, ssm_state))
        runner = SimpleNamespace(
            vllm_config=SimpleNamespace(
                compilation_config=SimpleNamespace(static_forward_context={"gdn_0": layer})
            )
        )
        grp = SimpleNamespace(block_size=1600, kv_cache_specs={"gdn_0": FakeMambaSpec()})
        chunk = ChunkDispatch(req_id="r1", generation=1, start_token=1600, num_tokens=1600, block_ids=(1, 3), is_final_chunk=False)

        fake_mod = types.ModuleType("vllm.v1.kv_cache_interface")
        fake_mod.MambaSpec = FakeMambaSpec  # type: ignore[attr-defined]
        saved = {k: sys.modules.get(k) for k in ("vllm", "vllm.v1", "vllm.v1.kv_cache_interface")}
        try:
            for pkg in ("vllm", "vllm.v1"):
                if pkg not in sys.modules:
                    sys.modules[pkg] = types.ModuleType(pkg)
            sys.modules["vllm.v1.kv_cache_interface"] = fake_mod
            _copy_mamba_boundary_state(runner, chunk, [grp], ((1, 3),), 1600)
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

        self.assertEqual(conv_state.slots[3].val, 11)
        self.assertEqual(ssm_state.slots[3].val, 101)

        # NULL_BLOCK_ID (0) in intermediate Mamba columns resolves to live tail block.
        from flash_next.prefill_lane.gpu_executor import _resolve_mamba_block

        self.assertEqual([_resolve_mamba_block((0, 0, 7), i) for i in range(3)], [7, 7, 7])
        self.assertEqual([_resolve_mamba_block((99, 0, 7), i) for i in range(3)], [99, 7, 7])

    def test_hisparse_host_writes_and_index_group_isolation(self) -> None:
        from flash_next.prefill_lane.gpu_executor import _compute_hisparse_host_writes
        from flash_next.prefill_lane.ple_private import (
            _PrefillHiSparseIndexGroup,
            install_thread_local_map_router,
        )

        # Non-HiSparse returns None
        plain_grp = SimpleNamespace(block_size=1600, host_resident=False)
        self.assertIsNone(_compute_hisparse_host_writes([plain_grp], ((1, 2),), 0, 1600, 1600))

        # HiSparse aligned + unaligned + contiguous coalescing
        host_grp = SimpleNamespace(block_size=1600, host_resident=True)
        # Single aligned block
        self.assertEqual(
            _compute_hisparse_host_writes([host_grp], ((5, 9),), 1600, 1600, 1600),
            [(0, 9 * 1600, 1600)],
        )
        # Cross two non-contiguous blocks
        self.assertEqual(
            _compute_hisparse_host_writes([host_grp], ((5, 9),), 1500, 300, 1600),
            [(0, 5 * 1600 + 1500, 100), (100, 9 * 1600, 200)],
        )
        # Cross two contiguous blocks -> coalesced into one DMA span
        self.assertEqual(
            _compute_hisparse_host_writes([host_grp], ((5, 6),), 1500, 300, 1600),
            [(0, 5 * 1600 + 1500, 300)],
        )

        # Thread-local map router isolates prefill thread from decode's HiSparse index_group
        class FakeImpl:
            def __init__(self, ig: object) -> None:
                self.index_group = ig

        class FakeQSA:
            def __init__(self, ig: object) -> None:
                self.index_group = ig
                self.impl = FakeImpl(ig)

        orig_ig = SimpleNamespace(name="decode_ig")
        qsa = FakeQSA(orig_ig)
        qsa.__dict__["_flash_decode_index_group"] = orig_ig
        qsa.impl.__dict__["_flash_decode_index_group"] = orig_ig
        self.assertTrue(install_thread_local_map_router(FakeQSA, "index_group", "hisparse_groups"))
        self.assertTrue(install_thread_local_map_router(FakeImpl, "index_group", "hisparse_groups"))

        shim = _PrefillHiSparseIndexGroup(orig_ig, scratch_gpu="SCRATCH", linear_slots=[0, 1, 2, 3])
        from flash_next.prefill_lane import ple_private

        # Decode thread sees orig_ig untouched
        self.assertIs(qsa.index_group, orig_ig)
        self.assertIs(qsa.impl.index_group, orig_ig)
        # Unvisited instance of the same class (e.g. MTP draft QSA layer) keeps its own attr.
        draft_ig = SimpleNamespace(name="draft_ig")
        draft_qsa = FakeQSA(draft_ig)
        self.assertIs(draft_qsa.index_group, draft_ig)
        self.assertIs(draft_qsa.impl.index_group, draft_ig)
        # Prefill thread with TLS mapping sees shim on both QSA and QSAImpl
        ple_private._PLE_TLS.hisparse_groups = {id(orig_ig): shim}
        try:
            self.assertIs(qsa.index_group, shim)
            self.assertIs(qsa.impl.index_group, shim)
            shim._cache._num_tokens = 3
            buf, slots, n = shim.cache(0).write_target(3, 3)
            self.assertEqual((buf, slots, n), ("SCRATCH", [0, 1, 2], 3))
        finally:
            ple_private._PLE_TLS.hisparse_groups = None
        self.assertIs(qsa.index_group, orig_ig)
        self.assertIs(qsa.impl.index_group, orig_ig)

    def test_deferred_async_load_preserves_pre_external_start_token(self) -> None:
        from flash_next.prefill_lane.connector import KVConnectorRole, PrefillLaneConnector

        cfg = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                kv_connector_extra_config={"min_tokens": 100, "chunk_tokens": 1600, "block_align_tokens": 1600}
            ),
            parallel_config=SimpleNamespace(world_size=1),
        )
        conn = PrefillLaneConnector(cfg, KVConnectorRole.SCHEDULER)
        # Simulate async scheduling (defer_load=True): vLLM advances request.num_computed_tokens
        # to prompt_len - 1 BEFORE calling update_state_after_alloc().
        toks = list(range(5000))
        req = SimpleNamespace(
            request_id="deferred-1",
            num_prompt_tokens=5000,
            num_computed_tokens=1600,  # local prefix hit of 1600 tokens
            prompt_token_ids=toks,
        )
        matched, is_async = conn.get_num_new_matched_tokens(req, 1600)
        self.assertEqual((matched, is_async), (3200, True))
        # Now vLLM advances num_computed_tokens = 1600 + 3200 = 4800 before deferred alloc hook!
        req.num_computed_tokens = 4800
        conn.update_state_after_alloc(req, ((1, 2, 3, 4),), matched)
        dispatches = conn.scheduler.plan_dispatches()
        self.assertEqual(len(dispatches), 1)
        self.assertEqual(dispatches[0].start_token, 1600)
        self.assertEqual(dispatches[0].num_tokens, 1600)
        self.assertEqual(len(dispatches[0].token_ids), 1600)

    def test_hisparse_pp_host_budget_matches_across_asymmetric_mtp_stages(self) -> None:
        from flash_next.plugin import _scale_hisparse_pp_host_budget

        layer_types = ["linear_attention"] * 36 + ["full_attention"] * 12
        hf_text = SimpleNamespace(layer_types=layer_types, mtp_num_hidden_layers=1)
        cfg_mtp = SimpleNamespace(
            model_config=SimpleNamespace(hf_text_config=hf_text),
            speculative_config=SimpleNamespace(method="mtp"),
        )
        host_budget = 40 * (1 << 30)
        grp_pp0 = SimpleNamespace(host_resident=True, kv_cache_specs={f"l{i}": None for i in range(6)})
        grp_pp1 = SimpleNamespace(host_resident=True, kv_cache_specs={f"l{i}": None for i in range(7)})
        b0 = _scale_hisparse_pp_host_budget(cfg_mtp, [grp_pp0], host_budget, pp=2)
        b1 = _scale_hisparse_pp_host_budget(cfg_mtp, [grp_pp1], host_budget, pp=2)
        per_layer_block = 1600 * 2 * 2 * 256 * 2  # BF16 QSA block
        self.assertEqual(b0 // (6 * per_layer_block), b1 // (7 * per_layer_block))
        self.assertLessEqual(b0 + b1, host_budget)

        # Also works via TLS total_host_layers even when hf_text_config has no layer_types.
        from flash_next import plugin as plugin_mod

        cfg_no_lt = SimpleNamespace(model_config=SimpleNamespace(hf_text_config=SimpleNamespace()), speculative_config=None)
        plugin_mod._HISPARSE_PP_TLS.total_host_layers = 13
        try:
            t0 = _scale_hisparse_pp_host_budget(cfg_no_lt, [grp_pp0], host_budget, pp=2)
            t1 = _scale_hisparse_pp_host_budget(cfg_no_lt, [grp_pp1], host_budget, pp=2)
        finally:
            plugin_mod._HISPARSE_PP_TLS.total_host_layers = 0
        self.assertEqual(t0, b0)
        self.assertEqual(t1, b1)

    def test_thread_local_forward_context_prevents_concurrent_clobber(self) -> None:
        import contextlib
        import threading
        import types
        from flash_next.prefill_lane.ple_private import install_thread_local_forward_context

        fc_mod = types.ModuleType("_fake_vllm_fc")
        fc_mod._forward_context = None

        def orig_get():
            assert fc_mod._forward_context is not None
            return fc_mod._forward_context

        def orig_avail():
            return fc_mod._forward_context is not None

        @contextlib.contextmanager
        def orig_override(ctx):
            prev = fc_mod._forward_context
            fc_mod._forward_context = ctx
            try:
                yield
            finally:
                fc_mod._forward_context = prev

        fc_mod.get_forward_context = orig_get
        fc_mod.is_forward_context_available = orig_avail
        fc_mod.override_forward_context = orig_override

        # Simulate a late-imported caller holding direct imported function refs.
        caller_mod = types.ModuleType("_fake_gdn_caller")
        caller_mod.get_forward_context = orig_get
        caller_mod.override_forward_context = orig_override
        sys.modules["_fake_gdn_caller"] = caller_mod
        try:
            self.assertTrue(install_thread_local_forward_context(fc_mod))
            self.assertIs(caller_mod.get_forward_context, fc_mod.get_forward_context)

            barrier = threading.Barrier(2)
            errors: list[BaseException] = []

            def worker(tag: str) -> None:
                try:
                    for i in range(200):
                        with caller_mod.override_forward_context((tag, i)):
                            if i == 0:
                                barrier.wait(timeout=2.0)
                            self.assertEqual(caller_mod.get_forward_context(), (tag, i))
                except BaseException as exc:
                    errors.append(exc)

            t1 = threading.Thread(target=worker, args=("decode",))
            t2 = threading.Thread(target=worker, args=("prefill",))
            t1.start()
            t2.start()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)
            self.assertEqual(errors, [])
        finally:
            sys.modules.pop("_fake_gdn_caller", None)

    def test_zero_draft_layer_blocks_clears_reused_hma_slab_for_mtp_wakeup(self) -> None:
        import numpy as np
        from flash_next.prefill_lane.gpu_executor import _zero_draft_layer_blocks
        from flash_next.prefill_lane.scheduler_state import ChunkDispatch

        class FakeTensor:
            def __init__(self, arr: np.ndarray) -> None:
                self._arr = arr
                self.shape = arr.shape

            def numel(self) -> int:
                return int(self._arr.size)

            def __getitem__(self, idx: int) -> "FakeTensor":
                return FakeTensor(self._arr[idx])

            def zero_(self) -> None:
                self._arr[...] = 0.0

        # Simulate reused HMA slab containing NaN/garbage from prior Mamba FP32 state.
        target_idx = FakeTensor(np.full((10, 4), 7.0, dtype=np.float32))
        draft_idx = FakeTensor(np.full((10, 4), np.nan, dtype=np.float32))
        draft_raw = FakeTensor(np.full((10, 4), np.inf, dtype=np.float32))
        draft_host = FakeTensor(np.full((10, 4), np.nan, dtype=np.float32))

        static_ctx = {
            "target_qsa_idx": SimpleNamespace(is_draft_layer=False, kv_cache=target_idx),
            "mtp_qsa_idx": SimpleNamespace(is_draft_layer=True, kv_cache=draft_idx),
            "mtp_qsa_raw": SimpleNamespace(is_draft_layer=True, kv_cache=draft_raw),
            "mtp_qsa_host": SimpleNamespace(is_draft_layer=True, kv_cache=draft_host),
        }
        runner = SimpleNamespace(
            vllm_config=SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context=static_ctx))
        )
        kv_groups = [
            SimpleNamespace(block_size=1600, kv_cache_specs={"mtp_qsa_host": object()}),
            SimpleNamespace(block_size=1600, kv_cache_specs={"target_qsa_idx": object(), "mtp_qsa_idx": object()}),
            SimpleNamespace(block_size=1600, kv_cache_specs={"mtp_qsa_raw": object()}),
        ]
        # Prefix-hit wakeup: blocks 1..2 cached (already clean), new chunk covers block 3 (col 2),
        # circular raw buffer is single block [5].
        chunk = ChunkDispatch(
            req_id="prefix-hit-req",
            generation=2,
            start_token=3200,
            num_tokens=1600,
            block_ids=(1, 2, 3),
            is_final_chunk=True,
            block_ids_by_group=((1, 2, 3), (4, 6, 7), (5,)),
        )
        _zero_draft_layer_blocks(runner, chunk, kv_groups, chunk.block_ids_by_group, 1600)

        # Target indexer block untouched (never races target forward); draft blocks cleanly zeroed!
        self.assertTrue(np.all(target_idx._arr[7] == 7.0))
        self.assertTrue(np.all(draft_idx._arr[7] == 0.0))
        self.assertTrue(np.all(draft_raw._arr[5] == 0.0))
        self.assertTrue(np.all(draft_host._arr[3] == 0.0))
        # Unrelated blocks owned by other requests untouched.
        self.assertTrue(np.all(np.isnan(draft_idx._arr[8])))

    def test_pad_block_table_row_matches_fixed_decode_width(self) -> None:
        from flash_next.prefill_lane.gpu_executor import _pad_block_table_row

        self.assertEqual(_pad_block_table_row([3, 7], 5), [3, 7, 0, 0, 0])
        self.assertEqual(_pad_block_table_row([3, 7], 2), [3, 7])
        self.assertEqual(_pad_block_table_row([3, 7], 1), [3, 7])

    def test_shared_experts_isolation_prevents_concurrent_output_race(self) -> None:
        import threading
        from flash_next.prefill_lane.ple_private import PrefillModelIsolation

        class FakeSharedExperts:
            def __init__(self) -> None:
                self._output: list[Any] = [None, None]

            @property
            def _disable_shared_experts_overlap(self) -> bool:
                return False

            def maybe_forward_async(self, x: Any) -> bool:
                if self._disable_shared_experts_overlap:
                    return False
                assert self._output[0] is None
                self._output[0] = f"async:{x}"
                return True

            def forward(self, x: Any) -> None:
                if not self._disable_shared_experts_overlap:
                    return
                assert self._output[0] is None
                self._output[0] = f"sync:{x}"

            @property
            def output(self) -> Any:
                out = self._output[0]
                self._output[0] = None
                return out

        se = FakeSharedExperts()
        fake_model = SimpleNamespace(modules=lambda: [SimpleNamespace(_shared_experts=se)])
        iso = PrefillModelIsolation(fake_model, max_chunk_tokens=1664, device=SimpleNamespace(type="cpu"))
        barrier = threading.Barrier(2)
        bg_res: list[Any] = []

        def _prefill_thread() -> None:
            with iso.activate():
                barrier.wait()
                used_async = se.maybe_forward_async("prefill-1664")
                se.forward("prefill-1664")
                barrier.wait()
                bg_res.append((used_async, se.output))

        t = threading.Thread(target=_prefill_thread)
        t.start()
        barrier.wait()
        fg_async = se.maybe_forward_async("decode-322")
        barrier.wait()
        fg_out = se.output
        t.join(timeout=5.0)
        self.assertTrue(fg_async)
        self.assertEqual(fg_out, "async:decode-322")
        self.assertEqual(bg_res, [(False, "sync:prefill-1664")])

    def test_cancel_prefill_when_idle_emits_immediate_cancelled_receipt(self) -> None:
        # Audit V7: abort arriving right after a chunk finishes (nothing queued/running)
        # must still emit a cancelled receipt so finished_sending releases deferred blocks.
        class DummyWorker(PrefillLaneWorkerExtension):
            def __init__(self) -> None:
                self.vllm_config = SimpleNamespace(
                    parallel_config=SimpleNamespace(
                        tensor_parallel_size=1, pipeline_parallel_size=1, rank=0
                    ),
                    kv_transfer_config=SimpleNamespace(
                        kv_connector_extra_config={"min_tokens": 1024, "chunk_tokens": 1024}
                    ),
                    scheduler_config=SimpleNamespace(max_num_batched_tokens=512),
                )
                self.local_rank = 0
                self.device = SimpleNamespace(type="cpu")
                self._test_tp_rank = 0
                self._test_pp_rank = 0
                self._test_chunk_fn = lambda chunk, topo, st, tp: True
                self.init_worker_extension()

        w = DummyWorker()
        try:
            w.cancel_prefill("req-idle-abort")
            receipts = w.poll_completed_chunks()
            self.assertEqual(len(receipts), 1)
            self.assertEqual(receipts[0]["req_id"], "req-idle-abort")
            self.assertTrue(receipts[0]["cancelled"])
            self.assertFalse(receipts[0]["ok"])
        finally:
            w.destroy_worker_extension()

    def test_thread_local_pp_group_isolates_single_pp_stage_during_mtp_overlap(self) -> None:
        import contextlib
        import threading
        import types
        from flash_next.prefill_lane.ple_private import install_thread_local_pp_group

        fake_ps = types.ModuleType("_fake_parallel_state_tl_test")
        fake_ps._PP = SimpleNamespace(is_first_rank=False, is_last_rank=True, name="pp_real")
        fake_ps._PP_SINGLE_STAGE = SimpleNamespace(is_first_rank=True, is_last_rank=True, name="pp_single")

        def _orig_get() -> Any:
            return fake_ps._PP

        @contextlib.contextmanager
        def _orig_single():
            old = fake_ps._PP
            fake_ps._PP = fake_ps._PP_SINGLE_STAGE
            try:
                yield
            finally:
                fake_ps._PP = old

        def _orig_in_single() -> bool:
            return fake_ps._PP is fake_ps._PP_SINGLE_STAGE

        fake_ps.get_pp_group = _orig_get
        fake_ps.single_pp_stage = _orig_single
        fake_ps.in_single_pp_stage = _orig_in_single

        fake_consumer = types.ModuleType("_fake_model_consumer_tl_test")
        fake_consumer.get_pp_group = _orig_get
        sys.modules["_fake_model_consumer_tl_test"] = fake_consumer
        try:
            self.assertTrue(install_thread_local_pp_group(fake_ps))
            barrier = threading.Barrier(2)
            prefill_seen: list[tuple[bool, bool]] = []

            def _prefill() -> None:
                barrier.wait()
                prefill_seen.append((fake_consumer.get_pp_group().is_first_rank, fake_ps.in_single_pp_stage()))
                barrier.wait()

            t = threading.Thread(target=_prefill)
            t.start()
            with fake_ps.single_pp_stage():
                self.assertTrue(fake_ps.get_pp_group().is_first_rank)
                self.assertTrue(fake_ps.in_single_pp_stage())
                barrier.wait()
                barrier.wait()
            t.join(timeout=5.0)
            self.assertEqual(prefill_seen, [(False, False)])
            self.assertFalse(fake_ps.get_pp_group().is_first_rank)
        finally:
            sys.modules.pop("_fake_model_consumer_tl_test", None)

    def test_mamba_local_hit_preservation_keeps_cached_state_block_pinned(self) -> None:
        from flash_next.prefill_lane.connector import _install_mamba_local_hit_preservation

        seen: list[tuple[int, int]] = []

        class FakeMambaManager:
            block_size = 1664
            prefix_caching = True
            _mid_block_states: dict[str, set[int]] = {}
            req_to_blocks = {
                "r-same": [SimpleNamespace(is_null=True), SimpleNamespace(is_null=False), SimpleNamespace(is_null=False)],
            }

            def add_local_computed_blocks(
                self, req_id: str, blocks: Any, local_toks: int, ext_toks: int
            ) -> None:
                seen.append((local_toks, ext_toks))

            def _decode_resume_block_idx(
                self, req_id: str, processed_tokens: int, num_prompt_tokens: int
            ) -> int | None:
                idx = (processed_tokens // self.block_size) - 1
                if idx < num_prompt_tokens // self.block_size:
                    return None
                return idx

        self.assertTrue(_install_mamba_local_hit_preservation(FakeMambaManager))
        self.assertFalse(_install_mamba_local_hit_preservation(FakeMambaManager))
        mgr = FakeMambaManager()
        # Append turn (local > 0 and external > 0 with cached hit blocks): pass external=0 so
        # add_local_computed_blocks touches & retains the cached Mamba boundary state block.
        mgr.add_local_computed_blocks("r-append", [object()], 1664, 1664)
        # Fresh turn (local == 0): untouched pass-through.
        mgr.add_local_computed_blocks("r-fresh", [], 0, 3328)
        self.assertEqual(seen, [(1664, 0), (0, 3328)])
        # Same-block decode keeps prompt boundary block (idx=1 for 3400-tok prompt) pinned until free/cross-block.
        self.assertEqual(mgr._decode_resume_block_idx("r-same", 3400, 3400), 1)
        self.assertEqual(mgr._decode_resume_block_idx("r-same", 5000, 3400), 2)

        # Bounded append yield preserves active bulk owner and prevents fresh-turn starvation.
        sched = PrefillLaneScheduler(
            PrefillLanePolicy(min_tokens=1664, chunk_tokens=1664, max_inflight_chunks=1, max_append_yield_chunks=2),
            expected_workers=1,
        )
        j_bulk = sched.register("bulk", 6657, 0, 6656, (1, 2, 3, 4))
        d0 = sched.plan_dispatches()
        self.assertEqual([d.req_id for d in d0], ["bulk"])
        sched.on_chunk_complete("bulk", j_bulk.generation, 1664, ok=True, rank=0)
        j_app = sched.register("app", 4993, 1664, 4992, (5, 6, 7))
        # First 2 chunks yield to short append without clobbering bulk active_owner; 3rd resumes bulk!
        for end_t in (3328, 4992):
            ds = sched.plan_dispatches()
            self.assertEqual([d.req_id for d in ds], ["app"])
            sched.on_chunk_complete("app", j_app.generation, end_t, ok=True, rank=0)
        d_back = sched.plan_dispatches()
        self.assertEqual([d.req_id for d in d_back], ["bulk"])

    def test_hisparse_prefill_sparse_staging_and_splitting(self) -> None:
        import types
        from flash_next.prefill_lane.ple_private import (
            _PrefillHiSparseIndexGroup,
            _SparsePrefillScratch,
            _run_prefill_hisparse_qsa_attention,
            install_hisparse_prefill_sparse_staging,
        )

        # Verify dispatch hook installs cleanly and routes prefill vs decode groups.
        decode_calls: list[str] = []
        fake_qh = types.ModuleType("vllm.models.qwen4_exp.nvidia.qsa_hisparse")
        fake_qsa = types.ModuleType("vllm.models.qwen4_exp.nvidia.qsa")

        def _orig_run(*args: Any, **kwargs: Any) -> None:
            decode_calls.append("orig")

        fake_qh.run_hisparse_qsa_attention = _orig_run
        fake_qsa.run_hisparse_qsa_attention = _orig_run
        prev_qh = sys.modules.get("vllm.models.qwen4_exp.nvidia.qsa_hisparse")
        prev_qsa = sys.modules.get("vllm.models.qwen4_exp.nvidia.qsa")
        sys.modules["vllm.models.qwen4_exp.nvidia.qsa_hisparse"] = fake_qh
        sys.modules["vllm.models.qwen4_exp.nvidia.qsa"] = fake_qsa
        try:
            self.assertTrue(install_hisparse_prefill_sparse_staging(fake_qh))
            self.assertFalse(install_hisparse_prefill_sparse_staging(fake_qh))
            # Both qsa_hisparse and qsa consumer module must be rebound to the same wrapper.
            self.assertIs(fake_qh.run_hisparse_qsa_attention, fake_qsa.run_hisparse_qsa_attention)
            # Decode group (not _PrefillHiSparseIndexGroup) passes straight to original.
            fake_qsa.run_hisparse_qsa_attention(
                None, SimpleNamespace(), None, None, None, None, None, None, False, None, None, None
            )
            self.assertEqual(decode_calls, ["orig"])
        finally:
            if prev_qh is None:
                sys.modules.pop("vllm.models.qwen4_exp.nvidia.qsa_hisparse", None)
            else:
                sys.modules["vllm.models.qwen4_exp.nvidia.qsa_hisparse"] = prev_qh
            if prev_qsa is None:
                sys.modules.pop("vllm.models.qwen4_exp.nvidia.qsa", None)
            else:
                sys.modules["vllm.models.qwen4_exp.nvidia.qsa"] = prev_qsa

        # Verify prepare_for_batch forces prefill path even on 1-token tail chunks.
        grp = _PrefillHiSparseIndexGroup(SimpleNamespace(), None, None, None)
        meta = SimpleNamespace(num_actual_tokens=1, num_decode_tokens=1, num_decodes=1)
        grp.prepare_for_batch(0, meta)
        self.assertEqual((meta.num_decode_tokens, meta.num_decodes, grp._cache._num_tokens), (0, 0, 1))

        # Full tensor verification when torch is available (e.g. inside the vLLM container).
        try:
            import torch
        except ImportError:
            return
        block_size, compress_ratio, row_width = 1664, 32, 16
        host_cache = torch.arange(10 * block_size, dtype=torch.int32).unsqueeze(1).expand(-1, row_width).clone()
        gathered_counts: list[int] = []

        class FakeCacheOps:
            def hisparse_gather_plan(self, h_2d: Any, staged: Any, row_ids: Any, dst_rows: Any, miss_mask: Any) -> None:
                gathered_counts.append(int(staged.shape[0]))
                flat_s = staged.view(-1, row_width)
                r, d, m = row_ids[0], dst_rows[0], miss_mask[0]
                for i in range(int(r.numel())):
                    if int(m[i]) != 0:
                        flat_s[int(d[i])] = h_2d[int(r[i])]

        rt = SimpleNamespace(host_cache=host_cache, row_width=row_width, kv_dtype=torch.int32, cache_ops=FakeCacheOps())
        orig_ig = SimpleNamespace(cache=lambda _: SimpleNamespace(runtime=rt))
        scratch = _SparsePrefillScratch(4, compress_ratio, row_width, torch.int32, torch.device("cpu"))
        grp = _PrefillHiSparseIndexGroup(orig_ig, None, None, scratch)
        block_table = torch.tensor([[3, 7, 0]], dtype=torch.int32)
        positions = torch.tensor([1700, 1701, 1702, 1703], dtype=torch.int64)
        block_indices = torch.tensor([
            [0, 1, 2],
            [0, 1, -1],
            [50, 51, 52],
            [50, 52, -1],
        ], dtype=torch.int32)
        query = torch.arange(4, dtype=torch.float32).unsqueeze(1)
        out = torch.zeros_like(query)
        gate = torch.ones_like(query)
        req_ids = torch.zeros(4, dtype=torch.int32)
        meta2 = SimpleNamespace(
            num_decode_tokens=0, block_size=block_size, block_table=block_table,
            req_id_per_token=req_ids, prefill=object(),
        )
        layer = SimpleNamespace(indexer=SimpleNamespace(compress_ratio=compress_ratio))
        verified_rows: list[int] = []

        class FakeImpl:
            def attend(self, layer_: Any, q: Any, kv: Any, bi: Any, bt: Any, rids: Any,
                       use_prefill: bool, o: Any, og: Any, positions: Any = None) -> None:
                for row_i in range(int(q.shape[0])):
                    p = int(positions[row_i])
                    for c in [int(x) for x in bi[row_i].tolist() if int(x) >= 0] + [p // compress_ratio]:
                        phys_page = int(bt[0, c])
                        self.assertGreaterEqual_fn(phys_page, 0)
                        for off in (0, compress_ratio - 1):
                            tok = c * compress_ratio + off
                            expected = int(block_table[0, tok // block_size]) * block_size + (tok % block_size)
                            self.assertEqual_fn(int(kv[phys_page, off, 0]), expected)
                    verified_rows.append(p)
                    o[row_i] = float(p)

            assertGreaterEqual_fn = self.assertGreaterEqual
            assertEqual_fn = self.assertEqual

        _run_prefill_hisparse_qsa_attention(
            lambda *a, **k: self.fail("should not fall back to dense staging"),
            FakeImpl(), grp, layer, query, block_indices, positions, meta2, req_ids,
            True, out, gate, lambda x: x,
        )
        self.assertIsNone(meta2.prefill)
        self.assertEqual(gathered_counts, [4, 4])
        self.assertEqual(verified_rows, [1700, 1701, 1702, 1703])
        self.assertEqual(out.squeeze(1).tolist(), [1700.0, 1701.0, 1702.0, 1703.0])

    def test_pp2_pipelined_multichunk_dispatch_cancel_and_failure(self) -> None:
        # 1. Policy auto-scales max_inflight_chunks to pp_size + 1 on PP > 1, 1 on PP == 1.
        cfg_pp1 = SimpleNamespace(parallel_config=SimpleNamespace(pipeline_parallel_size=1, world_size=2))
        cfg_pp2 = SimpleNamespace(parallel_config=SimpleNamespace(pipeline_parallel_size=2, world_size=4))
        self.assertEqual(PrefillLaneConnector(cfg_pp1, KVConnectorRole.SCHEDULER).policy.max_inflight_chunks, 1)
        self.assertEqual(PrefillLaneConnector(cfg_pp2, KVConnectorRole.SCHEDULER).policy.max_inflight_chunks, 3)

        # 2. Pipelined 4-chunk job across 4 workers (max_inflight_chunks=3).
        sched = PrefillLaneScheduler(
            PrefillLanePolicy(min_tokens=1664, chunk_tokens=1664, max_inflight_chunks=3, block_align_tokens=1664),
            expected_workers=4,
        )
        job = sched.register("pipe-ok", 6657, 0, 6656, (1, 2, 3, 4), tuple(range(6657)))
        d0 = sched.plan_dispatches()
        self.assertEqual([(d.start_token, d.num_tokens, d.is_final_chunk) for d in d0], [
            (0, 1664, False),
            (1664, 1664, False),
            (3328, 1664, False),
        ])
        self.assertEqual(sched.plan_dispatches(), [])  # Pipeline full (3 in flight)
        # Complete chunk 0 across all 4 workers -> chunk 3 dispatches immediately.
        for r in range(3):
            sched.on_chunk_complete("pipe-ok", job.generation, 1664, ok=True, rank=r)
            self.assertEqual(sched.plan_dispatches(), [])
        sched.on_chunk_complete("pipe-ok", job.generation, 1664, ok=True, rank=3)
        d1 = sched.plan_dispatches()
        self.assertEqual([(d.start_token, d.num_tokens, d.is_final_chunk) for d in d1], [(4992, 1664, True)])
        # Complete chunks 1, 2, 3 across all 4 workers -> DONE only after final chunk drains.
        for end_tok in (3328, 4992):
            for r in range(4):
                sched.on_chunk_complete("pipe-ok", job.generation, end_tok, ok=True, rank=r)
            self.assertEqual(sched.take_finished(), (set(), set()))
        for r in range(4):
            sched.on_chunk_complete("pipe-ok", job.generation, 6656, ok=True, rank=r)
        self.assertEqual(sched.take_finished(), ({"pipe-ok"}, set()))

        # 3. Cancel with 2 chunks in flight: blocks stay deferred until BOTH chunks drain.
        j_can = sched.register("pipe-cancel", 4993, 0, 4992, (1, 2, 3), tuple(range(4993)))
        self.assertEqual(len(sched.plan_dispatches()), 3)
        self.assertTrue(sched.cancel("pipe-cancel"))
        for end_tok in (1664, 3328):
            for r in range(4):
                sched.on_chunk_complete("pipe-cancel", j_can.generation, end_tok, ok=True, rank=r)
            self.assertEqual(sched.take_finished(), (set(), set()))
        for r in range(4):
            sched.on_chunk_complete("pipe-cancel", j_can.generation, 4992, ok=True, rank=r)
        self.assertEqual(sched.take_finished(), (set(), {"pipe-cancel"}))

        # 4. Failure on chunk 0 halts chunk 3 dispatch and waits for chunks 1 & 2 to drain.
        j_fail = sched.register("pipe-fail", 6657, 0, 6656, (1, 2, 3, 4), tuple(range(6657)))
        self.assertEqual(len(sched.plan_dispatches()), 3)
        sched.on_chunk_complete("pipe-fail", j_fail.generation, 1664, ok=False, rank=0)
        for r in range(1, 4):
            sched.on_chunk_complete("pipe-fail", j_fail.generation, 1664, ok=True, rank=r)
        self.assertEqual(sched.plan_dispatches(), [])  # Must NOT dispatch chunk 3 after chunk 0 failed!
        self.assertEqual(sched.take_failed(), set())  # Chunks 1 & 2 still draining
        for end_tok in (3328, 4992):
            for r in range(4):
                sched.on_chunk_complete("pipe-fail", j_fail.generation, end_tok, ok=True, rank=r)
        self.assertEqual(sched.take_failed(), {"pipe-fail"})

        # 5. Worker connector emits zero raw cancel/failure completions into KVOutputAggregator
        # until scheduler broadcasts failed_acks (even after PP1 early _flash_applied=True).
        from flash_next.prefill_lane.connector import PrefillLaneMetadata

        work_c = PrefillLaneConnector(cfg_pp2, KVConnectorRole.WORKER)
        noop_ext = SimpleNamespace(
            bind_kv_caches=lambda kv: None,
            cancel_prefill=lambda rid: None,
            submit_prefill_chunk=lambda c: None,
            set_overlap_active=lambda a: None,
            poll_completed_chunks=lambda: [
                {"req_id": "r-c", "generation": 1, "end_token": 1664, "rank": 0, "is_final_chunk": False, "cancelled": True, "drained": True, "ok": False},
                {"req_id": "r-f", "generation": 1, "end_token": 1664, "rank": 0, "is_final_chunk": False, "cancelled": False, "drained": True, "ok": False},
            ],
        )
        work_c.attach_worker_extension(noop_ext)
        res_raw = work_c.get_transfer_results(set())
        self.assertEqual((res_raw.finished_sending, res_raw.finished_recving, res_raw.failed_recving), (set(), set(), set()))
        ack_meta = PrefillLaneMetadata(failed_acks=("r-f",))
        ack_meta._flash_applied = True  # Simulate PP1 early_dispatch_hook having run before start_load_kv!
        work_c.bind_connector_metadata(ack_meta)
        work_c.start_load_kv(None)
        res_ack = work_c.get_transfer_results(set())
        self.assertEqual(res_ack.finished_sending, set())
        self.assertEqual(res_ack.finished_recving, {"r-f"})
        self.assertEqual(res_ack.failed_recving, {"r-f"})

    def test_triton_jit_prefill_drain_guard(self) -> None:
        import threading
        from flash_next.prefill_lane.worker_ext import install_triton_jit_prefill_drain_guard

        events: list[str] = []
        chunk_started = threading.Event()
        allow_finish = threading.Event()

        class DummyWorker(PrefillLaneWorkerExtension):
            def __init__(self) -> None:
                self.vllm_config = SimpleNamespace(
                    parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1, rank=0),
                    kv_transfer_config=SimpleNamespace(kv_connector_extra_config={"min_tokens": 1024, "chunk_tokens": 1024}),
                    scheduler_config=SimpleNamespace(max_num_batched_tokens=512),
                )
                self.local_rank = 0
                self.device = SimpleNamespace(type="cpu")
                self._test_tp_rank = 0
                self._test_pp_rank = 0

                def _chunk(_c, _t, _s, _tp):
                    chunk_started.set()
                    allow_finish.wait(timeout=2.0)
                    events.append("chunk_done")
                    return True

                self._test_chunk_fn = _chunk
                self.init_worker_extension()

        class FakeCompiledKernel:
            def _init_handles(self) -> str:
                events.append("cuModuleLoadData")
                return "ok"

        fake_mod = SimpleNamespace(CompiledKernel=FakeCompiledKernel)
        w = DummyWorker()
        try:
            self.assertTrue(install_triton_jit_prefill_drain_guard(w._drain_prefill_for_jit, fake_mod))
            self.assertFalse(install_triton_jit_prefill_drain_guard(w._drain_prefill_for_jit, fake_mod))
            w.submit_prefill_chunk(ChunkDispatch("r1", 1, 0, 1024, (1,), True))
            self.assertTrue(chunk_started.wait(timeout=2.0))

            ck = FakeCompiledKernel()
            t_release = threading.Timer(0.05, allow_finish.set)
            t_release.start()
            self.assertEqual(ck._init_handles(), "ok")
            t_release.join()
            # Prefill chunk MUST finish before cuModuleLoadData runs.
            self.assertEqual(events, ["chunk_done", "cuModuleLoadData"])

            # Second call on already-loaded kernel skips drain completely.
            self.assertEqual(ck._init_handles(), "ok")
            self.assertEqual(events, ["chunk_done", "cuModuleLoadData", "cuModuleLoadData"])
        finally:
            w.destroy_worker_extension()

    def test_early_prefill_dispatch_before_pp_recv_and_no_double_submit(self) -> None:
        import threading
        from flash_next.prefill_lane.connector import PrefillLaneMetadata

        order: list[str] = []
        dispatched = threading.Event()

        class FakePPWorker(PrefillLaneWorkerExtension):
            def __init__(self) -> None:
                self.vllm_config = SimpleNamespace(
                    parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=2, rank=1),
                    kv_transfer_config=SimpleNamespace(kv_connector_extra_config={"min_tokens": 1024, "chunk_tokens": 1024}),
                    scheduler_config=SimpleNamespace(max_num_batched_tokens=512),
                )
                self.local_rank = 1
                self.device = SimpleNamespace(type="cpu")
                self._test_tp_rank = 0
                self._test_pp_rank = 1

                def _chunk(c, _t, _s, _tp):
                    order.append(f"prefill:{c.req_id}")
                    dispatched.set()
                    return True

                self._test_chunk_fn = _chunk
                self.init_worker_extension()

            def execute_model(self, scheduler_output: Any) -> str:
                # Simulate PP1 blocking in _pp_transport.recv() until prefill chunk is dispatched.
                assert dispatched.wait(timeout=2.0), "prefill chunk must dispatch BEFORE PP1 recv()!"
                order.append("pp_recv_and_forward")
                return "done"

        w = FakePPWorker()
        try:
            pl_meta = PrefillLaneMetadata(
                dispatches=(ChunkDispatch("r-early", 1, 0, 1024, (1,), True),),
                has_active_work=True,
            )
            multi_meta = SimpleNamespace(metadata=(SimpleNamespace(), pl_meta))
            out = w.execute_model(SimpleNamespace(kv_connector_metadata=multi_meta))
            self.assertEqual(out, "done")
            self.assertEqual(order, ["prefill:r-early", "pp_recv_and_forward"])
            # Subsequent start_load_kv with the same metadata MUST NOT double-submit!
            work_c = PrefillLaneConnector(w.vllm_config, KVConnectorRole.WORKER)
            work_c.attach_worker_extension(w)
            work_c.bind_connector_metadata(pl_meta)
            work_c.start_load_kv(None)
            time.sleep(0.05)
            self.assertEqual(order, ["prefill:r-early", "pp_recv_and_forward"])
        finally:
            w.destroy_worker_extension()

    def test_offload_embed_tokens_to_uva_host_skips_lm_head_and_tied(self) -> None:
        from flash_next.prefill_lane.worker_ext import offload_embed_tokens_to_uva_host

        try:
            import torch
        except ImportError:
            # Verify symbol exists and module stays import-clean on CPU-only test hosts.
            self.assertTrue(callable(offload_embed_tokens_to_uva_host))
            return

        class FakeCudaWeight:
            def __init__(self, shape: tuple[int, ...], ptr: int) -> None:
                self.shape = shape
                self.dtype = torch.bfloat16
                self.device = SimpleNamespace(type="cuda")
                self._ptr = ptr
                self.data = torch.ones(shape, dtype=torch.bfloat16)

            def data_ptr(self) -> int:
                return self._ptr

            def numel(self) -> int:
                return self.data.numel()

            def element_size(self) -> int:
                return self.data.element_size()

        class VocabParallelEmbedding:
            def __init__(self, w: Any) -> None:
                self.weight = w

        class ParallelLMHead:
            def __init__(self, w: Any) -> None:
                self.weight = w

        untied_emb = VocabParallelEmbedding(FakeCudaWeight((8, 16), ptr=1001))
        spec_emb = VocabParallelEmbedding(FakeCudaWeight((8, 16), ptr=3003))
        tied_w = FakeCudaWeight((8, 16), ptr=2002)
        tied_emb = VocabParallelEmbedding(tied_w)
        lm_head = ParallelLMHead(tied_w)
        runner = SimpleNamespace(
            model=SimpleNamespace(modules=lambda: [untied_emb, tied_emb, lm_head]),
            drafter=None,
            speculator=SimpleNamespace(model=SimpleNamespace(modules=lambda: [spec_emb])),
        )
        freed = offload_embed_tokens_to_uva_host(runner, uva_view_fn=lambda cpu_t: cpu_t)
        self.assertEqual(freed, 2 * 8 * 16 * 2)
        self.assertIsNotNone(getattr(untied_emb, "_flash_host_embed_cpu", None))
        self.assertIsNotNone(getattr(spec_emb, "_flash_host_embed_cpu", None))
        self.assertIsNone(getattr(tied_emb, "_flash_host_embed_cpu", None))
        self.assertIs(lm_head.weight, tied_w)

    def test_startup_prefill_lane_warmup_covers_shapes_on_null_blocks(self) -> None:
        from flash_next.prefill_lane.worker_ext import PrefillLaneWorkerExtension

        seen: list[tuple[int, int, tuple[tuple[int, ...], ...], int]] = []

        class FakeWorker(PrefillLaneWorkerExtension):
            def __init__(self) -> None:
                self.vllm_config = SimpleNamespace(
                    parallel_config=SimpleNamespace(tensor_parallel_size=2, pipeline_parallel_size=2),
                    cache_config=SimpleNamespace(block_size=16),
                    kv_transfer_config=SimpleNamespace(kv_connector_extra_config={"chunk_tokens": 1664}),
                )
                self.device = None
                self.local_rank = 0
                self._test_tp_rank = 0
                self._test_pp_rank = 0
                kv_cfg = SimpleNamespace(
                    kv_cache_groups=[
                        SimpleNamespace(block_size=1664),
                        SimpleNamespace(block_size=16),
                        SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=200000)),
                    ]
                )
                bt_mgr = SimpleNamespace(
                    block_sizes=[1664, 16, 200000],
                    input_block_tables=[
                        SimpleNamespace(ndim=2, shape=(8, 121)),
                        SimpleNamespace(ndim=2, shape=(8, 12500)),
                        SimpleNamespace(ndim=2, shape=(8, 1)),
                    ],
                )
                self.model_runner = SimpleNamespace(
                    kv_cache_config=kv_cfg,
                    block_tables=bt_mgr,
                    vllm_config=self.vllm_config,
                    cudagraph_manager=None,
                )
                self._test_chunk_fn = self._run_chunk
                self.init_worker_extension()

            def _run_chunk(self, chunk: Any, topo: Any, stage: Any, tp: Any) -> bool:
                seen.append((chunk.start_token, chunk.num_tokens, chunk.block_ids_by_group, len(chunk.ple_prefix_tokens)))
                return True

        w = FakeWorker()
        try:
            self.assertFalse(w.flash_prefill_lane_status()["lane_warmed_up"])
            w.on_capture_complete()
            self.assertTrue(w.flash_prefill_lane_status()["lane_warmed_up"])
            # All 3 divisibility classes + intermediate QSA split-K regimes (16, 208, 512)
            # across first, continuation, and deep sparse depths.
            self.assertEqual(
                [(s, n, p) for s, n, _, p in seen],
                [
                    (0, 1, 0),
                    (0, 2, 0),
                    (0, 17, 0),
                    (0, 64, 0),
                    (0, 1664, 0),
                    (1664, 1, 16),
                    (1664, 2, 16),
                    (1664, 17, 16),
                    (1664, 64, 16),
                    (1664, 1664, 16),
                    (6656, 1, 16),
                    (6656, 2, 16),
                    (6656, 16, 16),
                    (6656, 17, 16),
                    (6656, 26, 16),
                    (6656, 32, 16),
                    (6656, 52, 16),
                    (6656, 64, 16),
                    (6656, 104, 16),
                    (6656, 128, 16),
                    (6656, 300, 16),
                    (6656, 416, 16),
                    (6656, 833, 16),
                    (6656, 1664, 16),
                ],
            )
            # Every block ID across all groups must be reserved NULL_BLOCK_ID (0),
            # and single-column state groups (e.g. QSA compressor state) must stay width 1.
            for _, _, groups, _ in seen:
                self.assertEqual(len(groups[2]), 1)
                for blk_tuple in groups:
                    self.assertTrue(all(b == 0 for b in blk_tuple))
            # Second on_capture_complete() must not re-run warmup.
            w.on_capture_complete()
            self.assertEqual(len(seen), 24)
        finally:
            w.destroy_worker_extension()

    def test_prefill_thread_forbids_triton_jit_during_active_decode(self) -> None:
        import threading
        from flash_next.prefill_lane.worker_ext import (
            PrefillLaneJitForbiddenError,
            PrefillLaneWorkerExtension,
            install_triton_jit_prefill_drain_guard,
        )

        handles_loaded: list[str] = []

        class FakeCompiledKernel:
            def __init__(self, name: str, hash_: str = "abc123", meta: str = "BLOCK=128") -> None:
                self.name = name
                self.hash = hash_
                self.metadata = meta

            def _init_handles(self) -> str:
                handles_loaded.append(self.name)
                return "ok"

        fake_mod = SimpleNamespace(CompiledKernel=FakeCompiledKernel)
        jit_err: list[Exception] = []
        chunk_done = threading.Event()

        class FakeWorker(PrefillLaneWorkerExtension):
            def __init__(self) -> None:
                self.vllm_config = SimpleNamespace(
                    parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
                    kv_transfer_config=SimpleNamespace(kv_connector_extra_config={"chunk_tokens": 64}),
                )
                self.device = None
                self.local_rank = 0
                self._test_tp_rank = 0
                self._test_pp_rank = 0
                self._test_chunk_fn = self._run_chunk
                self.init_worker_extension()

            def _run_chunk(self, chunk: Any, topo: Any, stage: Any, tp: Any) -> bool:
                try:
                    FakeCompiledKernel("_qsa_sparse_paged_gqa_splitk_kernel")._init_handles()
                    return True
                except PrefillLaneJitForbiddenError as exc:
                    jit_err.append(exc)
                    raise
                finally:
                    chunk_done.set()

        w = FakeWorker()
        try:
            self.assertTrue(
                install_triton_jit_prefill_drain_guard(
                    w._drain_prefill_for_jit,
                    compiler_mod=fake_mod,
                    on_load_fn=w._record_triton_kernel_load,
                )
            )
            # Pre-warmup loads on main thread are not flagged as post-warmup JIT loads.
            FakeCompiledKernel("_pre_warmup_kernel", "h0", "M=16")._init_handles()
            self.assertEqual(w.flash_prefill_lane_status()["post_warmup_jit_loads"], 0)
            w._prefill_lane.lane_warmed_up = True

            # Post-warmup load on main thread is logged and counted for soak verification.
            FakeCompiledKernel("_post_warmup_decode_kernel", "h1", "M=24")._init_handles()
            self.assertEqual(w.flash_prefill_lane_status()["post_warmup_jit_loads"], 1)
            self.assertEqual(w._post_warmup_jit_loads[0]["kernel"], "_post_warmup_decode_kernel")
            self.assertEqual(w._post_warmup_jit_loads[0]["hash"], "h1")
            handles_loaded.clear()

            # While decode overlap is active, _pl_thread trips the guard without loading handles.
            w.set_overlap_active(True)
            w.submit_prefill_chunk(ChunkDispatch("r-jit-active", 1, 0, 64, (1,), True))
            self.assertTrue(chunk_done.wait(timeout=3.0))
            time.sleep(0.05)
            self.assertEqual(len(jit_err), 1)
            self.assertIn("_qsa_sparse_paged_gqa_splitk_kernel", str(jit_err[0]))
            self.assertEqual(handles_loaded, [])
            receipts = w.poll_completed_chunks()
            self.assertEqual(len(receipts), 1)
            self.assertFalse(receipts[0]["ok"])

            # When decode is idle (not overlapping and not in main step), _pl_thread may load handles.
            chunk_done.clear()
            w.set_overlap_active(False)
            w.submit_prefill_chunk(ChunkDispatch("r-jit-idle", 2, 0, 64, (1,), True))
            self.assertTrue(chunk_done.wait(timeout=3.0))
            time.sleep(0.05)
            self.assertEqual(handles_loaded, ["_qsa_sparse_paged_gqa_splitk_kernel"])
        finally:
            w.destroy_worker_extension()

    def test_lane_deadline_watchdog_fails_loudly_on_scheduler_and_worker(self) -> None:
        import threading
        from flash_next.prefill_lane.connector import KVConnectorRole, PrefillLaneConnector
        from flash_next.prefill_lane.scheduler_state import PrefillLaneDeadlineError
        from flash_next.prefill_lane.worker_ext import PrefillLaneWorkerExtension

        # 1. Scheduler-side deadline check raises PrefillLaneDeadlineError in build_connector_meta.
        now = [100.0]
        cfg = SimpleNamespace(
            parallel_config=SimpleNamespace(world_size=2, pipeline_parallel_size=1),
            kv_transfer_config=SimpleNamespace(
                kv_connector_extra_config={"min_tokens": 64, "chunk_tokens": 64, "chunk_deadline_s": 5.0}
            ),
        )
        sched_c = PrefillLaneConnector(cfg, KVConnectorRole.SCHEDULER)
        assert sched_c.scheduler is not None
        sched_c.scheduler._clock = lambda: now[0]
        sched_c.scheduler.register("r-stuck", prompt_len=200, num_computed_tokens=0, num_lane_tokens=199, block_ids=(1, 2))
        meta = sched_c.build_connector_meta(None)
        self.assertEqual(len(meta.dispatches), 1)
        now[0] = 104.9
        sched_c.build_connector_meta(None)  # Still within deadline.
        now[0] = 105.1
        with self.assertRaises(PrefillLaneDeadlineError) as ctx:
            sched_c.build_connector_meta(None)
        self.assertIn("r-stuck", str(ctx.exception))

        # 2. Worker-side watchdog thread fires loudly even when main thread never polls.
        release_chunk = threading.Event()
        faults: list[str] = []
        fault_ev = threading.Event()

        class HungWorker(PrefillLaneWorkerExtension):
            def __init__(self) -> None:
                self.vllm_config = SimpleNamespace(
                    parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
                    kv_transfer_config=SimpleNamespace(
                        kv_connector_extra_config={"chunk_tokens": 64, "chunk_deadline_s": 0.08}
                    ),
                )
                self.device = None
                self.local_rank = 0
                self._test_tp_rank = 0
                self._test_pp_rank = 0
                self._test_chunk_fn = self._hang_chunk
                self._test_on_lane_deadline = self._record_fault
                self.init_worker_extension()

            def execute_model(self, scheduler_output: Any) -> str:
                return "ok"

            def _hang_chunk(self, chunk: Any, topo: Any, stage: Any, tp: Any) -> bool:
                release_chunk.wait(timeout=3.0)
                return True

            def _record_fault(self, reason: str) -> None:
                faults.append(reason)
                fault_ev.set()

        w = HungWorker()
        try:
            w.submit_prefill_chunk(ChunkDispatch("r-hang", 1, 0, 64, (1,), True))
            self.assertTrue(fault_ev.wait(timeout=2.0))
            self.assertEqual(len(faults), 1)
            self.assertIn("r-hang", faults[0])
            self.assertEqual(w.flash_prefill_lane_status()["lane_fault_reason"], faults[0])
            with self.assertRaises(PrefillLaneDeadlineError):
                w.submit_prefill_chunk(ChunkDispatch("r-after", 2, 0, 64, (1,), True))
            with self.assertRaises(PrefillLaneDeadlineError):
                w.execute_model(SimpleNamespace(kv_connector_metadata=None))
        finally:
            release_chunk.set()
            w.destroy_worker_extension()

    def test_concurrent_lane_canary_and_cold_hang_repro_harness(self) -> None:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import importlib.util
        import re
        import threading

        mod_path = Path(__file__).resolve().parents[1] / "ops" / "repro_cold_lane_hang.py"
        spec = importlib.util.spec_from_file_location("_v2_repro_test", str(mod_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # Prompt must comfortably exceed min_tokens=1664.
        sample_prompt = mod.build_long_lane_prompt("LANE-TEST1234", filler_repeats=240)
        self.assertGreater(len(sample_prompt.split()), 2400)

        def _run_against_mock(simulate_hang: bool) -> tuple[dict[str, Any], int]:
            state = {"active_decoders": 0, "overlap_seen": 0, "ext_kv": 0.0, "lock": threading.Lock()}
            unblock = threading.Event()

            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *args: Any) -> None:
                    pass

                def do_GET(self) -> None:
                    body = f'vllm:prompt_tokens_by_source_total{{source="external_kv_transfer"}} {state["ext_kv"]}\n'.encode()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

                def do_POST(self) -> None:
                    raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                    req = json.loads(raw)
                    msg = req["messages"][0]["content"]
                    is_long = len(msg) > 2000
                    if not is_long:
                        with state["lock"]:
                            state["active_decoders"] += 1
                        try:
                            time.sleep(0.15)
                            resp = {"choices": [{"finish_reason": "stop", "message": {"content": "1,2,3"}}]}
                        finally:
                            with state["lock"]:
                                state["active_decoders"] -= 1
                    else:
                        with state["lock"]:
                            state["overlap_seen"] = state["active_decoders"]
                        if simulate_hang:
                            unblock.wait(timeout=2.0)
                            return
                        m = re.search(r"LANE-[0-9A-F]{8}", msg)
                        code = m.group(0) if m else "MISSING"
                        with state["lock"]:
                            state["ext_kv"] += 2600.0
                        resp = {
                            "choices": [{"finish_reason": "stop", "message": {"content": code}}],
                            "usage": {"prompt_tokens": 2700},
                        }
                    out = json.dumps(resp).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("x-flashnext-request-id", "gw-mock")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)

            srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                url = f"http://127.0.0.1:{srv.server_address[1]}"
                res = mod.run_concurrent_lane_workload(
                    url,
                    "qwen38-w8a8-tp4",
                    num_decoders=3,
                    long_delay_s=0.05,
                    timeout_s=0.4 if simulate_hang else 5.0,
                )
                return res, state["overlap_seen"]
            finally:
                unblock.set()
                srv.shutdown()
                srv.server_close()

        # Healthy r2 path: long prompt overlaps active decoders and recalls exact code.
        ok_res, overlap = _run_against_mock(simulate_hang=False)
        self.assertTrue(ok_res["ok"])
        self.assertTrue(ok_res["long"]["recalled"])
        self.assertGreaterEqual(overlap, 2)

        # Hung r1 path: times out cleanly and reports failure.
        hang_res, _ = _run_against_mock(simulate_hang=True)
        self.assertFalse(hang_res["ok"])
        self.assertFalse(hang_res["long"]["ok"])

    def test_disable_cooperative_topk_triton_and_ep_decode_router(self) -> None:
        from flash_next.prefill_lane.gpu_comm import (
            install_thread_local_tp_router,
            use_prefill_tp_comm,
        )
        from flash_next.prefill_lane.worker_ext import disable_cooperative_topk_triton

        # 1. Cooperative topk_topp_triton & FlashInfer multi-CTA sampler disabled cleanly.
        fake_topk = SimpleNamespace(is_supported=lambda _v: True, _supported_device=lambda: True)
        fake_ops = SimpleNamespace(flashinfer_sampler_supported=lambda: True)
        fake_runner = SimpleNamespace(sampler=SimpleNamespace(use_flashinfer=True))
        self.assertTrue(disable_cooperative_topk_triton(fake_topk, fake_ops, fake_runner))
        self.assertFalse(fake_topk.is_supported(152064))
        self.assertFalse(fake_topk._supported_device())
        self.assertFalse(fake_ops.flashinfer_sampler_supported())
        self.assertFalse(fake_runner.sampler.use_flashinfer)
        self.assertFalse(disable_cooperative_topk_triton(fake_topk, fake_ops, fake_runner))

        # 2. Same-rank EP group delegates decode all_reduce to TP CustomAllreduce while
        #    prefill-lane threads still route through DedicatedNcclTpCommunicator.
        calls: list[str] = []
        tp_grp = SimpleNamespace(
            device_communicator=SimpleNamespace(all_reduce=lambda x: (calls.append("tp_custom"), x)[1])
        )
        ep_grp = SimpleNamespace(
            device_communicator=SimpleNamespace(all_reduce=lambda x: (calls.append("ep_nccl"), x)[1])
        )
        self.assertTrue(install_thread_local_tp_router(tp_grp))
        self.assertTrue(
            install_thread_local_tp_router(
                ep_grp, decode_all_reduce=tp_grp.device_communicator._flash_orig_all_reduce
            )
        )
        ep_grp.device_communicator.all_reduce("d")
        fake_prefill_comm = SimpleNamespace(
            active=True,
            all_reduce=lambda x, stream=None: (calls.append("prefill_nccl"), x)[1],
        )
        with use_prefill_tp_comm(fake_prefill_comm, stream="s"):
            ep_grp.device_communicator.all_reduce("p")
        self.assertEqual(calls, ["tp_custom", "prefill_nccl"])

    def test_hisparse_prefix_preservation_unpins_before_cached(self) -> None:
        from flash_next.prefill_lane.connector import _install_hisparse_prefix_preservation

        class FakeQueue:
            def __init__(self) -> None:
                self.items: list[Any] = []
                self.cached_idx: int | None = None

            def append_n(self, blks: list[Any]) -> None:
                if not blks:
                    return
                if self.cached_idx is None:
                    self.cached_idx = len(self.items)
                self.items.extend(blks)

            def insert_before_cached(self, blks: list[Any]) -> None:
                if not blks:
                    return
                idx = len(self.items) if self.cached_idx is None else self.cached_idx
                self.items[idx:idx] = blks
                if self.cached_idx is not None:
                    self.cached_idx += len(blks)

            def iter_blocks_after(self, _cursor: Any) -> Any:
                return iter(self.items)

        class FakeBlockPool:
            def __init__(self) -> None:
                self.free_block_queue = FakeQueue()
                self._reuse_watchers: dict[int, Any] = {}

            def unpin_blocks(self, blocks: Any, on_reuse: Any) -> None:
                raise AssertionError("should be replaced")

            def get_num_uncached_free_blocks(self, limit: int) -> int:
                raise AssertionError("should be replaced")

        self.assertTrue(_install_hisparse_prefix_preservation(FakeBlockPool))
        self.assertFalse(_install_hisparse_prefix_preservation(FakeBlockPool))

        pool = FakeBlockPool()
        raw_free = SimpleNamespace(block_id=1, ref_cnt=0, is_null=False, block_hash=None)
        mamba_tip = SimpleNamespace(block_id=2, ref_cnt=0, is_null=False, block_hash=b"mamba-tip")
        res_unhashed = SimpleNamespace(block_id=3, ref_cnt=1, is_null=False, block_hash=None)
        res_hashed = SimpleNamespace(block_id=4, ref_cnt=1, is_null=False, block_hash=b"hashed")
        pool.free_block_queue.items.append(raw_free)
        pool.free_block_queue.append_n([mamba_tip])

        watcher = object()
        pool.unpin_blocks([res_unhashed, res_hashed], watcher)

        # Unhashed resident block sits AFTER raw_free and BEFORE cached mamba_tip;
        # hashed block stays at cached tail.
        self.assertEqual(
            [b.block_id for b in pool.free_block_queue.items],
            [1, 3, 2, 4],
        )
        self.assertIs(pool._reuse_watchers[3], watcher)
        self.assertIs(pool._reuse_watchers[4], watcher)
        # Speculative host->GPU promotion counts only unwatched, unhashed free blocks (raw_free).
        self.assertEqual(pool.get_num_uncached_free_blocks(10), 1)

    def test_r2l_hardening_guards_and_2stream_cleanup(self) -> None:
        import threading

        from flash_next.prefill_lane.connector import (
            _install_hisparse_prefix_preservation,
            _install_mamba_local_hit_preservation,
            _verify_upstream_method_hash,
        )
        from flash_next.prefill_lane.ple_private import (
            _PLE_TLS,
            install_hisparse_prefill_sparse_staging,
        )
        from flash_next.prefill_lane.worker_ext import (
            PrefillLaneWorkerExtension,
            build_warmup_chunks,
        )
        from flash_next.profile import load_profile

        # 1. No unused idle_decode_sm_fraction / 3rd stream in profiles or rendered config.
        prof = load_profile(Path(__file__).resolve().parents[1] / "profiles" / "tp2pp2-3090.json")
        eff = prof.render(device_sms=82, compute_capability=(8, 6))
        self.assertNotIn("idle", eff["derived"]["resolved_sm_splits"])
        self.assertNotIn("idle_decode_sm_fraction", json.dumps(eff["argv"]))

        # 2. Upstream method hash guard raises loudly on drifted vllm.* classes.
        class BlockPool:
            __module__ = "vllm.v1.core.block_pool"

            def unpin_blocks(self, blocks: Any, on_reuse: Any) -> None:
                pass

            def get_num_uncached_free_blocks(self, limit: int) -> int:
                return 0

        with self.assertRaisesRegex(RuntimeError, "upstream drift in BlockPool.unpin_blocks"):
            _install_hisparse_prefix_preservation(BlockPool)

        class MambaManager:
            __module__ = "vllm.v1.core.single_type_kv_cache_manager"

            def add_local_computed_blocks(self, *args: Any) -> None:
                pass

            def _decode_resume_block_idx(self, *args: Any) -> Any:
                return None

        with self.assertRaisesRegex(RuntimeError, "upstream drift in MambaManager.add_local_computed_blocks"):
            _install_mamba_local_hit_preservation(MambaManager)

        # Non-vllm fake class passes without error.
        class LocalFake:
            def unpin_blocks(self) -> None:
                pass

        _verify_upstream_method_hash(LocalFake, "unpin_blocks")

        # 3. _drain_prefill_for_jit logs [FLASH_JIT_DRAIN_TIMEOUT] if wait() times out.
        class _FakeTimeoutEvent:
            def is_set(self) -> bool:
                return False

            def wait(self, timeout: float | None = None) -> bool:
                return False

        w = object.__new__(PrefillLaneWorkerExtension)
        w._pl_thread = object()
        w._pl_jit_resume = threading.Event()
        w._pl_jit_resume.set()
        w._pl_chunk_idle = _FakeTimeoutEvent()  # type: ignore[assignment]
        w._prefill_lane = SimpleNamespace(topology=SimpleNamespace(pp_rank=1, tp_rank=0))
        with self.assertLogs("flash_next.prefill_lane.worker_ext", level="WARNING") as cm:
            with w._drain_prefill_for_jit("fake_kernel"):
                self.assertFalse(w._pl_jit_resume.is_set())
        self.assertTrue(w._pl_jit_resume.is_set())
        self.assertTrue(any("[FLASH_JIT_DRAIN_TIMEOUT]" in msg and "fake_kernel" in msg for msg in cm.output))

        # 4. build_warmup_chunks warms half-chunk (1664) when chunk_tokens=3328.
        fake_kv = SimpleNamespace(kv_cache_groups=[SimpleNamespace(block_size=16)])
        chunks_3328 = build_warmup_chunks(fake_kv, 3328, max_model_len=200000)
        sizes_3328 = {c.num_tokens for c in chunks_3328}
        self.assertIn(3328, sizes_3328)
        self.assertIn(1664, sizes_3328)

        # 5. install_hisparse_prefill_sparse_staging installs idempotently without touching staging plan.
        fake_qh = SimpleNamespace(
            run_hisparse_qsa_attention=lambda *a, **kw: None,
        )
        self.assertTrue(install_hisparse_prefill_sparse_staging(fake_qh))
        self.assertFalse(install_hisparse_prefill_sparse_staging(fake_qh))

        # 6. ServeProfile emits decode_overlap_sms when > 0 and GreenContextPair closes wide+base handles.
        from flash_next.prefill_lane.green_ctx import GreenContextPair, GreenContextSplit

        prof_ov = load_profile(
            Path(__file__).resolve().parents[1] / "profiles" / "tp2pp2-3090.json",
            overrides=["prefill_lane_decode_overlap_sms=42"],
        )
        eff_ov = prof_ov.render(device_sms=82, compute_capability=(8, 6))
        self.assertIn('"decode_overlap_sms":42', " ".join(eff_ov["argv"]))

        closed: list[Any] = []
        fake_lib = SimpleNamespace(
            s5_decode_aux_create=lambda h, out: (setattr(out._obj, "value", 9001), 0)[1],
            s5_decode_aux_destroy=lambda h, tok: (closed.append(("d_aux", h, tok.value)), 0)[1],
            s5_prefill_aux_create=lambda h, out: (setattr(out._obj, "value", 9002), 0)[1],
            s5_prefill_aux_destroy=lambda h, tok: (closed.append(("p_aux", h, tok.value)), 0)[1],
            s5_close=lambda h: (closed.append(("close", h)), 0)[1],
        )
        split = GreenContextSplit(0, 82, (8, 6), 24, 42, 58, 100, 200, 300, 400, 42, True, 18)
        gp = GreenContextPair(fake_lib, "base_h", split, wide_handle="wide_h")
        self.assertEqual(gp.create_decode_aux_stream(), 9001)
        self.assertEqual(gp.create_prefill_aux_stream(), 9002)
        gp.close()
        self.assertEqual(
            closed,
            [("d_aux", "wide_h", 9001), ("p_aux", "base_h", 9002), ("close", "wide_h"), ("close", "base_h")],
        )

        # 8. Sparse QSA buffer sizing constants updated for fewer bisections.
        from flash_next.prefill_lane import ple_private as pp

        self.assertEqual(pp._SPARSE_PREFILL_MAX_TOKENS, 98304)
        self.assertEqual(pp._FG_SPARSE_PREFILL_MAX_TOKENS, 65536)

        # 9. _run_foreground_hisparse_qsa_attention caches spans per metadata object,
        #    NEVER across two distinct step metadata objects with identical shapes.
        seen_reqs: list[tuple[int, int, int]] = []
        tolist_calls = [0]

        class _FakeSlice:
            def __init__(self, vals: list[int]) -> None:
                self._vals = vals

            def __getitem__(self, sl: Any) -> "_FakeSlice":
                return _FakeSlice(self._vals[sl])

            def tolist(self) -> list[int]:
                tolist_calls[0] += 1
                return list(self._vals)

        class _FakeStateIdx:
            def __init__(self, vals: list[int]) -> None:
                self._vals = vals

            def __getitem__(self, idx: int) -> Any:
                return SimpleNamespace(item=lambda v=self._vals[idx]: v)

        class _FakeQuery:
            shape = (4, 8)

            def __getitem__(self, _sl: Any) -> Any:
                return self

        fake_rt = SimpleNamespace(request_state_indices=_FakeStateIdx([10, 20, 30]))
        fake_cache = SimpleNamespace(all_context_pages_resident=False, runtime=fake_rt, view=None, block_table=None)
        fake_group = SimpleNamespace(cache=lambda _i: fake_cache)
        fake_layer = SimpleNamespace(indexer=SimpleNamespace(compress_ratio=4))
        fake_scratch = SimpleNamespace(compress_ratio=4)
        orig_single = pp._run_sparse_qsa_for_single_req
        pp._run_sparse_qsa_for_single_req = lambda **kw: seen_reqs.append(
            (kw["host_bt"], kw["query"] is not None, kw["block_size"])
        )
        try:
            # Step 1 (2 QSA layers sharing meta1): req_ids=[0, 0, 1, 1] -> .tolist() called ONCE.
            meta1 = SimpleNamespace(
                num_decode_tokens=0,
                block_size=16,
                req_id_per_token=_FakeSlice([0, 0, 1, 1]),
                block_table=[100, 200, 300],
            )
            for _ in range(2):
                pp._run_foreground_hisparse_qsa_attention(
                    None, fake_scratch, None, fake_group, fake_layer,
                    _FakeQuery(), _FakeQuery(), _FakeQuery(), meta1, None, True, _FakeQuery(), _FakeQuery(), None,
                )
            self.assertEqual(tolist_calls[0], 1)
            self.assertEqual([x[0] for x in seen_reqs], [100, 200, 100, 200])

            # Step 2 (fresh meta2 with identical shape (0, 4) & same state_indices, different req_ids=[2, 2, 2, 2]):
            # MUST NOT reuse step 1 spans!
            meta2 = SimpleNamespace(
                num_decode_tokens=0,
                block_size=16,
                req_id_per_token=_FakeSlice([2, 2, 2, 2]),
                block_table=[100, 200, 300],
            )
            pp._run_foreground_hisparse_qsa_attention(
                None, fake_scratch, None, fake_group, fake_layer,
                _FakeQuery(), _FakeQuery(), _FakeQuery(), meta2, None, True, _FakeQuery(), _FakeQuery(), None,
            )
            self.assertEqual(tolist_calls[0], 2)
            self.assertEqual([x[0] for x in seen_reqs[-1:]], [300])
        finally:
            pp._run_sparse_qsa_for_single_req = orig_single

    def test_connector_skips_prefill_lane_for_mm_features_and_prompt_embeds(self) -> None:
        from flash_next.prefill_lane.connector import PrefillLaneConnector
        from flash_next.prefill_lane.scheduler_state import PrefillLanePolicy, PrefillLaneScheduler

        conn = object.__new__(PrefillLaneConnector)
        conn.scheduler = PrefillLaneScheduler(
            PrefillLanePolicy(min_tokens=1664, chunk_tokens=1664), expected_workers=4
        )
        conn._matched_start = {}

        text_req = SimpleNamespace(
            request_id="r-text", num_prompt_tokens=3205, num_computed_tokens=0,
            mm_features=[], prompt_embeds=None,
        )
        self.assertTrue(conn.may_load_async(text_req))
        self.assertEqual(conn.get_num_new_matched_tokens(text_req, 0), (3204, True))

        mm_req = SimpleNamespace(
            request_id="r-mm", num_prompt_tokens=3205, num_computed_tokens=0,
            mm_features=[SimpleNamespace(identifier="img0")], prompt_embeds=None,
        )
        self.assertFalse(conn.may_load_async(mm_req))
        self.assertEqual(conn.get_num_new_matched_tokens(mm_req, 0), (0, False))
        self.assertNotIn("r-mm", conn._matched_start)

        embed_req = SimpleNamespace(
            request_id="r-emb", num_prompt_tokens=3205, num_computed_tokens=0,
            mm_features=[], prompt_embeds=object(),
        )
        self.assertFalse(conn.may_load_async(embed_req))
        self.assertEqual(conn.get_num_new_matched_tokens(embed_req, 0), (0, False))
        self.assertNotIn("r-emb", conn._matched_start)

    def test_install_persistent_topk_launch_lock_serializes_concurrent_threads(self) -> None:
        import threading
        import time
        from flash_next.prefill_lane.worker_ext import install_persistent_topk_launch_lock

        active = [0]
        overlap_seen = [False]
        calls = [0]
        barrier = threading.Barrier(2)

        def fake_topk(smem_kb: int) -> int:
            active[0] += 1
            if active[0] > 1:
                overlap_seen[0] = True
            time.sleep(0.01)
            calls[0] += 1
            active[0] -= 1
            return smem_kb

        fake_mod = SimpleNamespace(_topk=fake_topk)
        self.assertTrue(install_persistent_topk_launch_lock(fake_mod))
        self.assertFalse(install_persistent_topk_launch_lock(fake_mod))

        results: list[int] = []

        def worker(val: int) -> None:
            barrier.wait()
            for _ in range(5):
                results.append(fake_mod._topk(val))

        t1 = threading.Thread(target=worker, args=(99,))
        t2 = threading.Thread(target=worker, args=(35,))
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        self.assertFalse(overlap_seen[0])
        self.assertEqual(calls[0], 10)
        self.assertEqual(sorted(results), [35] * 5 + [99] * 5)

    def test_receipt_dedup_duplicate_and_rankless_never_retire(self) -> None:
        """Part B test 1: 4 copies of rank=0 (or rankless) never finish active or CANCELLING jobs."""
        from flash_next.prefill_lane.connector import PrefillLaneConnector, PrefillLaneWorkerMetadata

        cfg = SimpleNamespace(
            parallel_config=SimpleNamespace(pipeline_parallel_size=2, world_size=4),
            kv_transfer_config=SimpleNamespace(kv_connector_extra_config={"min_tokens": 1664, "chunk_tokens": 1664}),
        )
        conn = PrefillLaneConnector(cfg, KVConnectorRole.SCHEDULER)
        sched = conn.scheduler
        assert sched is not None

        # Active job: 4 duplicate rank=0 receipts and 4 rankless receipts must not retire chunk.
        j_act = sched.register("r-dup-act", 1665, 0, 1664, (1,))
        self.assertEqual(len(sched.plan_dispatches()), 1)
        dup_meta = PrefillLaneWorkerMetadata(
            receipts=tuple(
                {"req_id": "r-dup-act", "generation": j_act.generation, "end_token": 1664, "rank": 0, "ok": True}
                for _ in range(4)
            )
            + tuple(
                {"req_id": "r-dup-act", "generation": j_act.generation, "end_token": 1664, "ok": True}
                for _ in range(4)
            )
        )
        conn.update_connector_output(SimpleNamespace(kv_connector_worker_meta=dup_meta))
        self.assertEqual(sched.take_finished(), (set(), set()))
        self.assertIn(1664, j_act.inflight_chunks)
        self.assertEqual(j_act.inflight_chunks[1664][0], {0})

        # CANCELLING job: 4 copies of rank=0 must not emit deferred_free_done_req_ids.
        self.assertTrue(sched.cancel("r-dup-act"))
        for _ in range(4):
            sched.on_chunk_complete("r-dup-act", j_act.generation, 1664, ok=True, rank=0)
            sched.on_chunk_complete("r-dup-act", j_act.generation, 1664, ok=True, rank=None)
        self.assertEqual(sched.take_finished(), (set(), set()))
        self.assertIn(1664, j_act.inflight_chunks)

    def test_receipt_dedup_exact_once_on_all_ranks_and_worker_emits_rank(self) -> None:
        """Part B test 2: {0,1,1,2,3} retires exactly once on rank 3; worker_ext stamps global_rank."""
        sched = PrefillLaneScheduler(
            PrefillLanePolicy(min_tokens=1664, chunk_tokens=1664), expected_workers=4
        )
        j_done = sched.register("r-all-done", 1665, 0, 1664, (1,))
        self.assertEqual(len(sched.plan_dispatches()), 1)
        for r in (0, 1, 1, 2):
            sched.on_chunk_complete("r-all-done", j_done.generation, 1664, ok=True, rank=r)
            self.assertEqual(sched.take_finished(), (set(), set()))
        sched.on_chunk_complete("r-all-done", j_done.generation, 1664, ok=True, rank=3)
        self.assertEqual(sched.take_finished(), ({"r-all-done"}, set()))
        self.assertEqual(sched.take_finished(), (set(), set()))

        j_can = sched.register("r-all-cancel", 1665, 0, 1664, (2,))
        self.assertEqual(len(sched.plan_dispatches()), 1)
        self.assertTrue(sched.cancel("r-all-cancel"))
        for r in (0, 1, 1, 2):
            sched.on_chunk_complete("r-all-cancel", j_can.generation, 1664, ok=True, rank=r)
            self.assertEqual(sched.take_finished(), (set(), set()))
        sched.on_chunk_complete("r-all-cancel", j_can.generation, 1664, ok=True, rank=3)
        self.assertEqual(sched.take_finished(), (set(), {"r-all-cancel"}))
        self.assertEqual(sched.take_finished(), (set(), set()))

        # Verify worker_ext includes global_rank on both chunk-completion and immediate-cancel receipts.
        w = PrefillLaneWorkerExtension()
        w.vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(tensor_parallel_size=2, pipeline_parallel_size=2, enable_expert_parallel=True)
        )
        w.device = SimpleNamespace(type="cpu")
        w.local_rank = 3
        w._test_tp_rank = 1
        w._test_pp_rank = 1  # global_rank == 3
        w._test_chunk_fn = lambda chunk, t, st, tp: True
        w.init_worker_extension()
        try:
            w.cancel_prefill("r-imm-cancel")
            imm = w.poll_completed_chunks()
            self.assertEqual(len(imm), 1)
            self.assertEqual(imm[0]["rank"], 3)

            w.submit_prefill_chunk(ChunkDispatch("r-w", 1, 0, 1664, (1,), True))
            deadline = time.monotonic() + 2.0
            recs: list[dict] = []
            while not recs and time.monotonic() < deadline:
                recs = w.poll_completed_chunks()
                if not recs:
                    time.sleep(0.005)
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0]["rank"], 3)
        finally:
            w.destroy_worker_extension()

    def test_receipt_dedup_out_of_range_rank_ignored_and_deadline_lists_ranks(self) -> None:
        """Part B test 3: out-of-range/bool ranks are ignored; deadline diagnostic lists seen ranks."""
        now = [100.0]
        sched = PrefillLaneScheduler(
            PrefillLanePolicy(min_tokens=1664, chunk_tokens=1664, chunk_deadline_s=10.0),
            expected_workers=4,
            clock=lambda: now[0],
        )
        job = sched.register("r-oob", 1665, 0, 1664, (1,))
        self.assertEqual(len(sched.plan_dispatches()), 1)
        for bad_rank in (-1, 4, 99, True, False, None):
            sched.on_chunk_complete("r-oob", job.generation, 1664, ok=True, rank=bad_rank)  # type: ignore[arg-type]
        self.assertEqual(job.inflight_chunks[1664][0], set())
        sched.on_chunk_complete("r-oob", job.generation, 1664, ok=True, rank=2)
        sched.on_chunk_complete("r-oob", job.generation, 1664, ok=True, rank=0)
        self.assertEqual(sched.take_finished(), (set(), set()))
        now[0] = 115.0
        err = sched.check_deadlines()
        self.assertIsNotNone(err)
        self.assertIn("ranks=[0, 2]/4", err)

    def test_connector_mm_bypass_logs_info_once_with_sizing_fields(self) -> None:
        """MM bypass emits one INFO line per request with req_hash, prompt/computed tokens, and image rows."""
        import hashlib
        from flash_next.prefill_lane import connector as conn_mod
        from flash_next.prefill_lane.connector import PrefillLaneConnector

        cfg = SimpleNamespace(
            parallel_config=SimpleNamespace(pipeline_parallel_size=1, world_size=1),
            kv_transfer_config=SimpleNamespace(kv_connector_extra_config={"min_tokens": 1664, "chunk_tokens": 1664}),
        )
        conn = PrefillLaneConnector(cfg, KVConnectorRole.SCHEDULER)

        # Text request must not emit [FLASH_MM_BYPASS].
        text_req = SimpleNamespace(
            request_id="req-text-1", num_prompt_tokens=3205, num_computed_tokens=0,
            mm_features=[], prompt_embeds=None,
        )
        with self.assertNoLogs(conn_mod.logger, level="INFO"):
            self.assertEqual(conn.get_num_new_matched_tokens(text_req, 0), (3204, True))

        # MM request emits once (even if scheduler retries while waiting) with exact sizing fields.
        mm_req = SimpleNamespace(
            request_id="req-mm-secret-42",
            num_prompt_tokens=3674,
            num_computed_tokens=0,
            mm_features=[
                SimpleNamespace(mm_position=SimpleNamespace(get_num_embeds=lambda: 972, length=974)),
                SimpleNamespace(mm_position=SimpleNamespace(length=500)),
            ],
            prompt_embeds=None,
        )
        expected_hash = hashlib.sha256(b"req-mm-secret-42").hexdigest()[:12]
        with self.assertLogs(conn_mod.logger, level="INFO") as cm:
            self.assertEqual(conn.get_num_new_matched_tokens(mm_req, 1664), (0, False))
            # Retry on next waiting step must not spam a second log line.
            self.assertEqual(conn.get_num_new_matched_tokens(mm_req, 1664), (0, False))
        self.assertEqual(len(cm.output), 1)
        line = cm.output[0]
        self.assertIn("[FLASH_MM_BYPASS]", line)
        self.assertIn(f"req_hash={expected_hash}", line)
        self.assertNotIn("req-mm-secret-42", line)
        self.assertIn("num_prompt_tokens=3674", line)
        self.assertIn("num_computed_tokens=1664", line)
        self.assertIn("image_rows=1472", line)

        # Finishing cleans up _mm_logged_reqs so no state leaks across requests.
        conn.request_finished(mm_req, [])
        self.assertNotIn("req-mm-secret-42", conn._mm_logged_reqs)

    def test_outer_completion_path_rank_dedup_across_kv_output_aggregator(self) -> None:
        """Outer path replay: rank sequence 0/1/1/3 never wakes or frees via KVOutputAggregator until rank 2 arrives."""
        from flash_next.prefill_lane.connector import PrefillLaneConnector, PrefillLaneWorkerMetadata

        cfg = SimpleNamespace(
            parallel_config=SimpleNamespace(pipeline_parallel_size=2, world_size=4),
            kv_transfer_config=SimpleNamespace(kv_connector_extra_config={"min_tokens": 1664, "chunk_tokens": 1664}),
        )
        sched_c = PrefillLaneConnector(cfg, KVConnectorRole.SCHEDULER)
        work_c = PrefillLaneConnector(cfg, KVConnectorRole.WORKER)
        assert sched_c.scheduler is not None

        def _poll_worker(receipt_list: list[dict[str, Any]]) -> tuple[Any, PrefillLaneWorkerMetadata | None]:
            work_c.attach_worker_extension(
                SimpleNamespace(bind_kv_caches=lambda kv: None, poll_completed_chunks=lambda: list(receipt_list))
            )
            tr = work_c.get_transfer_results(set())
            wm = work_c.build_connector_worker_meta()
            return tr, wm

        # 1. Normal completion with rank sequence 0/1/1/3 across polls, then rank 2.
        req_norm = SimpleNamespace(
            request_id="r-outer-norm", num_prompt_tokens=1665, num_computed_tokens=0,
            prompt_token_ids=list(range(1665)), mm_features=[], prompt_embeds=None,
        )
        n_m, _ = sched_c.get_num_new_matched_tokens(req_norm, 0)
        sched_c.update_state_after_alloc(req_norm, [[0]], n_m)
        meta = sched_c.build_connector_meta(None)
        gen_norm = meta.dispatches[0].generation

        # Simulate rankless KVOutputAggregator counting 4 reports (0/1/1/3) + foreign HiSparse entry.
        agg_meta: PrefillLaneWorkerMetadata | None = None
        recv_reports = 0
        for r in (0, 1, 1, 3):
            tr, wm = _poll_worker([{
                "req_id": "r-outer-norm", "generation": gen_norm, "end_token": 1664,
                "rank": r, "is_final_chunk": True, "cancelled": False, "drained": True, "ok": True,
            }])
            self.assertEqual(tr.finished_recving, set())
            self.assertEqual(tr.finished_sending, set())
            recv_reports += len(tr.finished_recving)
            agg_meta = wm if agg_meta is None else agg_meta.aggregate(wm)  # type: ignore[arg-type]
        self.assertEqual(recv_reports, 0)

        # Even if a buggy/injected KVOutputAggregator puts r-outer-norm into finished_recving,
        # update_connector_output must strip it while rank 2 is still missing, while keeping foreign IDs!
        kv_out_1 = SimpleNamespace(
            finished_sending={"r-hisparse-send"},
            finished_recving={"r-outer-norm", "r-hisparse-recv"},
            failed_recving=set(),
            kv_connector_worker_meta=agg_meta,
        )
        sched_c.update_connector_output(kv_out_1)
        self.assertEqual(kv_out_1.finished_recving, {"r-hisparse-recv"})
        self.assertEqual(kv_out_1.finished_sending, {"r-hisparse-send"})
        self.assertTrue(sched_c.scheduler.has_job("r-outer-norm"))

        # Rank 2 arrives on the next poll -> queues lockstep done_acks; worker ack wakes r-outer-norm!
        _, wm2 = _poll_worker([{
            "req_id": "r-outer-norm", "generation": gen_norm, "end_token": 1664,
            "rank": 2, "is_final_chunk": True, "cancelled": False, "drained": True, "ok": True,
        }])
        kv_out_2 = SimpleNamespace(
            finished_sending=None, finished_recving=None, failed_recving=set(), kv_connector_worker_meta=wm2
        )
        sched_c.update_connector_output(kv_out_2)
        self.assertIsNone(kv_out_2.finished_recving)
        self.assertFalse(sched_c.scheduler.has_job("r-outer-norm"))
        self.assertEqual(sched_c.build_connector_meta(None).done_acks, ("r-outer-norm",))
        kv_out_2_ack = SimpleNamespace(
            finished_sending=None, finished_recving={"r-outer-norm"}, failed_recving=set(), kv_connector_worker_meta=None
        )
        sched_c.update_connector_output(kv_out_2_ack)
        self.assertEqual(kv_out_2_ack.finished_recving, {"r-outer-norm"})
        self.assertIsNone(kv_out_2_ack.finished_sending)
        self.assertFalse(sched_c._awaiting_done_ack)

        # 2. Cancellation with rank sequence 0/1/1/3 across polls, then rank 2.
        req_can = SimpleNamespace(
            request_id="r-outer-can", num_prompt_tokens=1665, num_computed_tokens=0,
            prompt_token_ids=list(range(1665)), mm_features=[], prompt_embeds=None,
        )
        n_c, _ = sched_c.get_num_new_matched_tokens(req_can, 0)
        sched_c.update_state_after_alloc(req_can, [[1]], n_c)
        gen_can = sched_c.build_connector_meta(None).dispatches[0].generation
        defer, _ = sched_c.request_finished(req_can, [1])
        self.assertTrue(defer)

        agg_can: PrefillLaneWorkerMetadata | None = None
        for r in (0, 1, 1, 3):
            tr, wm = _poll_worker([{
                "req_id": "r-outer-can", "generation": gen_can, "end_token": 1664,
                "rank": r, "is_final_chunk": True, "cancelled": True, "drained": True, "ok": False,
            }])
            self.assertEqual(tr.finished_sending, set())
            agg_can = wm if agg_can is None else agg_can.aggregate(wm)  # type: ignore[arg-type]
        kv_can_1 = SimpleNamespace(
            finished_sending={"r-outer-can"}, finished_recving=None, failed_recving=set(),
            kv_connector_worker_meta=agg_can,
        )
        sched_c.update_connector_output(kv_can_1)
        self.assertIsNone(kv_can_1.finished_sending)
        self.assertTrue(sched_c.scheduler.has_job("r-outer-can"))

        _, wm_can2 = _poll_worker([{
            "req_id": "r-outer-can", "generation": gen_can, "end_token": 1664,
            "rank": 2, "is_final_chunk": True, "cancelled": True, "drained": True, "ok": False,
        }])
        kv_can_2 = SimpleNamespace(
            finished_sending=None, finished_recving=None, failed_recving=set(),
            kv_connector_worker_meta=wm_can2,
        )
        sched_c.update_connector_output(kv_can_2)
        self.assertIsNone(kv_can_2.finished_recving)
        self.assertFalse(sched_c.scheduler.has_job("r-outer-can"))
        m_can_ack = sched_c.build_connector_meta(None)
        self.assertEqual(m_can_ack.failed_acks, ("r-outer-can",))
        self.assertEqual(m_can_ack.done_acks, ())
        kv_can_2_ack = SimpleNamespace(
            finished_sending=None, finished_recving={"r-outer-can"}, failed_recving={"r-outer-can"},
            kv_connector_worker_meta=None,
        )
        sched_c.update_connector_output(kv_can_2_ack)
        self.assertEqual(kv_can_2_ack.finished_recving, {"r-outer-can"})
        self.assertIsNone(kv_can_2_ack.finished_sending)
        self.assertFalse(sched_c._awaiting_failed_ack)

        # 3. Failure queues failed_acks and strips any stray finished_recving while awaiting ack.
        req_fail = SimpleNamespace(
            request_id="r-outer-fail", num_prompt_tokens=1665, num_computed_tokens=0,
            prompt_token_ids=list(range(1665)), mm_features=[], prompt_embeds=None,
        )
        n_f, _ = sched_c.get_num_new_matched_tokens(req_fail, 0)
        sched_c.update_state_after_alloc(req_fail, [[2]], n_f)
        gen_f = sched_c.build_connector_meta(None).dispatches[0].generation
        wm_fail = PrefillLaneWorkerMetadata(receipts=tuple(
            {"req_id": "r-outer-fail", "generation": gen_f, "end_token": 1664, "rank": r, "ok": (r != 0)}
            for r in range(4)
        ))
        kv_fail = SimpleNamespace(
            finished_sending=None, finished_recving={"r-outer-fail"}, failed_recving=set(), kv_connector_worker_meta=wm_fail
        )
        sched_c.update_connector_output(kv_fail)
        self.assertIsNone(kv_fail.finished_recving)
        self.assertFalse(sched_c.scheduler.has_job("r-outer-fail"))
        self.assertEqual(sched_c._awaiting_failed_ack, {"r-outer-fail"})
        self.assertEqual(sched_c.build_connector_meta(None).failed_acks, ("r-outer-fail",))

    def test_production_hook_order_consumes_terminal_state_zero_leak_64_plus_64(self) -> None:
        """Ordinary production hook order (64 completed + 64 cancelled) retains 0 jobs and 0 ready IDs."""
        from flash_next.prefill_lane.connector import PrefillLaneConnector, PrefillLaneWorkerMetadata

        cfg = SimpleNamespace(
            parallel_config=SimpleNamespace(pipeline_parallel_size=2, world_size=4),
            kv_transfer_config=SimpleNamespace(kv_connector_extra_config={"min_tokens": 1664, "chunk_tokens": 1664}),
        )
        sched_c = PrefillLaneConnector(cfg, KVConnectorRole.SCHEDULER)
        assert sched_c.scheduler is not None

        # 64 normal completions: match -> alloc -> dispatch -> update_connector_output -> request_finished.
        for i in range(64):
            rid = f"r-ok-{i}"
            req = SimpleNamespace(
                request_id=rid, num_prompt_tokens=1665, num_computed_tokens=0,
                prompt_token_ids=list(range(1665)), mm_features=[], prompt_embeds=None,
            )
            n, _ = sched_c.get_num_new_matched_tokens(req, 0)
            sched_c.update_state_after_alloc(req, [[i]], n)
            gen = sched_c.build_connector_meta(None).dispatches[0].generation
            kv_out = SimpleNamespace(
                finished_sending=None,
                finished_recving=None,
                failed_recving=set(),
                kv_connector_worker_meta=PrefillLaneWorkerMetadata(receipts=tuple(
                    {"req_id": rid, "generation": gen, "end_token": 1664, "rank": r, "ok": True}
                    for r in range(4)
                )),
            )
            sched_c.update_connector_output(kv_out)
            self.assertIsNone(kv_out.finished_recving)
            self.assertEqual(sched_c.build_connector_meta(None).done_acks, (rid,))
            kv_ack = SimpleNamespace(
                finished_sending=None, finished_recving={rid}, failed_recving=set(), kv_connector_worker_meta=None
            )
            sched_c.update_connector_output(kv_ack)
            self.assertEqual(kv_ack.finished_recving, {rid})
            defer, _ = sched_c.request_finished(req, [i])
            self.assertFalse(defer)

        # 64 mid-flight cancellations: match -> alloc -> dispatch -> request_finished(defer=True) -> drain receipts -> lockstep done_ack.
        for i in range(64):
            rid = f"r-can-{i}"
            req = SimpleNamespace(
                request_id=rid, num_prompt_tokens=1665, num_computed_tokens=0,
                prompt_token_ids=list(range(1665)), mm_features=[], prompt_embeds=None,
            )
            n, _ = sched_c.get_num_new_matched_tokens(req, 0)
            sched_c.update_state_after_alloc(req, [[100 + i]], n)
            gen = sched_c.build_connector_meta(None).dispatches[0].generation
            defer, _ = sched_c.request_finished(req, [100 + i])
            self.assertTrue(defer)
            kv_out = SimpleNamespace(
                finished_sending=None,
                finished_recving=None,
                failed_recving=set(),
                kv_connector_worker_meta=PrefillLaneWorkerMetadata(receipts=tuple(
                    {"req_id": rid, "generation": gen, "end_token": 1664, "rank": r, "cancelled": True, "ok": False}
                    for r in range(4)
                )),
            )
            sched_c.update_connector_output(kv_out)
            self.assertIsNone(kv_out.finished_recving)
            self.assertEqual(sched_c.build_connector_meta(None).failed_acks, (rid,))
            kv_ack = SimpleNamespace(
                finished_sending=None, finished_recving={rid}, failed_recving={rid}, kv_connector_worker_meta=None
            )
            sched_c.update_connector_output(kv_ack)
            self.assertEqual(kv_ack.finished_recving, {rid})
            self.assertIsNone(kv_ack.finished_sending)

        self.assertEqual(len(sched_c.scheduler._jobs), 0)
        self.assertEqual(len(sched_c.scheduler._finished_ready), 0)
        self.assertEqual(len(sched_c.scheduler._deferred_free_ready), 0)
        self.assertEqual(len(sched_c.scheduler._failed_ready), 0)
        self.assertEqual(len(sched_c._matched_start), 0)
        self.assertEqual(len(sched_c._awaiting_done_ack), 0)
        self.assertEqual(len(sched_c._pending_done_acks), 0)
        self.assertEqual(len(sched_c._awaiting_failed_ack), 0)
        self.assertEqual(len(sched_c._pending_failed_acks), 0)

    def test_qual_vram_watch_env_gate_main_thread_and_rate_limit(self) -> None:
        """FLASH_QUAL_VRAM_WATCH is off by default, MainThread-only, and <= 1 sample / 5s."""
        import os
        import threading
        from unittest import mock
        from flash_next.prefill_lane import connector as conn_mod
        from flash_next.prefill_lane.connector import PrefillLaneConnector, PrefillLaneMetadata, _QualVramWatch

        # 1. Default OFF and invalid env rejection.
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FLASH_QUAL_VRAM_WATCH", None)
            self.assertFalse(_QualVramWatch.from_env().enabled)
        with mock.patch.dict(os.environ, {"FLASH_QUAL_VRAM_WATCH": "2"}):
            with self.assertRaises(ValueError):
                _QualVramWatch.from_env()

        # 2. MainThread-only guard and 5s rate limit with load/hold/drain phases.
        now = [100.0]
        free_seq = iter([
            (500 * 1024 * 1024, 24576 * 1024 * 1024),
            (320 * 1024 * 1024, 24576 * 1024 * 1024),
            (410 * 1024 * 1024, 24576 * 1024 * 1024),
        ])
        calls = [0]

        def _fake_mem_info() -> tuple[int, int]:
            calls[0] += 1
            return next(free_seq)

        watch = _QualVramWatch(enabled=True, interval_s=5.0, clock=lambda: now[0], mem_get_info=_fake_mem_info)
        worker_ext = SimpleNamespace(
            _prefill_lane=SimpleNamespace(topology=TopologySpec(tp_size=2, pp_size=2, tp_rank=1, pp_rank=1)),
            bind_kv_caches=lambda kv: None,
            cancel_prefill=lambda rid: None,
            submit_prefill_chunk=lambda c: None,
            set_overlap_active=lambda a: None,
            poll_completed_chunks=lambda: [],
        )

        # Background thread must never invoke mem_get_info.
        bg_res: list[Any] = []
        t = threading.Thread(target=lambda: bg_res.append(watch.maybe_sample(worker_ext, phase="load")))
        t.start()
        t.join()
        self.assertEqual(bg_res, [None])
        self.assertEqual(calls[0], 0)

        # Wire into worker connector and step across load -> hold (rate-limited) -> drain.
        cfg = SimpleNamespace(parallel_config=SimpleNamespace(pipeline_parallel_size=2, world_size=4))
        work_c = PrefillLaneConnector(cfg, KVConnectorRole.WORKER)
        work_c.attach_worker_extension(worker_ext)
        work_c._qual_vram_watch = watch

        with self.assertLogs(conn_mod.logger, level="INFO") as cm:
            work_c.bind_connector_metadata(PrefillLaneMetadata(has_active_work=True))
            work_c.start_load_kv(None)
            work_c.get_finished(set())  # t=100.0 -> load (500.0 MiB)

            now[0] = 104.9
            work_c.bind_connector_metadata(PrefillLaneMetadata(has_active_work=False))
            work_c.start_load_kv(None)
            work_c.get_finished(set())  # rate-limited (<5s) -> skipped

            now[0] = 105.0
            work_c.get_finished(set())  # t=105.0 -> hold (320.0 MiB, run_min=320.0)

            now[0] = 110.0
            work_c.get_finished({"req-done"})  # t=110.0 -> drain (410.0 MiB, run_min=320.0)

        self.assertEqual(calls[0], 3)
        self.assertEqual(len(cm.output), 3)
        self.assertIn("rank=3 pp=1 tp=1 phase=load min_free_mib=500.0 run_min_free_mib=500.0 total_mib=24576.0", cm.output[0])
        self.assertIn("rank=3 pp=1 tp=1 phase=hold min_free_mib=320.0 run_min_free_mib=320.0 total_mib=24576.0", cm.output[1])
        self.assertIn("rank=3 pp=1 tp=1 phase=drain min_free_mib=410.0 run_min_free_mib=320.0 total_mib=24576.0", cm.output[2])

    def test_fit200k_accounting_server_tokens_mtp_and_vram_log_parser(self) -> None:
        """fit200k_clean computes true server tok/s, MTP acceptance, and per-rank VRAM floor."""
        import importlib.util
        from pathlib import Path

        mod_path = Path(__file__).resolve().parent.parent / "ops" / "fit200k_clean.py"
        spec = importlib.util.spec_from_file_location("fit200k_clean", mod_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        m0 = mod.parse_prometheus_metrics(
            'vllm:generation_tokens_total{engine="0"} 1000.0\n'
            'vllm:spec_decode_num_drafts_total{engine="0"} 500.0\n'
            'vllm:spec_decode_num_draft_tokens_total{engine="0"} 1000.0\n'
            'vllm:spec_decode_num_accepted_tokens_total{engine="0"} 600.0\n'
            'vllm:num_preemptions_total{engine="0"} 0.0\n'
        )
        m1 = mod.parse_prometheus_metrics(
            'vllm:generation_tokens_total{engine="0"} 39400.0\n'
            'vllm:spec_decode_num_drafts_total{engine="0"} 16500.0\n'
            'vllm:spec_decode_num_draft_tokens_total{engine="0"} 33000.0\n'
            'vllm:spec_decode_num_accepted_tokens_total{engine="0"} 23000.0\n'
            'vllm:num_preemptions_total{engine="0"} 0.0\n'
        )
        hm = mod.summarize_hold_metrics(m0, m1, hold_wall_s=60.0, streams=8, client_sse_chunks_hold=16000)
        self.assertEqual(hm["server_gen_tokens"], 38400.0)
        self.assertEqual(hm["server_agg_decode_tps"], 640.0)
        self.assertEqual(hm["server_per_stream_decode_tps"], 80.0)
        self.assertEqual(hm["mean_acceptance_length"], 2.4)
        self.assertEqual(hm["draft_acceptance_rate"], 0.7)
        self.assertEqual(hm["client_sse_chunks_hold"], 16000)
        self.assertAlmostEqual(hm["client_sse_chunks_per_s"], 266.67, places=2)

        vram = mod.parse_qual_vram_lines([
            "INFO [connector.py:420] [FLASH_QUAL_VRAM] rank=0 pp=0 tp=0 phase=load min_free_mib=480.0 run_min_free_mib=480.0 total_mib=24576.0",
            "INFO [connector.py:420] [FLASH_QUAL_VRAM] rank=0 pp=0 tp=0 phase=hold min_free_mib=310.5 run_min_free_mib=310.5 total_mib=24576.0",
            "INFO [connector.py:420] [FLASH_QUAL_VRAM] rank=0 pp=0 tp=0 phase=hold min_free_mib=345.0 run_min_free_mib=310.5 total_mib=24576.0",
            "INFO [connector.py:420] [FLASH_QUAL_VRAM] rank=2 pp=1 tp=0 phase=hold min_free_mib=912.0 run_min_free_mib=912.0 total_mib=24576.0",
        ])
        self.assertEqual(vram["0"]["min_free_mib"], 310.5)
        self.assertEqual(vram["0"]["min_free_by_phase"], {"load": 480.0, "hold": 310.5})
        self.assertEqual(vram["0"]["samples"], 3)
        self.assertEqual(vram["2"]["min_free_mib"], 912.0)
        # Fail-closed 4-rank check: empty or partial rank coverage must FAIL when expect_ranks=4.
        self.assertFalse(mod.check_vram_ranks({}, 4))
        self.assertFalse(mod.check_vram_ranks(vram, 4))
        self.assertTrue(mod.check_vram_ranks({}, 0))
        vram_all4 = mod.parse_qual_vram_lines([
            f"INFO [connector.py] [FLASH_QUAL_VRAM] rank={r} pp={r // 2} tp={r % 2} phase=hold min_free_mib=400.0 run_min_free_mib=400.0 total_mib=24576.0"
            for r in range(4)
        ])
        self.assertTrue(mod.check_vram_ranks(vram_all4, 4))

    @unittest.skipUnless(UPSTREAM_VLLM.is_dir(), "vllm-upstream checkout not present")
    def test_real_upstream_aggregator_normal_cancel_and_all_failure_outcomes(self) -> None:
        """Real upstream KVOutputAggregator(4) + Scheduler methods: 0/1/1/3, 1..4 failed ranks (mid/final), recompute & default fail policy, intervening cancel."""
        import itertools
        import logging
        from flash_next.prefill_lane.connector import PrefillLaneConnector, PrefillLaneMetadata

        def _load_upstream_cls(rel_path: str, cls_name: str, methods: set[str]) -> type[Any]:
            src_path = UPSTREAM_VLLM / rel_path
            defn = next(n for n in ast.parse(src_path.read_text()).body if getattr(n, "name", None) == cls_name)
            defn.body = [n for n in defn.body if getattr(n, "name", None) in methods]
            defn.bases = []
            mod_ast = ast.Module(body=[defn], type_ignores=[])
            scope: dict[str, Any] = {
                "chain": itertools.chain,
                "KVConnectorOutput": SimpleNamespace,
                "logger": logging.getLogger("test_real_upstream_agg"),
                "RequestStatus": SimpleNamespace(
                    WAITING_FOR_REMOTE_KVS="waiting",
                    FINISHED_ERROR="finished_error",
                    FINISHED_ABORTED="finished_aborted",
                    is_finished=lambda st: st in ("finished_error", "finished_aborted"),
                ),
                "KV_FETCH_IN_PROGRESS": 0,
                "KV_FETCH_COMPLETED_WAITING": 1,
            }
            exec(compile("from __future__ import annotations\n" + ast.unparse(mod_ast), str(src_path), "exec"), scope)
            return scope[cls_name]

        RealAggregator = _load_upstream_cls(
            "distributed/kv_transfer/kv_connector/utils.py",
            "KVOutputAggregator",
            {"__init__", "aggregate"},
        )
        RealSched = _load_upstream_cls(
            "v1/core/sched/scheduler.py",
            "Scheduler",
            {"_handle_failed_recving", "_update_from_kv_xfer_finished"},
        )

        cfg = SimpleNamespace(
            parallel_config=SimpleNamespace(pipeline_parallel_size=2, world_size=4),
            kv_transfer_config=SimpleNamespace(
                kv_connector_extra_config={"min_tokens": 1664, "chunk_tokens": 1664, "max_inflight_chunks": 2}
            ),
        )

        def _make_harness(recompute: bool) -> tuple[Any, list[Any], Any, Any, dict[str, list[str]]]:
            sched_c = PrefillLaneConnector(cfg, KVConnectorRole.SCHEDULER)
            workers = [PrefillLaneConnector(cfg, KVConnectorRole.WORKER) for _ in range(4)]
            pending_by_rank: list[list[dict[str, Any]]] = [[] for _ in range(4)]
            for rk, w in enumerate(workers):
                def _mk_poll(idx: int) -> Any:
                    def _poll() -> list[dict[str, Any]]:
                        out = list(pending_by_rank[idx])
                        pending_by_rank[idx].clear()
                        return out
                    return _poll
                w.attach_worker_extension(
                    SimpleNamespace(
                        bind_kv_caches=lambda kv: None,
                        cancel_prefill=lambda rid: None,
                        submit_prefill_chunk=lambda c: None,
                        set_overlap_active=lambda a: None,
                        poll_completed_chunks=_mk_poll(rk),
                    )
                )
            agg = RealAggregator(4)
            core = RealSched()
            core.connector = sched_c
            core.recompute_kv_load_failures = recompute
            core.requests = {}
            core._kv_transfer_req_ids = set()
            core.finished_recving_kv_req_ids = set()
            core.failed_recving_kv_req_ids = set()
            core._aborted_kv_loads = set()
            core._refresh_queued_workload = lambda req: None
            events: dict[str, list[str]] = {"woke": [], "freed": [], "error": []}
            core._set_kv_fetch_stage = lambda req, st: events["woke"].append(req.request_id)

            def _free_blocks(req: Any) -> None:
                events["freed"].append(req.request_id)
                del core.requests[req.request_id]
                core._kv_transfer_req_ids.discard(req.request_id)

            core._free_blocks = _free_blocks
            return sched_c, workers, agg, core, events, pending_by_rank  # type: ignore[return-value]

        def _step(
            sched_c: Any,
            workers: list[Any],
            agg: Any,
            core: Any,
            events: dict[str, list[str]],
            pending_by_rank: list[list[dict[str, Any]]],
            *,
            broadcast_meta: PrefillLaneMetadata | None = None,
            active_ranks: tuple[int, ...] = (0, 1, 2, 3),
        ) -> Any:
            outputs = [SimpleNamespace(kv_connector_output=None) for _ in range(4)]
            for rk in active_ranks:
                if broadcast_meta is not None:
                    # Copy per worker; simulate PP1 (ranks 2,3) early_dispatch_hook having set _flash_applied=True.
                    m_copy = PrefillLaneMetadata(
                        dispatches=broadcast_meta.dispatches,
                        cancellations=broadcast_meta.cancellations,
                        done_acks=broadcast_meta.done_acks,
                        failed_acks=broadcast_meta.failed_acks,
                        has_active_work=broadcast_meta.has_active_work,
                    )
                    if rk >= 2:
                        m_copy._flash_applied = True
                    workers[rk].bind_connector_metadata(m_copy)
                    workers[rk].start_load_kv(None)
                tr = workers[rk].get_transfer_results(set())
                wm = workers[rk].build_connector_worker_meta()
                outputs[rk].kv_connector_output = SimpleNamespace(
                    finished_sending=tr.finished_sending or None,
                    finished_recving=tr.finished_recving or None,
                    failed_recving=set(tr.failed_recving),
                    kv_connector_worker_meta=wm,
                    kv_connector_stats=None,
                    kv_cache_events=None,
                    invalid_block_ids=set(),
                    mrope_position_deltas=None,
                    expected_finished_count=0,
                )
            out = agg.aggregate(outputs).kv_connector_output
            # Mirror Scheduler.update_from_output order: line 2538 -> line 2854 -> line 2871.
            if out.failed_recving:
                err_ids = core._handle_failed_recving(out.failed_recving)
                for rid in err_ids:
                    events["error"].append(rid)
                    req = core.requests[rid]
                    req.status = "finished_error"
                    core._aborted_kv_loads.add(rid)
                    self.assertTrue(sched_c.request_finished_all_groups(req, ())[0])
            core._update_from_kv_xfer_finished(out)
            return out

        def _assert_clean(sched_c: Any, agg: Any, core: Any) -> None:
            self.assertEqual(agg._recv_remaining_count, {})
            self.assertEqual(agg._send_remaining_count, {})
            self.assertEqual(agg._failed_recving_pending, set())
            self.assertEqual(len(sched_c.scheduler._jobs), 0)
            self.assertEqual(sched_c._awaiting_done_ack, set())
            self.assertEqual(sched_c._pending_done_acks, [])
            self.assertEqual(sched_c._awaiting_failed_ack, set())
            self.assertEqual(sched_c._pending_failed_acks, [])
            self.assertEqual(core._aborted_kv_loads, set())

        # A. Real aggregator: 0/1/1/3 across polls then delayed 2 (normal & cancel).
        for cancel in (False, True):
            sched_c, workers, agg, core, events, pend = _make_harness(recompute=False)
            rid = "r-real-cancel" if cancel else "r-real-norm"
            req = SimpleNamespace(
                request_id=rid, status="waiting", num_prompt_tokens=1665,
                num_computed_tokens=0, prompt_token_ids=list(range(1665)),
                mm_features=[], prompt_embeds=None,
            )
            core.requests[rid] = req
            core._kv_transfer_req_ids.add(rid)
            n, _ = sched_c.get_num_new_matched_tokens(req, 0)
            sched_c.update_state_after_alloc(req, [[1]], n)
            gen = sched_c.build_connector_meta(None).dispatches[0].generation
            if cancel:
                req.status = "finished_aborted"
                self.assertTrue(sched_c.request_finished_all_groups(req, ())[0])
            for rk in (0, 1, 1, 3):
                pend[rk].append({
                    "req_id": rid, "generation": gen, "end_token": 1664, "rank": rk,
                    "is_final_chunk": True, "cancelled": cancel, "drained": True, "ok": not cancel,
                })
                _step(sched_c, workers, agg, core, events, pend, active_ranks=(rk,))
                self.assertEqual((events["woke"], events["freed"], events["error"]), ([], [], []))
            pend[2].append({
                "req_id": rid, "generation": gen, "end_token": 1664, "rank": 2,
                "is_final_chunk": True, "cancelled": cancel, "drained": True, "ok": not cancel,
            })
            _step(sched_c, workers, agg, core, events, pend, active_ranks=(2,))
            self.assertEqual((events["woke"], events["freed"], events["error"]), ([], [], []))
            m_ack = sched_c.build_connector_meta(None)
            if cancel:
                self.assertEqual(m_ack.failed_acks, (rid,))
                self.assertEqual(m_ack.done_acks, ())
            else:
                self.assertEqual(m_ack.done_acks, (rid,))
                self.assertEqual(m_ack.failed_acks, ())
            _step(sched_c, workers, agg, core, events, pend, broadcast_meta=m_ack)
            if cancel:
                self.assertEqual((events["woke"], events["freed"], events["error"]), ([], [rid], []))
            else:
                self.assertEqual((events["woke"], events["freed"], events["error"]), ([rid], [], []))
            _assert_clean(sched_c, agg, core)

        # B. Real aggregator: 1, 2, 3, or 4 failing ranks on non-final (chunk 0 of 2) and final chunks,
        #    for BOTH recompute_kv_load_failures=True AND False (default fail policy), with staggered 0/1/1/3 + 2!
        for recompute in (True, False):
            for non_final in (True, False):
                for bad_ranks in ((0,), (0, 1), (0, 1, 2), (0, 1, 2, 3)):
                    sched_c, workers, agg, core, events, pend = _make_harness(recompute=recompute)
                    rid = f"r-fail-r{int(recompute)}-nf{int(non_final)}-b{len(bad_ranks)}"
                    p_len = 3329 if non_final else 1665
                    req = SimpleNamespace(
                        request_id=rid, status="waiting", num_prompt_tokens=p_len,
                        num_computed_tokens=0, prompt_token_ids=list(range(p_len)),
                        mm_features=[], prompt_embeds=None,
                    )
                    core.requests[rid] = req
                    core._kv_transfer_req_ids.add(rid)
                    n, _ = sched_c.get_num_new_matched_tokens(req, 0)
                    sched_c.update_state_after_alloc(req, [[1, 2]], n)
                    m0 = sched_c.build_connector_meta(None)
                    dispatches = m0.dispatches
                    self.assertEqual(len(dispatches), 2 if non_final else 1)
                    gen = dispatches[0].generation

                    # Chunk 0 (non-final if 2 chunks) arrives staggered as 0, 1, 1, 3, then 2.
                    for rk in (0, 1, 1, 3, 2):
                        pend[rk].append({
                            "req_id": rid, "generation": gen, "end_token": 1664, "rank": rk,
                            "is_final_chunk": not non_final, "cancelled": False, "drained": not non_final,
                            "ok": (rk not in bad_ranks),
                        })
                        _step(sched_c, workers, agg, core, events, pend, active_ranks=(rk,))
                    if non_final:
                        # Pipelined chunk 1 (end_token=3328) must also drain before failed_acks fires.
                        self.assertEqual(sched_c._pending_failed_acks, [])
                        for rk in range(4):
                            pend[rk].append({
                                "req_id": rid, "generation": gen, "end_token": 3328, "rank": rk,
                                "is_final_chunk": True, "cancelled": False, "drained": True, "ok": True,
                            })
                        _step(sched_c, workers, agg, core, events, pend)

                    # Now all distinct ranks drained -> next step broadcasts failed_acks to all 4 workers.
                    self.assertEqual(events["woke"], [])
                    self.assertEqual(events["freed"], [])
                    self.assertEqual(events["error"], [])
                    m_ack = sched_c.build_connector_meta(None)
                    self.assertEqual(m_ack.failed_acks, (rid,))
                    _step(sched_c, workers, agg, core, events, pend, broadcast_meta=m_ack)

                    if recompute:
                        self.assertEqual(events["woke"], [rid])
                        self.assertEqual(events["freed"], [])
                        self.assertEqual(events["error"], [])
                        self.assertIn(rid, core.finished_recving_kv_req_ids)
                        self.assertIn(rid, core.failed_recving_kv_req_ids)
                        self.assertEqual(req.num_computed_tokens, 0)
                    else:
                        self.assertEqual(events["woke"], [])
                        self.assertEqual(events["error"], [rid])
                        self.assertEqual(events["freed"], [rid])
                        self.assertNotIn(rid, core.requests)
                    _assert_clean(sched_c, agg, core)

        # C. Intervening cancellation during the 1-step failed_acks window -> 1 free, 0 error, 0 leak.
        sched_c, workers, agg, core, events, pend = _make_harness(recompute=False)
        rid = "r-intervening-cancel"
        req = SimpleNamespace(
            request_id=rid, status="waiting", num_prompt_tokens=1665,
            num_computed_tokens=0, prompt_token_ids=list(range(1665)),
            mm_features=[], prompt_embeds=None,
        )
        core.requests[rid] = req
        core._kv_transfer_req_ids.add(rid)
        n, _ = sched_c.get_num_new_matched_tokens(req, 0)
        sched_c.update_state_after_alloc(req, [[1]], n)
        gen = sched_c.build_connector_meta(None).dispatches[0].generation
        for rk in range(4):
            pend[rk].append({
                "req_id": rid, "generation": gen, "end_token": 1664, "rank": rk,
                "is_final_chunk": True, "cancelled": False, "drained": True, "ok": (rk != 0),
            })
        _step(sched_c, workers, agg, core, events, pend)
        # Client aborts before failed_acks step executes.
        req.status = "finished_aborted"
        core._aborted_kv_loads.add(rid)
        self.assertTrue(sched_c.request_finished_all_groups(req, ())[0])
        m_ack = sched_c.build_connector_meta(None)
        self.assertEqual(m_ack.failed_acks, (rid,))
        _step(sched_c, workers, agg, core, events, pend, broadcast_meta=m_ack)
        self.assertEqual(events["error"], [])
        self.assertEqual(events["woke"], [])
        self.assertEqual(events["freed"], [rid])
        self.assertNotIn(rid, core.requests)
        _assert_clean(sched_c, agg, core)

    def test_fold_tail_eligibility_boundaries_and_short_append_yield(self) -> None:
        """fold_tail covers 1663/1664/1665/1666(G2 r==1)/1667, splits at 1664, and yields <1664 appends ahead of bulk."""
        from dataclasses import replace

        # Default fold_tail=False preserves exact r2o boundary truncation.
        sched_off = PrefillLaneScheduler(
            PrefillLanePolicy(min_tokens=1664, chunk_tokens=1664, block_align_tokens=1664, fold_tail=False)
        )
        self.assertEqual(sched_off.eligible_tokens(1664, 0), 0)
        self.assertEqual(sched_off.eligible_tokens(1665, 0), 1664)
        self.assertEqual(sched_off.eligible_tokens(5000, 0), 4992)

        # fold_tail=True with min_tokens=256: exact bookkeeping at 1663/1664/1665/1666/1667/4992/5000.
        sched = PrefillLaneScheduler(
            PrefillLanePolicy(
                min_tokens=256,
                chunk_tokens=1664,
                max_inflight_chunks=1,
                block_align_tokens=1664,
                fold_tail=True,
            )
        )
        expected = {
            1663: 1662,  # 1 fg token
            1664: 1663,  # 1 fg token (exact block multiple folded!)
            1665: 1664,  # 1 fg token (boundary exact)
            1666: 1664,  # G2 r==1 rule: leave 2 fg tokens (never a 1-row lane chunk!)
            1667: 1666,  # 1 fg token (r==2 -> 2-row tail chunk!)
            3327: 3326,  # 1 fg token
            3328: 3327,  # 1 fg token
            3329: 3328,  # 1 fg token
            3330: 3328,  # G2 r==1 rule -> 2 fg tokens
            4992: 4991,  # 1 fg token
            5000: 4999,  # 1 fg token
        }
        for p_len, want_ext in expected.items():
            got = sched.eligible_tokens(p_len, 0)
            self.assertEqual(got, want_ext, f"prompt_len={p_len}")
            self.assertIn(p_len - got, (1, 2))

        # Chunks for prompt_len=5000 split cleanly at 1664 boundaries: [0,1664), [1664,3328), [3328,4992), [4992,4999).
        job = sched.register("r-5000", 5000, 0, 4999, (0, 0, 10, 11), tuple(range(5000)))
        ranges: list[tuple[int, int]] = []
        while True:
            ds = sched.plan_dispatches()
            if not ds:
                break
            d = ds[0]
            ranges.append((d.start_token, d.start_token + d.num_tokens))
            sched.on_chunk_complete("r-5000", job.generation, d.start_token + d.num_tokens, ok=True, rank=0)
        self.assertEqual(ranges, [(0, 1664), (1664, 3328), (3328, 4992), (4992, 4999)])
        self.assertEqual(sched.take_finished(), ({"r-5000"}, set()))

        # Short returning append (822 tok on cached 3328) yields ahead of a queued 100k bulk job!
        self.assertEqual(sched.eligible_tokens(3400, 3328), 0)  # 71 < 256 -> foreground
        app_ext = sched.eligible_tokens(4150, 3328)
        self.assertEqual(app_ext, 821)  # 1 fg token
        sched.register("bulk-100k", 100000, 0, 99999, (1,))
        sched.register("app-822", 4150, 3328, app_ext, (2, 3))
        d_first = sched.plan_dispatches()
        self.assertEqual([(d.req_id, d.start_token, d.num_tokens, d.is_final_chunk) for d in d_first], [("app-822", 3328, 821, True)])

        # Profile renders fold_tail only when enabled.
        base_prof = load_profile(ROOT / "profiles/tp2pp2-3090.json")
        base_kv = base_prof._kv_transfer_config()
        base_pl = [c for c in base_kv["kv_connector_extra_config"]["connectors"] if c["kv_connector"] == "PrefillLaneConnector"][0]
        self.assertNotIn("fold_tail", base_pl["kv_connector_extra_config"])
        fold_prof = replace(base_prof, prefill_lane_fold_tail=True, prefill_lane_min_tokens=512)
        fold_kv = fold_prof._kv_transfer_config()
        fold_pl = [c for c in fold_kv["kv_connector_extra_config"]["connectors"] if c["kv_connector"] == "PrefillLaneConnector"][0]
        self.assertTrue(fold_pl["kv_connector_extra_config"]["fold_tail"])
        self.assertEqual(fold_pl["kv_connector_extra_config"]["min_tokens"], 512)

    def test_fold_tail_mamba_checkpoint_block_retention_and_drift_hashes(self) -> None:
        """Folded cross-block external loads reserve and populate Mamba checkpoint block u_idx for 100% cache reuse."""
        import hashlib
        from flash_next.prefill_lane.connector import (
            _FOLD_CHECKPOINT_REQS,
            _UPSTREAM_METHOD_SHA256,
            PrefillLaneConnector,
            _install_mamba_local_hit_preservation,
        )

        # 1. Verify our pinned upstream SHA-256 hashes match vllm-upstream when present.
        if UPSTREAM_VLLM.is_dir():
            p = UPSTREAM_VLLM / "v1/core/single_type_kv_cache_manager.py"
            src = p.read_text()
            lines = src.splitlines(keepends=True)
            tree = ast.parse(src)
            found: dict[tuple[str, str], str] = {}
            for node in tree.body:
                if isinstance(node, ast.ClassDef) and node.name in ("SingleTypeKVCacheManager", "MambaManager"):
                    for m in node.body:
                        if isinstance(m, ast.FunctionDef):
                            seg = "".join(lines[m.lineno - 1 : m.end_lineno])
                            found[(node.name, m.name)] = hashlib.sha256(seg.encode("utf-8")).hexdigest()
            self.assertEqual(
                _UPSTREAM_METHOD_SHA256[("MambaManager", "allocate_external_computed_blocks")],
                found[("SingleTypeKVCacheManager", "allocate_external_computed_blocks")],
            )
            self.assertEqual(
                _UPSTREAM_METHOD_SHA256[("MambaManager", "get_num_blocks_to_allocate")],
                found[("MambaManager", "get_num_blocks_to_allocate")],
            )

        # 2. Exercise _install_mamba_local_hit_preservation on a fake MambaManager.
        class _Blk:
            def __init__(self, bid: int, is_null: bool = False) -> None:
                self.block_id = bid
                self.is_null = is_null

        class _Pool:
            def __init__(self) -> None:
                self.next_id = 100

            def get_new_blocks(self, n: int) -> list[_Blk]:
                out = [_Blk(self.next_id + i) for i in range(n)]
                self.next_id += n
                return out

        null_blk = _Blk(0, is_null=True)

        class _FakeMambaMgr:
            block_size = 1664
            prefix_caching = True
            _record_new_block_ids = False

            def __init__(self) -> None:
                self.block_pool = _Pool()
                self.req_to_blocks: dict[str, list[_Blk]] = {}
                self._allocated_block_reqs: set[str] = set()
                self._mid_block_states: dict[str, set[int]] = {}
                self.new_block_ids: list[int] = []

            def add_local_computed_blocks(self, rid: str, blks: Any, loc: int, ext: int) -> None:
                self.req_to_blocks[rid] = list(blks)

            def _decode_resume_block_idx(self, rid: str, processed: int, prompt_toks: int) -> int | None:
                return None

            def get_num_blocks_to_allocate(
                self, rid: str, num_tokens: int, new_computed_blocks: Any,
                total_computed_tokens: int, num_local_computed_tokens: int, num_tokens_main_model: int,
            ) -> int:
                return 3  # base: 1 tail + 2 spec

            def allocate_external_computed_blocks(
                self, rid: str, loc: int, ext: int, record_for_zeroing: bool = True, num_tokens_main_model: int = 0
            ) -> None:
                total = loc + ext
                n_blks = (total + self.block_size - 1) // self.block_size
                req_b = self.req_to_blocks.setdefault(rid, [])
                while len(req_b) < n_blks - 1:
                    req_b.append(null_blk)
                req_b.extend(self.block_pool.get_new_blocks(1))

        self.assertTrue(_install_mamba_local_hit_preservation(_FakeMambaMgr))
        mgr = _FakeMambaMgr()
        _FOLD_CHECKPOINT_REQS.clear()

        # Non-lane unaligned external load (e.g. HiSparse / foreign connector) MUST leave req_blocks untouched!
        self.assertEqual(mgr.get_num_blocks_to_allocate("r-foreign-unaligned", 4999, [], 4999, 0, 4999), 3)
        mgr.allocate_external_computed_blocks(
            "r-foreign-unaligned", 0, 4999, record_for_zeroing=False, num_tokens_main_model=4999
        )
        foreign_blks = mgr.req_to_blocks["r-foreign-unaligned"]
        self.assertEqual(len(foreign_blks), 4)
        self.assertTrue(foreign_blks[2].is_null)  # Untouched: never insert uninitialized checkpoint!
        self.assertFalse(foreign_blks[3].is_null)

        # fold_tail=False connector never populates _FOLD_CHECKPOINT_REQS.
        cfg_off = SimpleNamespace(
            parallel_config=SimpleNamespace(pipeline_parallel_size=1, world_size=1),
            kv_transfer_config=SimpleNamespace(
                kv_connector_extra_config={"min_tokens": 256, "chunk_tokens": 1664, "block_align_tokens": 1664, "fold_tail": False}
            ),
        )
        conn_off = PrefillLaneConnector(cfg_off, KVConnectorRole.SCHEDULER)
        req_off = SimpleNamespace(
            request_id="r-off", num_prompt_tokens=5000, num_computed_tokens=0, mm_features=[], prompt_embeds=None
        )
        self.assertEqual(conn_off.get_num_new_matched_tokens(req_off, 0), (4992, True))
        self.assertNotIn("r-off", _FOLD_CHECKPOINT_REQS)

        # fold_tail=True connector populates _FOLD_CHECKPOINT_REQS in get_num_new_matched_tokens,
        # triggers +1 checkpoint block during allocate_slots, and clears it in update_state_after_alloc.
        cfg_on = SimpleNamespace(
            parallel_config=SimpleNamespace(pipeline_parallel_size=1, world_size=1),
            kv_transfer_config=SimpleNamespace(
                kv_connector_extra_config={"min_tokens": 256, "chunk_tokens": 1664, "block_align_tokens": 1664, "fold_tail": True}
            ),
        )
        conn_on = PrefillLaneConnector(cfg_on, KVConnectorRole.SCHEDULER)

        # Cross-block folded fresh load (0 -> 4999, u=4992, u_idx=2): +1 block reserved & placed at [2]!
        req_fold = SimpleNamespace(
            request_id="r-fold", num_prompt_tokens=5000, num_computed_tokens=0,
            prompt_token_ids=list(range(5000)), mm_features=[], prompt_embeds=None,
        )
        self.assertEqual(conn_on.get_num_new_matched_tokens(req_fold, 0), (4999, True))
        self.assertIn("r-fold", _FOLD_CHECKPOINT_REQS)
        self.assertEqual(mgr.get_num_blocks_to_allocate("r-fold", 4999, [], 4999, 0, 4999), 4)
        mgr.allocate_external_computed_blocks("r-fold", 0, 4999, record_for_zeroing=False, num_tokens_main_model=4999)
        blks = mgr.req_to_blocks["r-fold"]
        self.assertEqual(len(blks), 4)
        self.assertTrue(blks[0].is_null and blks[1].is_null)
        self.assertFalse(blks[2].is_null)  # B_u checkpoint block at 4992!
        self.assertFalse(blks[3].is_null)  # B_tail mid-block state at 4999!
        self.assertNotEqual(blks[2].block_id, blks[3].block_id)
        conn_on.update_state_after_alloc(req_fold, [[b.block_id for b in blks]], 4999)
        self.assertNotIn("r-fold", _FOLD_CHECKPOINT_REQS)
        # On 1-token wakeup (4999 -> 5000), _decode_resume_block_idx pins u_idx=2 (B_u)!
        self.assertEqual(mgr._decode_resume_block_idx("r-fold", 4999, 5000), 2)

        # Cross-block folded append (3328 -> 4999): keeps B_1 at [1], allocates B_u at [2] and B_tail at [3]!
        req_app_x = SimpleNamespace(
            request_id="r-app-x", num_prompt_tokens=5000, num_computed_tokens=3328,
            prompt_token_ids=list(range(5000)), mm_features=[], prompt_embeds=None,
        )
        self.assertEqual(conn_on.get_num_new_matched_tokens(req_app_x, 3328), (1671, True))
        self.assertIn("r-app-x", _FOLD_CHECKPOINT_REQS)
        mgr.add_local_computed_blocks("r-app-x", [null_blk, _Blk(50)], 3328, 1671)
        self.assertEqual(mgr.get_num_blocks_to_allocate("r-app-x", 4999, [null_blk, _Blk(50)], 4999, 3328, 4999), 4)
        mgr.allocate_external_computed_blocks("r-app-x", 3328, 1671, record_for_zeroing=False, num_tokens_main_model=4999)
        blks_x = mgr.req_to_blocks["r-app-x"]
        self.assertEqual(len(blks_x), 4)
        self.assertEqual(blks_x[1].block_id, 50)
        self.assertFalse(blks_x[2].is_null)
        self.assertFalse(blks_x[3].is_null)
        conn_on.update_state_after_alloc(req_app_x, [[b.block_id for b in blks_x]], 1671)
        self.assertNotIn("r-app-x", _FOLD_CHECKPOINT_REQS)

        # Same-block folded append (3328 -> 4149, u=3328==local): not added to _FOLD_CHECKPOINT_REQS, +0 extra blocks!
        req_same = SimpleNamespace(
            request_id="r-same", num_prompt_tokens=4150, num_computed_tokens=3328, mm_features=[], prompt_embeds=None
        )
        self.assertEqual(conn_on.get_num_new_matched_tokens(req_same, 3328), (821, True))
        self.assertNotIn("r-same", _FOLD_CHECKPOINT_REQS)
        self.assertEqual(mgr.get_num_blocks_to_allocate("r-same", 4149, [null_blk, _Blk(50)], 4149, 3328, 4149), 3)
        # Non-folded block-aligned external load (0 -> 4992) and pure foreground (3328 -> 3328): +0 extra blocks!
        self.assertEqual(mgr.get_num_blocks_to_allocate("r-aligned", 4992, [], 4992, 0, 4992), 3)
        self.assertEqual(mgr.get_num_blocks_to_allocate("r-fg", 4150, [null_blk, _Blk(50)], 3328, 3328, 4150), 3)
        self.assertEqual(_FOLD_CHECKPOINT_REQS, set())

    @unittest.skipUnless(UPSTREAM_VLLM.is_dir(), "vllm-upstream checkout not present")
    def test_real_upstream_finish_requests_cancel_queued_inflight_and_limit_1(self) -> None:
        """Real Scheduler.finish_requests + _free_request + _free_blocks + _admits_inflight_kv_load(limit=1) for queued, last-queued, in-flight, and post-ack cancellations."""
        import itertools
        import logging
        from flash_next.prefill_lane.connector import PrefillLaneConnector, PrefillLaneMetadata

        def _load_upstream_cls(rel_path: str, cls_name: str, methods: set[str], extra_scope: dict[str, Any]) -> type[Any]:
            src_path = UPSTREAM_VLLM / rel_path
            defn = next(n for n in ast.parse(src_path.read_text()).body if getattr(n, "name", None) == cls_name)
            defn.body = [n for n in defn.body if getattr(n, "name", None) in methods]
            defn.bases = []
            mod_ast = ast.Module(body=[defn], type_ignores=[])
            scope = dict(extra_scope)
            exec(compile("from __future__ import annotations\n" + ast.unparse(mod_ast), str(src_path), "exec"), scope)
            return scope[cls_name]

        status_ns = SimpleNamespace(
            RUNNING="running",
            WAITING_FOR_REMOTE_KVS="waiting",
            WAITING_FOR_STREAMING_REQ="streaming",
            FINISHED_ABORTED="abort",
            FINISHED_ERROR="error",
            is_finished=lambda s: s in ("abort", "error"),
        )
        RealAggregator = _load_upstream_cls(
            "distributed/kv_transfer/kv_connector/utils.py",
            "KVOutputAggregator",
            {"__init__", "aggregate"},
            {"chain": itertools.chain, "KVConnectorOutput": SimpleNamespace, "logger": logging.getLogger("t_cancel_agg")},
        )
        RealEngine = _load_upstream_cls(
            "v1/core/sched/scheduler.py",
            "Scheduler",
            {
                "finish_requests", "_free_request", "_free_blocks",
                "_update_from_kv_xfer_finished", "_admits_inflight_kv_load",
                "_handle_failed_recving", "has_finished_requests", "has_requests", "should_schedule",
            },
            {
                "RequestStatus": status_ns,
                "KV_FETCH_IN_PROGRESS": 0,
                "KV_FETCH_IN_PROGRESS": 0,
                "KV_FETCH_COMPLETED_WAITING": 1,
                "logger": logging.getLogger("t_cancel_sched"),
            },
        )

        class _Q(set):
            remove_requests = set.difference_update

        class _Req:
            def __init__(self, rid: str) -> None:
                self.request_id = rid
                self.status = "waiting"
                self.num_prompt_tokens = 1665
                self.num_computed_tokens = 0
                self.prompt_token_ids = list(range(1665))
                self.mm_features: list[Any] = []
                self.prompt_embeds = None

            def is_finished(self) -> bool:
                return status_ns.is_finished(self.status)

        cfg = SimpleNamespace(
            parallel_config=SimpleNamespace(pipeline_parallel_size=2, world_size=4),
            kv_transfer_config=SimpleNamespace(
                kv_connector_extra_config={"min_tokens": 1664, "chunk_tokens": 1664, "max_inflight_chunks": 1}
            ),
        )

        def _setup(rids: list[str]) -> tuple[Any, Any, Any, list[Any], list[str], list[list[dict[str, Any]]]]:
            core = RealEngine()
            lane = PrefillLaneConnector(cfg, KVConnectorRole.SCHEDULER)
            agg = RealAggregator(4)
            core.connector = lane
            core.requests = {r: _Req(r) for r in rids}
            core.waiting = _Q()
            core.kv_holding_waiting = _Q()
            core.async_kv_waiting = _Q(core.requests.values())
            core.get_request_counts = lambda: (0, len(core.async_kv_waiting))
            core.has_unfinished_requests = lambda: bool(core.async_kv_waiting)
            core.finished_req_ids_dict = core.aux_output_connector = core.ec_connector = None
            core._unreserve_parked = lambda req: None
            core._set_kv_fetch_stage = lambda *args: None
            core.dropped_streaming_updates = {}
            core._idle_step = None
            core.recompute_kv_load_failures = False
            core.deferred_loads, core._pending_encoder_input_ids = {}, {}
            core.encoder_cache_manager = SimpleNamespace(free=lambda req: None)
            core._kv_fetch_counts = {0: 0, 1: 0}
            core.scheduler_config = SimpleNamespace(max_num_inflight_kv_loads=1)
            for name in (
                "_inflight_prefills", "finished_req_ids", "_aborted_kv_loads",
                "deferred_waiting", "finished_recving_kv_req_ids", "failed_recving_kv_req_ids",
            ):
                setattr(core, name, set())
            core._kv_transfer_req_ids = set(rids)
            core._connector_finished = lambda req: lane.request_finished_all_groups(req, ())
            frees: list[str] = []
            core._free_request_blocks = lambda req: frees.append(req.request_id)
            workers = [PrefillLaneConnector(cfg, KVConnectorRole.WORKER) for _ in range(4)]
            pend: list[list[dict[str, Any]]] = [[] for _ in range(4)]
            for rk, w in enumerate(workers):
                def _mk_ext(idx: int) -> Any:
                    def _cancel(rid: str) -> None:
                        pend[idx].append({
                            "req_id": rid, "generation": 0, "end_token": 0,
                            "rank": idx, "is_final_chunk": False, "cancelled": True, "drained": True, "ok": False,
                        })
                    def _poll() -> list[dict[str, Any]]:
                        out = list(pend[idx])
                        pend[idx].clear()
                        return out
                    return SimpleNamespace(
                        bind_kv_caches=lambda kv: None,
                        cancel_prefill=_cancel,
                        submit_prefill_chunk=lambda c: None,
                        set_overlap_active=lambda a: None,
                        poll_completed_chunks=_poll,
                    )
                w.attach_worker_extension(_mk_ext(rk))
            for r in rids:
                req = core.requests[r]
                n, _ = lane.get_num_new_matched_tokens(req, 0)
                lane.update_state_after_alloc(req, [[1]], n)
            return core, lane, agg, workers, frees, pend

        def _deliver(core: Any, agg: Any, workers: list[Any], meta: PrefillLaneMetadata | None = None, foreign_send: set[str] | None = None) -> Any:
            outputs = [SimpleNamespace(kv_connector_output=None) for _ in range(4)]
            for rk in range(4):
                if meta is not None:
                    m_copy = PrefillLaneMetadata(
                        dispatches=meta.dispatches,
                        cancellations=meta.cancellations,
                        done_acks=meta.done_acks,
                        failed_acks=meta.failed_acks,
                        has_active_work=meta.has_active_work,
                    )
                    if rk >= 2:
                        m_copy._flash_applied = True
                    workers[rk].bind_connector_metadata(m_copy)
                    workers[rk].start_load_kv(None)
                tr = workers[rk].get_transfer_results(set())
                wm = workers[rk].build_connector_worker_meta()
                f_send = set(foreign_send) if foreign_send else set()
                outputs[rk].kv_connector_output = SimpleNamespace(
                    finished_sending=(tr.finished_sending | f_send) or None,
                    finished_recving=tr.finished_recving or None,
                    failed_recving=set(tr.failed_recving),
                    kv_connector_worker_meta=wm,
                    kv_connector_stats=None,
                    kv_cache_events=None,
                    invalid_block_ids=set(),
                    mrope_position_deltas=None,
                    expected_finished_count=0,
                )
            out = agg.aggregate(outputs).kv_connector_output
            # Only deliver non-empty KVConnectorOutput (mirrors EngineCore is_empty() check!).
            if any((out.finished_sending, out.finished_recving, out.failed_recving, out.kv_connector_worker_meta)):
                if out.failed_recving:
                    err_ids = core._handle_failed_recving(out.failed_recving)
                    if err_ids:
                        core.finish_requests(err_ids, "error")
                core._update_from_kv_xfer_finished(out)
            return out

        # 1. Cancelled while QUEUED behind an active owner (0 writes dispatched for queued job).
        core, lane, agg, workers, frees, pend = _setup(["owner", "queued"])
        m0 = lane.build_connector_meta(None)
        self.assertEqual([d.req_id for d in m0.dispatches], ["owner"])
        core.finish_requests("queued", "abort")
        self.assertEqual(frees, [])
        self.assertEqual(core._aborted_kv_loads, {"queued"})
        # Owner completes -> done_acks=("owner",), queued cancel -> failed_acks=("queued",), strictly disjoint!
        gen_owner = m0.dispatches[0].generation
        for rk in range(4):
            pend[rk].append({"req_id": "owner", "generation": gen_owner, "end_token": 1664, "rank": rk, "ok": True})
        out0 = _deliver(core, agg, workers)
        self.assertIsNone(out0.finished_recving)
        m_ack = lane.build_connector_meta(None)
        self.assertEqual(m_ack.done_acks, ("owner",))
        self.assertEqual(m_ack.failed_acks, ("queued",))
        out = _deliver(core, agg, workers, meta=m_ack)
        self.assertEqual(out.finished_recving, {"owner", "queued"})
        self.assertEqual(out.failed_recving, {"queued"})
        self.assertIsNone(out.finished_sending)
        self.assertEqual(frees, ["queued"])
        self.assertEqual(core._aborted_kv_loads, set())
        self.assertNotIn("queued", core.requests)
        self.assertEqual(core._kv_transfer_req_ids, set())
        self.assertTrue(core._admits_inflight_kv_load())

        # 2. Cancelled while QUEUED as the ONLY/LAST request (0 other requests, 0 writes dispatched).
        core, lane, agg, workers, frees, pend = _setup(["solo-queued"])
        core.finish_requests("solo-queued", "abort")
        self.assertEqual(frees, [])
        self.assertEqual(core._aborted_kv_loads, {"solo-queued"})
        self.assertTrue(core.should_schedule())
        m_can = lane.build_connector_meta(None)
        self.assertEqual(m_can.failed_acks, ("solo-queued",))
        self.assertEqual(m_can.done_acks, ())
        self.assertEqual(m_can.cancellations, ())
        out = _deliver(core, agg, workers, meta=m_can)
        self.assertEqual(out.finished_recving, {"solo-queued"})
        self.assertEqual(out.failed_recving, {"solo-queued"})
        self.assertIsNone(out.finished_sending)
        self.assertEqual(frees, ["solo-queued"])
        self.assertEqual(core.requests, {})
        self.assertEqual(core._aborted_kv_loads, set())
        self.assertEqual(core._kv_transfer_req_ids, set())
        self.assertTrue(core._admits_inflight_kv_load())

        # 3. Cancelled while IN-FLIGHT -> drains all 4 distinct ranks -> lockstep failed_acks -> 1 free, 0 leak, limit=1 admits next!
        core, lane, agg, workers, frees, pend = _setup(["inflight"])
        m0 = lane.build_connector_meta(None)
        gen = m0.dispatches[0].generation
        core.finish_requests("inflight", "abort")
        self.assertEqual(frees, [])
        self.assertEqual(core._aborted_kv_loads, {"inflight"})
        self.assertFalse(core._admits_inflight_kv_load())
        for rk in range(4):
            pend[rk].append({"req_id": "inflight", "generation": gen, "end_token": 1664, "rank": rk, "cancelled": True, "ok": False})
        out0 = _deliver(core, agg, workers)
        self.assertIsNone(out0.finished_recving)
        m_ack = lane.build_connector_meta(None)
        self.assertEqual(m_ack.failed_acks, ("inflight",))
        self.assertEqual(m_ack.done_acks, ())
        out = _deliver(core, agg, workers, meta=m_ack)
        self.assertEqual(out.finished_recving, {"inflight"})
        self.assertEqual(out.failed_recving, {"inflight"})
        self.assertIsNone(out.finished_sending)
        self.assertEqual(frees, ["inflight"])
        self.assertEqual(core.requests, {})
        self.assertEqual(core._aborted_kv_loads, set())
        self.assertEqual(core._kv_transfer_req_ids, set())
        self.assertTrue(core._admits_inflight_kv_load())

        # 4. Control: cancelled after failed_acks is already queued -> 1 free, 0 leak, limit=1 admits next!
        core, lane, agg, workers, frees, pend = _setup(["post-ack"])
        m0 = lane.build_connector_meta(None)
        gen = m0.dispatches[0].generation
        for rk in range(4):
            pend[rk].append({"req_id": "post-ack", "generation": gen, "end_token": 1664, "rank": rk, "ok": (rk != 0)})
        _deliver(core, agg, workers)
        core.finish_requests("post-ack", "abort")
        m_ack = lane.build_connector_meta(None)
        self.assertEqual(m_ack.failed_acks, ("post-ack",))
        out = _deliver(core, agg, workers, meta=m_ack)
        self.assertEqual(out.finished_recving, {"post-ack"})
        self.assertEqual(out.failed_recving, {"post-ack"})
        self.assertIsNone(out.finished_sending)
        self.assertEqual(frees, ["post-ack"])
        self.assertEqual(core.requests, {})
        self.assertEqual(core._aborted_kv_loads, set())
        self.assertEqual(core._kv_transfer_req_ids, set())
        self.assertEqual(agg._recv_remaining_count, {})
        self.assertEqual(agg._failed_recving_pending, set())
        self.assertTrue(core._admits_inflight_kv_load())

        # 5. Control: cancelled before done_acks is broadcast -> promoted to failed_acks (no host publish) -> 1 free, 0 leak!
        core, lane, agg, workers, frees, pend = _setup(["post-done-ack"])
        m0 = lane.build_connector_meta(None)
        gen = m0.dispatches[0].generation
        for rk in range(4):
            pend[rk].append({"req_id": "post-done-ack", "generation": gen, "end_token": 1664, "rank": rk, "ok": True})
        _deliver(core, agg, workers)
        core.finish_requests("post-done-ack", "abort")
        self.assertEqual(frees, [])
        self.assertEqual(core._aborted_kv_loads, {"post-done-ack"})
        m_ack = lane.build_connector_meta(None)
        self.assertEqual(m_ack.failed_acks, ("post-done-ack",))
        self.assertEqual(m_ack.done_acks, ())
        out = _deliver(core, agg, workers, meta=m_ack)
        self.assertEqual(out.finished_recving, {"post-done-ack"})
        self.assertEqual(out.failed_recving, {"post-done-ack"})
        self.assertEqual(frees, ["post-done-ack"])
        self.assertEqual(core.requests, {})
        self.assertEqual(core._aborted_kv_loads, set())
        self.assertEqual(lane._awaiting_done_ack, set())
        self.assertEqual(lane._awaiting_failed_ack, set())
        self.assertTrue(core._admits_inflight_kv_load())

    @unittest.skipUnless(UPSTREAM_VLLM.is_dir(), "vllm-upstream checkout not present")
    def test_multiconnector_hisparse_index0_sees_done_and_failed_acks_before_prefill_lane(self) -> None:
        """Real MultiConnector([Real HiSparseConnectorScheduler + Real HiSparseCoordinator, PrefillLane]) + real KVOutputAggregator(4) + real Scheduler."""
        import itertools
        import logging
        from flash_next.prefill_lane.connector import PrefillLaneConnector, PrefillLaneMetadata

        def _load_cls(rel_path: str, cls_name: str, methods: set[str], extra_scope: dict[str, Any] | None = None) -> type[Any]:
            src_path = UPSTREAM_VLLM / rel_path
            defn = next(n for n in ast.parse(src_path.read_text()).body if getattr(n, "name", None) == cls_name)
            defn.body = [n for n in defn.body if getattr(n, "name", None) in methods]
            defn.bases = []
            scope: dict[str, Any] = {
                "chain": itertools.chain,
                "KVConnectorOutput": SimpleNamespace,
                "logger": logging.getLogger(f"test_real_{cls_name}"),
                "RequestStatus": SimpleNamespace(
                    RUNNING="running",
                    WAITING="waiting_fg",
                    WAITING_FOR_FSM="waiting_fsm",
                    WAITING_FOR_STREAMING_REQ="waiting_stream",
                    WAITING_FOR_REMOTE_KVS="waiting_remote",
                    FINISHED_ERROR="finished_error",
                    FINISHED_ABORTED="finished_aborted",
                    is_finished=lambda st: st in ("finished_error", "finished_aborted"),
                ),
                "KV_FETCH_IN_PROGRESS": 0,
                "KV_FETCH_COMPLETED_WAITING": 1,
            }
            if extra_scope:
                scope.update(extra_scope)
            exec(compile("from __future__ import annotations\n" + ast.unparse(ast.Module(body=[defn], type_ignores=[])), str(src_path), "exec"), scope)
            return scope[cls_name]

        class _MultiWorkerMeta:
            def __init__(self, metadata: tuple[Any, ...]) -> None:
                self.metadata = metadata
            def aggregate(self, other: "_MultiWorkerMeta") -> "_MultiWorkerMeta":
                return _MultiWorkerMeta(tuple(
                    a if b is None else (b if a is None else a.aggregate(b))
                    for a, b in zip(self.metadata, other.metadata)
                ))

        RealAggregator = _load_cls("distributed/kv_transfer/kv_connector/utils.py", "KVOutputAggregator", {"__init__", "aggregate"})
        RealMultiConnector = _load_cls(
            "distributed/kv_transfer/kv_connector/v1/multi_connector.py",
            "MultiConnector",
            {"update_connector_output"},
            {"MultiKVConnectorWorkerMetadata": _MultiWorkerMeta},
        )
        RealHiSparseSched = _load_cls(
            "distributed/kv_transfer/kv_connector/v1/hisparse/connector.py",
            "HiSparseConnectorScheduler",
            {"__init__", "bind_coordinator", "update_connector_output"},
            {"HiSparseConnectorWorkerMetadata": SimpleNamespace},
        )
        RealHiSparseCoord = _load_cls(
            "v1/hisparse/coordinator.py",
            "HiSparseCoordinator",
            {
                "size_import", "record_pending_host_import", "update_import_reservation",
                "_set_import_reservation", "finish_host_import", "complete_host_import",
                "_publish_host_blocks_if_ready", "free",
            },
        )
        RealSched = _load_cls(
            "v1/core/sched/scheduler.py",
            "Scheduler",
            {"finish_requests", "_free_request", "_free_blocks", "_handle_failed_recving", "_update_from_kv_xfer_finished", "_admits_inflight_kv_load"},
        )

        def _make_stack(max_inflight_chunks: int = 3) -> tuple[Any, ...]:
            cfg = SimpleNamespace(
                parallel_config=SimpleNamespace(pipeline_parallel_size=2, world_size=4),
                kv_transfer_config=SimpleNamespace(kv_connector_extra_config={
                    "min_tokens": 1664, "chunk_tokens": 1664, "max_inflight_chunks": max_inflight_chunks,
                }),
            )
            lane = PrefillLaneConnector(cfg, KVConnectorRole.SCHEDULER)
            published: list[tuple[str, int]] = []
            promoted: list[tuple[str, int]] = []
            transfers: list[tuple[str, tuple[int, ...], bool]] = []
            finish_calls: list[tuple[str, bool, bool]] = []
            frees: list[str] = []

            coord = RealHiSparseCoord.__new__(RealHiSparseCoord)
            coord._resident_requests = set()
            coord._pending_imports = {}
            coord._sized_import = None
            coord._import_pages = {}
            coord._import_reservations = {}
            coord._num_reserved_import_pages = 0
            coord.request_states = {}
            coord.resident_managers = [SimpleNamespace(
                block_size=1664,
                get_residency_row=lambda rid: [],
                drop_resident_pages=lambda rid, dropped: None,
            )]
            coord.host_manager = SimpleNamespace(
                block_size=1664,
                kv_cache_group_id=0,
                req_to_blocks={},
                num_cached_block={},
                publish_blocks=lambda req, ntok, **kw: published.append((req.request_id, ntok)),
            )
            coord._get_request_state = lambda rid: coord.request_states.setdefault(
                rid, SimpleNamespace(valid_pages=set(), ready_prefix_pages=0, copies_recorded_blocks=0, pending_pages=set(), publication=None)
            )
            coord._adopt_pending_copies = lambda rid, st: None
            coord._promote_imported_pages = lambda rid, tail: (promoted.append((rid, tail)) or [tail])
            coord._plan_page_transfers = lambda rid, pages, **kw: transfers.append((rid, tuple(pages), bool(kw.get("restore"))))
            coord._record_copies = lambda rid, ntok: None
            orig_finish = coord.finish_host_import
            def _tracked_finish(request_id: str, *, failed: bool, restore: bool = True) -> None:
                finish_calls.append((request_id, failed, restore))
                return orig_finish(request_id, failed=failed, restore=restore)
            coord.finish_host_import = _tracked_finish

            hisparse = RealHiSparseSched(async_speculative=False)
            hisparse.bind_coordinator(coord)

            multi = RealMultiConnector.__new__(RealMultiConnector)
            multi._connectors = [hisparse, lane]
            multi.request_finished_all_groups = lambda req, blocks: (
                hisparse.requests.pop(req.request_id, None) and False,
                lane.request_finished_all_groups(req, blocks),
            )[1]
            multi.request_finished = lambda req, blocks: multi.request_finished_all_groups(req, (blocks,))

            agg = RealAggregator(4)
            pend: list[list[dict[str, Any]]] = [[] for _ in range(4)]
            workers = []
            for rk in range(4):
                wc = PrefillLaneConnector(cfg, KVConnectorRole.WORKER)
                wc.attach_worker_extension(SimpleNamespace(
                    poll_completed_chunks=lambda p=pend[rk]: [p.pop(0) for _ in range(len(p))],
                    submit_prefill_chunk=lambda c: None,
                    cancel_prefill=lambda r: None,
                    set_overlap_active=lambda a: None,
                ))
                workers.append(wc)

            class _Q(set):
                remove_requests = set.difference_update
                remove_request = set.discard
                append = set.add
                prepend_request = set.add

            core = RealSched.__new__(RealSched)
            core.connector = multi
            core.requests = {}
            core.running = []
            core.waiting = _Q()
            core.kv_holding_waiting = _Q()
            core.async_kv_waiting = _Q()
            core.deferred_waiting = _Q()
            core.finished_req_ids = set()
            core.finished_req_ids_dict = None
            core.aux_output_connector = None
            core.ec_connector = None
            core.dropped_streaming_updates = {}
            core._idle_step = None
            core.deferred_loads = {}
            core._pending_encoder_input_ids = {}
            core._inflight_prefills = set()
            core._kv_fetch_counts = {0: 0, 1: 0}
            core._unreserve_parked = lambda req: None
            core._connector_finished = lambda req: multi.request_finished_all_groups(req, ())
            core._free_request_blocks = lambda req: (frees.append(req.request_id), coord.free(req.request_id))
            core.finished_recving_kv_req_ids = set()
            core.failed_recving_kv_req_ids = set()
            core._aborted_kv_loads = set()
            core._kv_transfer_req_ids = set()
            core.recompute_kv_load_failures = False
            core.scheduler_config = SimpleNamespace(max_num_inflight_kv_loads=1)
            core.kv_cache_manager = SimpleNamespace(
                get_block_ids=lambda rid: [[1]],
                free=lambda req: (frees.append(req.request_id), coord.free(req.request_id)),
            )
            core.encoder_cache_manager = SimpleNamespace(free=lambda req: None)
            core.structured_output_manager = SimpleNamespace(clear_backend=lambda req: None)
            core.use_pp = True
            core._refresh_queued_workload = lambda req: None
            core._remove_from_waiting_queues = lambda req: (core.async_kv_waiting.discard(req), core.deferred_waiting.discard(req))
            core._on_request_finished = lambda req: None
            core._notify_kv_load_complete = lambda req: None
            core._set_kv_fetch_stage = lambda *args: None

            class _Req:
                def __init__(self, rid: str, prompt_len: int) -> None:
                    self.request_id = rid
                    self.status = "waiting_remote"
                    self.num_prompt_tokens = prompt_len
                    self.num_computed_tokens = 0
                    self.prompt_token_ids = list(range(prompt_len))
                    self.mm_features: list[Any] = []
                    self.prompt_embeds = None
                    self.stop_reason = None
                def is_finished(self) -> bool:
                    return self.status in ("finished_error", "finished_aborted")

            def _admit(rid: str, prompt_len: int = 3329) -> Any:
                req = _Req(rid, prompt_len)
                core.requests[rid] = req
                core.async_kv_waiting.add(req)
                core._kv_transfer_req_ids.add(rid)
                hisparse.requests[rid] = req
                n, _ = lane.get_num_new_matched_tokens(req, 0)
                lane.update_state_after_alloc(req, [[1, 2]], n)
                # Mirror HiSparse admission: size_import + record_pending_host_import + reservation + publication.
                num_pages = n // 1664
                coord.size_import(rid, num_pages)
                coord.record_pending_host_import(rid, n)
                coord.update_import_reservation(rid, 0)
                st = coord._get_request_state(rid)
                st.publication = SimpleNamespace(
                    request=req, num_computed_tokens=n, num_pages=num_pages,
                    retention_interval=None, replay_boundaries=(),
                )
                return req

            def _step(meta: PrefillLaneMetadata | None = None) -> Any:
                outputs = [SimpleNamespace(kv_connector_output=None) for _ in range(4)]
                for rk in range(4):
                    if meta is not None:
                        mc = PrefillLaneMetadata(
                            dispatches=meta.dispatches, cancellations=meta.cancellations,
                            done_acks=meta.done_acks, failed_acks=meta.failed_acks,
                            has_active_work=meta.has_active_work,
                        )
                        if rk >= 2:
                            mc._flash_applied = True  # PP1 early dispatch already applied
                        workers[rk].bind_connector_metadata(mc)
                        workers[rk].start_load_kv(None)
                        # Calling start_load_kv a second time with the same meta must be a no-op (_flash_acks_applied).
                        workers[rk].start_load_kv(None)
                    tr = workers[rk].get_transfer_results(set())
                    wm = workers[rk].build_connector_worker_meta()
                    outputs[rk].kv_connector_output = SimpleNamespace(
                        finished_sending=tr.finished_sending or None,
                        finished_recving=tr.finished_recving or None,
                        failed_recving=set(tr.failed_recving),
                        kv_connector_worker_meta=_MultiWorkerMeta(metadata=(None, wm)),
                        kv_connector_stats=None, kv_cache_events=None, invalid_block_ids=set(),
                        mrope_position_deltas=None, expected_finished_count=0,
                    )
                out = agg.aggregate(outputs).kv_connector_output
                if out.failed_recving:
                    err_ids = core._handle_failed_recving(out.failed_recving)
                    if err_ids:
                        core.finish_requests(err_ids, "finished_error")
                core._update_from_kv_xfer_finished(out)
                return out

            return core, lane, coord, agg, workers, pend, finish_calls, published, promoted, transfers, frees, _admit, _step

        # 1. Normal completion: finish_host_import called ONCE with failed=False, promotion + host publication preserved.
        core, lane, coord, agg, workers, pend, finish_calls, published, promoted, transfers, frees, admit, step = _make_stack()
        req_n = admit("r-norm")
        chunks = lane.build_connector_meta(None).dispatches
        for ch in chunks:
            for rk in range(4):
                pend[rk].append({"req_id": "r-norm", "generation": ch.generation, "end_token": ch.start_token + ch.num_tokens, "rank": rk, "ok": True})
        step()
        m_done = lane.build_connector_meta(None)
        self.assertEqual((m_done.done_acks, m_done.failed_acks), (("r-norm",), ()))
        step(m_done)
        # Subsequent empty step must NOT report r-norm again.
        step(lane.build_connector_meta(None))
        self.assertEqual(finish_calls, [("r-norm", False, True)])
        self.assertEqual(published, [("r-norm", 3328)])
        self.assertEqual(promoted, [("r-norm", 1)])
        self.assertEqual(transfers, [("r-norm", (1, 1), True)])
        self.assertEqual(coord.request_states["r-norm"].valid_pages, {0, 1})
        self.assertEqual(coord._pending_imports, {})
        self.assertEqual(core._aborted_kv_loads, set())
        core.finish_requests("r-norm", "finished_aborted")
        self.assertEqual(coord._import_reservations, {})

        # 2. Queued cancel (0 writes): finish_host_import called ONCE with failed=True, ZERO valid pages, ZERO host publication!
        core, lane, coord, agg, workers, pend, finish_calls, published, promoted, transfers, frees, admit, step = _make_stack()
        admit("r-qcan")
        st_q = coord.request_states["r-qcan"]
        core.finish_requests("r-qcan", "finished_aborted")
        m_q = lane.build_connector_meta(None)
        self.assertEqual((m_q.done_acks, m_q.failed_acks), ((), ("r-qcan",)))
        step(m_q)
        step(lane.build_connector_meta(None))
        self.assertEqual(finish_calls, [("r-qcan", True, False)])
        self.assertEqual(st_q.valid_pages, set())
        self.assertEqual(published, [])
        self.assertEqual(promoted, [])
        self.assertEqual(frees, ["r-qcan"])
        self.assertEqual(coord._pending_imports, {})
        self.assertEqual(coord._import_reservations, {})
        self.assertEqual(core._aborted_kv_loads, set())
        self.assertTrue(core._admits_inflight_kv_load())

        # 3. Between-chunks cancel (chunk 0 of 2 finished, cancelled before chunk 1 dispatches): failed=True, 0 valid pages, 0 publish!
        core, lane, coord, agg, workers, pend, finish_calls, published, promoted, transfers, frees, admit, step = _make_stack(max_inflight_chunks=1)
        admit("r-bcan", prompt_len=3329)
        st_b = coord.request_states["r-bcan"]
        ch0, = lane.build_connector_meta(None).dispatches
        self.assertFalse(ch0.is_final_chunk)
        for rk in range(4):
            pend[rk].append({"req_id": "r-bcan", "generation": ch0.generation, "end_token": 1664, "rank": rk, "ok": True})
        step()
        core.finish_requests("r-bcan", "finished_aborted")
        m_b = lane.build_connector_meta(None)
        self.assertEqual((m_b.done_acks, m_b.failed_acks), ((), ("r-bcan",)))
        step(m_b)
        step(lane.build_connector_meta(None))
        self.assertEqual(finish_calls, [("r-bcan", True, False)])
        self.assertEqual(st_b.valid_pages, set())
        self.assertEqual(published, [])
        self.assertEqual(frees, ["r-bcan"])
        self.assertEqual(coord._pending_imports, {})
        self.assertEqual(coord._import_reservations, {})
        self.assertEqual(core._aborted_kv_loads, set())
        self.assertTrue(core._admits_inflight_kv_load())

        # 4. In-flight cancel: drains all 4 ranks -> failed_acks -> finish_host_import ONCE with failed=True, 0 valid pages, 0 publish!
        core, lane, coord, agg, workers, pend, finish_calls, published, promoted, transfers, frees, admit, step = _make_stack()
        admit("r-ican", prompt_len=1665)
        st_i = coord.request_states["r-ican"]
        gen = lane.build_connector_meta(None).dispatches[0].generation
        core.finish_requests("r-ican", "finished_aborted")
        for rk in range(4):
            pend[rk].append({"req_id": "r-ican", "generation": gen, "end_token": 1664, "rank": rk, "cancelled": True, "ok": False})
        step()
        m_i = lane.build_connector_meta(None)
        self.assertEqual((m_i.done_acks, m_i.failed_acks), ((), ("r-ican",)))
        step(m_i)
        step(lane.build_connector_meta(None))
        self.assertEqual(finish_calls, [("r-ican", True, False)])
        self.assertEqual(st_i.valid_pages, set())
        self.assertEqual(published, [])
        self.assertEqual(frees, ["r-ican"])
        self.assertEqual(coord._pending_imports, {})
        self.assertEqual(coord._import_reservations, {})
        self.assertEqual(core._aborted_kv_loads, set())
        self.assertTrue(core._admits_inflight_kv_load())

        # 5. 1..4-rank failures: finish_host_import ONCE with failed=True, ZERO valid pages, ZERO publication, 1 free, clean pools!
        for n_bad in (1, 2, 3, 4):
            core, lane, coord, agg, workers, pend, finish_calls, published, promoted, transfers, frees, admit, step = _make_stack()
            rid = f"r-fail-{n_bad}"
            admit(rid, prompt_len=1665)
            st_f = coord.request_states[rid]
            gen = lane.build_connector_meta(None).dispatches[0].generation
            for rk in range(4):
                pend[rk].append({"req_id": rid, "generation": gen, "end_token": 1664, "rank": rk, "ok": (rk >= n_bad)})
            step()
            m_f = lane.build_connector_meta(None)
            self.assertEqual((m_f.done_acks, m_f.failed_acks), ((), (rid,)))
            step(m_f)
            step(lane.build_connector_meta(None))
            self.assertEqual(finish_calls, [(rid, True, False)])
            self.assertEqual(st_f.valid_pages, set())
            self.assertEqual(published, [])
            self.assertEqual(frees, [rid])
            self.assertEqual(coord._pending_imports, {})
            self.assertEqual(coord._import_reservations, {})
            self.assertEqual(core._aborted_kv_loads, set())
            self.assertTrue(core._admits_inflight_kv_load())


if __name__ == "__main__":
    unittest.main()
