"""PrefillLaneWorkerExtension: --worker-extension-cls for latest vLLM (b338d2085f+).

Runs bounded prefill chunks on a dedicated background thread and CUDA green-context
stream sharing the worker's model weights and KV cache, with isolated TP/PP transport
(NoOp at TP=1 or PP=1; dedicated PyNccl at TP>=2 / PP>=2), dynamic split decode graphs
via upstream ModelCudaGraphManager.capture, and automatic standalone/MultiConnector binding.
"""

from __future__ import annotations

import contextlib
import faulthandler
import inspect
import logging
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

logger = logging.getLogger(__name__)

from flash_next.prefill_lane.connector import (
    PrefillLaneMetadata,
    extract_prefill_lane_extra_config,
    register_worker_extension,
    unregister_worker_extension,
)
from flash_next.prefill_lane.gpu_comm import (
    build_gpu_stage_transport,
    build_gpu_tp_communicator,
    ensure_prefill_workspace_lane,
    reserve_prefill_workspace_lane,
)
from flash_next.prefill_lane.gpu_executor import GpuPrefillChunkExecutor
from flash_next.prefill_lane.green_ctx import GreenContextPair
from flash_next.prefill_lane.scheduler_state import ChunkDispatch, PrefillLaneDeadlineError
from flash_next.prefill_lane.split_graphs import SplitDecodeGraphRouter
from flash_next.prefill_lane.topology import (
    NoOpTpCommunicator,
    StageTransport,
    TopologySpec,
    TpCommunicator,
    build_stage_transport,
)


def _make_coalesced_uva_embedding_method(orig_qm: Any, uva_weight: Any) -> Any:
    """Wrap quant_method.embedding with a coalesced Triton row-copy over UVA pinned RAM.

    PyTorch's default F.embedding over a UVA host tensor issues uncoalesced PCIe loads
    (~6 ms/step at batch 24). A single Triton program per token reading int16 words with
    BLOCK = next_power_of_2(hidden_size) coalesces into full 128-byte PCIe bursts (~0.02 ms).
    """
    import torch
    from vllm.triton_utils import tl, triton

    @triton.jit
    def _uva_embed_rows_kernel(
        table_ptr,
        ids_ptr,
        out_ptr,
        row_width,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        idx = tl.load(ids_ptr + row).to(tl.int64)
        lanes = tl.arange(0, BLOCK)
        mask = lanes < row_width
        vals = tl.load(table_ptr + idx * row_width + lanes, mask=mask, other=0)
        tl.store(out_ptr + row * row_width + lanes, vals, mask=mask)

    table_i16 = uva_weight.view(torch.int16)
    row_width = int(table_i16.shape[1])
    block = triton.next_power_of_2(row_width)

    def _uva_embedding(layer: Any, input_: Any) -> Any:
        flat = input_.reshape(-1)
        out = torch.empty((*input_.shape, row_width), dtype=uva_weight.dtype, device=input_.device)
        if flat.numel() > 0:
            _uva_embed_rows_kernel[(flat.numel(),)](
                table_i16,
                flat,
                out.view(-1, row_width).view(torch.int16),
                row_width,
                BLOCK=block,
            )
        return out

    # Pre-compile for int64/int32 before capture_model() so CUDA graphs see a warmed kernel.
    if uva_weight.device.type == "cuda":
        for id_dtype in (torch.int64, torch.int32):
            dummy_ids = torch.zeros(1, dtype=id_dtype, device=uva_weight.device)
            _uva_embedding(None, dummy_ids)
        torch.cuda.synchronize(uva_weight.device)

    class _UvaEmbeddingMethod:
        def __init__(self, base: Any) -> None:
            self._base = base

        def embedding(self, layer: Any, input_: Any) -> Any:
            return _uva_embedding(layer, input_)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._base, name)

    return _UvaEmbeddingMethod(orig_qm)


def offload_embed_tokens_to_uva_host(
    runner: Any,
    uva_view_fn: Callable[[Any], Any] | None = None,
) -> int:
    """Move untied VocabParallelEmbedding tables to UVA pinned host RAM (~606 MiB/rank).

    Called in bind_kv_caches() BEFORE capture_model() so CUDA graphs capture the
    permanent UVA pointer directly. Never touches ParallelLMHead or tied weights.
    """
    import torch

    if uva_view_fn is None:
        from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor as uva_view_fn

    roots = [getattr(runner, "model", None)]
    for attr in ("drafter", "speculator"):
        draft = getattr(runner, attr, None)
        if draft is not None:
            m = getattr(draft, "model", None)
            if m is not None and m not in roots:
                roots.append(m)

    lm_head_ptrs: set[int] = set()
    for root in roots:
        if root is None:
            continue
        for mod in root.modules():
            if type(mod).__name__ == "ParallelLMHead":
                w = getattr(mod, "weight", None)
                if w is not None and hasattr(w, "data_ptr"):
                    lm_head_ptrs.add(int(w.data_ptr()))

    freed_bytes = 0
    for root in roots:
        if root is None:
            continue
        for mod in root.modules():
            if type(mod).__name__ != "VocabParallelEmbedding":
                continue
            if getattr(mod, "_flash_host_embed_cpu", None) is not None:
                continue
            w = getattr(mod, "weight", None)
            if w is None or getattr(getattr(w, "device", None), "type", "") != "cuda":
                continue
            if int(w.data_ptr()) in lm_head_ptrs:
                continue
            cpu_w = torch.empty(w.shape, dtype=w.dtype, device="cpu", pin_memory=True)
            cpu_w.copy_(w.data)
            uva_w = uva_view_fn(cpu_w)
            mod._flash_host_embed_cpu = cpu_w
            mod.weight = torch.nn.Parameter(uva_w, requires_grad=False)
            qm = getattr(mod, "quant_method", None)
            if qm is not None and getattr(uva_w, "device", None) is not None and uva_w.device.type == "cuda":
                mod.quant_method = _make_coalesced_uva_embedding_method(qm, uva_w)
            freed_bytes += int(w.numel() * w.element_size())
            del w
    if freed_bytes > 0 and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return freed_bytes


class PrefillLaneJitForbiddenError(RuntimeError):
    """Raised when the background prefill-lane thread attempts Triton cuModuleLoadData during decode."""


def disable_cooperative_topk_triton(
    topk_mod: Any | None = None,
    sampler_ops_mod: Any | None = None,
    runner: Any | None = None,
) -> bool:
    """Disable cooperative / cross-CTA top-k/top-p GPU samplers during green-context overlap.

    Both topk_topp_triton._filter_kernel (launch_cooperative_grid=True across all SMs) and
    FlashInfer's multi-CTA top-k/top-p kernel (cross-CTA software barrier) deadlock when the
    prefill green context holds SMs concurrently on PP last stage (temperature > 0).
    Disabling both routes cleanly to vLLM's built-in non-cooperative PyTorch fallback.
    """
    changed = False
    if topk_mod is None:
        try:
            from vllm.v1.sample.ops import topk_topp_triton as topk_mod
        except ImportError:
            topk_mod = None
    if topk_mod is not None and not getattr(topk_mod, "_flash_coop_disabled", False):
        topk_mod.is_supported = lambda _vocab_size: False
        if hasattr(topk_mod, "_supported_device"):
            topk_mod._supported_device = lambda: False
        topk_mod._flash_coop_disabled = True
        changed = True
    if sampler_ops_mod is None:
        try:
            from vllm.v1.sample.ops import topk_topp_sampler as sampler_ops_mod
        except ImportError:
            sampler_ops_mod = None
    if sampler_ops_mod is not None and not getattr(sampler_ops_mod, "_flash_fi_sampler_disabled", False):
        sampler_ops_mod.flashinfer_sampler_supported = lambda: False
        sampler_ops_mod._flash_fi_sampler_disabled = True
        changed = True
    try:
        from vllm.v1.worker.gpu.sample import sampler as gpu_sampler_mod
        if not getattr(gpu_sampler_mod, "_flash_fi_sampler_disabled", False):
            gpu_sampler_mod.flashinfer_sampler_supported = lambda: False
            gpu_sampler_mod._flash_fi_sampler_disabled = True
            changed = True
    except ImportError:
        pass
    sampler = getattr(runner, "sampler", None) if runner is not None else None
    if sampler is not None and getattr(sampler, "use_flashinfer", False):
        sampler.use_flashinfer = False
        changed = True
    return changed


def install_persistent_topk_launch_lock(qsa_indexer_mod: Any | None = None) -> bool:
    """Serialize host-side persistent_topk launches across foreground and prefill-lane threads.

    Upstream csrc/attention/dsa/topk/topk.cu:236-241 calls cudaFuncSetAttribute(kernel,
    cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size) with a per-call smem_size
    (35/48/99 KiB depending on num_rows and stride) immediately before kernel<<<..., smem_size>>>.
    Without a host lock, a concurrent call with a smaller smem_size lowers the process-global
    attribute between another thread's set and launch, raising cudaErrorInvalidValue (topk.cu:255).
    """
    if qsa_indexer_mod is None:
        try:
            from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as qsa_indexer_mod
        except ImportError:
            return False
    if getattr(qsa_indexer_mod, "_flash_topk_lock_installed", False):
        return False
    orig_topk = getattr(qsa_indexer_mod, "_topk", None)
    if not callable(orig_topk):
        return False
    use_gvr2 = getattr(qsa_indexer_mod, "use_gvr2_topk", None)
    platform = getattr(qsa_indexer_mod, "current_platform", None)
    has_cap90 = getattr(platform, "has_device_capability", None)
    if (callable(use_gvr2) and use_gvr2("auto", 512, 4096)) or (callable(has_cap90) and has_cap90(90)):
        logger.warning(
            "[FLASH_TOPK_LOCK_NON_SM86] persistent_topk launch lock installed on hardware where "
            "gvr2/cooperative topk may be reachable; verify no Triton JIT runs under _locked_topk"
        )
    launch_lock = threading.Lock()

    def _locked_topk(*args: Any, **kwargs: Any) -> Any:
        with launch_lock:
            return orig_topk(*args, **kwargs)

    qsa_indexer_mod._topk = _locked_topk
    qsa_indexer_mod._flash_topk_lock_installed = True
    return True


def install_triton_jit_prefill_drain_guard(
    drain_fn: Callable[..., None],
    compiler_mod: Any | None = None,
    on_load_fn: Callable[[str, str, str, str], None] | None = None,
) -> bool:
    """Coordinate Triton CUDA module loads between foreground decode and prefill-lane threads.

    In CUDA, cuModuleLoadData (called by CompiledKernel._init_handles on the first
    launch of a new Triton specialization) synchronizes the GPU context, which can
    deadlock if another stream currently holds an unmatched NCCL collective or mirror.
    When on_load_fn is provided, every first-time handle load is reported with
    (thread_name, kernel_name, kernel_hash, spec_meta) so post-READY loads can be audited.
    """
    if compiler_mod is None:
        try:
            import triton.compiler.compiler as compiler_mod
        except ImportError:
            return False
    ck_cls = getattr(compiler_mod, "CompiledKernel", None)
    if ck_cls is None or getattr(ck_cls, "_flash_jit_drain_installed", False):
        return False
    orig_init_handles = ck_cls._init_handles
    accepts_name = len(inspect.signature(drain_fn).parameters) >= 1

    def _guarded_init_handles(self: Any) -> Any:
        if not getattr(self, "_flash_handles_loaded", False):
            kname = str(getattr(self, "name", "") or "unknown")
            khash = str(getattr(self, "hash", "") or "")
            kmeta = str(getattr(self, "metadata", "") or "")
            if on_load_fn is not None:
                on_load_fn(threading.current_thread().name, kname, khash, kmeta)
            guard = drain_fn(kname) if accepts_name else drain_fn()
            if hasattr(guard, "__enter__") and hasattr(guard, "__exit__"):
                with guard:
                    res = orig_init_handles(self)
            else:
                res = orig_init_handles(self)
            self._flash_handles_loaded = True
            return res
        return orig_init_handles(self)

    ck_cls._init_handles = _guarded_init_handles
    ck_cls._flash_jit_drain_installed = True
    return True


def build_warmup_chunks(
    kv_cache_config: Any,
    max_chunk_tokens: int,
    default_block_size: int = 16,
    max_model_len: int | None = None,
    block_sizes: Any | None = None,
    max_blocks_per_group: Any | None = None,
) -> tuple[ChunkDispatch, ...]:
    """Build synthetic null-block chunks covering tail, non-16-aligned, full, and sparse-depth shapes."""
    kv_groups = getattr(kv_cache_config, "kv_cache_groups", None) or ()
    full_n = max(1, int(max_chunk_tokens))
    specs: list[tuple[int, int]] = []

    def _add(start_tok: int, n_toks: int) -> None:
        n = min(n_toks, full_n)
        if n <= 0:
            return
        if max_model_len is not None and start_tok + n > max_model_len:
            return
        pair = (start_tok, n)
        if pair not in specs:
            specs.append(pair)

    # Cover all Triton divisibility classes (==1, !%16, %16) at first and continuation depths,
    # and BOTH !%16 and %16 sizes in EVERY QSA _select_config split-K regime (for num_kv_heads
    # in {1, 2}) at sparse depth (start=full_n*4 >= device_buffer_size) so bisected chunks above
    # _SPARSE_PREFILL_MAX_TOKENS (32,768) never trigger post-warmup cuModuleLoadData.
    half_n = full_n // 2 if (full_n >= 2048 and full_n % 2 == 0) else 0
    for start_tok in (0, full_n):
        for n_toks in (1, 2, 17, 64, half_n, full_n):
            _add(start_tok, n_toks)
    for n_toks in (1, 2, 16, 17, 26, 32, 52, 64, 104, 128, 300, 416, 833, half_n, full_n):
        _add(full_n * 4, n_toks)

    chunks: list[ChunkDispatch] = []
    for idx, (start_tok, n_toks) in enumerate(specs):
        end_pos = start_tok + n_toks
        groups_blocks: list[tuple[int, ...]] = []
        for g_idx, grp in enumerate(kv_groups):
            if block_sizes is not None and g_idx < len(block_sizes) and block_sizes[g_idx]:
                g_bs = max(1, int(block_sizes[g_idx]))
            else:
                spec_bs = getattr(getattr(grp, "kv_cache_spec", None), "block_size", 0)
                g_bs = max(1, int(getattr(grp, "block_size", 0) or spec_bs or default_block_size))
            n_blks = max(1, (end_pos + g_bs - 1) // g_bs)
            if max_blocks_per_group is not None and g_idx < len(max_blocks_per_group):
                cap = int(max_blocks_per_group[g_idx] or 0)
                if cap > 0:
                    n_blks = min(n_blks, cap)
            groups_blocks.append((0,) * n_blks)
        block_ids_by_group = tuple(groups_blocks)
        block_ids = block_ids_by_group[0] if block_ids_by_group else (0,)
        chunks.append(
            ChunkDispatch(
                req_id=f"__flash_warmup_{idx}__",
                generation=0,
                start_token=start_tok,
                num_tokens=n_toks,
                block_ids=block_ids,
                is_final_chunk=True,
                token_ids=(1,) * n_toks,
                block_ids_by_group=block_ids_by_group,
                ple_prefix_tokens=(1,) * 16 if start_tok > 0 else (),
            )
        )
    return tuple(chunks)


def find_prefill_lane_connector(root_connector: Any) -> Any | None:
    """Locate PrefillLaneConnector standalone or nested inside MultiConnector."""
    if root_connector is None:
        return None
    if type(root_connector).__name__ == "PrefillLaneConnector":
        return root_connector
    for attr in ("sub_connectors", "_connectors"):
        children = getattr(root_connector, attr, None)
        if callable(children):
            children = children()
        if children:
            for child in children:
                hit = find_prefill_lane_connector(child)
                if hit is not None:
                    return hit
    return None


@dataclass
class _LaneRuntime:
    topology: TopologySpec
    tp_comm: TpCommunicator
    stage_transport: StageTransport
    green_pair: GreenContextPair | None
    graph_router: SplitDecodeGraphRouter | None
    kv_caches: dict[str, Any]
    capture_sizes: tuple[int, ...]
    max_chunk_tokens: int = 4096
    max_num_batched_tokens: int = 1024
    workspace_lane: int = 0
    auto_capture_split_graphs: bool = True
    split_graphs_captured: bool = False
    auto_warmup_lane: bool = True
    lane_warmed_up: bool = False
    chunk_deadline_s: float = 60.0
    overlap_active: bool = False
    chunk_fn: Callable[[ChunkDispatch, TopologySpec, StageTransport, TpCommunicator], bool] | None = None


class PrefillLaneWorkerExtension:
    """Mixed into vLLM GPUWorker via --worker-extension-cls (zero gpu_worker.py patches)."""

    def init_worker_extension(self) -> None:
        vllm_config = getattr(self, "vllm_config", None)
        device = getattr(self, "device", None)
        is_cuda = device is not None and getattr(device, "type", "") == "cuda"
        local_rank = int(getattr(self, "local_rank", 0))
        extra = extract_prefill_lane_extra_config(vllm_config)

        green_pair: GreenContextPair | None = None
        prefill_stream: Any = None
        decode_stream: Any = None
        device_sms = 0
        compute_cap = (0, 0)
        green_lib = extra.get("green_lib")
        if green_lib and is_cuda:
            import torch

            green_pair = GreenContextPair.create(
                green_lib,
                local_rank,
                float(extra.get("decode_sm_fraction", 0.50)),
                decode_overlap_sms=int(extra.get("decode_overlap_sms", 0)),
            )
            device_sms = green_pair.split.total_sms
            compute_cap = green_pair.split.compute_capability
            prefill_stream = torch.cuda.ExternalStream(green_pair.split.prefill_stream_ptr, device=device)
            decode_stream = torch.cuda.ExternalStream(green_pair.split.decode_stream_ptr, device=device)
        elif is_cuda:
            import torch

            prefill_stream = torch.cuda.Stream(device=device)

        topology = TopologySpec.from_vllm(
            vllm_config,
            tp_rank=getattr(self, "_test_tp_rank", None),
            pp_rank=getattr(self, "_test_pp_rank", None),
            device_sms=device_sms,
            compute_capability=compute_cap,
        )

        workspace_lane = 0
        if is_cuda:
            workspace_lane = ensure_prefill_workspace_lane()
            tp_comm = build_gpu_tp_communicator(topology, device=device, stream=prefill_stream)
            stage_transport = build_gpu_stage_transport(topology, device=device, stream=prefill_stream)
        else:
            tp_comm = NoOpTpCommunicator()
            stage_transport = build_stage_transport(topology)

        comp = getattr(vllm_config, "compilation_config", None) if vllm_config else None
        raw_sizes = getattr(comp, "cudagraph_capture_sizes", None) or ()
        capture_sizes = tuple(int(x) for x in raw_sizes)
        sched_cfg = getattr(vllm_config, "scheduler_config", None) if vllm_config else None
        max_batched = int(getattr(sched_cfg, "max_num_batched_tokens", 1024) or 1024)
        max_chunk = int(extra.get("chunk_tokens", 4096))

        runner = getattr(self, "model_runner", None)
        graph_router: SplitDecodeGraphRouter | None = None
        chunk_fn = getattr(self, "_test_chunk_fn", None)
        if runner is not None:
            graph_router = SplitDecodeGraphRouter(runner, decode_stream=decode_stream)
            graph_router.install()
            if chunk_fn is None and is_cuda:
                gpu_exec = GpuPrefillChunkExecutor(
                    runner=runner,
                    topology=topology,
                    max_chunk_tokens=max_chunk,
                    prefill_stream=prefill_stream,
                    workspace_lane=workspace_lane,
                )
                chunk_fn = gpu_exec.execute_chunk

        self._prefill_lane = _LaneRuntime(
            topology=topology,
            tp_comm=tp_comm,
            stage_transport=stage_transport,
            green_pair=green_pair,
            graph_router=graph_router,
            kv_caches={},
            capture_sizes=capture_sizes,
            max_chunk_tokens=max_chunk,
            max_num_batched_tokens=max_batched,
            workspace_lane=workspace_lane,
            auto_capture_split_graphs=bool(extra.get("auto_capture_split_graphs", True)),
            auto_warmup_lane=bool(extra.get("auto_warmup_lane", True)),
            chunk_deadline_s=float(extra.get("chunk_deadline_s", 60.0)),
            chunk_fn=chunk_fn,
        )
        self._pl_local_rank = local_rank
        self._main_step_active = False
        self._pl_clock: Callable[[], float] = getattr(self, "_test_clock", None) or time.monotonic
        self._pl_chunk_started_at: float | None = None
        self._pl_active_chunk_desc: str = ""
        self._pl_fault_reason: str | None = None
        self._post_warmup_jit_loads: list[dict[str, str]] = []
        self._pl_watchdog_stop = threading.Event()
        self._on_lane_deadline: Callable[[str], None] = (
            getattr(self, "_test_on_lane_deadline", None) or self._default_on_lane_deadline
        )
        self._pl_work_q: queue.Queue[ChunkDispatch | None] = queue.Queue(maxsize=64)
        self._pl_done_lock = threading.Lock()
        self._pl_completed: list[dict[str, Any]] = []
        self._pl_cancelled: set[str] = set()
        self._pl_failed: set[str] = set()
        self._pl_inflight: dict[str, int] = {}
        self._pl_inflight_total = 0
        self._pl_idle_event = threading.Event()
        self._pl_idle_event.set()
        self._pl_jit_resume = threading.Event()
        self._pl_jit_resume.set()
        self._pl_chunk_idle = threading.Event()
        self._pl_chunk_idle.set()
        self._pl_thread = threading.Thread(
            target=self._prefill_lane_loop,
            name=f"flash-prefill-lane-r{topology.global_rank}",
            daemon=True,
        )
        self._pl_thread.start()
        self._pl_watchdog_thread: threading.Thread | None = None
        if self._prefill_lane.chunk_deadline_s > 0:
            self._pl_watchdog_thread = threading.Thread(
                target=self._prefill_watchdog_loop,
                name=f"flash-prefill-watchdog-r{topology.global_rank}",
                daemon=True,
            )
            self._pl_watchdog_thread.start()
        if is_cuda:
            disable_cooperative_topk_triton(runner=getattr(self, "model_runner", None))
            install_persistent_topk_launch_lock()
            install_triton_jit_prefill_drain_guard(
                self._drain_prefill_for_jit,
                on_load_fn=self._record_triton_kernel_load,
            )
        self._install_early_dispatch_hook()
        register_worker_extension(local_rank, self)
        self._try_attach_connector()

    def _install_early_dispatch_hook(self) -> None:
        """Apply PrefillLaneMetadata before PP recv() in Worker.execute_model().

        On PP > 1, downstream stages block in _pp_transport.recv() before reaching
        model_runner.execute_model() -> start_load_kv(). Submitting prefill chunks
        at execute_model() entry delivers dispatches to all PP ranks simultaneously,
        preventing a 3-way deadlock if PP0 triggers a Triton cuModuleLoadData while
        PP0's prefill_lane is waiting on PP1 to receive a chunk.
        """
        orig_exec = getattr(self, "execute_model", None)
        if not callable(orig_exec) or getattr(orig_exec, "_flash_early_dispatch", False):
            return

        def _wrapped_execute_model(scheduler_output: Any, *args: Any, **kwargs: Any) -> Any:
            if self._pl_fault_reason is not None:
                raise PrefillLaneDeadlineError(self._pl_fault_reason)
            self._apply_early_prefill_metadata(getattr(scheduler_output, "kv_connector_metadata", None))
            self._main_step_active = True
            try:
                return orig_exec(scheduler_output, *args, **kwargs)
            finally:
                self._main_step_active = False

        _wrapped_execute_model._flash_early_dispatch = True  # type: ignore[attr-defined]
        self.execute_model = _wrapped_execute_model  # type: ignore[method-assign]

    def _apply_early_prefill_metadata(self, meta_root: Any) -> None:
        pl_meta: PrefillLaneMetadata | None = None
        if isinstance(meta_root, PrefillLaneMetadata):
            pl_meta = meta_root
        else:
            children = getattr(meta_root, "metadata", None)
            if isinstance(children, (list, tuple)):
                for child in children:
                    if isinstance(child, PrefillLaneMetadata):
                        pl_meta = child
                        break
        if pl_meta is None or getattr(pl_meta, "_flash_applied", False):
            return
        pl_meta._flash_applied = True
        for req_id in pl_meta.cancellations:
            self.cancel_prefill(req_id)
        for chunk in pl_meta.dispatches:
            self.submit_prefill_chunk(chunk)
        self.set_overlap_active(pl_meta.has_active_work)

    def _try_attach_connector(self) -> bool:
        """Bind to PrefillLaneConnector (standalone or inside MultiConnector) if ready."""
        try:
            from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group

            if not has_kv_transfer_group():
                return False
            conn = find_prefill_lane_connector(get_kv_transfer_group())
            if conn is not None:
                conn.attach_worker_extension(self)
                return True
        except ImportError:
            pass
        return False

    def bind_kv_caches(self, kv_caches: dict[str, Any]) -> None:
        self._prefill_lane.kv_caches = kv_caches
        # Offload embed_tokens to UVA pinned host RAM BEFORE capture_model() so
        # full + split CUDA graphs capture the permanent UVA pointer directly.
        if (
            os.environ.get("FLASH_HOST_EMBED", "0") not in ("", "0")
            and getattr(getattr(self, "device", None), "type", "") == "cuda"
        ):
            runner = getattr(self, "model_runner", None)
            if runner is not None:
                freed = offload_embed_tokens_to_uva_host(runner)
                if freed > 0:
                    rt = self._prefill_lane
                    print(
                        f"[FLASH_HOST_EMBED] pp={rt.topology.pp_rank} tp={rt.topology.tp_rank} "
                        f"freed={freed/1048576:.1f}M",
                        file=sys.stderr,
                        flush=True,
                    )
        if self._prefill_lane.graph_router is not None:
            self._prefill_lane.graph_router.install()

    def on_kv_cache_ready(self) -> None:
        """Called via KVConnector.on_kv_cache_ready() once cudagraph_manager exists."""
        if self._prefill_lane.graph_router is not None:
            self._prefill_lane.graph_router.install()

    def on_capture_complete(self) -> None:
        """Called via KVConnector.reset_capture_state() right before lock_workspace()."""
        rt = self._prefill_lane
        runner = getattr(self, "model_runner", None)
        cg_mgr = getattr(runner, "cudagraph_manager", None) if runner is not None else None
        # Skip throwaway profile_only capture runs (upstream sets _max_full_descs_to_capture).
        if getattr(cg_mgr, "_max_full_descs_to_capture", None) is not None:
            return
        if rt.chunk_fn is not None and hasattr(rt.chunk_fn, "__self__"):
            owner = rt.chunk_fn.__self__
            if hasattr(owner, "prepare_isolation"):
                owner.prepare_isolation()
        if rt.workspace_lane > 0:
            reserve_prefill_workspace_lane(
                rt.workspace_lane,
                max_chunk_tokens=rt.max_chunk_tokens,
                max_num_batched_tokens=rt.max_num_batched_tokens,
            )
        if rt.graph_router is not None:
            rt.graph_router.install()
            if rt.auto_capture_split_graphs and not rt.split_graphs_captured and rt.green_pair is not None:
                rt.split_graphs_captured = rt.graph_router.capture_split_bank() > 0
                if rt.split_graphs_captured:
                    self._reset_sibling_hisparse_capture_state()
        if rt.auto_warmup_lane and not rt.lane_warmed_up:
            self._warmup_prefill_lane()
        if getattr(getattr(self, "device", None), "type", "") == "cuda":
            import torch

            torch.cuda.empty_cache()
            free_b, _total_b = torch.cuda.mem_get_info(self.device)
            print(
                f"[FLASH_VRAM] post_capture pp={rt.topology.pp_rank} tp={rt.topology.tp_rank} "
                f"alloc={torch.cuda.memory_allocated(self.device)/1048576:.1f}M "
                f"res={torch.cuda.memory_reserved(self.device)/1048576:.1f}M "
                f"free={free_b/1048576:.1f}M split_graphs={rt.split_graphs_captured}",
                file=sys.stderr,
                flush=True,
            )

    def _reset_sibling_hisparse_capture_state(self) -> None:
        """Clear dummy hot-cache entries dirtied by split-bank capture when HiSparse is active."""
        try:
            from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group

            if not has_kv_transfer_group():
                return
            root = get_kv_transfer_group()
            for child in getattr(root, "sub_connectors", getattr(root, "_connectors", ())):
                if type(child).__name__ == "HiSparseConnector" and hasattr(child, "reset_capture_state"):
                    child.reset_capture_state()
        except Exception:
            pass

    def flash_prefill_lane_capture_split_graphs(self) -> int:
        """Explicit collective_rpc trigger to capture split decode graphs."""
        rt = self._prefill_lane
        if rt.graph_router is None:
            return 0
        rt.graph_router.install()
        count = rt.graph_router.capture_split_bank()
        rt.split_graphs_captured = count > 0
        return count

    def set_overlap_active(self, active: bool) -> None:
        self._prefill_lane.overlap_active = bool(active)
        if self._prefill_lane.graph_router is not None:
            if not self._prefill_lane.graph_router.installed:
                self._prefill_lane.graph_router.install()
            self._prefill_lane.graph_router.set_overlap_active(active)

    def _default_on_lane_deadline(self, reason: str) -> None:
        """Fail the wedged worker process loudly so EngineCore turns /health red immediately."""
        print(f"FATAL PREFILL_LANE_WATCHDOG: {reason}", file=sys.stderr, flush=True)
        try:
            faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
        except Exception:
            pass
        os._exit(86)

    def _prefill_watchdog_loop(self) -> None:
        limit = float(self._prefill_lane.chunk_deadline_s)
        poll_s = min(2.0, max(0.02, limit / 4.0))
        while not self._pl_watchdog_stop.wait(timeout=poll_s):
            reason: str | None = None
            with self._pl_done_lock:
                started = self._pl_chunk_started_at
                desc = self._pl_active_chunk_desc
                inflight = self._pl_inflight_total
            if started is not None:
                elapsed = self._pl_clock() - started
                if elapsed >= limit:
                    reason = (
                        f"worker pp={self._prefill_lane.topology.pp_rank} tp={self._prefill_lane.topology.tp_rank} "
                        f"prefill-lane chunk hung ({elapsed:.2f}s >= {limit:.2f}s): {desc}"
                    )
            elif inflight > 0 and not self._pl_thread.is_alive():
                reason = (
                    f"worker pp={self._prefill_lane.topology.pp_rank} tp={self._prefill_lane.topology.tp_rank} "
                    f"prefill-lane thread died with {inflight} inflight chunks"
                )
            if reason is not None:
                self._pl_fault_reason = reason
                logger.critical("FATAL %s", reason)
                self._on_lane_deadline(reason)
                return

    def submit_prefill_chunk(self, chunk: ChunkDispatch) -> None:
        if self._pl_fault_reason is not None:
            raise PrefillLaneDeadlineError(self._pl_fault_reason)
        with self._pl_done_lock:
            self._pl_inflight[chunk.req_id] = self._pl_inflight.get(chunk.req_id, 0) + 1
            self._pl_inflight_total += 1
            self._pl_idle_event.clear()
        self._pl_work_q.put(chunk)

    def _warmup_prefill_lane(self) -> int:
        """Pre-compile prefill-lane Triton kernels on null blocks before serving begins."""
        rt = self._prefill_lane
        runner = getattr(self, "model_runner", None)
        kv_cfg = getattr(runner, "kv_cache_config", None) if runner is not None else None
        if rt.chunk_fn is None or kv_cfg is None:
            return 0
        cache_cfg = getattr(getattr(runner, "vllm_config", None), "cache_config", None)
        model_cfg = getattr(getattr(runner, "vllm_config", None), "model_config", None)
        default_bs = int(getattr(cache_cfg, "block_size", 16) or 16)
        max_model_len = getattr(model_cfg, "max_model_len", None)
        bt_mgr = getattr(runner, "block_tables", None)
        bt_sizes = getattr(bt_mgr, "block_sizes", None)
        bt_refs = getattr(bt_mgr, "input_block_tables", None)
        max_blocks = (
            tuple(
                int(t.shape[1]) if (t is not None and getattr(t, "ndim", 0) >= 2) else 0
                for t in bt_refs
            )
            if bt_refs is not None
            else None
        )
        chunks = build_warmup_chunks(
            kv_cfg,
            rt.max_chunk_tokens,
            default_block_size=default_bs,
            max_model_len=int(max_model_len) if max_model_len else None,
            block_sizes=bt_sizes,
            max_blocks_per_group=max_blocks,
        )
        ran = 0
        for chunk in chunks:
            rt.chunk_fn(chunk, rt.topology, rt.stage_transport, rt.tp_comm)
            ran += 1
        compact_profiles = self._warmup_hisparse_compact_bt_kernels(runner)
        rt.lane_warmed_up = True
        self._reset_sibling_hisparse_capture_state()
        print(
            f"[FLASH_PREFILL_WARMUP] pp={rt.topology.pp_rank} tp={rt.topology.tp_rank} "
            f"chunks={ran} compact_qsa_profiles={compact_profiles} "
            f"group_bs={list(bt_sizes) if bt_sizes else None} group_max_cols={max_blocks}",
            file=sys.stderr,
            flush=True,
        )
        return ran

    def _warmup_hisparse_compact_bt_kernels(self, runner: Any) -> int:
        """Warm every reachable QSA split-K/merge profile for ple_private's compact_bt."""
        try:
            import vllm.models.qwen4_exp.nvidia.ops.qsa as ops_qsa
            import vllm.models.qwen4_exp.nvidia.qsa as qsa_mod
            import vllm.models.qwen4_exp.nvidia.qsa_indexer as idx_mod
        except Exception:
            return 0
        warmup_fn = getattr(ops_qsa, "warmup_qsa_sparse_paged_attention", None)
        model = getattr(runner, "model", None)
        if warmup_fn is None or model is None:
            return 0
        indexer = None
        owners: list[Any] = []
        for mod in model.modules():
            if indexer is None and isinstance(mod, idx_mod.QSAIndexer):
                indexer = mod
            elif isinstance(mod, qsa_mod.Qwen4ExpQSAAttention) and getattr(mod, "index_group", None) is not None:
                owners.append(mod)
        if indexer is None or not owners:
            return 0
        rt = self._prefill_lane
        exec_owner = getattr(rt.chunk_fn, "__self__", None)
        iso = getattr(exec_owner, "_model_isolation", None) if exec_owner is not None else None
        prefill_groups = getattr(iso, "hisparse_groups", None) if iso is not None else None
        bt_mgr = getattr(runner, "block_tables", None)
        kv_cfg = getattr(runner, "kv_cache_config", None)
        if not prefill_groups or bt_mgr is None or kv_cfg is None:
            return 0
        bt_refs = getattr(bt_mgr, "input_block_tables", ())
        bt_sizes = getattr(bt_mgr, "block_sizes", ())
        cr = int(indexer.compress_ratio)
        warmed = 0
        seen_keys: set[tuple[int, int, bool]] = set()
        for owner in owners:
            bt_cols = 0
            block_size = 0
            for g_idx, grp in enumerate(getattr(kv_cfg, "kv_cache_groups", ())):
                if owner.layer_name in getattr(grp, "layer_names", ()):
                    if g_idx < len(bt_refs) and getattr(bt_refs[g_idx], "ndim", 0) >= 2:
                        bt_cols = int(bt_refs[g_idx].shape[1])
                    if g_idx < len(bt_sizes):
                        block_size = int(bt_sizes[g_idx])
                    break
            if bt_cols <= 0 or block_size <= 0:
                continue
            max_comp_blocks = (bt_cols * block_size + cr - 1) // cr
            for pg in prefill_groups.values():
                scratch = getattr(pg, "_sparse_scratch", None)
                if scratch is None:
                    continue
                key = (max_comp_blocks, int(scratch.max_blocks), bool(getattr(owner.impl, "is_nvfp4", False)))
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                compact_bt = scratch.get_compact_bt(max_comp_blocks, scratch.staged_buf.device)
                kv_view = owner.impl.kv_view(scratch.staged_buf)
                profiles = warmup_fn(
                    kv_view,
                    compact_bt,
                    num_query_heads=owner.num_heads,
                    block_topk=indexer.block_topk,
                    compress_ratio=cr,
                    physical_indices=False,
                )
                warmed += len(profiles) if profiles is not None else 1
        # Triton .warmup() populates JITFunction.cache without calling _init_handles()
        # (cuModuleLoadData); eagerly load every cached handle while all ranks are idle.
        for kattr in ("_qsa_sparse_paged_gqa_splitk_kernel", "_qsa_merge_splitk_kernel"):
            jit_fn = getattr(ops_qsa, kattr, None)
            cache = getattr(jit_fn, "cache", None)
            if isinstance(cache, dict):
                for dev_cache in cache.values():
                    if isinstance(dev_cache, dict):
                        for ck in dev_cache.values():
                            init_fn = getattr(ck, "_init_handles", None)
                            if callable(init_fn):
                                init_fn()
        return warmed

    def _record_triton_kernel_load(self, thread_name: str, kernel_name: str, kernel_hash: str, spec_meta: str) -> None:
        """Audit every Triton cuModuleLoadData on any thread after startup warmup completes."""
        rt = self._prefill_lane
        if not rt.lane_warmed_up:
            return
        rec = {
            "thread": thread_name,
            "kernel": kernel_name,
            "hash": kernel_hash,
            "meta": spec_meta[:240],
        }
        with self._pl_done_lock:
            self._post_warmup_jit_loads.append(rec)
        print(
            f"[FLASH_POST_WARMUP_JIT] pp={rt.topology.pp_rank} tp={rt.topology.tp_rank} "
            f"thread={thread_name} kernel={kernel_name} hash={kernel_hash} meta={rec['meta']}",
            file=sys.stderr,
            flush=True,
        )

    def _drain_prefill_for_jit(self, kernel_name: str = "") -> Any:
        """Pause prefill lane across foreground cuModuleLoadData; tripwire on _pl_thread.

        Pausing at the chunk boundary waits only for the single active chunk (~150 ms)
        instead of draining an entire queued prompt, and holds _pl_thread paused across
        orig_init_handles() so a queued next chunk cannot enter NCCL concurrently with
        cuModuleLoadData.
        """
        if threading.current_thread() is self._pl_thread:
            if self._prefill_lane.overlap_active or self._main_step_active:
                raise PrefillLaneJitForbiddenError(
                    "Triton JIT tripwire tripped on prefill-lane thread during active decode: "
                    f"{kernel_name or 'unknown'}"
                )
            return contextlib.nullcontext()

        @contextlib.contextmanager
        def _pause_lane() -> Any:
            self._pl_jit_resume.clear()
            try:
                if not self._pl_chunk_idle.is_set():
                    if not self._pl_chunk_idle.wait(timeout=30.0):
                        rt = self._prefill_lane
                        logger.warning(
                            "[FLASH_JIT_DRAIN_TIMEOUT] pp=%d tp=%d kernel=%s waited 30.0s for prefill chunk idle",
                            rt.topology.pp_rank,
                            rt.topology.tp_rank,
                            kernel_name or "unknown",
                        )
                yield
            finally:
                self._pl_jit_resume.set()

        return _pause_lane()

    def cancel_prefill(self, req_id: str) -> None:
        with self._pl_done_lock:
            if self._pl_inflight.get(req_id, 0) > 0:
                self._pl_cancelled.add(req_id)
            else:
                # No chunk queued/running on this worker (e.g. abort raced right after chunk
                # completion): emit an immediate cancelled receipt so finished_sending releases
                # deferred blocks instead of leaking them (audit V7).
                self._pl_cancelled.discard(req_id)
                self._pl_completed.append(
                    {
                        "req_id": req_id,
                        "generation": 0,
                        "end_token": 0,
                        "rank": int(self._prefill_lane.topology.global_rank),
                        "is_final_chunk": False,
                        "cancelled": True,
                        "drained": True,
                        "ok": False,
                    }
                )

    def poll_completed_chunks(self) -> list[dict[str, Any]]:
        with self._pl_done_lock:
            out = list(self._pl_completed)
            self._pl_completed.clear()
            return out

    def flash_prefill_lane_status(self) -> dict[str, Any]:
        """Callable via collective_rpc('flash_prefill_lane_status')."""
        rt = self._prefill_lane
        return {
            "global_rank": rt.topology.global_rank,
            "tp_size": rt.topology.tp_size,
            "pp_size": rt.topology.pp_size,
            "tp_rank": rt.topology.tp_rank,
            "pp_rank": rt.topology.pp_rank,
            "overlap_active": rt.overlap_active,
            "workspace_lane": rt.workspace_lane,
            "split_graphs_captured": rt.split_graphs_captured,
            "lane_warmed_up": rt.lane_warmed_up,
            "post_warmup_jit_loads": len(self._post_warmup_jit_loads),
            "chunk_deadline_s": rt.chunk_deadline_s,
            "lane_fault_reason": self._pl_fault_reason,
            "capture_sizes": rt.capture_sizes,
            "green_split": None if rt.green_pair is None else {
                "decode_sms": rt.green_pair.split.decode_sms,
                "prefill_sms": rt.green_pair.split.prefill_sms,
                "total_sms": rt.green_pair.split.total_sms,
                "cc": rt.green_pair.split.compute_capability,
            },
        }

    def _prefill_lane_loop(self) -> None:
        rt = self._prefill_lane
        dev = getattr(self, "device", None)
        if getattr(dev, "type", "") == "cuda":
            import torch

            torch.cuda.set_device(dev)
        while True:
            chunk = self._pl_work_q.get()
            if chunk is None:
                return
            with self._pl_done_lock:
                already_cancelled = chunk.req_id in self._pl_cancelled
            # Only skip queued chunks on cancel when world_size == 1; on TP/PP > 1 every rank
            # must execute already-dispatched chunks in lockstep so NCCL collectives never hang.
            skip_exec = already_cancelled and rt.topology.world_size == 1
            ok = True
            if not skip_exec and rt.chunk_fn is not None:
                self._pl_jit_resume.wait()
                self._pl_chunk_idle.clear()
                with self._pl_done_lock:
                    self._pl_chunk_started_at = self._pl_clock()
                    self._pl_active_chunk_desc = (
                        f"req_id={chunk.req_id} gen={chunk.generation} "
                        f"start={chunk.start_token} tokens={chunk.num_tokens}"
                    )
                faulthandler.dump_traceback_later(min(45.0, max(5.0, rt.chunk_deadline_s * 0.75)), repeat=True, file=sys.stderr)
                try:
                    ok = bool(rt.chunk_fn(chunk, rt.topology, rt.stage_transport, rt.tp_comm))
                except Exception as exc:
                    frame_info = []
                    tb = exc.__traceback__
                    while tb is not None:
                        loc = tb.tb_frame.f_locals
                        snap = {}
                        for k in ("layer_idx", "x", "hidden_states", "prev_block_output", "recv_buffers", "intermediate"):
                            if k in loc:
                                v = loc[k]
                                snap[k] = getattr(v, "shape", type(v).__name__) if not isinstance(v, int) else v
                        if snap:
                            frame_info.append(f"{tb.tb_frame.f_code.co_name}:{tb.tb_lineno}={snap}")
                        tb = tb.tb_next
                    logger.exception(
                        "Prefill lane chunk failed [pp=%d tp=%d] req_id=%s gen=%d start=%d tokens=%d frames=%s",
                        rt.topology.pp_rank,
                        rt.topology.tp_rank,
                        chunk.req_id,
                        chunk.generation,
                        chunk.start_token,
                        chunk.num_tokens,
                        frame_info,
                    )
                    ok = False
                finally:
                    faulthandler.cancel_dump_traceback_later()
                    self._pl_chunk_idle.set()
                    with self._pl_done_lock:
                        self._pl_chunk_started_at = None
                        self._pl_active_chunk_desc = ""
            with self._pl_done_lock:
                if not ok:
                    self._pl_failed.add(chunk.req_id)
                rem = self._pl_inflight.get(chunk.req_id, 1) - 1
                if rem <= 0:
                    self._pl_inflight.pop(chunk.req_id, None)
                else:
                    self._pl_inflight[chunk.req_id] = rem
                drained = rem <= 0
                cancelled = chunk.req_id in self._pl_cancelled
                failed_any = chunk.req_id in self._pl_failed
                if drained:
                    if cancelled:
                        self._pl_cancelled.discard(chunk.req_id)
                    if failed_any:
                        self._pl_failed.discard(chunk.req_id)
                self._pl_inflight_total = max(0, self._pl_inflight_total - 1)
                if self._pl_inflight_total == 0:
                    self._pl_idle_event.set()
                self._pl_completed.append(
                    {
                        "req_id": chunk.req_id,
                        "generation": chunk.generation,
                        "end_token": chunk.start_token + chunk.num_tokens,
                        "rank": int(rt.topology.global_rank),
                        "is_final_chunk": chunk.is_final_chunk,
                        "cancelled": cancelled,
                        "drained": drained,
                        "ok": ok and not cancelled and not (drained and failed_any),
                    }
                )

    def destroy_worker_extension(self) -> None:
        if not hasattr(self, "_pl_work_q"):
            return
        self._pl_watchdog_stop.set()
        if getattr(self, "_pl_watchdog_thread", None) is not None:
            self._pl_watchdog_thread.join(timeout=2.0)
        unregister_worker_extension(getattr(self, "_pl_local_rank", 0), self)
        self._pl_jit_resume.set()
        self._pl_work_q.put(None)
        self._pl_thread.join(timeout=5.0)
        self._pl_idle_event.set()
        rt = self._prefill_lane
        if rt.graph_router is not None:
            rt.graph_router.uninstall()
        rt.stage_transport.close()
        rt.tp_comm.close()
        if rt.green_pair is not None:
            rt.green_pair.close()
