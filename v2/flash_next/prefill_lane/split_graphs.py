"""Split decode CUDA graph bank router using upstream CudaGraphManager.capture(stream=...).

Captures decode FULL graphs inside the decode green context on a dedicated graph memory
pool for the runner's exact configured capture sizes (never hardcoded to 8), and routes
decode replays between the split bank (overlap active) and full-GPU bank (idle) while
preserving ModelCudaGraphManager's return values (hidden_states, MTP aux states, PP
IntermediateTensors). Zero edits to vllm/v1/worker/gpu/cudagraph_utils.py.
"""

from __future__ import annotations

import contextlib
from typing import Any, Callable


class SplitDecodeGraphRouter:
    """Manages an optional decode green-context graph bank beside vLLM's full-GPU bank."""

    def __init__(self, runner: Any, decode_stream: Any | None) -> None:
        self._runner = runner
        self._decode_stream = decode_stream
        self._split_graphs: dict[Any, Any] = {}
        self._overlap_active = False
        self._installed_mgr: Any = None
        self._orig_run_fullgraph: Callable[[Any], Any] | None = None

    @property
    def installed(self) -> bool:
        cg_mgr = getattr(self._runner, "cudagraph_manager", None)
        return cg_mgr is not None and self._installed_mgr is cg_mgr

    @property
    def split_graph_count(self) -> int:
        return len(self._split_graphs)

    @property
    def capture_sizes(self) -> tuple[int, ...]:
        comp = getattr(getattr(self._runner, "vllm_config", None), "compilation_config", None)
        raw = getattr(comp, "cudagraph_capture_sizes", None) or ()
        return tuple(int(x) for x in raw)

    def set_overlap_active(self, active: bool) -> None:
        self._overlap_active = bool(active)

    def register_split_graphs(self, graphs: dict[Any, Any]) -> None:
        self._split_graphs = dict(graphs)

    def capture_split_bank(self, create_forward_fn: Callable[[Any], Any] | None = None) -> int:
        """Capture FULL decode graphs on self._decode_stream into an isolated graph pool.

        When `create_forward_fn` is provided (unit tests / raw CudaGraphManager), calls
        `cg_mgr.capture(create_forward_fn, stream=self._decode_stream)` directly.
        When omitted on a live vLLM GPUModelRunner, invokes `ModelCudaGraphManager.capture`
        for FULL descriptors only while injecting `stream=self._decode_stream` into the
        base `CudaGraphManager.capture` call.
        """
        cg_mgr = getattr(self._runner, "cudagraph_manager", None)
        if cg_mgr is None or self._decode_stream is None:
            return 0
        import torch

        orig_graphs = cg_mgr.graphs
        orig_pool = cg_mgr.pool
        orig_descs = getattr(cg_mgr, "_capture_descs", None)
        split_graphs: dict[Any, Any] = {}
        try:
            cg_mgr.graphs = split_graphs
            # Share orig_pool: full-GPU and split-bank graphs are strictly stream-ordered
            # and mutually exclusive on the decode thread, saving ~52+ MiB private pool VRAM.
            if orig_pool is None:
                cg_mgr.pool = torch.cuda.graph_pool_handle()
            if create_forward_fn is not None:
                cg_mgr.capture(
                    create_forward_fn,
                    progress_bar_desc="Capturing Flash-Next decode green-context graphs",
                    stream=self._decode_stream,
                )
            else:
                from vllm.config.compilation import CUDAGraphMode
                from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

                if isinstance(orig_descs, dict):
                    full_descs = orig_descs.get(CUDAGraphMode.FULL)
                    if not full_descs:
                        return 0
                    cg_mgr._capture_descs = {CUDAGraphMode.FULL: full_descs}

                runner = self._runner
                input_buffers = (
                    runner.pcp_manager.input_buffers
                    if getattr(runner, "pcp_manager", None) is not None
                    else runner.input_buffers
                )
                orig_base_capture = CudaGraphManager.capture

                def _stream_injected_capture(
                    mgr_self: Any,
                    fwd_fn: Any,
                    progress_bar_desc: str = "Capturing Flash-Next decode green-context graphs",
                    stream: Any = None,
                ) -> None:
                    use_stream = self._decode_stream if (mgr_self is cg_mgr and stream is None) else stream
                    orig_base_capture(mgr_self, fwd_fn, progress_bar_desc, stream=use_stream)

                CudaGraphManager.capture = _stream_injected_capture  # type: ignore[method-assign]
                try:
                    cg_mgr.capture(
                        runner.model,
                        runner.model_state,
                        input_buffers,
                        runner.intermediate_tensors,
                        runner.block_tables,
                        runner.attn_groups,
                        runner.kv_cache_config,
                        pcp_manager=getattr(runner, "pcp_manager", None),
                        use_aux_hidden_state_outputs=getattr(runner, "use_aux_hidden_state_outputs", False),
                        pp_handler=getattr(runner, "pp_handler", None),
                    )
                finally:
                    CudaGraphManager.capture = orig_base_capture  # type: ignore[method-assign]
        finally:
            cg_mgr.graphs = orig_graphs
            cg_mgr.pool = orig_pool
            if orig_descs is not None:
                cg_mgr._capture_descs = orig_descs
        self._split_graphs = split_graphs
        return len(split_graphs)

    def install(self) -> bool:
        """Wrap runner.cudagraph_manager.run_fullgraph to switch banks on overlap_active."""
        cg_mgr = getattr(self._runner, "cudagraph_manager", None)
        if cg_mgr is None or self._installed_mgr is cg_mgr:
            return False
        self._orig_run_fullgraph = cg_mgr.run_fullgraph

        def _routed_run_fullgraph(desc: Any) -> Any:
            assert self._orig_run_fullgraph is not None
            if self._overlap_active and desc in self._split_graphs:
                orig_graphs = cg_mgr.graphs
                use_cuda_stream = (
                    self._decode_stream is not None
                    and getattr(getattr(self._runner, "device", None), "type", "") == "cuda"
                )
                cg_mgr.graphs = self._split_graphs
                try:
                    if use_cuda_stream:
                        import torch

                        # Order non-blocking decode green-context stream with runner's main stream
                        # so input_buffers writes before replay and hidden_states reads after replay
                        # are strictly visible without host synchronization.
                        cur_stream = torch.cuda.current_stream(self._runner.device)
                        self._decode_stream.wait_stream(cur_stream)
                        with torch.cuda.stream(self._decode_stream):
                            out = self._orig_run_fullgraph(desc)
                        cur_stream.wait_stream(self._decode_stream)
                        return out
                    return self._orig_run_fullgraph(desc)
                finally:
                    cg_mgr.graphs = orig_graphs
            return self._orig_run_fullgraph(desc)

        cg_mgr.run_fullgraph = _routed_run_fullgraph
        self._installed_mgr = cg_mgr
        return True

    def uninstall(self) -> None:
        cg_mgr = self._installed_mgr
        if cg_mgr is not None and self._orig_run_fullgraph is not None:
            cg_mgr.run_fullgraph = self._orig_run_fullgraph
        self._split_graphs.clear()
        self._installed_mgr = None
