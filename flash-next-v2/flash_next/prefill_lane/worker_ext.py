"""PrefillLaneWorkerExtension: --worker-extension-cls for latest vLLM (b338d2085f+).

Runs bounded prefill chunks on a dedicated background thread and CUDA green-context
stream sharing the worker's model weights and KV cache, with isolated TP/PP transport
(NoOp at TP=1 or PP=1; dedicated PyNccl at TP>=2 / PP>=2), dynamic split decode graphs
via upstream ModelCudaGraphManager.capture, and automatic standalone/MultiConnector binding.
"""

from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass
from typing import Any, Callable

logger = logging.getLogger(__name__)

from flash_next.prefill_lane.connector import (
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
from flash_next.prefill_lane.scheduler_state import ChunkDispatch
from flash_next.prefill_lane.split_graphs import SplitDecodeGraphRouter
from flash_next.prefill_lane.topology import (
    NoOpTpCommunicator,
    StageTransport,
    TopologySpec,
    TpCommunicator,
    build_stage_transport,
)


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
    workspace_lane: int = 0
    auto_capture_split_graphs: bool = True
    split_graphs_captured: bool = False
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
                    max_chunk_tokens=int(extra.get("chunk_tokens", 4096)),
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
            workspace_lane=workspace_lane,
            auto_capture_split_graphs=bool(extra.get("auto_capture_split_graphs", True)),
            chunk_fn=chunk_fn,
        )
        self._pl_local_rank = local_rank
        self._pl_work_q: queue.Queue[ChunkDispatch | None] = queue.Queue(maxsize=64)
        self._pl_done_lock = threading.Lock()
        self._pl_completed: list[dict[str, Any]] = []
        self._pl_cancelled: set[str] = set()
        self._pl_thread = threading.Thread(
            target=self._prefill_lane_loop,
            name=f"flash-prefill-lane-r{topology.global_rank}",
            daemon=True,
        )
        self._pl_thread.start()
        register_worker_extension(local_rank, self)
        self._try_attach_connector()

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
        if rt.workspace_lane > 0:
            reserve_prefill_workspace_lane(rt.workspace_lane)
        if rt.graph_router is not None:
            rt.graph_router.install()
            if rt.auto_capture_split_graphs and not rt.split_graphs_captured and rt.green_pair is not None:
                rt.split_graphs_captured = rt.graph_router.capture_split_bank() > 0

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

    def submit_prefill_chunk(self, chunk: ChunkDispatch) -> None:
        self._pl_work_q.put(chunk)

    def cancel_prefill(self, req_id: str) -> None:
        with self._pl_done_lock:
            self._pl_cancelled.add(req_id)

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
        while True:
            chunk = self._pl_work_q.get()
            if chunk is None:
                return
            with self._pl_done_lock:
                already_cancelled = chunk.req_id in self._pl_cancelled
            ok = True
            if not already_cancelled and rt.chunk_fn is not None:
                try:
                    ok = bool(rt.chunk_fn(chunk, rt.topology, rt.stage_transport, rt.tp_comm))
                except Exception:
                    logger.exception(
                        "Prefill lane chunk failed for req_id=%s gen=%d start=%d tokens=%d",
                        chunk.req_id,
                        chunk.generation,
                        chunk.start_token,
                        chunk.num_tokens,
                    )
                    ok = False
            with self._pl_done_lock:
                cancelled = chunk.req_id in self._pl_cancelled
                if cancelled:
                    self._pl_cancelled.discard(chunk.req_id)
                self._pl_completed.append(
                    {
                        "req_id": chunk.req_id,
                        "generation": chunk.generation,
                        "end_token": chunk.start_token + chunk.num_tokens,
                        "is_final_chunk": chunk.is_final_chunk,
                        "cancelled": cancelled,
                        "ok": ok and not cancelled,
                    }
                )

    def destroy_worker_extension(self) -> None:
        if not hasattr(self, "_pl_work_q"):
            return
        unregister_worker_extension(getattr(self, "_pl_local_rank", 0), self)
        self._pl_work_q.put(None)
        self._pl_thread.join(timeout=5.0)
        rt = self._prefill_lane
        if rt.graph_router is not None:
            rt.graph_router.uninstall()
        rt.stage_transport.close()
        rt.tp_comm.close()
        if rt.green_pair is not None:
            rt.green_pair.close()
