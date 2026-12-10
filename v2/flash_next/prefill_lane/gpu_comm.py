"""Isolated GPU TP/PP communicators for the prefill lane.

Prevents collectives on the prefill-lane thread/stream from colliding with decode's
custom all-reduce or main TP/PP NCCL communicators, while degrading cleanly to no-ops
at TP=1 or PP=1.
"""

from __future__ import annotations

import contextlib
import threading
from typing import Any, Iterator

from flash_next.prefill_lane.topology import (
    NoOpStageTransport,
    NoOpTpCommunicator,
    RingStageTransport,
    StageTransport,
    TopologySpec,
    TpCommunicator,
)

# Thread-local override: when set on the prefill-lane worker thread, TP all_reduce
# routes through the prefill lane's dedicated PyNcclCommunicator instead of decode's.
_TLS = threading.local()


class DedicatedNcclTpCommunicator:
    """Dedicated PyNcclCommunicator on TP ranks, bound to the prefill green-context stream."""

    active = True

    def __init__(self, pynccl_comm: Any, stream: Any = None) -> None:
        self._comm = pynccl_comm
        self._stream = stream

    @classmethod
    def from_vllm_tp_group(cls, device: Any, stream: Any = None) -> "DedicatedNcclTpCommunicator":
        from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
        from vllm.distributed.parallel_state import get_tp_group

        tp_group = get_tp_group()
        comm = PyNcclCommunicator(group=tp_group.cpu_group, device=device)
        if getattr(comm, "disabled", False):
            raise RuntimeError("DedicatedNcclTpCommunicator created disabled on TP > 1")
        return cls(comm, stream=stream)

    def all_reduce(self, tensor: Any, stream: Any = None) -> Any:
        use_stream = stream if stream is not None else self._stream
        t = tensor.contiguous() if hasattr(tensor, "contiguous") else tensor
        out = self._comm.all_reduce(t, stream=use_stream)
        return t if out is None else out

    def close(self) -> None:
        self._comm = None


def install_thread_local_tp_router(tp_group: Any, decode_all_reduce: Any = None) -> bool:
    """Install a thread-local dispatch shim on tp_group.device_communicator.all_reduce.

    Main worker thread keeps decode's fast custom all-reduce (and delegates same-rank
    EP/ETP groups to it so decode MoE stays off NCCL); only threads entering
    `use_prefill_tp_comm()` route to the isolated prefill PyNcclCommunicator.
    """
    dev_comm = getattr(tp_group, "device_communicator", None)
    if dev_comm is None or getattr(dev_comm, "_flash_tl_router_installed", False):
        return False

    orig_all_reduce = decode_all_reduce if decode_all_reduce is not None else dev_comm.all_reduce

    def _routed_all_reduce(input_: Any) -> Any:
        override = getattr(_TLS, "tp_comm", None)
        if override is not None and override.active:
            return override.all_reduce(input_, stream=getattr(_TLS, "stream", None))
        return orig_all_reduce(input_)

    dev_comm._flash_orig_all_reduce = orig_all_reduce
    dev_comm.all_reduce = _routed_all_reduce
    dev_comm._flash_tl_router_installed = True
    return True


@contextlib.contextmanager
def use_prefill_tp_comm(comm: TpCommunicator, stream: Any = None) -> Iterator[None]:
    prev_comm = getattr(_TLS, "tp_comm", None)
    prev_stream = getattr(_TLS, "stream", None)
    _TLS.tp_comm = comm
    _TLS.stream = stream
    try:
        yield
    finally:
        _TLS.tp_comm = prev_comm
        _TLS.stream = prev_stream


def build_gpu_tp_communicator(topology: TopologySpec, device: Any, stream: Any = None) -> TpCommunicator:
    if not topology.has_tp:
        return NoOpTpCommunicator()
    from vllm.distributed import parallel_state as ps

    tp_group = ps.get_tp_group()
    install_thread_local_tp_router(tp_group)
    # Also route EP / ETP groups sharing the exact same TP ranks (e.g. --enable-expert-parallel
    # at DP=1, and Qwen4 PLE ETP) so MoE + PLE all-reduces stay off decode's communicators.
    tp_ranks = getattr(tp_group, "ranks", None)
    for getter_name in ("get_ep_group", "get_etp_group"):
        getter = getattr(ps, getter_name, None)
        if not callable(getter):
            continue
        try:
            grp = getter()
        except Exception:
            continue
        if grp is not None and grp is not tp_group and getattr(grp, "ranks", None) == tp_ranks:
            tp_decode_ar = getattr(getattr(tp_group, "device_communicator", None), "_flash_orig_all_reduce", None)
            install_thread_local_tp_router(grp, decode_all_reduce=tp_decode_ar)
    return DedicatedNcclTpCommunicator.from_vllm_tp_group(device=device, stream=stream)


def build_gpu_stage_transport(topology: TopologySpec, device: Any, stream: Any = None) -> StageTransport:
    if not topology.has_pp:
        return NoOpStageTransport()
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    from vllm.distributed.parallel_state import get_pp_group

    import torch
    import torch.distributed as dist

    pp_group = get_pp_group()
    comm = PyNcclCommunicator(group=pp_group.cpu_group, device=device)
    # Build one dedicated Gloo group per PP chain in identical global order so downstream
    # PP stages wait on CPU instead of spinning an unmatched GPU ncclRecv ahead of upstream.
    ready_group = None
    if dist.is_available() and dist.is_initialized() and pp_group.world_size > 1:
        my_chain = tuple(pp_group.ranks)
        all_chains: list[Any] = [None] * dist.get_world_size()
        dist.all_gather_object(all_chains, my_chain)
        for chain in sorted({tuple(c) for c in all_chains if c}):
            g = dist.new_group(ranks=list(chain), backend="gloo")
            if chain == my_chain:
                ready_group = g
    sig_send = torch.zeros(1, dtype=torch.int64)
    sig_recv = torch.zeros(1, dtype=torch.int64)

    def _send(dst_stage: int, _tag: int, payload: Any, s: Any = None) -> None:
        use_s = s if s is not None else stream
        if ready_group is not None:
            sig_send[0] = int(_tag)
            dist.send(sig_send, dst=pp_group.ranks[dst_stage], group=ready_group)
        if hasattr(payload, "tensors"):
            for k in sorted(payload.tensors):
                t = payload.tensors[k]
                comm.send(t.contiguous() if hasattr(t, "contiguous") else t, dst=dst_stage, stream=use_s)
        else:
            comm.send(payload.contiguous() if hasattr(payload, "contiguous") else payload, dst=dst_stage, stream=use_s)

    def _recv(src_stage: int, _tag: int, s: Any = None, buffers: Any = None) -> Any:
        use_s = s if s is not None else stream
        if buffers is None:
            raise RuntimeError("PP recv requires pre-allocated intermediate buffers")
        if ready_group is not None:
            dist.recv(sig_recv, src=pp_group.ranks[src_stage], group=ready_group)
        if hasattr(buffers, "tensors"):
            for k in sorted(buffers.tensors):
                comm.recv(buffers.tensors[k], src=src_stage, stream=use_s)
        else:
            comm.recv(buffers, src=src_stage, stream=use_s)
        return buffers

    return RingStageTransport(topology, send_fn=_send, recv_fn=_recv)


def ensure_prefill_workspace_lane() -> int:
    """Add one dedicated WorkspaceManager lane for the prefill thread before lock_workspace().

    Upstream gpu_worker defaults to num_lanes=1 (or 2 with DSpark); adding a lane in place
    preserves every existing (ubatch, lane) slot while giving the prefill lane an isolated
    scratch buffer and persistent-resource table.
    """
    import vllm.v1.worker.workspace as ws_mod
    from vllm.v1.worker.workspace import current_workspace_manager, is_workspace_manager_initialized

    if not is_workspace_manager_initialized():
        return 0
    mgr = current_workspace_manager()
    if mgr.is_locked():
        raise RuntimeError("Cannot add prefill workspace lane after WorkspaceManager is locked")
    old_lanes = mgr._num_lanes
    new_lanes = old_lanes + 1
    num_ubatches = mgr._num_ubatches
    # Re-index slots by inserting one new lane at the end of each ubatch stride.
    new_ws: list[Any] = []
    new_res: list[dict[Any, Any]] = []
    new_ret: list[Any] = []
    for u in range(num_ubatches):
        base = u * old_lanes
        new_ws.extend(mgr._current_workspaces[base : base + old_lanes])
        new_ws.append(None)
        new_res.extend(mgr._persistent_resources[base : base + old_lanes])
        new_res.append({})
        new_ret.extend(mgr._retained[base : base + old_lanes])
        new_ret.append(None)
    mgr._current_workspaces = new_ws
    mgr._persistent_resources = new_res
    mgr._retained = new_ret
    mgr._num_lanes = new_lanes

    # Prefill lane runs pure eager (no CUDA graphs); allow lazy one-time init of
    # stream-keyed persistent resources (e.g. Marlin locks) after lock_workspace()
    # while keeping lane 0 strictly locked for captured decode graphs.
    lane_var = getattr(ws_mod, "_workspace_lane", None)
    if (
        lane_var is not None
        and hasattr(mgr, "get_persistent_resource")
        and not getattr(mgr, "_flash_prefill_persistent_wrapped", False)
    ):
        orig_get_persistent = mgr.get_persistent_resource

        def _get_persistent_with_eager_prefill(key: Any, factory: Any) -> Any:
            if lane_var.get() >= old_lanes:
                resources = mgr._persistent_resources[mgr._get_workspace_id()]
                if key not in resources:
                    resources[key] = factory()
                return resources[key]
            return orig_get_persistent(key, factory)

        mgr.get_persistent_resource = _get_persistent_with_eager_prefill
        mgr._flash_prefill_persistent_wrapped = True
    return old_lanes


def reserve_prefill_workspace_lane(
    lane: int,
    max_chunk_tokens: int = 0,
    max_num_batched_tokens: int = 0,
) -> int:
    """Reserve prefill-lane scratch capacity before lock_workspace().

    Scales lane 0's profiled scratch size proportionally to max_chunk_tokens /
    max_num_batched_tokens (with headroom) so FusedMoE / attention scratch never
    hits locked-workspace growth assertions when chunk_tokens > max_num_batched_tokens.
    """
    from vllm.v1.worker.workspace import current_workspace_manager, is_workspace_manager_initialized

    if not is_workspace_manager_initialized() or lane <= 0:
        return 0
    mgr = current_workspace_manager()
    if mgr.is_locked() or lane >= mgr._num_lanes:
        return 0
    base_bytes = mgr._workspace_size_bytes(mgr._current_workspaces[0])
    scale = 1.0
    if max_chunk_tokens > 0 and max_num_batched_tokens > 0 and max_chunk_tokens > max_num_batched_tokens:
        scale = (max_chunk_tokens / max_num_batched_tokens) * 1.25
    required = int(base_bytes * scale)
    if required > 0:
        mgr._ensure_workspace_size(required, lane)
    return required
