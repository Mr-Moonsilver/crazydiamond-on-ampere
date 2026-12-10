"""Topology descriptor and TP/PP transport adapters for the prefill lane.

Eliminates every hardcoded TP=2, PP=2, world_size=4, and stage in {0,1} assumption.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class TopologySpec:
    tp_size: int
    pp_size: int
    tp_rank: int
    pp_rank: int
    ep_enabled: bool = False
    device_sms: int = 0
    compute_capability: tuple[int, int] = (0, 0)

    def __post_init__(self) -> None:
        if self.tp_size < 1 or self.pp_size < 1:
            raise ValueError(f"tp_size and pp_size must be >= 1, got {self.tp_size}x{self.pp_size}")
        if not (0 <= self.tp_rank < self.tp_size):
            raise ValueError(f"tp_rank {self.tp_rank} out of [0, {self.tp_size})")
        if not (0 <= self.pp_rank < self.pp_size):
            raise ValueError(f"pp_rank {self.pp_rank} out of [0, {self.pp_size})")

    @property
    def world_size(self) -> int:
        return self.tp_size * self.pp_size

    @property
    def global_rank(self) -> int:
        return self.pp_rank * self.tp_size + self.tp_rank

    @property
    def is_first_stage(self) -> bool:
        return self.pp_rank == 0

    @property
    def is_last_stage(self) -> bool:
        return self.pp_rank == self.pp_size - 1

    @property
    def has_pp(self) -> bool:
        return self.pp_size > 1

    @property
    def has_tp(self) -> bool:
        return self.tp_size > 1

    @classmethod
    def from_vllm(
        cls,
        vllm_config: Any,
        *,
        tp_rank: int | None = None,
        pp_rank: int | None = None,
        device_sms: int = 0,
        compute_capability: tuple[int, int] = (0, 0),
    ) -> "TopologySpec":
        pc = vllm_config.parallel_config
        if tp_rank is None or pp_rank is None:
            from vllm.distributed.parallel_state import get_pp_group, get_tp_group

            tp_rank = get_tp_group().rank_in_group if tp_rank is None else tp_rank
            pp_rank = get_pp_group().rank_in_group if pp_rank is None else pp_rank
        return cls(
            tp_size=int(pc.tensor_parallel_size),
            pp_size=int(pc.pipeline_parallel_size),
            tp_rank=int(tp_rank),
            pp_rank=int(pp_rank),
            ep_enabled=bool(getattr(pc, "enable_expert_parallel", False)),
            device_sms=device_sms,
            compute_capability=compute_capability,
        )


class TpCommunicator(Protocol):
    """Minimal TP collective interface for the prefill lane (isolated from decode TP)."""

    @property
    def active(self) -> bool: ...
    def all_reduce(self, tensor: Any, stream: Any = None) -> Any: ...
    def close(self) -> None: ...


class NoOpTpCommunicator:
    """TP=1 communicator: zero collectives, fixes legacy PyNccl disabled crash."""

    active = False

    def all_reduce(self, tensor: Any, stream: Any = None) -> Any:
        return tensor

    def close(self) -> None:
        return


class StageTransport(Protocol):
    """Inter-stage activation transport for PP=1 (no-op) and PP>=2 (ring)."""

    @property
    def active(self) -> bool: ...
    def recv_prev(self, tag: int, stream: Any = None, buffers: Any = None) -> Any: ...
    def send_next(self, tag: int, payload: Any, stream: Any = None) -> None: ...
    def close(self) -> None: ...


class NoOpStageTransport:
    """PP=1 transport: zero stage handoff overhead."""

    active = False

    def recv_prev(self, tag: int, stream: Any = None, buffers: Any = None) -> Any:
        return None

    def send_next(self, tag: int, payload: Any, stream: Any = None) -> None:
        return

    def close(self) -> None:
        return


class RingStageTransport:
    """General N-stage PP handoff (stage s receives from s-1, sends to s+1).

    In CPU tests a custom `backend` callable pair `(send_fn, recv_fn)` can be injected;
    on GPU it binds to a dedicated PyNccl point-to-point group separate from decode PP.
    """

    active = True

    def __init__(self, topology: TopologySpec, *, send_fn: Any = None, recv_fn: Any = None) -> None:
        if not topology.has_pp:
            raise ValueError("RingStageTransport requires pp_size > 1")
        self.topology = topology
        self._send_fn = send_fn
        self._recv_fn = recv_fn

    def recv_prev(self, tag: int, stream: Any = None, buffers: Any = None) -> Any:
        if self.topology.is_first_stage:
            return None
        if self._recv_fn is None:
            raise RuntimeError("RingStageTransport recv backend not initialized")
        if buffers is not None:
            return self._recv_fn(self.topology.pp_rank - 1, tag, stream, buffers)
        return self._recv_fn(self.topology.pp_rank - 1, tag, stream)

    def send_next(self, tag: int, payload: Any, stream: Any = None) -> None:
        if self.topology.is_last_stage:
            return
        if self._send_fn is None:
            raise RuntimeError("RingStageTransport send backend not initialized")
        self._send_fn(self.topology.pp_rank + 1, tag, payload, stream)

    def close(self) -> None:
        return


def build_stage_transport(topology: TopologySpec, *, send_fn: Any = None, recv_fn: Any = None) -> StageTransport:
    if not topology.has_pp:
        return NoOpStageTransport()
    return RingStageTransport(topology, send_fn=send_fn, recv_fn=recv_fn)
