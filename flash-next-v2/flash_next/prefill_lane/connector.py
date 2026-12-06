"""PrefillLaneConnector: vLLM V1 KVConnectorBase_V1 for concurrent green-context prefill.

Parks long prompts in vLLM's native WAITING_FOR_REMOTE_KVS state with real HMA-allocated
blocks (single allocator authority), runs bounded prefill chunks on the worker's isolated
prefill green-context lane, and wakes the request into normal decode/sampling/XGrammar/MTP
on the final prompt token. Composes natively with HiSparseConnector via MultiConnector.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from flash_next.prefill_lane.scheduler_state import (
    ChunkDispatch,
    PrefillLanePolicy,
    PrefillLaneScheduler,
)

try:
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorBase_V1,
        KVConnectorMetadata,
        KVConnectorRole,
        KVConnectorTransferResults,
        KVConnectorWorkerMetadata,
        SupportsHMA,
    )
except ImportError:  # Offline CPU unit tests without full torch/vllm installed.
    import enum
    from dataclasses import field

    class KVConnectorRole(enum.Enum):  # type: ignore[no-redef]
        SCHEDULER = 0
        WORKER = 1

    class KVConnectorMetadata:  # type: ignore[no-redef]
        pass

    class KVConnectorWorkerMetadata:  # type: ignore[no-redef]
        def aggregate(self, other: Any) -> Any:
            raise NotImplementedError

    @dataclass
    class KVConnectorTransferResults:  # type: ignore[no-redef]
        finished_sending: set[str] = field(default_factory=set)
        finished_recving: set[str] = field(default_factory=set)
        failed_recving: set[str] = field(default_factory=set)

    class SupportsHMA:  # type: ignore[no-redef]
        pass

    class KVConnectorBase_V1:  # type: ignore[no-redef]
        def __init__(self, vllm_config: Any, role: KVConnectorRole, kv_cache_config: Any = None):
            self._vllm_config = vllm_config
            self._role = role
            self._kv_cache_config = kv_cache_config
            self._connector_metadata: Any = None

        @property
        def role(self) -> KVConnectorRole:
            return self._role

        def bind_connector_metadata(self, meta: Any) -> None:
            self._connector_metadata = meta

        def clear_connector_metadata(self) -> None:
            self._connector_metadata = None

        def _get_connector_metadata(self) -> Any:
            return self._connector_metadata


# Process-local worker-extension registry so PrefillLaneConnector (constructed later during
# initialize_from_config) automatically binds to PrefillLaneWorkerExtension (constructed
# earlier during init_device).
_WORKER_EXTENSIONS: dict[int, Any] = {}


def register_worker_extension(local_rank: int, ext: Any) -> None:
    _WORKER_EXTENSIONS[int(local_rank)] = ext


def unregister_worker_extension(local_rank: int, ext: Any | None = None) -> None:
    key = int(local_rank)
    if ext is None or _WORKER_EXTENSIONS.get(key) is ext:
        _WORKER_EXTENSIONS.pop(key, None)


def get_registered_worker_extension(local_rank: int | None = None) -> Any | None:
    if local_rank is not None and int(local_rank) in _WORKER_EXTENSIONS:
        return _WORKER_EXTENSIONS[int(local_rank)]
    if len(_WORKER_EXTENSIONS) == 1:
        return next(iter(_WORKER_EXTENSIONS.values()))
    return None


def extract_prefill_lane_extra_config(vllm_config: Any) -> dict[str, Any]:
    """Return PrefillLaneConnector's extra config standalone or nested in MultiConnector."""
    kt = getattr(vllm_config, "kv_transfer_config", None) if vllm_config is not None else None
    extra = getattr(kt, "kv_connector_extra_config", None) or {}
    if not isinstance(extra, dict):
        return {}
    connectors = extra.get("connectors")
    if isinstance(connectors, list):
        for child in connectors:
            if isinstance(child, dict) and child.get("kv_connector") == "PrefillLaneConnector":
                child_extra = child.get("kv_connector_extra_config")
                return dict(child_extra) if isinstance(child_extra, dict) else {}
    return dict(extra)


@dataclass
class PrefillLaneMetadata(KVConnectorMetadata):
    dispatches: tuple[ChunkDispatch, ...] = ()
    cancellations: tuple[str, ...] = ()
    has_active_work: bool = False


@dataclass
class PrefillLaneWorkerMetadata(KVConnectorWorkerMetadata):
    """Carries completed chunk receipts back to the scheduler via KVConnectorOutput."""

    receipts: tuple[dict[str, Any], ...] = ()

    def aggregate(self, other: KVConnectorWorkerMetadata) -> "PrefillLaneWorkerMetadata":
        if not isinstance(other, PrefillLaneWorkerMetadata):
            return self
        return PrefillLaneWorkerMetadata(receipts=self.receipts + other.receipts)


def _policy_from_config(vllm_config: Any) -> PrefillLanePolicy:
    extra = extract_prefill_lane_extra_config(vllm_config)
    return PrefillLanePolicy(
        min_tokens=int(extra.get("min_tokens", 4096)),
        chunk_tokens=int(extra.get("chunk_tokens", 4096)),
        max_inflight_chunks=int(extra.get("max_inflight_chunks", 1)),
        yield_max_new_tokens=int(extra.get("yield_max_new_tokens", 8192)),
        yield_handback_steps=int(extra.get("yield_handback_steps", 16)),
        fast_handback=bool(extra.get("fast_handback", True)),
        bulk_shortest_first=bool(extra.get("bulk_shortest_first", True)),
    )


def _extract_block_ids_by_group(blocks: Any) -> tuple[tuple[int, ...], ...]:
    raw = blocks.get_block_ids() if hasattr(blocks, "get_block_ids") else blocks
    if not raw:
        return ()
    if isinstance(raw[0], (list, tuple)):
        return tuple(tuple(int(b) for b in grp) for grp in raw)
    return (tuple(int(b) for b in raw),)


class PrefillLaneConnector(KVConnectorBase_V1, SupportsHMA):
    """Scheduler + worker KVConnector driving the green-context prefill lane."""

    def __init__(self, vllm_config: Any, role: KVConnectorRole, kv_cache_config: Any = None) -> None:
        super().__init__(vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config)
        self.policy = _policy_from_config(vllm_config)
        self.scheduler = PrefillLaneScheduler(self.policy) if role == KVConnectorRole.SCHEDULER else None
        self._pending_cancels: list[str] = []
        self._worker_ext: Any = None
        self._kv_caches: dict[str, Any] = {}
        self._last_receipts: list[dict[str, Any]] = []
        self._failed_recving: set[str] = set()
        if role == KVConnectorRole.WORKER:
            self._auto_attach_worker_ext()

    def _auto_attach_worker_ext(self) -> bool:
        if self._worker_ext is not None:
            return True
        ext = get_registered_worker_extension()
        if ext is not None:
            self.attach_worker_extension(ext)
            return True
        return False

    def attach_worker_extension(self, worker_ext: Any) -> None:
        """Bind PrefillLaneWorkerExtension (called explicitly or via registry discovery)."""
        self._worker_ext = worker_ext
        if self._kv_caches:
            worker_ext.bind_kv_caches(self._kv_caches)

    # ---------------- Scheduler-side KVConnectorBase_V1 hooks ----------------

    @property
    def supports_transfer_polling(self) -> bool:
        # Deliver receipts deterministically in post_forward() so intermediate chunk
        # receipts are never delayed behind empty-result transfer polls.
        return False

    def may_load_async(self, request: Any) -> bool:
        if self.scheduler is None:
            return False
        return self.scheduler.eligible_tokens(request.num_prompt_tokens, request.num_computed_tokens) > 0

    def get_num_new_matched_tokens(self, request: Any, num_computed_tokens: int) -> tuple[int | None, bool]:
        if self.scheduler is None:
            return 0, False
        n = self.scheduler.eligible_tokens(request.num_prompt_tokens, num_computed_tokens)
        if n <= 0:
            return 0, False
        return n, True

    def update_state_after_alloc(self, request: Any, blocks: Any, num_external_tokens: int) -> None:
        if self.scheduler is None or num_external_tokens <= 0:
            return
        raw_toks = getattr(request, "prompt_token_ids", None)
        tok_tuple = tuple(int(t) for t in raw_toks) if raw_toks is not None else ()
        groups = _extract_block_ids_by_group(blocks)
        self.scheduler.register(
            req_id=request.request_id,
            prompt_len=request.num_prompt_tokens,
            num_computed_tokens=request.num_computed_tokens,
            num_lane_tokens=num_external_tokens,
            block_ids=groups[0] if groups else (),
            prompt_token_ids=tok_tuple,
            block_ids_by_group=groups,
        )

    def build_connector_meta(self, scheduler_output: Any) -> PrefillLaneMetadata:
        if self.scheduler is None:
            return PrefillLaneMetadata()
        dispatches = tuple(self.scheduler.plan_dispatches())
        cancels = tuple(self._pending_cancels)
        self._pending_cancels.clear()
        return PrefillLaneMetadata(
            dispatches=dispatches,
            cancellations=cancels,
            has_active_work=self.scheduler.has_active_work(),
        )

    def update_connector_output(self, connector_output: Any) -> None:
        if self.scheduler is None or connector_output is None:
            return
        meta = getattr(connector_output, "kv_connector_worker_meta", None)
        if meta is None:
            return
        for receipt in getattr(meta, "receipts", ()):
            self.scheduler.on_chunk_complete(
                receipt["req_id"],
                receipt["generation"],
                receipt["end_token"],
                ok=receipt.get("ok", True),
            )

    def request_finished(self, request: Any, block_ids: list[int]) -> tuple[bool, dict[str, Any] | None]:
        return self._finish_request(request.request_id)

    def request_finished_all_groups(
        self, request: Any, block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        return self._finish_request(request.request_id)

    def _finish_request(self, req_id: str) -> tuple[bool, dict[str, Any] | None]:
        if self.scheduler is None:
            return False, None
        must_defer = self.scheduler.cancel(req_id)
        if must_defer:
            self._pending_cancels.append(req_id)
        return must_defer, None

    # ---------------- Worker-side KVConnectorBase_V1 hooks ----------------

    def register_kv_caches(self, kv_caches: dict[str, Any]) -> None:
        self._kv_caches = kv_caches
        self._auto_attach_worker_ext()
        if self._worker_ext is not None:
            self._worker_ext.bind_kv_caches(kv_caches)

    def on_kv_cache_ready(self) -> None:
        self._auto_attach_worker_ext()
        if self._worker_ext is not None and hasattr(self._worker_ext, "on_kv_cache_ready"):
            self._worker_ext.on_kv_cache_ready()

    def reset_capture_state(self) -> None:
        """Called at the end of capture_model() right before lock_workspace()."""
        if self._worker_ext is not None and hasattr(self._worker_ext, "on_capture_complete"):
            self._worker_ext.on_capture_complete()

    def start_load_kv(self, forward_context: Any, **kwargs: Any) -> None:
        self._auto_attach_worker_ext()
        meta = self._get_connector_metadata()
        if not isinstance(meta, PrefillLaneMetadata) or self._worker_ext is None:
            return
        for req_id in meta.cancellations:
            self._worker_ext.cancel_prefill(req_id)
        for chunk in meta.dispatches:
            self._worker_ext.submit_prefill_chunk(chunk)
        self._worker_ext.set_overlap_active(meta.has_active_work)

    def wait_for_layer_load(self, layer_name: str) -> None:
        return

    def save_kv_layer(self, layer_name: str, kv_layer: Any, attn_metadata: Any, **kwargs: Any) -> None:
        return

    def wait_for_save(self) -> None:
        return

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str] | None, set[str] | None]:
        if self._worker_ext is not None:
            receipts = self._worker_ext.poll_completed_chunks()
            self._last_receipts.extend(receipts)
            done_recving = {
                r["req_id"]
                for r in receipts
                if r.get("is_final_chunk") and r.get("ok", True) and not r.get("cancelled")
            }
            done_sending = {r["req_id"] for r in receipts if r.get("cancelled")}
            failed = {r["req_id"] for r in receipts if not r.get("ok", True) and not r.get("cancelled")}
            self._failed_recving.update(failed)
            return (done_sending or None), (done_recving or None)
        if self.scheduler is not None:
            recving, freed = self.scheduler.take_finished()
            return (freed or None), (recving or None)
        return None, None

    def get_transfer_results(self, finished_req_ids: set[str]) -> KVConnectorTransferResults:
        done_sending, done_recving = self.get_finished(finished_req_ids)
        failed = set(self._failed_recving)
        self._failed_recving.clear()
        if self.scheduler is not None:
            failed |= self.scheduler.take_failed()
        return KVConnectorTransferResults(
            finished_sending=set(done_sending or ()),
            finished_recving=set(done_recving or ()),
            failed_recving=failed,
        )

    def build_connector_worker_meta(self) -> PrefillLaneWorkerMetadata | None:
        if not self._last_receipts:
            return None
        out = PrefillLaneWorkerMetadata(receipts=tuple(self._last_receipts))
        self._last_receipts.clear()
        return out
