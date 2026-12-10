"""PrefillLaneConnector: vLLM V1 KVConnectorBase_V1 for concurrent green-context prefill.

Parks long prompts in vLLM's native WAITING_FOR_REMOTE_KVS state with real HMA-allocated
blocks (single allocator authority), runs bounded prefill chunks on the worker's isolated
prefill green-context lane, and wakes the request into normal decode/sampling/XGrammar/MTP
on the final prompt token. Composes natively with HiSparseConnector via MultiConnector.
"""

from __future__ import annotations

import hashlib
import inspect
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from flash_next.prefill_lane.scheduler_state import (
    ChunkDispatch,
    PrefillLaneDeadlineError,
    PrefillLanePolicy,
    PrefillLaneScheduler,
)

# Under "vllm." so INFO/WARNING lines inherit vLLM's configured handler in EngineCore.
logger = logging.getLogger(f"vllm.{__name__}")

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
# Scheduler-side set of request_ids currently admitting a fold_tail PrefillLane load that
# crosses a full Mamba block boundary u; gates the MambaManager checkpoint hook so non-lane
# external connectors (e.g. HiSparse) never receive synthetic uninitialized blocks.
_FOLD_CHECKPOINT_REQS: set[str] = set()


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
    done_acks: tuple[str, ...] = ()
    failed_acks: tuple[str, ...] = ()
    has_active_work: bool = False


@dataclass
class PrefillLaneWorkerMetadata(KVConnectorWorkerMetadata):
    """Carries completed chunk receipts back to the scheduler via KVConnectorOutput."""

    receipts: tuple[dict[str, Any], ...] = ()

    def aggregate(self, other: KVConnectorWorkerMetadata) -> "PrefillLaneWorkerMetadata":
        if not isinstance(other, PrefillLaneWorkerMetadata):
            return self
        return PrefillLaneWorkerMetadata(receipts=self.receipts + other.receipts)


def _mamba_block_align(kv_cache_config: Any) -> int:
    """Return Mamba/GDN block_size when present so chunks align cleanly to state boundaries."""
    groups = getattr(kv_cache_config, "kv_cache_groups", None) or ()
    sizes: list[int] = []
    for grp in groups:
        specs = list(getattr(grp, "kv_cache_specs", {}).values())
        single = getattr(grp, "kv_cache_spec", None)
        if single is not None:
            specs.append(single)
        if any(type(s).__name__ == "MambaSpec" for s in specs):
            bs = int(getattr(grp, "block_size", 0) or (getattr(specs[0], "block_size", 0) if specs else 0))
            if bs > 0:
                sizes.append(bs)
    return min(sizes) if sizes else 0


def _policy_from_config(vllm_config: Any, kv_cache_config: Any = None) -> PrefillLanePolicy:
    extra = extract_prefill_lane_extra_config(vllm_config)
    align = int(extra.get("block_align_tokens", 0)) or _mamba_block_align(kv_cache_config)
    pc = getattr(vllm_config, "parallel_config", None) if vllm_config is not None else None
    pp_size = max(1, int(getattr(pc, "pipeline_parallel_size", 1) or 1))
    # Pipeline PP stages with one lookahead chunk so upstream stages never stall on scheduler RTT.
    default_inflight = pp_size + 1 if pp_size > 1 else 1
    return PrefillLanePolicy(
        min_tokens=int(extra.get("min_tokens", 4096)),
        chunk_tokens=int(extra.get("chunk_tokens", 4096)),
        max_inflight_chunks=max(1, int(extra.get("max_inflight_chunks", default_inflight))),
        yield_max_new_tokens=int(extra.get("yield_max_new_tokens", 8192)),
        yield_handback_steps=int(extra.get("yield_handback_steps", 16)),
        fast_handback=bool(extra.get("fast_handback", True)),
        bulk_shortest_first=bool(extra.get("bulk_shortest_first", True)),
        max_append_yield_chunks=int(extra.get("max_append_yield_chunks", 4)),
        block_align_tokens=align,
        fold_tail=bool(extra.get("fold_tail", False)),
        chunk_deadline_s=float(extra.get("chunk_deadline_s", 60.0)),
    )


def _extract_block_ids_by_group(blocks: Any) -> tuple[tuple[int, ...], ...]:
    raw = blocks.get_block_ids() if hasattr(blocks, "get_block_ids") else blocks
    if not raw:
        return ()
    if isinstance(raw[0], (list, tuple)):
        return tuple(tuple(int(b) for b in grp) for grp in raw)
    return (tuple(int(b) for b in raw),)


_UPSTREAM_METHOD_SHA256: dict[tuple[str, str], str] = {
    ("BlockPool", "unpin_blocks"): "96d1d12a79c36cf582009cb3d70fcf4bccb78da3ac5598d56968ed9130350070",
    ("BlockPool", "get_num_uncached_free_blocks"): "4fcedabd00a956c582a3fa6bbdad1e8c072ae825535af3b7de9192e2aa871949",
    ("MambaManager", "_decode_resume_block_idx"): "8f8f64673e74f948df0037fb7e78c1f7b45680f8ef3757166d4d57b4a27e0d2f",
    ("MambaManager", "add_local_computed_blocks"): "629522a985000eca249edfbeab98e87aeff5f53d596b6e25b6596be16155b7f0",
    ("MambaManager", "allocate_external_computed_blocks"): "1c24461a5b39f42db75ad2c61fc09b7a1e64bea813e6ec0896678dc4fb99fc1f",
    ("MambaManager", "get_num_blocks_to_allocate"): "c92e799fd4b2af661105b2380e494d8ee73297393ad32dbd7fc6ed07e5578b40",
}


def _verify_upstream_method_hash(cls: Any, method_name: str) -> None:
    """Fail loudly if an upstream vLLM method we patch drifted across an image upgrade."""
    if not str(getattr(cls, "__module__", "")).startswith("vllm."):
        return
    expected = _UPSTREAM_METHOD_SHA256.get((cls.__name__, method_name))
    if expected is None:
        return
    fn = getattr(cls, method_name, None)
    if fn is None:
        raise RuntimeError(f"upstream drift: {cls.__name__}.{method_name} missing")
    actual = hashlib.sha256(inspect.getsource(fn).encode("utf-8")).hexdigest()
    if actual != expected:
        raise RuntimeError(
            f"upstream drift in {cls.__name__}.{method_name}: "
            f"expected sha256={expected}, got {actual}; re-audit patch before enabling"
        )


def _install_mamba_local_hit_preservation(manager_cls: Any | None = None) -> bool:
    """Keep Mamba's local prefix-hit and prompt-boundary state blocks pinned across load/decode.

    1. Upstream SingleTypeKVCacheManager.add_local_computed_blocks skips blocks up to
       `local + external`, assuming a remote P/D connector overwrites the final Mamba state.
       PrefillLane computes `[local, local + external)` incrementally from the cached local
       Mamba state, so `b_local` must stay pinned until wakeup's `remove_skipped_blocks()`.
    2. Upstream MambaManager._decode_resume_block_idx ignores `idx == num_prompt_tokens // bs - 1`,
       unpinning the last full prompt-boundary state block at decode start; on same-block decode
       turns that block sits at LRU head for 10-20s and gets evicted before the next turn arrives.
       Keeping it pinned until superseded by a decode-crossed boundary or `free()` releases it at
       MRU tail (0% miss rate like cross-block turns) for 1 block/active seq.
    """
    if manager_cls is None:
        try:
            from vllm.v1.core.single_type_kv_cache_manager import MambaManager as manager_cls
        except ImportError:
            return False
    if getattr(manager_cls, "_flash_preserve_local_hit", False):
        return False
    _verify_upstream_method_hash(manager_cls, "add_local_computed_blocks")
    _verify_upstream_method_hash(manager_cls, "_decode_resume_block_idx")
    if hasattr(manager_cls, "allocate_external_computed_blocks"):
        _verify_upstream_method_hash(manager_cls, "allocate_external_computed_blocks")
    if hasattr(manager_cls, "get_num_blocks_to_allocate"):
        _verify_upstream_method_hash(manager_cls, "get_num_blocks_to_allocate")
    orig_add = manager_cls.add_local_computed_blocks

    def _needs_fold_checkpoint(mgr: Any, request_id: str, local_tok: int, total_tok: int) -> bool:
        if request_id not in _FOLD_CHECKPOINT_REQS:
            return False
        bs = int(getattr(mgr, "block_size", 0) or 0)
        if bs <= 0 or not getattr(mgr, "prefix_caching", False):
            return False
        if total_tok <= local_tok or total_tok % bs == 0:
            return False
        u = (total_tok // bs) * bs
        return u > local_tok

    def _add_local_computed_blocks(
        self: Any,
        request_id: str,
        new_computed_blocks: Any,
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        if num_local_computed_tokens > 0 and num_external_computed_tokens > 0 and new_computed_blocks:
            orig_add(self, request_id, new_computed_blocks, num_local_computed_tokens, 0)
            return
        orig_add(
            self, request_id, new_computed_blocks, num_local_computed_tokens, num_external_computed_tokens
        )

    manager_cls.add_local_computed_blocks = _add_local_computed_blocks

    orig_resume_idx = getattr(manager_cls, "_decode_resume_block_idx", None)
    if orig_resume_idx is not None:
        def _decode_resume_block_idx_with_prompt(
            self: Any, request_id: str, processed_tokens: int, num_prompt_tokens: int
        ) -> int | None:
            res = orig_resume_idx(self, request_id, processed_tokens, num_prompt_tokens)
            if res is not None:
                return res
            prompt_idx = num_prompt_tokens // self.block_size - 1
            if prompt_idx < 0 or processed_tokens < (prompt_idx + 1) * self.block_size:
                return None
            blocks = self.req_to_blocks.get(request_id, ())
            if prompt_idx >= len(blocks) or blocks[prompt_idx].is_null:
                return None
            if getattr(self, "prefix_caching", False) and prompt_idx in getattr(
                self, "_mid_block_states", {}
            ).get(request_id, ()):
                return None
            return prompt_idx

        manager_cls._decode_resume_block_idx = _decode_resume_block_idx_with_prompt

    orig_get_num = getattr(manager_cls, "get_num_blocks_to_allocate", None)
    orig_alloc_ext = getattr(manager_cls, "allocate_external_computed_blocks", None)
    if orig_get_num is not None and orig_alloc_ext is not None:
        def _get_num_blocks_to_allocate_with_fold(
            self: Any,
            request_id: str,
            num_tokens: int,
            new_computed_blocks: Any,
            total_computed_tokens: int,
            num_local_computed_tokens: int,
            num_tokens_main_model: int,
            *args: Any,
            **kwargs: Any,
        ) -> int:
            n = orig_get_num(
                self,
                request_id,
                num_tokens,
                new_computed_blocks,
                total_computed_tokens,
                num_local_computed_tokens,
                num_tokens_main_model,
                *args,
                **kwargs,
            )
            if (
                request_id not in getattr(self, "_allocated_block_reqs", ())
                and _needs_fold_checkpoint(self, request_id, num_local_computed_tokens, total_computed_tokens)
            ):
                n += 1
            return n

        def _allocate_external_computed_blocks_with_fold(
            self: Any,
            request_id: str,
            num_local_computed_tokens: int,
            num_external_computed_tokens: int,
            record_for_zeroing: bool = True,
            num_tokens_main_model: int = 0,
        ) -> None:
            orig_alloc_ext(
                self,
                request_id,
                num_local_computed_tokens,
                num_external_computed_tokens,
                record_for_zeroing=record_for_zeroing,
                num_tokens_main_model=num_tokens_main_model,
            )
            total_tok = num_local_computed_tokens + num_external_computed_tokens
            if _needs_fold_checkpoint(self, request_id, num_local_computed_tokens, total_tok):
                u_idx = (total_tok // self.block_size) - 1
                req_blocks = self.req_to_blocks.get(request_id)
                if req_blocks is not None and 0 <= u_idx < len(req_blocks) and req_blocks[u_idx].is_null:
                    ckpt_blk = self.block_pool.get_new_blocks(1)[0]
                    req_blocks[u_idx] = ckpt_blk
                    if getattr(self, "_record_new_block_ids", False) and record_for_zeroing:
                        self.new_block_ids.append(ckpt_blk.block_id)

        manager_cls.get_num_blocks_to_allocate = _get_num_blocks_to_allocate_with_fold
        manager_cls.allocate_external_computed_blocks = _allocate_external_computed_blocks_with_fold

    manager_cls._flash_preserve_local_hit = True
    return True


def _install_hisparse_prefix_preservation(pool_cls: Any | None = None) -> bool:
    """Reclaim host-backed unpinned HiSparse resident GPU blocks before prefix-cached blocks.

    Upstream BlockPool.unpin_blocks() appends unpinned host-mirrored resident QSA pages to the
    MRU tail of free_block_queue behind prefix-cached Mamba tips and QSA indexer blocks. Under
    multi-turn agentic workloads, allocating new blocks then evicts an idle agent's Mamba tip
    or indexer blocks while ~1,000 expendable host-backed resident copies sit protected behind
    them. Splicing unhashed unpinned blocks via insert_before_cached() reclaims host-backed
    resident copies first (in FIFO order), while get_num_uncached_free_blocks() stops at watched
    blocks so speculative host->GPU promotion never thrashes active resident pages.
    """
    if pool_cls is None:
        try:
            from vllm.v1.core.block_pool import BlockPool as pool_cls
        except ImportError:
            return False
    if getattr(pool_cls, "_flash_hisparse_prefix_preserve", False):
        return False
    if not hasattr(pool_cls, "unpin_blocks") or not hasattr(pool_cls, "get_num_uncached_free_blocks"):
        return False
    _verify_upstream_method_hash(pool_cls, "unpin_blocks")
    _verify_upstream_method_hash(pool_cls, "get_num_uncached_free_blocks")

    def _unpin_blocks(self: Any, blocks: Any, on_reuse: Any) -> None:
        before_cached: list[Any] = []
        cached_tail: list[Any] = []
        for block in blocks:
            assert block.ref_cnt > 0 and not block.is_null
            block.ref_cnt -= 1
            self._reuse_watchers[block.block_id] = on_reuse
            if block.ref_cnt == 0:
                if block.block_hash is None:
                    before_cached.append(block)
                else:
                    cached_tail.append(block)
        if before_cached:
            self.free_block_queue.insert_before_cached(before_cached)
        if cached_tail:
            self.free_block_queue.append_n(cached_tail)

    def _get_num_uncached_free_blocks(self: Any, limit: int) -> int:
        count = 0
        watchers = self._reuse_watchers
        for block in self.free_block_queue.iter_blocks_after(None):
            if count >= limit or block.block_hash is not None or block.block_id in watchers:
                break
            count += 1
        return count

    pool_cls.unpin_blocks = _unpin_blocks
    pool_cls.get_num_uncached_free_blocks = _get_num_uncached_free_blocks
    pool_cls._flash_hisparse_prefix_preserve = True
    return True


_QUAL_VRAM_WATCH_ENV = "FLASH_QUAL_VRAM_WATCH"
_QUAL_VRAM_INTERVAL_S = 5.0


class _QualVramWatch:
    """Qualification-only in-process VRAM low-water logger (MainThread step boundary, <= 1/5s)."""

    def __init__(
        self,
        *,
        enabled: bool,
        interval_s: float = _QUAL_VRAM_INTERVAL_S,
        clock: Callable[[], float] | None = None,
        mem_get_info: Callable[[], tuple[int, int]] | None = None,
    ) -> None:
        self.enabled = enabled
        self._interval_s = float(interval_s)
        self._clock = clock or time.monotonic
        self._mem_get_info = mem_get_info
        self._last_sample_ts: float | None = None
        self._run_min_free_mib: float | None = None

    @classmethod
    def from_env(cls) -> "_QualVramWatch":
        raw = os.environ.get(_QUAL_VRAM_WATCH_ENV, "0").strip()
        if raw not in ("0", "1"):
            raise ValueError(f"{_QUAL_VRAM_WATCH_ENV} must be '0' or '1', got {raw!r}")
        return cls(enabled=(raw == "1"))

    def maybe_sample(self, worker_ext: Any, *, phase: str) -> float | None:
        if not self.enabled or threading.current_thread() is not threading.main_thread():
            return None
        now = self._clock()
        if self._last_sample_ts is not None and (now - self._last_sample_ts) < self._interval_s:
            return None
        free_b: int
        total_b: int
        if self._mem_get_info is not None:
            free_b, total_b = self._mem_get_info()
        else:
            dev = getattr(worker_ext, "device", None)
            if getattr(dev, "type", "") != "cuda":
                return None
            import torch

            free_b, total_b = torch.cuda.mem_get_info(dev)
        self._last_sample_ts = now
        free_mib = free_b / (1024.0 * 1024.0)
        total_mib = total_b / (1024.0 * 1024.0)
        if self._run_min_free_mib is None or free_mib < self._run_min_free_mib:
            self._run_min_free_mib = free_mib
        rt = getattr(worker_ext, "_prefill_lane", None)
        topo = getattr(rt, "topology", None)
        rank = int(getattr(topo, "global_rank", 0))
        pp = int(getattr(topo, "pp_rank", 0))
        tp = int(getattr(topo, "tp_rank", 0))
        logger.info(
            "[FLASH_QUAL_VRAM] rank=%d pp=%d tp=%d phase=%s min_free_mib=%.1f run_min_free_mib=%.1f total_mib=%.1f",
            rank,
            pp,
            tp,
            phase,
            free_mib,
            self._run_min_free_mib,
            total_mib,
        )
        return free_mib


class PrefillLaneConnector(KVConnectorBase_V1, SupportsHMA):
    """Scheduler + worker KVConnector driving the green-context prefill lane."""

    @classmethod
    def only_restores_canonical_kv(cls, kv_transfer_config: Any) -> bool:
        # Prefill lane computes KV with vLLM's own model forward pass (no foreign bytes).
        return True

    def get_loaded_kv_cache_group_ids(self, request: Any) -> tuple[int, ...]:
        # Prefill lane populates every KV cache group (QSA main, raw/compressed indexer, GDN, PLE).
        cfg = getattr(self, "_kv_cache_config", None)
        groups = getattr(cfg, "kv_cache_groups", None) if cfg is not None else None
        if groups:
            return tuple(range(len(groups)))
        return super().get_loaded_kv_cache_group_ids(request)

    def __init__(self, vllm_config: Any, role: KVConnectorRole, kv_cache_config: Any = None) -> None:
        super().__init__(vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config)
        self.policy = _policy_from_config(vllm_config, kv_cache_config)
        pc = getattr(vllm_config, "parallel_config", None) if vllm_config is not None else None
        world_size = int(getattr(pc, "world_size", 1) or 1)
        self.scheduler = (
            PrefillLaneScheduler(self.policy, expected_workers=world_size)
            if role == KVConnectorRole.SCHEDULER
            else None
        )
        self._pending_cancels: list[str] = []
        self._pending_done_acks: list[str] = []
        self._awaiting_done_ack: set[str] = set()
        self._pending_failed_acks: list[str] = []
        self._awaiting_failed_ack: set[str] = set()
        self._matched_start: dict[str, int] = {}
        self._mm_logged_reqs: set[str] = set()
        self._worker_ext: Any = None
        self._kv_caches: dict[str, Any] = {}
        self._last_receipts: list[dict[str, Any]] = []
        self._failed_recving: set[str] = set()
        self._worker_done_acks: set[str] = set()
        self._worker_failed_acks: set[str] = set()
        self._last_lane_active: bool = False
        self._qual_vram_watch: _QualVramWatch | None = (
            _QualVramWatch.from_env() if role == KVConnectorRole.WORKER else None
        )
        if role == KVConnectorRole.SCHEDULER:
            _install_mamba_local_hit_preservation()
            _install_hisparse_prefix_preservation()
        elif role == KVConnectorRole.WORKER:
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

    @staticmethod
    def _has_mm_or_embeds(request: Any) -> bool:
        # shortcut: prefill lane computes token_ids only (inputs_embeds=None, 1D positions);
        # upgrade to native MM splice + MRoPE positions before routing multimodal prompts here.
        return bool(
            getattr(request, "mm_features", None)
            or getattr(request, "prompt_embeds", None) is not None
        )

    @staticmethod
    def _mm_image_rows(request: Any) -> int:
        total = 0
        for feat in getattr(request, "mm_features", None) or ():
            pos = getattr(feat, "mm_position", None)
            if pos is None:
                continue
            get_n = getattr(pos, "get_num_embeds", None)
            total += int(get_n()) if callable(get_n) else int(getattr(pos, "length", 0) or 0)
        return total

    def _log_mm_bypass(self, request: Any, num_computed_tokens: int) -> None:
        req_id = str(getattr(request, "request_id", ""))
        logged = getattr(self, "_mm_logged_reqs", None)
        if logged is not None:
            if req_id in logged:
                return
            if len(logged) >= 4096:
                logged.clear()
            logged.add(req_id)
        req_hash = hashlib.sha256(req_id.encode("utf-8")).hexdigest()[:12]
        logger.info(
            "[FLASH_MM_BYPASS] req_hash=%s num_prompt_tokens=%d num_computed_tokens=%d image_rows=%d",
            req_hash,
            int(getattr(request, "num_prompt_tokens", 0)),
            int(num_computed_tokens),
            self._mm_image_rows(request),
        )

    def may_load_async(self, request: Any) -> bool:
        if self.scheduler is None or self._has_mm_or_embeds(request):
            return False
        return self.scheduler.eligible_tokens(request.num_prompt_tokens, request.num_computed_tokens) > 0

    def get_num_new_matched_tokens(self, request: Any, num_computed_tokens: int) -> tuple[int | None, bool]:
        if self.scheduler is None:
            return 0, False
        if self._has_mm_or_embeds(request):
            _FOLD_CHECKPOINT_REQS.discard(request.request_id)
            self._log_mm_bypass(request, num_computed_tokens)
            return 0, False
        n = self.scheduler.eligible_tokens(request.num_prompt_tokens, num_computed_tokens)
        if n <= 0:
            _FOLD_CHECKPOINT_REQS.discard(request.request_id)
            return 0, False
        # Record pre-external computed count: under async scheduling (defer_load=True),
        # vLLM advances request.num_computed_tokens before calling update_state_after_alloc.
        loc = int(num_computed_tokens)
        self._matched_start[request.request_id] = loc
        align = self.scheduler.policy.block_align_tokens
        total = loc + int(n)
        if (
            self.scheduler.policy.fold_tail
            and align > 0
            and total % align != 0
            and (total // align) * align > loc
        ):
            _FOLD_CHECKPOINT_REQS.add(request.request_id)
        else:
            _FOLD_CHECKPOINT_REQS.discard(request.request_id)
        return n, True

    def update_state_after_alloc(self, request: Any, blocks: Any, num_external_tokens: int) -> None:
        _FOLD_CHECKPOINT_REQS.discard(request.request_id)
        if self.scheduler is None or num_external_tokens <= 0:
            self._matched_start.pop(request.request_id, None)
            return
        raw_toks = getattr(request, "prompt_token_ids", None)
        tok_tuple = tuple(int(t) for t in raw_toks) if raw_toks is not None else ()
        groups = _extract_block_ids_by_group(blocks)
        fallback_start = min(
            int(request.num_computed_tokens),
            max(0, int(request.num_prompt_tokens) - 1 - int(num_external_tokens)),
        )
        start_computed = self._matched_start.pop(request.request_id, fallback_start)
        self.scheduler.register(
            req_id=request.request_id,
            prompt_len=request.num_prompt_tokens,
            num_computed_tokens=start_computed,
            num_lane_tokens=num_external_tokens,
            block_ids=groups[0] if groups else (),
            prompt_token_ids=tok_tuple,
            block_ids_by_group=groups,
        )

    def build_connector_meta(self, scheduler_output: Any) -> PrefillLaneMetadata:
        if self.scheduler is None:
            return PrefillLaneMetadata()
        deadline_err = self.scheduler.check_deadlines()
        if deadline_err is not None:
            logger.critical("FATAL %s", deadline_err)
            raise PrefillLaneDeadlineError(deadline_err)
        dispatches = tuple(self.scheduler.plan_dispatches())
        cancels = tuple(self._pending_cancels)
        self._pending_cancels.clear()
        done_acks = tuple(self._pending_done_acks)
        self._pending_done_acks.clear()
        failed_acks = tuple(self._pending_failed_acks)
        self._pending_failed_acks.clear()
        assert not (set(done_acks) & set(failed_acks)), (
            f"done_acks and failed_acks must be disjoint: {set(done_acks) & set(failed_acks)}"
        )
        return PrefillLaneMetadata(
            dispatches=dispatches,
            cancellations=cancels,
            done_acks=done_acks,
            failed_acks=failed_acks,
            has_active_work=self.scheduler.has_active_work(),
        )

    def update_connector_output(self, connector_output: Any) -> None:
        if self.scheduler is None or connector_output is None:
            return
        meta = getattr(connector_output, "kv_connector_worker_meta", None)
        if meta is not None:
            for receipt in getattr(meta, "receipts", ()):
                self.scheduler.on_chunk_complete(
                    receipt["req_id"],
                    receipt["generation"],
                    receipt["end_token"],
                    ok=receipt.get("ok", True),
                    rank=receipt.get("rank"),
                )
        # Consume terminal scheduler state on every update and broadcast lockstep worker
        # acks so upstream KVOutputAggregator publishes finished_recving / failed_recving
        # BEFORE MultiConnector.update_connector_output invokes sibling connectors
        # (HiSparseConnector runs at index 0 and relies on finished_recving to call
        # coordinator.finish_host_import()). Only lane-complete rids (recving) use
        # done_acks (failed=False); cancelled/freed and failed rids both use failed_acks
        # (finished_recving + failed_recving) so HiSparse never publishes partial host prefixes.
        recving, freed = self.scheduler.take_finished()
        failed = self.scheduler.take_failed()
        if freed and self._pending_cancels:
            self._pending_cancels = [rid for rid in self._pending_cancels if rid not in freed]
        awaiting_done = self._awaiting_done_ack
        awaiting_failed = self._awaiting_failed_ack
        for rid in sorted(recving):
            if rid not in awaiting_done and rid not in awaiting_failed:
                self._pending_done_acks.append(rid)
                awaiting_done.add(rid)
        for rid in sorted(freed | failed):
            if rid not in awaiting_failed and rid not in awaiting_done:
                self._pending_failed_acks.append(rid)
                awaiting_failed.add(rid)
        reported_recv = set(getattr(connector_output, "finished_recving", None) or ())
        acked_done = reported_recv & awaiting_done
        awaiting_done.difference_update(acked_done)
        reported_failed = set(getattr(connector_output, "failed_recving", None) or ())
        acked_failed = (reported_recv & reported_failed) & awaiting_failed
        awaiting_failed.difference_update(acked_failed)

        def _blocked(rid: str) -> bool:
            return (
                self.scheduler.has_job(rid)  # type: ignore[union-attr]
                or rid in awaiting_done
                or rid in awaiting_failed
            )

        # Filtering and blocking only: workers alone report completions via lockstep acks.
        final_recv: set[str] = set()
        if hasattr(connector_output, "finished_recving"):
            cur_recv = {rid for rid in (connector_output.finished_recving or ()) if not _blocked(rid)}
            final_recv = cur_recv
            connector_output.finished_recving = cur_recv or None
        if hasattr(connector_output, "finished_sending"):
            cur_send = {rid for rid in (connector_output.finished_sending or ()) if not _blocked(rid)}
            cur_send -= final_recv
            connector_output.finished_sending = cur_send or None

    def request_finished(self, request: Any, block_ids: list[int]) -> tuple[bool, dict[str, Any] | None]:
        return self._finish_request(request.request_id)

    def request_finished_all_groups(
        self, request: Any, block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        return self._finish_request(request.request_id)

    def _finish_request(self, req_id: str) -> tuple[bool, dict[str, Any] | None]:
        self._matched_start.pop(req_id, None)
        _FOLD_CHECKPOINT_REQS.discard(req_id)
        logged = getattr(self, "_mm_logged_reqs", None)
        if logged is not None:
            logged.discard(req_id)
        if self.scheduler is None:
            return False, None
        must_defer = self.scheduler.cancel(req_id)
        if must_defer:
            if self.scheduler.has_job(req_id):
                self._pending_cancels.append(req_id)
            else:
                # Queued / between-chunks cancel (0 in-flight writes): release via lockstep
                # failed_acks (finished_recving + failed_recving) so HiSparse pops _pending_imports
                # without publishing an empty/partial prefix and Scheduler clears _aborted_kv_loads.
                self.scheduler.consume_deferred_free(req_id)
                if req_id not in self._awaiting_failed_ack and req_id not in self._awaiting_done_ack:
                    self._pending_failed_acks.append(req_id)
                    self._awaiting_failed_ack.add(req_id)
            return True, None
        if req_id in self._pending_done_acks:
            # Cancelled before done_acks was broadcast: convert to failed_acks so cancelled
            # request never publishes host blocks.
            self._pending_done_acks = [r for r in self._pending_done_acks if r != req_id]
            self._awaiting_done_ack.discard(req_id)
            if req_id not in self._awaiting_failed_ack:
                self._pending_failed_acks.append(req_id)
                self._awaiting_failed_ack.add(req_id)
            return True, None
        if req_id in self._awaiting_done_ack or req_id in self._awaiting_failed_ack:
            return True, None
        return False, None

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
        self._last_lane_active = bool(meta.has_active_work or meta.dispatches)
        if (meta.done_acks or meta.failed_acks) and not getattr(meta, "_flash_acks_applied", False):
            meta._flash_acks_applied = True
            if meta.done_acks:
                self._worker_done_acks.update(meta.done_acks)
            if meta.failed_acks:
                self._worker_failed_acks.update(meta.failed_acks)
        if getattr(meta, "_flash_applied", False):
            return
        meta._flash_applied = True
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
            watch = getattr(self, "_qual_vram_watch", None)
            if watch is not None and watch.enabled:
                phase = (
                    "load"
                    if getattr(self, "_last_lane_active", False)
                    else ("drain" if finished_req_ids else "hold")
                )
                watch.maybe_sample(self._worker_ext, phase=phase)
            receipts = self._worker_ext.poll_completed_chunks()
            self._last_receipts.extend(receipts)
            # Workers never emit raw chunk completions/cancellations/failures into
            # rankless KVOutputAggregator. Only scheduler-broadcast done_acks and
            # failed_acks (sent after all distinct ranks complete/drain) emit lockstep
            # finished_recving / failed_recving across every worker so KVOutputAggregator
            # publishes them before MultiConnector invokes HiSparseConnector (index 0).
            done_acks = set(self._worker_done_acks)
            self._worker_done_acks.clear()
            failed_acks = set(self._worker_failed_acks)
            self._worker_failed_acks.clear()
            self._failed_recving.update(failed_acks)
            all_recving = done_acks | failed_acks
            return None, (all_recving or None)
        if self.scheduler is not None:
            recving, freed = self.scheduler.take_finished()
            failed = self.scheduler.take_failed()
            self._failed_recving.update(failed)
            return (freed or None), ((recving | failed) or None)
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
