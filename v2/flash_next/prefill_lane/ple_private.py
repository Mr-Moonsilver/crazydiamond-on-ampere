"""Thread-local private host-staged PLE buffers for the prefill lane.

Qwen4ExpPLEHostStagedEmbedding keeps a single set of staging tensors sized to
`max_num_batched_tokens` (e.g. 1024) and bound into decode CUDA graphs. Calling
`stage_host_rows()` from the prefill thread would both race with decode and fail
when chunk_tokens (e.g. 1600 or 3344) exceeds max_num_batched_tokens.

This module installs a thread-local override on `staged_rows()` so:
- The main decode thread takes the untouched original path (zero overhead, fixed
  CUDA graph buffer addresses).
- The background prefill thread gathers from read-only CPU embedding tables into
  its own private pinned host + GPU staging buffers on the prefill stream.
"""

from __future__ import annotations

import contextlib
import sys
import threading
from typing import Any, Iterator

_PLE_TLS = threading.local()
_FC_TLS = threading.local()
_PP_TLS = threading.local()


def install_thread_local_pp_group(ps_mod: Any | None = None) -> bool:
    """Make vllm.distributed.parallel_state.single_pp_stage() thread-local.

    Upstream MTP drafting on the last PP stage enters `single_pp_stage()`, which
    mutates process-global `_PP = _PP_SINGLE_STAGE` (`is_first_rank=True`). When
    the prefill-lane thread concurrently runs `Qwen4ExpModel.forward()` on PP1,
    it sees `is_first_rank == True`, skips `intermediate_tensors`, passes 1D
    `input_ids` through `PPMissingLayer`, and crashes at `hc.py:73`.
    """
    if ps_mod is None:
        try:
            from vllm.distributed import parallel_state as ps_mod
        except ImportError:
            return False
    if not hasattr(ps_mod, "single_pp_stage") or not hasattr(ps_mod, "get_pp_group"):
        return False
    if getattr(ps_mod, "_flash_tl_pp_installed", False):
        orig_get = ps_mod._flash_orig_get_pp_group
        orig_single = ps_mod._flash_orig_single_pp_stage
        orig_in_single = getattr(ps_mod, "_flash_orig_in_single_pp_stage", None)
    else:
        orig_get = ps_mod.get_pp_group
        orig_single = ps_mod.single_pp_stage
        orig_in_single = getattr(ps_mod, "in_single_pp_stage", None)

        def _get_pp_group() -> Any:
            override = getattr(_PP_TLS, "pp", None)
            if override is not None:
                return override
            return orig_get()

        @contextlib.contextmanager
        def _single_pp_stage() -> Iterator[None]:
            single = getattr(ps_mod, "_PP_SINGLE_STAGE", None)
            cur = getattr(_PP_TLS, "pp", None) or getattr(ps_mod, "_PP", None)
            if single is None or cur is single:
                yield
                return
            prev = getattr(_PP_TLS, "pp", None)
            _PP_TLS.pp = single
            try:
                yield
            finally:
                _PP_TLS.pp = prev

        def _in_single_pp_stage() -> bool:
            single = getattr(ps_mod, "_PP_SINGLE_STAGE", None)
            cur = getattr(_PP_TLS, "pp", None) or getattr(ps_mod, "_PP", None)
            return single is not None and cur is single

        ps_mod._flash_orig_get_pp_group = orig_get
        ps_mod._flash_orig_single_pp_stage = orig_single
        ps_mod._flash_orig_in_single_pp_stage = orig_in_single
        ps_mod.get_pp_group = _get_pp_group
        ps_mod.single_pp_stage = _single_pp_stage
        if orig_in_single is not None:
            ps_mod.in_single_pp_stage = _in_single_pp_stage
        ps_mod._flash_tl_pp_installed = True

    new_get = ps_mod.get_pp_group
    new_single = ps_mod.single_pp_stage
    new_in_single = getattr(ps_mod, "in_single_pp_stage", None)
    for mod in list(sys.modules.values()):
        d = getattr(mod, "__dict__", None)
        if not isinstance(d, dict):
            continue
        for k, v in list(d.items()):
            if v is orig_get:
                d[k] = new_get
            elif v is orig_single:
                d[k] = new_single
            elif orig_in_single is not None and v is orig_in_single:
                d[k] = new_in_single
    return True


def install_thread_local_forward_context(fc_mod: Any | None = None) -> bool:
    """Make vllm.forward_context thread-local so concurrent decode and prefill threads never race."""
    import sys

    if fc_mod is None:
        try:
            import vllm.forward_context as fc_mod
        except ImportError:
            return False

    orig_get = getattr(fc_mod, "_flash_orig_get_forward_context", None) or fc_mod.get_forward_context
    orig_avail = (
        getattr(fc_mod, "_flash_orig_is_forward_context_available", None)
        or fc_mod.is_forward_context_available
    )
    orig_override = (
        getattr(fc_mod, "_flash_orig_override_forward_context", None)
        or fc_mod.override_forward_context
    )

    if not getattr(fc_mod, "_flash_tl_fc_installed", False):
        def _get_forward_context() -> Any:
            ctx = getattr(_FC_TLS, "ctx", None)
            if ctx is None:
                ctx = getattr(fc_mod, "_forward_context", None)
            assert ctx is not None, (
                "Forward context is not set. "
                "Please use `set_forward_context` to set the forward context."
            )
            return ctx

        def _is_forward_context_available() -> bool:
            return (
                getattr(_FC_TLS, "ctx", None) is not None
                or getattr(fc_mod, "_forward_context", None) is not None
            )

        @contextlib.contextmanager
        def _override_forward_context(forward_context: Any) -> Iterator[None]:
            prev = getattr(_FC_TLS, "ctx", None)
            _FC_TLS.ctx = forward_context
            try:
                yield
            finally:
                _FC_TLS.ctx = prev

        fc_mod._flash_orig_get_forward_context = orig_get
        fc_mod._flash_orig_is_forward_context_available = orig_avail
        fc_mod._flash_orig_override_forward_context = orig_override
        fc_mod.get_forward_context = _get_forward_context
        fc_mod.is_forward_context_available = _is_forward_context_available
        fc_mod.override_forward_context = _override_forward_context
        fc_mod._flash_tl_fc_installed = True

    new_get = fc_mod.get_forward_context
    new_avail = fc_mod.is_forward_context_available
    new_override = fc_mod.override_forward_context
    # Always re-scan sys.modules so late-imported model/attention modules get rebound too.
    for mod in list(sys.modules.values()):
        d = getattr(mod, "__dict__", None)
        if not isinstance(d, dict):
            continue
        for k, v in list(d.items()):
            if v is orig_get:
                d[k] = new_get
            elif v is orig_avail:
                d[k] = new_avail
            elif v is orig_override:
                d[k] = new_override
    return True


def install_thread_local_ple_router(cls: type[Any]) -> bool:
    """Install a thread-local dispatch shim on Qwen4ExpPLEHostStagedEmbedding.staged_rows."""
    if getattr(cls, "_flash_ple_router_installed", False):
        return False
    orig_staged_rows = cls.staged_rows

    def _routed_staged_rows(self: Any, num_tokens: int) -> Any:
        override = getattr(_PLE_TLS, "staged", None)
        if override is not None:
            hit = override.get(id(self))
            if hit is not None:
                return hit[:num_tokens]
        return orig_staged_rows(self, num_tokens)

    cls.staged_rows = _routed_staged_rows  # type: ignore[method-assign]
    cls._flash_ple_router_installed = True
    return True


@contextlib.contextmanager
def use_prefill_ple_staged(staged_by_id: dict[int, Any]) -> Iterator[None]:
    prev = getattr(_PLE_TLS, "staged", None)
    _PLE_TLS.staged = staged_by_id
    try:
        yield
    finally:
        _PLE_TLS.staged = prev


def install_thread_local_ple_prefetch_router(cls: type[Any]) -> bool:
    """Route pinned-host PLE prefetch modules to sync_lookup() on the prefill thread.

    Decode keeps its overlapped _prefetch_stream/_prefetch_buffer untouched; the
    prefill thread skips start_prefetch() and performs a synchronous UVA lookup
    on its own prefill stream without touching decode's 1024-token prefetch buffer.
    """
    if getattr(cls, "_flash_ple_prefetch_router_installed", False):
        return False
    orig_start = cls.start_prefetch
    orig_forward = cls.forward

    def _routed_start_prefetch(self: Any, *args: Any, **kwargs: Any) -> Any:
        if getattr(_PLE_TLS, "prefill_sync_prefetch", False):
            return None
        return orig_start(self, *args, **kwargs)

    def _routed_forward(
        self: Any,
        hidden_states: Any,
        input_ids: Any,
        query_start_loc: Any,
        ngram_context: Any,
    ) -> Any:
        if getattr(_PLE_TLS, "prefill_sync_prefetch", False):
            emb = getattr(self, "ngram_embedding", None)
            if emb is not None and getattr(emb, "supports_prefetch", False):
                ngram_ids = self.compute_ngram_ids(input_ids, query_start_loc, ngram_context)
                embeddings = emb.sync_lookup(ngram_ids).flatten(-2)
                if getattr(self, "use_sequence_parallel", False):
                    return self._sp_shard_embeddings(embeddings)
                return embeddings
        return orig_forward(self, hidden_states, input_ids, query_start_loc, ngram_context)

    cls.start_prefetch = _routed_start_prefetch  # type: ignore[method-assign]
    cls.forward = _routed_forward  # type: ignore[method-assign]
    cls._flash_ple_prefetch_router_installed = True
    return True


def install_thread_local_shared_experts_router(cls: type[Any]) -> bool:
    """Isolate MoE SharedExperts on the prefill thread (sync on prefill stream + TLS _output).

    Upstream SharedExperts stores its result in a shared `self._output[0]` slot and may
    dispatch on a shared aux CUDA stream, which races whenever decode and prefill execute
    MoE layers concurrently and leaks prefill work outside the prefill green context.
    """
    if getattr(cls, "_flash_se_router_installed", False):
        return False
    orig_disable = cls._disable_shared_experts_overlap

    @property  # type: ignore[misc]
    def _routed_disable_overlap(self: Any) -> bool:
        if getattr(_PLE_TLS, "prefill_sync_prefetch", False):
            return True
        if isinstance(orig_disable, property):
            return bool(orig_disable.fget(self))  # type: ignore[misc]
        return bool(orig_disable)

    cls._disable_shared_experts_overlap = _routed_disable_overlap  # type: ignore[assignment]
    install_thread_local_buffer_router(cls, "_output", "se_output")
    cls._flash_se_router_installed = True
    return True


_UNSET = object()


def install_thread_local_buffer_router(cls: type[Any], attr_name: str, tls_key: str) -> bool:
    """Install a thread-local descriptor for a shared model scratch buffer (e.g. topk_indices_buffer)."""
    flag = f"_flash_tl_buf_{attr_name}"
    if getattr(cls, flag, False):
        return False
    store_key = f"_flash_decode_{attr_name}"

    def _get(self: Any) -> Any:
        override = getattr(_PLE_TLS, tls_key, _UNSET)
        if override is not _UNSET:
            return override
        d = self.__dict__
        if store_key in d:
            return d[store_key]
        return d.get(attr_name)

    def _set(self: Any, value: Any) -> None:
        if getattr(_PLE_TLS, tls_key, _UNSET) is not _UNSET:
            return
        self.__dict__[store_key] = value

    setattr(cls, attr_name, property(_get, _set))
    setattr(cls, flag, True)
    return True


def install_thread_local_map_router(cls: type[Any], attr_name: str, tls_key: str) -> bool:
    """Install a thread-local per-object mapping descriptor (e.g. QSA HiSparse index_group)."""
    flag = f"_flash_tl_map_{attr_name}"
    if getattr(cls, flag, False):
        return False
    store_key = f"_flash_decode_{attr_name}"

    def _get(self: Any) -> Any:
        d = self.__dict__
        orig = d[store_key] if store_key in d else d.get(attr_name)
        mapping = getattr(_PLE_TLS, tls_key, None)
        if mapping is not None and orig is not None:
            hit = mapping.get(id(orig))
            if hit is not None:
                return hit
        return orig

    def _set(self: Any, value: Any) -> None:
        if getattr(_PLE_TLS, tls_key, None) is not None:
            return
        self.__dict__[store_key] = value

    setattr(cls, attr_name, property(_get, _set))
    setattr(cls, flag, True)
    return True


class _PrefillHiSparseCache:
    """Thread-private HiSparseCacheHandle shim: writes chunks to host_cache via GPU scratch."""

    all_context_pages_resident = False

    def __init__(self, orig_group: Any, scratch_gpu: Any, linear_slots: Any) -> None:
        self._orig_group = orig_group
        self._scratch_gpu = scratch_gpu
        self._linear_slots = linear_slots
        self._num_tokens = 0

    @property
    def runtime(self) -> Any:
        return self._orig_group.cache(0).runtime

    def write_target(self, num_input_rows: int, num_slot_rows: int) -> tuple[Any, Any, int]:
        num_rows = min(num_input_rows, num_slot_rows, self._num_tokens)
        return self._scratch_gpu, self._linear_slots[:num_rows], num_rows

    def finish_kv_update(self) -> None:
        spans = getattr(_PLE_TLS, "hisparse_host_writes", None)
        if not spans or self._num_tokens <= 0:
            return
        import torch

        rt = self.runtime
        host_cache = rt.host_cache
        row_bytes = int(host_cache.shape[-1]) * int(host_cache.element_size())
        scratch_base = int(self._scratch_gpu.data_ptr())
        host_base = int(host_cache.data_ptr())
        src_ptrs = torch.tensor(
            [scratch_base + src_off * row_bytes for src_off, _dst, _cnt in spans],
            dtype=torch.int64,
        )
        dst_ptrs = torch.tensor(
            [host_base + dst_row * row_bytes for _src, dst_row, _cnt in spans],
            dtype=torch.int64,
        )
        sizes = torch.tensor(
            [cnt * row_bytes for _src, _dst, cnt in spans],
            dtype=torch.int64,
        )
        rt.backend.swap_blocks_batch(src_ptrs, dst_ptrs, sizes)


_SPARSE_PREFILL_MAX_TOKENS = 98304  # 98,304 * 512 B = 48.0 MiB fixed prefill-lane staging buffer (= 24,576 blocks @ cr=4)
_FG_SPARSE_PREFILL_MAX_TOKENS = 65536  # 65,536 * 512 B = 32.0 MiB fixed foreground tail-prefill buffer (separate thread!)
_FG_SPARSE_SCRATCH_BY_GROUP: dict[int, _SparsePrefillScratch] = {}


class _SparsePrefillScratch:
    """Worker-shared fixed GPU staging buffer for sparse QSA HiSparse prefill."""

    def __init__(self, max_blocks: int, compress_ratio: int, row_width: int, dtype: Any, device: Any) -> None:
        import torch

        self.max_blocks = int(max_blocks)
        self.compress_ratio = int(compress_ratio)
        self.staged_buf = torch.empty((self.max_blocks, self.compress_ratio, int(row_width)), dtype=dtype, device=device)
        self.dst_rows = torch.arange(self.max_blocks * self.compress_ratio, dtype=torch.int32, device=device).view(1, -1)
        self.compact_ids = torch.arange(self.max_blocks, dtype=torch.int32, device=device)
        self.group_offsets = torch.arange(self.compress_ratio, dtype=torch.int64, device=device)
        self.zero_req_ids = torch.zeros(self.max_blocks, dtype=torch.int32, device=device)
        # Pre-allocate compact_bt at startup (256 KiB, covers up to 262k tokens at compress_ratio=4);
        # never lazily store a runtime GPU tensor on self, which would pin a 100+ MiB allocator segment.
        self.compact_bt_width = 65536
        self.compact_bt = torch.full((1, self.compact_bt_width), -1, dtype=torch.int32, device=device)
        self.slice_hint: int = 0

    def get_compact_bt(self, width: int, device: Any) -> Any:
        import torch

        w = int(width)
        if w <= self.compact_bt_width:
            return self.compact_bt[:, :w]
        return torch.full((1, w), -1, dtype=torch.int32, device=device)

    def get_zero_req_ids(self, n: int, device: Any) -> Any:
        import torch

        if n <= int(self.zero_req_ids.shape[0]):
            return self.zero_req_ids[:n]
        return torch.zeros(n, dtype=torch.int32, device=device)


class _PrefillHiSparseIndexGroup:
    """Race-free HiSparseMLAIndexGroup shim for background prefill chunks.

    Writes new K/V directly to this request's exclusive host_cache blocks via a shared
    3.2 MiB GPU scratch buffer + swap_blocks_batch on the prefill stream, then stages
    ONLY the QSA-selected compressed blocks into a fixed 17 MiB GPU buffer.
    """

    def __init__(
        self,
        orig_group: Any,
        scratch_gpu: Any,
        linear_slots: Any,
        sparse_scratch: _SparsePrefillScratch | None = None,
    ) -> None:
        self._orig_group = orig_group
        self._cache = _PrefillHiSparseCache(orig_group, scratch_gpu, linear_slots)
        self._sparse_scratch = sparse_scratch

    def cache(self, layer_index: int) -> _PrefillHiSparseCache:
        return self._cache

    def prepare_for_batch(self, layer_index: int, attn_metadata: Any) -> None:
        self._cache._num_tokens = int(getattr(attn_metadata, "num_actual_tokens", 0))
        # Ensure even a 1-token tail prefill chunk uses the prefill path, never decode hot cache.
        attn_metadata.num_decode_tokens = 0
        attn_metadata.num_decodes = 0

    def stage_prefill_rows(
        self, layer_index: int, kv_cache: Any, attn_metadata: Any
    ) -> tuple[Any, Any, Any]:
        plan = attn_metadata.prefill.host_staging_plan
        staged = self._cache.runtime.gather_prefill_cache(kv_cache, plan, resident_cache=None)
        req_ids = attn_metadata.req_id_per_token[attn_metadata.num_decode_tokens :]
        return staged, plan.block_table, req_ids


def _run_sparse_qsa_for_single_req(
    *,
    scratch: _SparsePrefillScratch,
    rt: Any,
    impl: Any,
    layer: Any,
    query: Any,
    block_indices: Any,
    positions: Any,
    host_bt: Any,
    block_size: int,
    use_prefill_config: bool,
    out: Any,
    output_gate: Any,
    kv_view: Any,
    res_cache: Any = None,
    res_bt: Any = None,
    res_bs: int = 0,
) -> None:
    """Iterative fixed-VRAM sparse QSA prefill for one request slice (0 ref-cycles, 0 dynamic staging)."""
    import torch

    num_tokens = int(query.shape[0])
    if num_tokens <= 0:
        return
    compress_ratio = scratch.compress_ratio
    bt_cols = int(host_bt.shape[0])
    max_comp_blocks = (bt_cols * block_size + compress_ratio - 1) // compress_ratio
    compact_bt = scratch.get_compact_bt(max_comp_blocks, query.device)
    staged_buf = scratch.staged_buf
    max_blocks = scratch.max_blocks
    dst_rows = scratch.dst_rows
    compact_ids = scratch.compact_ids
    group_offsets = scratch.group_offsets
    host_cache_2d = rt.host_cache.view(-1, int(rt.row_width))
    res_cols = int(res_bt.shape[0]) if res_bt is not None else 0

    hint = scratch.slice_hint
    if 0 < hint < num_tokens:
        pending: list[tuple[int, int]] = [(i, min(num_tokens, i + hint)) for i in range(0, num_tokens, hint)]
        pending.reverse()
    else:
        pending = [(0, num_tokens)]
    while pending:
        s, e = pending.pop()
        bi = block_indices[s:e]
        pos = positions[s:e]
        cand = torch.cat((bi.reshape(-1), (pos // compress_ratio).to(torch.int32)))
        u = torch.unique(cand)
        u = u[(u >= 0) & (u < max_comp_blocks)]
        num_u = int(u.numel())
        if num_u == 0:
            continue
        if num_u > max_blocks and (e - s) > 1:
            mid = s + (e - s) // 2
            scratch.slice_hint = max(1, mid - s)
            pending.append((mid, e))
            pending.append((s, mid))
            continue
        if num_u > max_blocks:
            raise RuntimeError(f"QSA sparse prefill slice needs {num_u} blocks > buffer {max_blocks}")
        if scratch.slice_hint > 0 and (e - s) >= scratch.slice_hint and num_u <= max_blocks // 2:
            scratch.slice_hint = min(num_tokens, scratch.slice_hint * 2)
        tok = u.to(torch.int64)[:, None] * compress_ratio + group_offsets[None, :]
        blk_col = tok // block_size
        blk_off = tok % block_size
        in_bounds = blk_col < bt_cols
        host_blk = host_bt[blk_col.clamp(max=bt_cols - 1)].to(torch.int64)
        valid_host = in_bounds & (host_blk > 0)
        staged = staged_buf[:num_u]
        if res_bt is not None and res_cache is not None and res_bs > 0 and res_cols > 0:
            res_col = tok // res_bs
            res_off = tok % res_bs
            res_in = res_col < res_cols
            res_blk = res_bt[res_col.clamp(max=res_cols - 1)].to(torch.int64)
            res_hit = res_in & (res_blk > 0) & valid_host
            if bool(res_hit.any()):
                res_rows = res_cache[res_blk.clamp(min=0), res_off]
                res_rows = res_rows.reshape(num_u, compress_ratio, -1)
                if res_rows.dtype != staged.dtype:
                    res_rows = res_rows.contiguous().view(staged.dtype)
                staged.copy_(res_rows)
                host_needed = valid_host & (~res_hit)
            else:
                host_needed = valid_host
        else:
            host_needed = valid_host
        row_ids = torch.where(host_needed, host_blk * block_size + blk_off, -1).reshape(1, -1).to(torch.int32)
        miss_mask = host_needed.reshape(1, -1).to(torch.int32)
        n_rows = num_u * compress_ratio
        rt.cache_ops.hisparse_gather_plan(
            host_cache_2d,
            staged,
            row_ids,
            dst_rows[:, :n_rows],
            miss_mask,
        )
        u_i64 = u.to(torch.int64)
        compact_bt[0, u_i64] = compact_ids[:num_u]
        try:
            impl.attend(
                layer,
                query[s:e],
                kv_view(staged),
                bi,
                compact_bt,
                scratch.get_zero_req_ids(e - s, query.device),
                use_prefill_config,
                out[s:e],
                output_gate[s:e],
                positions=pos,
            )
        finally:
            compact_bt[0, u_i64] = -1


def _run_prefill_hisparse_qsa_attention(
    orig_fn: Any,
    impl: Any,
    group: _PrefillHiSparseIndexGroup,
    layer: Any,
    query: Any,
    block_indices: Any,
    positions: Any,
    metadata: Any,
    token_to_req: Any,
    use_prefill_config: bool,
    out: Any,
    output_gate: Any,
    kv_view: Any,
) -> None:
    """Sparse prefill staging for background prefill-lane chunks (single request per chunk)."""
    scratch = group._sparse_scratch
    compress_ratio = int(getattr(getattr(layer, "indexer", None), "compress_ratio", 0))
    if (
        scratch is None
        or compress_ratio != scratch.compress_ratio
        or int(getattr(metadata, "num_decode_tokens", 0)) != 0
        or int(metadata.block_table.shape[0]) != 1
    ):
        orig_fn(
            impl, group, layer, query, block_indices, positions, metadata,
            token_to_req, use_prefill_config, out, output_gate, kv_view,
        )
        return
    if getattr(metadata, "prefill", None) is not None:
        metadata.prefill = None
    _run_sparse_qsa_for_single_req(
        scratch=scratch,
        rt=group._cache.runtime,
        impl=impl,
        layer=layer,
        query=query,
        block_indices=block_indices,
        positions=positions,
        host_bt=metadata.block_table[0],
        block_size=int(metadata.block_size),
        use_prefill_config=use_prefill_config,
        out=out,
        output_gate=output_gate,
        kv_view=kv_view,
    )


def _run_foreground_hisparse_qsa_attention(
    orig_fn: Any,
    scratch: _SparsePrefillScratch,
    impl: Any,
    group: Any,
    layer: Any,
    query: Any,
    block_indices: Any,
    positions: Any,
    metadata: Any,
    token_to_req: Any,
    use_prefill_config: bool,
    out: Any,
    output_gate: Any,
    kv_view: Any,
) -> None:
    """Sparse prefill staging for foreground tail/mixed prefill (avoids 88+ MiB gather_prefill_cache OOM)."""
    num_tokens = int(query.shape[0])
    num_decode_tokens = int(getattr(metadata, "num_decode_tokens", 0))
    cache = group.cache(0)
    compress_ratio = int(getattr(getattr(layer, "indexer", None), "compress_ratio", 0))
    if (
        num_decode_tokens >= num_tokens
        or getattr(cache, "all_context_pages_resident", False)
        or compress_ratio != scratch.compress_ratio
    ):
        orig_fn(
            impl, group, layer, query, block_indices, positions, metadata,
            token_to_req, use_prefill_config, out, output_gate, kv_view,
        )
        return
    if num_decode_tokens > 0:
        # Delegate decode tokens [0:num_decode_tokens] to upstream's hot-cache decode path untouched.
        orig_fn(
            impl,
            group,
            layer,
            query[:num_decode_tokens],
            block_indices[:num_decode_tokens],
            positions[:num_decode_tokens],
            metadata,
            token_to_req[:num_decode_tokens],
            use_prefill_config,
            out[:num_decode_tokens],
            output_gate[:num_decode_tokens],
            kv_view,
        )
    rt = cache.runtime
    res_view = getattr(cache, "view", None)
    res_cache = getattr(res_view, "cache", None) if res_view is not None else None
    res_bs = int(getattr(res_view, "block_size", 0)) if res_view is not None else 0
    res_bt_all = getattr(cache, "block_table", None)
    state_indices = getattr(rt, "request_state_indices", None)
    block_size = int(metadata.block_size)

    # Walk contiguous per-request spans in [num_decode_tokens:num_tokens]; cache per-step
    # on metadata so .tolist()/.item() GPU->CPU syncs happen once per step instead of per QSA layer.
    # Safe ONLY because Qwen4ExpQSAHiSparseMetadataBuilder.build() allocates a fresh metadata object
    # on every step (never mutated across steps).
    cache_key = (num_decode_tokens, num_tokens, id(state_indices), id(metadata.req_id_per_token))
    cached = getattr(metadata, "_flash_fg_spans", None)
    if cached is not None and cached[0] == cache_key:
        spans = cached[1]
    else:
        req_list = metadata.req_id_per_token[num_decode_tokens:num_tokens].tolist()
        spans = []
        span_start = 0
        total_pf = len(req_list)
        while span_start < total_pf:
            req_id = int(req_list[span_start])
            span_end = span_start + 1
            while span_end < total_pf and int(req_list[span_end]) == req_id:
                span_end += 1
            st_idx = int(state_indices[req_id].item()) if state_indices is not None else -1
            spans.append((req_id, num_decode_tokens + span_start, num_decode_tokens + span_end, st_idx))
            span_start = span_end
        try:
            metadata._flash_fg_spans = (cache_key, spans)
        except Exception:
            pass
    for req_id, s, e, st_idx in spans:
        res_bt = res_bt_all[st_idx] if (res_bt_all is not None and res_cache is not None and st_idx >= 0) else None
        _run_sparse_qsa_for_single_req(
            scratch=scratch,
            rt=rt,
            impl=impl,
            layer=layer,
            query=query[s:e],
            block_indices=block_indices[s:e],
            positions=positions[s:e],
            host_bt=metadata.block_table[req_id],
            block_size=block_size,
            use_prefill_config=use_prefill_config,
            out=out[s:e],
            output_gate=output_gate[s:e],
            kv_view=kv_view,
            res_cache=res_cache,
            res_bt=res_bt,
            res_bs=res_bs,
        )


def install_hisparse_prefill_sparse_staging(qh_mod: Any = None) -> bool:
    """Route prefill-lane AND foreground HiSparse QSA prefills through fixed-VRAM sparse staging."""
    import sys

    if qh_mod is None:
        try:
            import vllm.models.qwen4_exp.nvidia.qsa_hisparse as qh
        except Exception:
            return False
    else:
        qh = qh_mod
    if getattr(qh, "_flash_sparse_prefill_installed", False):
        return False
    orig_fn = qh.run_hisparse_qsa_attention

    def _wrapped_run_hisparse_qsa_attention(
        impl: Any,
        group: Any,
        layer: Any,
        query: Any,
        block_indices: Any,
        positions: Any,
        metadata: Any,
        token_to_req: Any,
        use_prefill_config: bool,
        out: Any,
        output_gate: Any,
        kv_view: Any,
    ) -> None:
        if isinstance(group, _PrefillHiSparseIndexGroup):
            _run_prefill_hisparse_qsa_attention(
                orig_fn, impl, group, layer, query, block_indices, positions,
                metadata, token_to_req, use_prefill_config, out, output_gate, kv_view,
            )
            return
        fg_scratch = _FG_SPARSE_SCRATCH_BY_GROUP.get(id(group))
        if fg_scratch is not None:
            _run_foreground_hisparse_qsa_attention(
                orig_fn, fg_scratch, impl, group, layer, query, block_indices, positions,
                metadata, token_to_req, use_prefill_config, out, output_gate, kv_view,
            )
            return
        orig_fn(
            impl, group, layer, query, block_indices, positions, metadata,
            token_to_req, use_prefill_config, out, output_gate, kv_view,
        )

    qh.run_hisparse_qsa_attention = _wrapped_run_hisparse_qsa_attention
    qh._flash_sparse_prefill_installed = True
    for mod in tuple(sys.modules.values()):
        md = getattr(mod, "__dict__", None)
        if md is not None and md.get("run_hisparse_qsa_attention") is orig_fn:
            md["run_hisparse_qsa_attention"] = _wrapped_run_hisparse_qsa_attention
    return True


class PrefillModelIsolation:
    """Owns private QSA top-k/HiSparse + PLE prefetch/MTP thread-local routers for one worker."""

    def __init__(
        self,
        model: Any,
        max_chunk_tokens: int,
        device: Any,
        extra_fg_models: tuple[Any, ...] = (),
    ) -> None:
        self.topk_buf: Any = None
        self.hisparse_groups: dict[int, _PrefillHiSparseIndexGroup] = {}
        self._hisparse_scratch: Any = None
        self._hisparse_linear_slots: Any = None
        self._sparse_prefill_scratch: _SparsePrefillScratch | None = None
        self._fg_sparse_prefill_scratch: _SparsePrefillScratch | None = None
        seen_ple: set[type[Any]] = set()
        seen_se: set[type[Any]] = set()
        topk_classes: set[type[Any]] = set()
        mtp_classes: set[type[Any]] = set()
        hisparse_classes: set[type[Any]] = set()
        modules = list(model.modules()) if hasattr(model, "modules") else []
        # Pass 1: stash every decode ref into __dict__ BEFORE installing class descriptors.
        for mod in modules:
            emb = getattr(mod, "ngram_embedding", None)
            if emb is not None and getattr(emb, "supports_prefetch", False) and hasattr(mod, "start_prefetch"):
                seen_ple.add(type(mod))
            for se in (mod, getattr(mod, "_shared_experts", None)):
                if se is not None and callable(getattr(se, "maybe_forward_async", None)):
                    sd = getattr(se, "__dict__", {})
                    if "_output" in sd:
                        sd["_flash_decode__output"] = sd["_output"]
                        seen_se.add(type(se))
            d = getattr(mod, "__dict__", {})
            if "topk_indices_buffer" in d:
                orig = d["topk_indices_buffer"]
                d["_flash_decode_topk_indices_buffer"] = orig
                topk_classes.add(type(mod))
                if orig is not None and self.topk_buf is None:
                    import torch

                    width = int(orig.shape[1]) if len(orig.shape) > 1 else 1
                    self.topk_buf = torch.empty((max_chunk_tokens, width), dtype=orig.dtype, device=device)
            if "_mtp_hidden_buffer" in d:
                d["_flash_decode__mtp_hidden_buffer"] = d["_mtp_hidden_buffer"]
                mtp_classes.add(type(mod))
            if "index_group" in d:
                orig_ig = d["index_group"]
                if orig_ig is not None and hasattr(orig_ig, "stage_prefill_rows"):
                    d["_flash_decode_index_group"] = orig_ig
                    hisparse_classes.add(type(mod))
                    impl = d.get("impl")
                    if impl is not None and "index_group" in getattr(impl, "__dict__", {}):
                        impl.__dict__["_flash_decode_index_group"] = impl.__dict__["index_group"]
                        hisparse_classes.add(type(impl))
                    if id(orig_ig) not in self.hisparse_groups:
                        rt = orig_ig.cache(0).runtime
                        if self._hisparse_scratch is None:
                            import torch

                            self._hisparse_scratch = torch.empty(
                                (1, max_chunk_tokens, int(rt.row_width)),
                                dtype=rt.kv_dtype,
                                device=device,
                            )
                            self._hisparse_linear_slots = torch.arange(
                                max_chunk_tokens, dtype=torch.int64, device=device
                            )
                            compress_ratio = int(
                                getattr(getattr(mod, "indexer", None), "compress_ratio", 4) or 4
                            )
                            max_blocks = max(_SPARSE_PREFILL_MAX_TOKENS // compress_ratio, 1024)
                            self._sparse_prefill_scratch = _SparsePrefillScratch(
                                max_blocks,
                                compress_ratio,
                                int(rt.row_width),
                                rt.kv_dtype,
                                device,
                            )
                            fg_blocks = max(_FG_SPARSE_PREFILL_MAX_TOKENS // compress_ratio, 1024)
                            self._fg_sparse_prefill_scratch = _SparsePrefillScratch(
                                fg_blocks,
                                compress_ratio,
                                int(rt.row_width),
                                rt.kv_dtype,
                                device,
                            )
                        if self._fg_sparse_prefill_scratch is not None:
                            _FG_SPARSE_SCRATCH_BY_GROUP[id(orig_ig)] = self._fg_sparse_prefill_scratch
                        self.hisparse_groups[id(orig_ig)] = _PrefillHiSparseIndexGroup(
                            orig_ig,
                            self._hisparse_scratch,
                            self._hisparse_linear_slots,
                            self._sparse_prefill_scratch,
                        )
        # Register foreground-only models (e.g. MTP speculator QSA layer on PP1) so their
        # foreground chunked prefills also use fixed-VRAM sparse staging instead of 100+ MiB dense gather.
        if self._fg_sparse_prefill_scratch is not None:
            for extra_m in extra_fg_models:
                if extra_m is None or not hasattr(extra_m, "modules"):
                    continue
                for mod in extra_m.modules():
                    md = getattr(mod, "__dict__", {})
                    orig_ig = md.get("_flash_decode_index_group") or md.get("index_group")
                    if orig_ig is not None and hasattr(orig_ig, "stage_prefill_rows"):
                        _FG_SPARSE_SCRATCH_BY_GROUP[id(orig_ig)] = self._fg_sparse_prefill_scratch
        # Pass 2: install thread-local routers on classes once all decode refs are stashed.
        for cls in seen_ple:
            install_thread_local_ple_prefetch_router(cls)
        for cls in seen_se:
            install_thread_local_shared_experts_router(cls)
        for cls in topk_classes:
            install_thread_local_buffer_router(cls, "topk_indices_buffer", "topk_buf")
        for cls in mtp_classes:
            install_thread_local_buffer_router(cls, "_mtp_hidden_buffer", "mtp_hidden_buf")
        for cls in hisparse_classes:
            install_thread_local_map_router(cls, "index_group", "hisparse_groups")
        if self.hisparse_groups:
            install_hisparse_prefill_sparse_staging()
        install_thread_local_forward_context()
        install_thread_local_pp_group()
        try:
            from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import init_gvr2

            if getattr(device, "type", "") == "cuda":
                init_gvr2(max_chunk_tokens)
        except Exception:
            pass

    @contextlib.contextmanager
    def activate(
        self, hisparse_host_writes: list[tuple[int, int, int]] | None = None
    ) -> Iterator[None]:
        prev_sync = getattr(_PLE_TLS, "prefill_sync_prefetch", False)
        prev_se_out = getattr(_PLE_TLS, "se_output", _UNSET)
        prev_topk = getattr(_PLE_TLS, "topk_buf", _UNSET)
        prev_mtp = getattr(_PLE_TLS, "mtp_hidden_buf", _UNSET)
        prev_hs_groups = getattr(_PLE_TLS, "hisparse_groups", None)
        prev_hs_writes = getattr(_PLE_TLS, "hisparse_host_writes", None)
        _PLE_TLS.prefill_sync_prefetch = True
        _PLE_TLS.se_output = [None, None]
        if self.topk_buf is not None:
            _PLE_TLS.topk_buf = self.topk_buf
        _PLE_TLS.mtp_hidden_buf = None
        if self.hisparse_groups:
            _PLE_TLS.hisparse_groups = self.hisparse_groups
            _PLE_TLS.hisparse_host_writes = hisparse_host_writes
        try:
            yield
        finally:
            _PLE_TLS.prefill_sync_prefetch = prev_sync
            if prev_se_out is _UNSET:
                if hasattr(_PLE_TLS, "se_output"):
                    delattr(_PLE_TLS, "se_output")
            else:
                _PLE_TLS.se_output = prev_se_out
            if prev_topk is _UNSET:
                if hasattr(_PLE_TLS, "topk_buf"):
                    delattr(_PLE_TLS, "topk_buf")
            else:
                _PLE_TLS.topk_buf = prev_topk
            if prev_mtp is _UNSET:
                if hasattr(_PLE_TLS, "mtp_hidden_buf"):
                    delattr(_PLE_TLS, "mtp_hidden_buf")
            else:
                _PLE_TLS.mtp_hidden_buf = prev_mtp
            _PLE_TLS.hisparse_groups = prev_hs_groups
            _PLE_TLS.hisparse_host_writes = prev_hs_writes


class _ModulePrivateBuffers:
    """Private pinned-host + GPU staging buffers for one Qwen4ExpPLEHostStagedEmbedding."""

    def __init__(self, embedding: Any, max_tokens: int, device: Any) -> None:
        import torch

        self.embedding = embedding
        self.max_tokens = max_tokens
        num_heads = int(embedding._host_ids.shape[1])
        pin = bool(getattr(embedding, "_pin_memory", False))
        self.pin = pin
        self.nvfp4 = bool(getattr(embedding, "_nvfp4", False))
        rows = (max_tokens, num_heads)
        self.host_ids = torch.empty(rows, dtype=torch.long, device="cpu", pin_memory=pin)
        self.planes: dict[str, tuple[Any, Any]] = {}
        for name, (gpu_ref, _host_ref) in embedding._planes.items():
            shape = (*rows, gpu_ref.shape[-1])
            dtype = gpu_ref.dtype
            self.planes[name] = (
                torch.zeros(shape, dtype=dtype, device=device),
                torch.empty(shape, dtype=dtype, device="cpu", pin_memory=pin),
            )
        self.output = None
        self.row_ids = None
        if self.nvfp4:
            self.output = torch.zeros(
                (*rows, embedding._output.shape[-1]),
                dtype=embedding._output.dtype,
                device=device,
            )
            self.row_ids = torch.arange(rows[0] * rows[1], device=device)

    def gather_and_stage(self, num_tokens: int) -> Any:
        """Gather CPU table rows into private host buffer, H2D onto prefill stream, decode."""
        import torch

        emb = self.embedding
        ids = self.host_ids[:num_tokens].flatten()
        unowned = None
        if getattr(emb, "tp_size", 1) > 1:
            if ((ids < 0) | (ids >= emb.org_vocab_size)).any():
                raise IndexError(f"PLE id out of range for {emb.org_vocab_size} rows")
            start = emb.shard_indices.org_vocab_start_index
            end = emb.shard_indices.org_vocab_end_index
            unowned = (ids < start) | (ids >= end)
            ids = (ids - start).masked_fill_(unowned, 0)

        for name, (gpu_dst, host_dst) in self.planes.items():
            table = getattr(emb, name).view(torch.uint8)
            out = host_dst[:num_tokens].flatten(0, 1).view(torch.uint8)
            torch.index_select(table, 0, ids, out=out)
            if unowned is not None:
                out[unowned] = 0
            gpu_dst[:num_tokens].copy_(host_dst[:num_tokens], non_blocking=self.pin)

        weight, *scale = (gpu_dst[:num_tokens] for gpu_dst, _ in self.planes.values())
        if not self.nvfp4:
            res = weight.flatten(-2)
        else:
            from vllm.models.qwen4_exp.common.ngram_embedding import (
                Qwen4ExpPLENvFp4EmbeddingMethod,
            )

            assert self.output is not None and self.row_ids is not None
            num_rows = weight.shape[0] * weight.shape[1]
            out_buf = self.output[:num_tokens]
            Qwen4ExpPLENvFp4EmbeddingMethod.decode_rows(
                weight,
                scale[0],
                emb.weight_scale_2,
                self.row_ids[:num_rows],
                out_buf,
                0,
                num_rows,
            )
            res = out_buf.flatten(-2)
        if getattr(emb, "reduce_results", False) and hasattr(emb, "_reduce_etp_embeddings"):
            res = emb._reduce_etp_embeddings(res)
        return res


class PrefillPleStaging:
    """Lazily owns private PLE staging buffers for every host-staged module in a runner."""

    def __init__(self, max_tokens: int, device: Any) -> None:
        self._max_tokens = max_tokens
        self._device = device
        self._entries: list[tuple[Any, _ModulePrivateBuffers]] | None = None

    def _ensure_init(self, host_staged_modules: list[tuple[Any, Any]]) -> list[tuple[Any, _ModulePrivateBuffers]]:
        if self._entries is not None:
            return self._entries
        # Install thread-local router on the base class(es) once.
        seen_classes: set[type[Any]] = set()
        entries: list[tuple[Any, _ModulePrivateBuffers]] = []
        for module, emb in host_staged_modules:
            emb_cls = type(emb)
            if emb_cls not in seen_classes:
                install_thread_local_ple_router(emb_cls)
                seen_classes.add(emb_cls)
            entries.append((module, _ModulePrivateBuffers(emb, self._max_tokens, self._device)))
        self._entries = entries
        return entries

    def prepare(
        self,
        host_staged_modules: list[tuple[Any, Any]],
        input_ids: Any,
        query_start_loc: Any,
        ngram_context: Any,
        stream: Any | None = None,
    ) -> dict[int, Any]:
        """Compute ngram IDs on prefill stream, sync prefill stream only, stage private rows."""
        entries = self._ensure_init(host_staged_modules)
        num_tokens = int(input_ids.shape[0])
        for module, buf in entries:
            ids = module.compute_ngram_ids(input_ids, query_start_loc, ngram_context)
            buf.host_ids[:num_tokens].copy_(ids, non_blocking=buf.pin)
        if getattr(input_ids.device, "type", "") == "cuda":
            import torch
            from vllm.utils.gpu_sync_debug import gpu_sync_allowed

            sync_stream = stream if stream is not None else torch.cuda.current_stream(input_ids.device)
            with gpu_sync_allowed():
                sync_stream.synchronize()
        return {id(buf.embedding): buf.gather_and_stage(num_tokens) for _, buf in entries}
