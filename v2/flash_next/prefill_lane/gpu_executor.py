"""GPU chunk forward executor for the prefill lane on latest vLLM (b338d2085f).

Executes one bounded prefill ChunkDispatch on private InputBuffers, a dedicated workspace
lane, the prefill green-context stream, isolated TP/PP communicators, private host-staged
PLE buffers (ple_private.py), and race-free attention metadata (never mutating decode's
MambaHybridModelState or CUDA graph buffers), synchronizing a GPU completion event before
reporting the chunk done (completion != submission, V2 §3).
"""

from __future__ import annotations

import contextlib
import copy
import os
import threading
from typing import Any, Iterator

import numpy as np

from flash_next.prefill_lane.gpu_comm import use_prefill_tp_comm
from flash_next.prefill_lane.ple_private import (
    PrefillModelIsolation,
    PrefillPleStaging,
    use_prefill_ple_staged,
)
from flash_next.prefill_lane.scheduler_state import ChunkDispatch
from flash_next.prefill_lane.topology import StageTransport, TopologySpec, TpCommunicator

_ATTN_TLS = threading.local()


def install_thread_local_mamba_state_isolation(builder_cls: type[Any]) -> bool:
    """Ensure prefill thread never reads decode's shared mamba_aligned_state_indices."""
    if getattr(builder_cls, "_flash_mamba_tl_installed", False):
        return False

    def _get(self: Any) -> Any:
        if getattr(_ATTN_TLS, "prefill_lane_active", False):
            return None
        return self.__dict__.get("_flash_decode_mamba_aligned_state_indices")

    def _set(self: Any, value: Any) -> None:
        if getattr(_ATTN_TLS, "prefill_lane_active", False):
            return
        self.__dict__["_flash_decode_mamba_aligned_state_indices"] = value

    builder_cls.mamba_aligned_state_indices = property(_get, _set)  # type: ignore[assignment]
    builder_cls._flash_mamba_tl_installed = True
    return True


@contextlib.contextmanager
def use_prefill_mamba_isolation() -> Iterator[None]:
    prev = getattr(_ATTN_TLS, "prefill_lane_active", False)
    _ATTN_TLS.prefill_lane_active = True
    try:
        yield
    finally:
        _ATTN_TLS.prefill_lane_active = prev


def _iter_state_tensors(obj: Any) -> list[Any]:
    """Flatten layer.kv_cache into all state tensors (e.g. both conv_state and ssm_state)."""
    if obj is None:
        return []
    if isinstance(obj, (list, tuple)):
        out: list[Any] = []
        for item in obj:
            out.extend(_iter_state_tensors(item))
        return out
    return [obj]


def _pad_block_table_row(eff_blocks: list[int], fixed_cols: int) -> list[int]:
    """Pad a 1-request block table to decode's fixed column count to prevent Triton JIT recompilation."""
    if fixed_cols > len(eff_blocks):
        return eff_blocks + [0] * (fixed_cols - len(eff_blocks))
    return eff_blocks


def _resolve_mamba_block(g_blocks: tuple[int, ...], col: int) -> int:
    """Resolve a Mamba block-table column, substituting the live tail block for NULL_BLOCK_ID (0).

    MambaManager with async external loads allocates NULL_BLOCK_ID (0) for intermediate
    columns (e.g. `(0, 0, live_blk)`) and keeps a single real state block at the tail.
    Intermediate prefill chunks carry recurrent state in-place inside that live block.
    """
    blk = g_blocks[col] if 0 <= col < len(g_blocks) else 0
    if blk != 0:
        return blk
    for cand in reversed(g_blocks):
        if cand != 0:
            return cand
    return 0


def _copy_mamba_boundary_state(
    runner: Any,
    chunk: ChunkDispatch,
    kv_groups: list[Any],
    groups_blocks: tuple[tuple[int, ...], ...],
    default_block_size: int,
) -> None:
    """Carry Mamba/GDN recurrent state forward when a chunk starts in a new Mamba block."""
    if chunk.start_token <= 0:
        return
    try:
        from vllm.v1.kv_cache_interface import MambaSpec
    except ImportError:
        return
    static_ctx = getattr(getattr(runner.vllm_config, "compilation_config", None), "static_forward_context", None)
    if not isinstance(static_ctx, dict):
        return

    end_pos = chunk.start_token + chunk.num_tokens
    for g_idx, grp in enumerate(kv_groups):
        specs_map = getattr(grp, "kv_cache_specs", None) or {}
        if not any(isinstance(s, MambaSpec) for s in specs_map.values()):
            continue
        g_bs = int(getattr(grp, "block_size", 0) or default_block_size)
        prev_col = (chunk.start_token - 1) // g_bs
        new_col = (end_pos - 1) // g_bs
        if prev_col == new_col:
            continue
        g_blocks = groups_blocks[g_idx] if g_idx < len(groups_blocks) else groups_blocks[0]
        if prev_col >= len(g_blocks) or new_col >= len(g_blocks):
            continue
        src_blk = _resolve_mamba_block(g_blocks, prev_col)
        dst_blk = _resolve_mamba_block(g_blocks, new_col)
        if src_blk == 0 or dst_blk == 0 or src_blk == dst_blk:
            continue
        for layer_name in specs_map:
            layer = static_ctx.get(layer_name)
            kv_cache = getattr(layer, "kv_cache", None) if layer is not None else None
            for buf in _iter_state_tensors(kv_cache):
                if getattr(buf, "numel", lambda: 0)() > 0:
                    buf[dst_blk].copy_(buf[src_blk])


def _zero_draft_layer_blocks(
    runner: Any,
    chunk: ChunkDispatch,
    kv_groups: list[Any],
    groups_blocks: tuple[tuple[int, ...], ...],
    default_block_size: int,
) -> None:
    """Zero draft-only KV/indexer/raw-key blocks not written by the target prefill forward.

    PrefillLaneConnector skips scheduler block zeroing so target prefill writes are never
    raced, so MTP draft layers (e.g. mtp.layers.48 on PP1) must zero their own blocks for
    every chunk before wakeup — preventing reused HMA slab bytes (e.g. FP32 Mamba state
    reinterpreted as BF16 NaN) from corrupting draft top-k indexing.
    """
    static_ctx = getattr(getattr(runner.vllm_config, "compilation_config", None), "static_forward_context", None)
    if not isinstance(static_ctx, dict):
        return
    end_pos = chunk.start_token + chunk.num_tokens
    for g_idx, grp in enumerate(kv_groups):
        specs_map = getattr(grp, "kv_cache_specs", None) or {}
        draft_layers = [
            layer
            for layer_name in specs_map
            if (layer := static_ctx.get(layer_name)) is not None and getattr(layer, "is_draft_layer", False)
        ]
        if not draft_layers:
            continue
        g_blocks = groups_blocks[g_idx] if g_idx < len(groups_blocks) else ()
        if not g_blocks:
            continue
        g_bs = int(getattr(grp, "block_size", 0) or default_block_size)
        if len(g_blocks) == 1:
            # Circular / single-block buffer (e.g. QSARawKeyCache): zero once on first chunk.
            blk_ids = (g_blocks[0],) if chunk.start_token == 0 or chunk.is_final_chunk else ()
        else:
            start_col = max(0, chunk.start_token // g_bs)
            end_col = min(len(g_blocks) - 1, max(0, (end_pos - 1) // g_bs))
            blk_ids = tuple(b for b in g_blocks[start_col : end_col + 1] if b > 0)
        if not blk_ids:
            continue
        for layer in draft_layers:
            kv_cache = getattr(layer, "kv_cache", None)
            for buf in _iter_state_tensors(kv_cache):
                if getattr(buf, "numel", lambda: 0)() > 0 and getattr(buf, "shape", (0,))[0] > 0:
                    max_blk = buf.shape[0]
                    for blk in blk_ids:
                        if 0 < blk < max_blk:
                            buf[blk].zero_()


def _compute_hisparse_host_writes(
    kv_groups: list[Any],
    groups_blocks: tuple[tuple[int, ...], ...],
    start_token: int,
    num_tokens: int,
    default_block_size: int,
) -> list[tuple[int, int, int]] | None:
    """Return contiguous (src_row, dst_host_row, count) spans for HiSparse host-resident KV."""
    for g_idx, grp in enumerate(kv_groups):
        if not getattr(grp, "host_resident", False):
            continue
        g_blocks = groups_blocks[g_idx] if g_idx < len(groups_blocks) else groups_blocks[0]
        g_bs = int(getattr(grp, "block_size", 0) or default_block_size)
        spans: list[tuple[int, int, int]] = []
        cur = start_token
        end = start_token + num_tokens
        src_off = 0
        while cur < end:
            b_idx, b_off = divmod(cur, g_bs)
            cnt = min(g_bs - b_off, end - cur)
            host_blk = g_blocks[b_idx]
            dst_row = host_blk * g_bs + b_off
            if spans and spans[-1][0] + spans[-1][2] == src_off and spans[-1][1] + spans[-1][2] == dst_row:
                prev_s, prev_d, prev_c = spans[-1]
                spans[-1] = (prev_s, prev_d, prev_c + cnt)
            else:
                spans.append((src_off, dst_row, cnt))
            cur += cnt
            src_off += cnt
        return spans
    return None


def _clone_builder_for_prefill(builder: Any, max_chunk_tokens: int, device: Any) -> Any:
    """Shallow-copy a metadata builder with private prefill buffers (never touches decode)."""
    cloned = copy.copy(builder)
    if hasattr(cloned, "mamba_aligned_state_indices"):
        cloned.mamba_aligned_state_indices = None
    if hasattr(cloned, "token_to_req_buffer"):
        import torch

        cloned.token_to_req_buffer = torch.empty(max_chunk_tokens, dtype=torch.int32, device=device)
        if hasattr(cloned, "slot_mapping_buffer"):
            cloned.slot_mapping_buffer = torch.empty(max_chunk_tokens, dtype=torch.int64, device=device)
        if hasattr(cloned, "logical_positions_buffer"):
            cloned.logical_positions_buffer = torch.empty(max_chunk_tokens, dtype=torch.int64, device=device)
        if hasattr(cloned, "visible_blocks_buffer"):
            cloned.visible_blocks_buffer = torch.empty(max_chunk_tokens, dtype=torch.int32, device=device)
        if hasattr(cloned, "k_work_metadata_buffer"):
            compress = int(getattr(cloned, "compress_ratio", 1) or 1)
            is_circ = bool(getattr(cloned, "is_circular_buffer", False))
            if not is_circ and compress != 1:
                max_k_work = (max_chunk_tokens + (compress - 1)) // compress
                cloned.k_work_metadata_buffer = torch.empty(max_k_work, 2, dtype=torch.int32, device=device)
            else:
                cloned.k_work_metadata_buffer = torch.empty(0, 2, dtype=torch.int32, device=device)
    return cloned


def clone_attn_groups_for_prefill(
    attn_groups: list[list[Any]],
    max_chunk_tokens: int,
    device: Any,
) -> list[list[Any]]:
    """Build private AttentionGroup list with isolated metadata builders for the prefill lane."""
    out: list[list[Any]] = []
    for group_list in attn_groups:
        cloned_list: list[Any] = []
        for grp in group_list:
            g = copy.copy(grp)
            builders = getattr(grp, "metadata_builders", None)
            if builders is not None:
                g.metadata_builders = [_clone_builder_for_prefill(b, max_chunk_tokens, device) for b in builders]
            if getattr(grp, "kernel_block_table", None) is not None:
                g.kernel_block_table = grp.kernel_block_table.clone()
            cloned_list.append(g)
        out.append(cloned_list)
    return out


class GpuPrefillChunkExecutor:
    """Runs bounded eager prefill chunks against a shared vLLM GPUModelRunner."""

    def __init__(
        self,
        runner: Any,
        topology: TopologySpec,
        max_chunk_tokens: int,
        prefill_stream: Any | None = None,
        workspace_lane: int = 1,
    ) -> None:
        self._runner = runner
        self._topology = topology
        self._max_chunk_tokens = max_chunk_tokens
        self._prefill_stream = prefill_stream
        self._workspace_lane = workspace_lane
        self._input_buffers: Any = None
        self._ple_staging: PrefillPleStaging | None = None
        self._prefill_attn_groups: list[list[Any]] | None = None
        self._model_isolation: PrefillModelIsolation | None = None

    def prepare_isolation(self) -> None:
        """Install model-level thread-local routers and private buffers before lock_workspace()."""
        self._ensure_model_isolation()

    def _ensure_model_isolation(self) -> PrefillModelIsolation:
        if self._model_isolation is None:
            extra_fg: list[Any] = []
            for attr in ("speculator", "drafter"):
                sub = getattr(self._runner, attr, None)
                sub_m = getattr(sub, "model", None) if sub is not None else None
                if sub_m is not None and sub_m is not self._runner.model and sub_m not in extra_fg:
                    extra_fg.append(sub_m)
            self._model_isolation = PrefillModelIsolation(
                self._runner.model,
                self._max_chunk_tokens,
                self._runner.device,
                extra_fg_models=tuple(extra_fg),
            )
        return self._model_isolation

    def _ensure_buffers(self) -> Any:
        if self._input_buffers is not None:
            return self._input_buffers
        from vllm.v1.worker.gpu.input_batch import InputBuffers

        self._input_buffers = InputBuffers(
            max_num_reqs=1,
            max_num_tokens=self._max_chunk_tokens,
            device=self._runner.device,
        )
        return self._input_buffers

    def _ensure_prefill_attn_groups(self) -> list[list[Any]]:
        if self._prefill_attn_groups is not None:
            return self._prefill_attn_groups
        self._prefill_attn_groups = clone_attn_groups_for_prefill(
            self._runner.attn_groups, self._max_chunk_tokens, self._runner.device
        )
        return self._prefill_attn_groups

    def execute_chunk(
        self,
        chunk: ChunkDispatch,
        topology: TopologySpec,
        stage_transport: StageTransport,
        tp_comm: TpCommunicator,
    ) -> bool:
        """Run one chunk on the prefill stream and wait for its completion event."""
        if not chunk.token_ids:
            raise ValueError(f"chunk for {chunk.req_id} missing token_ids for GPU execution")
        if len(chunk.token_ids) != chunk.num_tokens:
            raise ValueError(
                f"chunk token_ids len ({len(chunk.token_ids)}) != num_tokens ({chunk.num_tokens})"
            )
        if chunk.num_tokens > self._max_chunk_tokens:
            raise ValueError(
                f"chunk num_tokens ({chunk.num_tokens}) exceeds max_chunk_tokens ({self._max_chunk_tokens})"
            )

        import torch
        from vllm.config.compilation import CUDAGraphMode
        from vllm.forward_context import BatchDescriptor, set_forward_context
        from vllm.v1.worker.gpu.attn_utils import build_attn_metadata, build_slot_mappings_by_layer
        from vllm.v1.worker.gpu.input_batch import InputBatch
        from vllm.v1.worker.gpu.model_states.mamba_hybrid import (
            MambaHybridAttnMetadata,
            MambaHybridModelState,
        )
        from vllm.v1.worker.workspace import use_workspace_lane

        runner = self._runner
        bufs = self._ensure_buffers()
        prefill_attn_groups = self._ensure_prefill_attn_groups()
        model_iso = self._ensure_model_isolation()
        n = chunk.num_tokens
        end_pos = chunk.start_token + n
        stream = self._prefill_stream
        is_cuda = getattr(runner.device, "type", "") == "cuda"
        dev_ctx = torch.cuda.device(runner.device) if is_cuda else contextlib.nullcontext()
        stream_ctx = torch.cuda.stream(stream) if (stream is not None and is_cuda) else contextlib.nullcontext()
        ws_ctx = use_workspace_lane(self._workspace_lane) if self._workspace_lane > 0 else contextlib.nullcontext()

        default_block_size = int(runner.vllm_config.cache_config.block_size)
        kv_groups = runner.kv_cache_config.kv_cache_groups
        groups_blocks = chunk.block_ids_by_group or ((chunk.block_ids,) if chunk.block_ids else ())
        hisparse_writes = _compute_hisparse_host_writes(
            kv_groups, groups_blocks, chunk.start_token, n, default_block_size
        )

        with (
            torch.inference_mode(),
            dev_ctx,
            stream_ctx,
            ws_ctx,
            use_prefill_tp_comm(tp_comm, stream=stream),
            use_prefill_mamba_isolation(),
            model_iso.activate(hisparse_host_writes=hisparse_writes),
        ):
            # Populate private InputBuffers (never touches decode's runner.input_buffers).
            bufs.input_ids[:n].copy_(
                torch.tensor(chunk.token_ids, dtype=torch.int32, device=runner.device),
                non_blocking=is_cuda,
            )
            bufs.positions[:n].copy_(
                torch.arange(chunk.start_token, end_pos, dtype=torch.int64, device=runner.device),
                non_blocking=is_cuda,
            )
            bufs.is_padding[:n].zero_()
            bufs.query_start_loc[0] = 0
            bufs.query_start_loc[1] = n
            bufs.seq_lens[0] = end_pos

            # Build per-group HMA block tables and slot mappings matching runner.block_tables.
            from vllm.v1.attention.backends.utils import PAD_SLOT_ID
            from vllm.v1.kv_cache_interface import MambaSpec

            bt_mgr = getattr(runner, "block_tables", None)
            bt_sizes = getattr(bt_mgr, "block_sizes", None)
            bt_slot_enabled = getattr(bt_mgr, "_slot_mapping_enabled", None)
            pos = bufs.positions[:n]
            block_table_list = []
            slot_rows = []
            for g_idx, grp in enumerate(kv_groups):
                g_blocks = groups_blocks[g_idx] if g_idx < len(groups_blocks) else groups_blocks[0]
                g_bs = int(bt_sizes[g_idx]) if (bt_sizes and g_idx < len(bt_sizes)) else int(getattr(grp, "block_size", 0) or default_block_size)
                specs_map = getattr(grp, "kv_cache_specs", None) or {}
                if any(isinstance(s, MambaSpec) for s in specs_map.values()):
                    # Replace NULL_BLOCK_ID (0) in intermediate Mamba columns with this request's
                    # live tail block so multi-chunk prefill preserves continuous GDN/PLE state.
                    eff_blocks = [_resolve_mamba_block(g_blocks, i) for i in range(len(g_blocks))]
                else:
                    eff_blocks = list(g_blocks)
                bt_refs = getattr(bt_mgr, "input_block_tables", None) if bt_mgr is not None else None
                bt_ref = bt_refs[g_idx] if (bt_refs is not None and g_idx < len(bt_refs)) else None
                fixed_cols = (
                    int(bt_ref.shape[1])
                    if (bt_ref is not None and getattr(bt_ref, "ndim", 0) >= 2 and bt_ref.shape[1] >= len(eff_blocks))
                    else len(eff_blocks)
                )
                bt = torch.tensor([_pad_block_table_row(eff_blocks, fixed_cols)], dtype=torch.int32, device=runner.device)
                block_table_list.append(bt)
                is_host_grp = bool(getattr(grp, "host_resident", False))
                enabled = bool(eff_blocks) and (
                    True
                    if is_host_grp
                    else (bool(bt_slot_enabled[g_idx]) if (bt_slot_enabled and g_idx < len(bt_slot_enabled)) else True)
                )
                if enabled:
                    blk_idx = torch.clamp(pos // g_bs, max=max(0, len(eff_blocks) - 1))
                    slot_rows.append((bt[0, blk_idx] * g_bs + (pos % g_bs)).to(torch.int64))
                else:
                    slot_rows.append(torch.full((n,), PAD_SLOT_ID, dtype=torch.int64, device=runner.device))
            block_tables = tuple(block_table_list)
            slot_mappings = torch.stack(slot_rows, dim=0).contiguous()
            slot_mappings_by_layer = build_slot_mappings_by_layer(slot_mappings, runner.kv_cache_config)

            # Carry Mamba/GDN state forward across block boundaries on our prefill stream,
            # and zero draft-only (MTP) KV/indexer blocks not populated by runner.model.
            _copy_mamba_boundary_state(runner, chunk, kv_groups, groups_blocks, default_block_size)
            _zero_draft_layer_blocks(runner, chunk, kv_groups, groups_blocks, default_block_size)
            if os.environ.get("FLASH_PREFILL_DEBUG") == "1" and topology.tp_rank == 0:
                print(
                    f"[PREFILL_DBG pp={topology.pp_rank}] start={chunk.start_token} n={n} end={end_pos} "
                    f"groups={len(kv_groups)} blocks={groups_blocks} bs={[int(getattr(g, 'block_size', 0)) for g in kv_groups]} "
                    f"mrope={getattr(runner.model_state, 'rope_state', None) is not None}",
                    flush=True,
                )

            input_batch = InputBatch(
                req_ids=[chunk.req_id],
                num_reqs=1,
                num_reqs_after_padding=1,
                idx_mapping=torch.zeros(1, dtype=torch.int64, device=runner.device),
                idx_mapping_np=np.zeros(1, dtype=np.intp),
                expanded_idx_mapping=torch.zeros(n, dtype=torch.int64, device=runner.device),
                expanded_local_pos=torch.arange(n, dtype=torch.int32, device=runner.device),
                num_scheduled_tokens=np.array([n], dtype=np.int32),
                num_tokens=n,
                num_tokens_after_padding=n,
                num_draft_tokens=0,
                num_draft_tokens_per_req=None,
                query_start_loc=bufs.query_start_loc[:2],
                query_start_loc_np=np.array([0, n], dtype=np.int32),
                seq_lens=bufs.seq_lens[:1],
                seq_lens_cpu_upper_bound=torch.tensor([end_pos], dtype=torch.int32),
                dcp_local_seq_lens=None,
                num_computed_tokens_np=np.array([chunk.start_token], dtype=np.int32),
                prefill_len_np=np.array([end_pos], dtype=np.int32),
                num_computed_prefill_tokens_np=np.array([chunk.start_token], dtype=np.int32),
                is_prefilling_np=np.array([True], dtype=np.bool_),
                has_prefill=True,
                decode_graph_eligible=False,
                input_ids=bufs.input_ids[:n],
                positions=bufs.positions[:n],
                is_padding=bufs.is_padding[:n],
                logits_indices=torch.tensor([n - 1], dtype=torch.int64, device=runner.device),
                cu_num_logits=torch.tensor([0, 1], dtype=torch.int32, device=runner.device),
                cu_num_logits_np=np.array([0, 1], dtype=np.int32),
                has_structured_output_reqs=False,
                prompt_lens=None,
            )

            # Populate per-group private mamba_aligned_state_indices on our cloned builders
            # so both GDN build() and update_block_table() see this chunk's exact block table.
            from vllm.v1.attention.backends.utils import mamba_get_block_table_tensor

            prefix_caching = bool(runner.vllm_config.cache_config.enable_prefix_caching)
            for g_idx, grp_list in enumerate(prefill_attn_groups):
                for attn_grp in grp_list:
                    for b in getattr(attn_grp, "metadata_builders", ()):
                        if hasattr(b, "mamba_aligned_state_indices"):
                            b.mamba_aligned_state_indices = mamba_get_block_table_tensor(
                                block_tables[g_idx],
                                input_batch.seq_lens,
                                b.kv_cache_spec,
                                prefix_caching,
                                int(getattr(b, "num_speculative_blocks", 0)),
                            )

            # Build attention metadata directly without mutating decode's MambaHybridModelState.
            is_prefilling = torch.tensor([True], dtype=torch.bool, device="cpu")
            model_specific = (
                MambaHybridAttnMetadata(is_prefilling=is_prefilling)
                if isinstance(runner.model_state, MambaHybridModelState)
                else None
            )
            attn_metadata = build_attn_metadata(
                attn_groups=prefill_attn_groups,
                num_reqs=1,
                num_tokens=n,
                query_start_loc_gpu=input_batch.query_start_loc,
                query_start_loc_cpu=torch.from_numpy(input_batch.query_start_loc_np),
                max_query_len=n,
                seq_lens=input_batch.seq_lens,
                max_seq_len=end_pos,
                block_tables=block_tables,
                slot_mappings=slot_mappings,
                kv_cache_config=runner.kv_cache_config,
                seq_lens_cpu_upper_bound=input_batch.seq_lens_cpu_upper_bound,
                dcp_local_seq_lens=None,
                positions=input_batch.positions,
                is_prefilling=is_prefilling,
                model_specific_attn_metadata=model_specific,
                for_cudagraph_capture=False,
                rswa_prefix_lens=None,
            )

            uses_ple = bool(getattr(runner.model_state, "uses_ngram_embedding", False))
            needs_raw_tokens = uses_ple or bool(getattr(runner.model, "requires_raw_input_tokens", False))
            # Stage PLE context BEFORE queuing PP recv_prev on prefill_stream so pageable H2D
            # copies never stall behind an in-flight NCCL recv from the upstream PP stage.
            ple_ctx: Any = contextlib.nullcontext()
            ple_qsl: Any = None
            ple_ngram_ctx: Any = None
            if uses_ple:
                ctx_len = int(getattr(runner.model_state, "ngram_context_len", 0))
                eos_id = int(getattr(runner.model_state, "ngram_eos_token_id", 0))
                prefix = list(chunk.ple_prefix_tokens[-ctx_len:]) if ctx_len > 0 else []
                padded = [eos_id] * max(0, ctx_len - len(prefix)) + prefix
                ple_ngram_ctx = torch.tensor([padded], dtype=torch.int32, device=runner.device)
                ple_qsl = bufs.query_start_loc[:2]
                host_mods = getattr(runner.model_state, "host_staged_modules", None)
                if host_mods:
                    if self._ple_staging is None:
                        self._ple_staging = PrefillPleStaging(self._max_chunk_tokens, runner.device)
                    staged = self._ple_staging.prepare(
                        host_mods, input_batch.input_ids, ple_qsl, ple_ngram_ctx, stream=stream
                    )
                    ple_ctx = use_prefill_ple_staged(staged)

            intermediate = None
            if topology.has_pp and not topology.is_first_stage:
                dtype = getattr(getattr(runner, "model_config", None), "dtype", None) or getattr(runner, "dtype", None)
                recv_buffers = runner.model.make_empty_intermediate_tensors(
                    batch_size=n, dtype=dtype, device=runner.device
                )
                intermediate = stage_transport.recv_prev(
                    chunk.generation, stream=stream, buffers=recv_buffers
                )

            # Match DefaultModelState.prepare_inputs(): 2D [3, n] positions when MRoPE is active.
            model_positions = input_batch.positions
            if getattr(runner.model_state, "rope_state", None) is not None and model_positions.ndim == 1:
                model_positions = model_positions.unsqueeze(0).expand(3, -1).contiguous()
            model_inputs: dict[str, Any] = {
                "input_ids": (
                    None
                    if (topology.has_pp and not topology.is_first_stage and not needs_raw_tokens)
                    else input_batch.input_ids
                ),
                "positions": model_positions,
                "inputs_embeds": None,
                "intermediate_tensors": intermediate,
            }
            if uses_ple:
                model_inputs["query_start_loc"] = ple_qsl
                model_inputs["ngram_context"] = ple_ngram_ctx

            with (
                ple_ctx,
                set_forward_context(
                    attn_metadata,
                    runner.vllm_config,
                    num_tokens=n,
                    cudagraph_runtime_mode=CUDAGraphMode.NONE,
                    batch_descriptor=BatchDescriptor(num_tokens=n, num_active_loras=0),
                    slot_mapping=slot_mappings_by_layer,
                    skip_compiled=True,
                    is_padding=input_batch.is_padding,
                ),
            ):
                output = runner.model(**model_inputs)

            if topology.has_pp and not topology.is_last_stage:
                stage_transport.send_next(chunk.generation, output, stream=stream)

            # Synchronize a dedicated GPU event before emitting completion (V2 §3).
            if is_cuda:
                done_event = torch.cuda.Event()
                done_event.record(stream if stream is not None else torch.cuda.current_stream(runner.device))
                done_event.synchronize()
        return True
