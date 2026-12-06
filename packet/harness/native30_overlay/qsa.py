# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVIDIA QSA owner with Triton kernels."""

from __future__ import annotations

import os
from typing import ClassVar, cast

import torch
from torch import nn

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import VllmConfig
from vllm.config.cache import CacheDType
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.distributed.utils import get_pp_indices
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention.attention import (
    set_default_quant_scales,
)
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import MRotaryEmbedding, get_rope
from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
from vllm.platforms import current_platform
from vllm.transformers_utils.configs.qwen4_exp import (
    Qwen4ExpTextConfig,
)
from vllm.utils.torch_utils import (
    kv_cache_dtype_str_to_dtype,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionType,
    MultipleOf,
)
from vllm.v1.attention.backends.fa_utils import is_flash_attn_varlen_func_available
from vllm.v1.attention.backends.flash_attn import (
    FlashAttentionBackend,
    FlashAttentionImpl,
    FlashAttentionMetadata,
    FlashAttentionMetadataBuilder,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheSpec,
    get_kv_quant_mode,
)

from ..common.qsa_cache import QSAForwardMetadata
from . import model
from .indexer_qsa import QSAIndexer


_QSA_HOST_META_VERIFY = os.environ.get("QSA_HOST_META_VERIFY", "0") == "1"
_QSA_HOST_META = os.environ.get("QSA_HOST_META", "0") == "1" or _QSA_HOST_META_VERIFY
_QSA_HOST_META_STATS = [0, 0]  # verified calls, mismatches
_QSA_HOST_META_COV = [0, 0]    # staged calls that used the host lists, fell back to GPU lists


def _qsa_host_meta_report():
    n = _QSA_HOST_META_COV[0] + _QSA_HOST_META_COV[1]
    if n % 500 == 0:
        from vllm.logger import init_logger
        init_logger(__name__).info("QSA host meta coverage: host %d fallback %d verified %d mismatches %d",
                                   _QSA_HOST_META_COV[0], _QSA_HOST_META_COV[1], *_QSA_HOST_META_STATS)


class Qwen4ExpQSAMetadataBuilder(FlashAttentionMetadataBuilder):
    """Flash metadata supporting uniform decode and target-verify graphs."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        md = super().build(common_prefix_len, common_attn_metadata, fast_build)
        if _QSA_HOST_META:
            # S6a (make_hostmeta.py): CPU copies for the staged prefill, no per-layer GPU read
            qsl = getattr(common_attn_metadata, "query_start_loc_cpu", None)
            sl = getattr(common_attn_metadata, "seq_lens_cpu_upper_bound", None)
            if qsl is not None and sl is not None:
                # copied to lists now: the runner's CPU buffers are reused by the next step's preparation
                md._qsa_host_meta = (qsl.tolist(), sl.tolist())
        return md


class Qwen4ExpQSAFlashAttentionBackend(FlashAttentionBackend):
    """FullAttentionSpec backend used by the merged QSA owner."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["auto", "bfloat16"]

    @staticmethod
    def get_name() -> str:
        return "QWEN4_EXP_QSA_TRITON"

    @staticmethod
    def get_supported_kernel_block_sizes() -> list[int | MultipleOf]:
        # QSA consumes manager pages directly and does not use FA4 paged attention.
        return [MultipleOf(16)]

    @staticmethod
    def get_impl_cls() -> type[Qwen4ExpQSAFlashAttentionImpl]:
        return Qwen4ExpQSAFlashAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[Qwen4ExpQSAMetadataBuilder]:
        return Qwen4ExpQSAMetadataBuilder

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_kv_connector(cls) -> bool:
        return False


_QSA_STAGE_MIN_ROWS = 64


def _qsa_staged_prefill(
    layer,
    query,
    kv_cache,
    logical_indices,
    attn_metadata,
    token_to_req,
    num_tokens,
    use_prefill_config,
    output,
):
    """Serve prefill rows from host-resident K/V through a staging arena.

    Returns the ``(start, end)`` row range that was handled, or None to leave
    the whole batch to the direct path. Only the contiguous rows of a single
    request can be staged, so a mixed batch is served for its largest request
    and the remaining rows fall back to the direct path.
    """
    if not getattr(layer, "_qsa_kv_offload", False):
        return None
    _s5_op = getattr(layer, "_flash_s5_operation", None)
    if _s5_op is not None:
        raise RuntimeError("S5 requires the bounded layer dispatcher; stock forward refused")
    min_rows = getattr(layer, "_qsa_stage_min_rows", 0)
    if min_rows <= 0 or num_tokens < min_rows:
        return None
    starts = getattr(attn_metadata, "query_start_loc", None)
    seq_lens = getattr(attn_metadata, "seq_lens", None)
    if starts is None or seq_lens is None:
        return None
    num_requests = int(seq_lens.shape[0])
    if num_requests < 1 or starts.shape[0] < num_requests + 1:
        return None
    host = getattr(attn_metadata, "_qsa_host_meta", None)
    if host is not None and len(host[0]) >= num_requests + 1 and len(host[1]) >= num_requests:
        _QSA_HOST_META_COV[0] += 1
        offsets = host[0][: num_requests + 1]  # host lists: no device sync
        lengths = host[1][:num_requests]
        best = max(range(num_requests), key=lambda i: offsets[i + 1] - offsets[i])
        if _QSA_HOST_META_VERIFY:
            g_off, g_len = starts[: num_requests + 1].tolist(), seq_lens[:num_requests].tolist()
            _QSA_HOST_META_STATS[0] += 1
            if g_off != offsets or int(g_len[best]) != int(lengths[best]):
                _QSA_HOST_META_STATS[1] += 1
                if _QSA_HOST_META_STATS[1] <= 5:
                    from vllm.logger import init_logger
                    init_logger(__name__).error("QSA host meta MISMATCH (%d of %d): cpu %s / %s gpu %s / %s",
                                                _QSA_HOST_META_STATS[1], _QSA_HOST_META_STATS[0], offsets[:8],
                                                lengths[best], g_off[:8], g_len[best])
                offsets, lengths = g_off, g_len
                best = max(range(num_requests), key=lambda i: offsets[i + 1] - offsets[i])
        _qsa_host_meta_report()
    else:
        if _QSA_HOST_META:
            _QSA_HOST_META_COV[1] += 1
            _qsa_host_meta_report()
        offsets = starts[: num_requests + 1].tolist()
        lengths = seq_lens[:num_requests].tolist()
        best = max(range(num_requests), key=lambda i: offsets[i + 1] - offsets[i])
    start, end = offsets[best], offsets[best + 1]
    if end - start < min_rows or end > num_tokens:
        return None

    from .ops.qsa import qsa_get_staging_arena, qsa_retained_history_from, qsa_sparse_paged_attention_staged

    arena = qsa_get_staging_arena(
        kv_cache, getattr(layer, "_qsa_stage_arena_bytes", 0)
    )
    if arena is None:
        return None
    page_size = kv_cache.shape[2]
    max_logical_page = (max(int(lengths[best]), 1) - 1) // page_size
    if max_logical_page >= attn_metadata.block_table.shape[1]:
        return None
    rows = torch.arange(start, end, device=query.device, dtype=torch.int64)
    _e2_ref = getattr(layer, "_flash_e2_lifecycle_ref", None)
    _e2 = _e2_ref() if _e2_ref is not None else None
    if _e2 is not None and _e2.frame is not None:
        from .ops.qsa import flash_e2_arena_attention
        _e2.staged(
            layer._flash_e2_layer_name, best, int(start), int(end), int(lengths[best]),
            (query[:num_tokens], kv_cache, logical_indices, attn_metadata.block_table[best],
             rows, max_logical_page, arena, use_prefill_config, output[:num_tokens]),
            qsa_sparse_paged_attention_staged, flash_e2_arena_attention,
            gpu_metadata=(starts, seq_lens))
        return start, end
    retained, copied = None, 0
    if os.environ.get("QSA_RETAIN_HISTORY", "0") == "1" and not os.path.exists("/work/retain.off"):
        # S3 (make_retain.py): request identity = the runner's per-request id, as for the row cache.
        # /work/retain.off: test-only A/B switch inside one engine process (the launcher removes it).
        import vllm.forward_context as _fc
        uids = getattr(_fc, "QSA_REQ_UID", None)
        if uids is not None and getattr(_fc, "QSA_REQ_UID_WRITER", False) and best < uids.shape[0]:
            retained, copied = qsa_retained_history_from(
                kv_cache, attn_metadata.block_table[best], max_logical_page + 1, int(lengths[best]), uids, best)
    qsa_sparse_paged_attention_staged(
        query[:num_tokens],
        kv_cache,
        logical_indices,
        attn_metadata.block_table[best],
        rows,
        max_logical_page,
        arena,
        use_prefill_config,
        output[:num_tokens],
        retained=retained,
        retained_copied=copied,
    )
    return start, end


class Qwen4ExpQSAFlashAttentionImpl(FlashAttentionImpl):
    """Run paged sparse GQA with the QSA Triton kernel."""

    supports_dcp: bool = False
    supports_pcp: bool = False

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if not is_flash_attn_varlen_func_available():
            raise NotImplementedError("Qwen4Exp QSA requires FlashAttention")
        if self.dcp_world_size != 1:
            raise NotImplementedError(
                "Qwen4Exp QSA does not support decode context parallelism"
            )
        if self.kv_cache_dtype not in ("auto", "bfloat16"):
            raise NotImplementedError("Qwen4Exp QSA requires a BF16 main KV cache")
        self.supports_quant_query_input = False

    def forward_qsa(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: FlashAttentionMetadata,
        output: torch.Tensor,
        token_to_req: torch.Tensor,
        use_prefill_config: bool,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del key, value
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("QSA does not support fused output quantization")
        if self.alibi_slopes is not None or self.sinks is not None:
            raise NotImplementedError("QSA does not support ALiBi or attention sinks")
        if self.sliding_window != (-1, -1):
            raise NotImplementedError("QSA does not support sliding-window attention")

        num_tokens = attn_metadata.num_actual_tokens
        output.zero_()
        if num_tokens == 0:
            return output

        topk_buffer = getattr(layer, "topk_indices_buffer", None)
        if topk_buffer is None:
            raise RuntimeError("QSA owner did not provide its top-k buffer")
        logical_indices = topk_buffer[:num_tokens]
        token_to_req = token_to_req[:num_tokens]
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        if key_cache.dtype != torch.bfloat16 or query.dtype != torch.bfloat16:
            raise NotImplementedError("Qwen4Exp QSA requires BF16 Q/K/V")

        from .ops.qsa import qsa_sparse_paged_attention

        staged = _qsa_staged_prefill(
            layer,
            query,
            kv_cache,
            logical_indices,
            attn_metadata,
            token_to_req,
            num_tokens,
            use_prefill_config,
            output,
        )
        rowcache = getattr(layer, "_qsa_rowcache", None)
        if rowcache is not None and not getattr(__import__("vllm.forward_context").forward_context,
                                                 "QSA_REQ_UID_WRITER", False):
            # Without the runner patch every request would carry the same id: never cache then.
            rowcache = None
        if rowcache is not None:
            # Cache rows belong to requests, not batch indices: with pipeline parallelism two
            # micro-batches alternate, so batch index i is a different request on every other step.
            # A request is identified by the id the model runner assigns it (QSA_REQ_UID, batch
            # order). NOT by its first physical KV page: under prefix caching sessions with the same
            # prompt start share that page, and keying on it let them read each other's rows
            # (cross-session leak, 23 Oct 2026). Each step: find the row owned by each request; give
            # new requests (or ones in their first chunk) the least recently used row and clear its
            # tags. Fixed-shape tensor ops only, so this also replays inside graphs.
            import vllm.forward_context as _fc
            _, tags, _, _, row_owner, row_last, row_map, step = rowcache
            rows = row_owner.shape[0] - 1  # last row is the dummy
            num_reqs = min(attn_metadata.seq_lens.shape[0], attn_metadata.block_table.shape[0], rows)
            query_lens = attn_metadata.query_start_loc[1:num_reqs + 1] - attn_metadata.query_start_loc[:num_reqs]
            owner = _fc.QSA_REQ_UID[:num_reqs]
            active = query_lens > 0
            fresh = active & (attn_metadata.seq_lens[:num_reqs] == query_lens)
            matches = (row_owner[None, :rows] == owner[:, None]) & active[:, None]
            has = matches.any(dim=1) & ~fresh
            match_row = matches.to(torch.int32).argmax(dim=1)
            used = torch.zeros(rows + 1, dtype=torch.int64, device=owner.device).scatter_reduce_(
                0, match_row.long(), has.long(), "amax")
            order = torch.argsort(row_last + used * 2**61)  # unused rows, oldest first; dummy last
            need = active & ~has
            pick = order[(torch.cumsum(need.long(), 0) - 1).clamp(min=0)]
            row = torch.where(has, match_row.long(), torch.where(need, pick, torch.full_like(pick, rows)))
            step.add_(1)
            new_rows = torch.where(need, row, torch.full_like(row, rows))
            tags.index_fill_(0, new_rows, -1)
            row_owner.index_put_((new_rows,), owner)
            row_last.index_put_((row,), step.expand(num_reqs))
            row_last[rows:].fill_(2**62)
            row_owner[rows:].fill_(-1)
            tags[rows:].fill_(-1)
            row_map[:num_reqs].copy_(torch.where(active, row, torch.full_like(row, -1)).to(torch.int32))
            if hasattr(layer, "_d3_qsa_stats"):
                from .ops.qsa import _d3_invalidate
                seq_lens, starts = attn_metadata.seq_lens, attn_metadata.query_start_loc
                slots = tags.shape[1]
                _d3_invalidate[(num_reqs, (slots + 255) // 256)](
                    tags, row_map, seq_lens, starts, layer._d3_qsa_stats,
                    SLOTS=slots, ROWS=rows, TILE=256, VERIFY=not use_prefill_config,
                )
                rowcache = (*rowcache, seq_lens, starts, layer._d3_qsa_stats)
            if os.environ.get("QSA_ROWCACHE_DEBUG") and layer.layer_name.split(".")[-3] == "3":
                dbg = getattr(layer, "_qsa_dbg_steps", 0)
                if dbg < 40:
                    layer._qsa_dbg_steps = dbg + 1
                    from vllm.logger import init_logger
                    init_logger(__name__).warning("QSA_ROWCACHE_DEBUG step=%d owner=%s row=%s has=%s",
                                                  dbg, owner.tolist(), row_map[:num_reqs].tolist(), has.tolist())
        # Hit counters are read back (a GPU sync) only while /work/rowcache.report exists, and only on
        # the first QSA layer of each stage; reading them on every layer and prefill step cost ~15-20 %
        # of prefill throughput.
        if (rowcache is not None and use_prefill_config and layer.layer_name.split(".")[-3] in ("3", "27")
                and os.path.exists("/work/rowcache.report")):
            selected, misses = rowcache[2].tolist()
            if selected:
                from vllm.logger import init_logger
                init_logger(__name__).warning(
                    "QSA_ROWCACHE_HITS layer=%s selected=%d misses=%d hit_rate=%.3f",
                    layer.layer_name, selected, misses, 1 - misses / selected)
            rowcache[2].zero_()
        # A/B switch for experiments: the flush above still runs while the cache is off.
        if rowcache is not None and os.path.exists("/work/rowcache.off"):
            rowcache = None
        if staged is None:
            qsa_sparse_paged_attention(
                query[:num_tokens],
                key_cache,
                value_cache,
                logical_indices,
                attn_metadata.block_table,
                token_to_req,
                use_prefill_config,
                output[:num_tokens],
                rowcache=None if use_prefill_config else rowcache,
            )
            return output
        staged_start, staged_end = staged
        for low, high in ((0, staged_start), (staged_end, num_tokens)):
            if high > low:
                qsa_sparse_paged_attention(
                    query[low:high],
                    key_cache,
                    value_cache,
                    logical_indices[low:high],
                    attn_metadata.block_table,
                    token_to_req[low:high],
                    use_prefill_config,
                    output[low:high],
                )
        return output


class Qwen4ExpQSAAttention(Qwen3NextAttention, AttentionLayerBase):
    """Merged Qwen full-attention owner with a QSA index side branch."""

    supports_dcp = False

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        cache_config = vllm_config.cache_config
        model_config = vllm_config.model_config
        if cache_config is None:
            raise ValueError("Qwen4Exp QSA requires a paged KV cache")
        if model_config.dtype != torch.bfloat16:
            raise NotImplementedError("Qwen4Exp QSA currently requires BF16")
        if cache_config.cache_dtype not in ("auto", "bfloat16"):
            raise NotImplementedError("Qwen4Exp QSA requires a BF16 main KV cache")
        if getattr(quant_config, "kv_cache_scheme", None) is not None:
            raise NotImplementedError("Qwen4Exp QSA does not support KV quantization")
        parallel_config = vllm_config.parallel_config
        if (
            parallel_config.prefill_context_parallel_size > 1
            or parallel_config.decode_context_parallel_size > 1
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA does not support context parallelism"
            )
        if not getattr(config, "is_causal", True):
            raise NotImplementedError("Qwen4Exp QSA requires causal decoder attention")

        self.config = config
        self.hidden_size = int(config.hidden_size)
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = int(config.num_attention_heads)
        if self.total_num_heads % tp_size:
            raise ValueError("QSA attention heads must be divisible by TP size")
        self.num_heads = self.total_num_heads // tp_size
        # Decode/verify batches have at most 1 + num_spec query tokens per
        # request; use_prefill_config (max_query_len > this) steers the
        # config table. Shorter batches take the decode profile — harmless,
        # the difference is tile-shape tuning, not correctness.
        self._max_decode_query_len = 1 + vllm_config.num_speculative_tokens
        self.total_num_kv_heads = int(config.num_key_value_heads)
        if self.total_num_kv_heads >= tp_size:
            if self.total_num_kv_heads % tp_size:
                raise ValueError("QSA KV heads must be divisible by TP size")
        elif tp_size % self.total_num_kv_heads:
            raise ValueError("TP size must be divisible by replicated QSA KV heads")
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = int(config.head_dim or self.hidden_size // self.num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.dual_chunk_attention_config = getattr(
            config, "dual_chunk_attention_config", None
        )
        if self.dual_chunk_attention_config is not None:
            raise NotImplementedError("Qwen4Exp QSA does not support dual-chunk RoPE")
        # Qwen4Exp full-attention checkpoints always pack a sigmoid output
        # gate next to Q, even when an inherited config default says otherwise.
        self.attn_output_gate = True

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads * (1 + self.attn_output_gate),
            self.total_num_kv_heads,
            bias=False,
            quant_config=model.without_modelopt_fp4(quant_config),
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters=config.rope_parameters,
        )
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        mm_config = model_config.multimodal_config
        text_only = mm_config is None or mm_config.language_model_only
        mrope_section = getattr(self.rotary_emb, "mrope_section", None)
        supports_mrope = bool(
            type(self.rotary_emb) is MRotaryEmbedding
            and mrope_section
            and len(mrope_section) == 3
            and sum(mrope_section) == self.rotary_emb.rotary_dim // 2
            and getattr(self.rotary_emb, "mrope_interleaved", False)
        )
        supports_dtype = getattr(self.rotary_emb, "dtype", None) in (
            torch.float16,
            torch.bfloat16,
        )
        self.use_fused_qk_norm_rope_gate = (
            self.attn_output_gate
            and getattr(self.rotary_emb, "is_neox_style", False)
            and current_platform.is_cuda()
            and supports_dtype
            and (text_only or supports_mrope)
        )

        self.layer_name = f"{prefix}.attn"
        if vllm_config.speculative_config is not None:
            self._d3_qsa_layer = layer_id
        self.attn_type = AttentionType.DECODER
        self.kv_cache_dtype = cache_config.cache_dtype
        self.kv_cache_torch_dtype = kv_cache_dtype_str_to_dtype(
            self.kv_cache_dtype, model_config
        )
        if self.kv_cache_torch_dtype != torch.bfloat16:
            raise NotImplementedError("Qwen4Exp QSA requires BF16 cache storage")
        self.kv_sharing_target_layer_name = None
        self.kv_cache = torch.tensor([])
        self._qsa_kv_offload = os.environ.get("VLLM_QSA_KV_OFFLOAD", "0") == "1"
        self._qsa_host_kv = None
        pp = get_pp_group()
        local_start, local_end = get_pp_indices(
            config.num_hidden_layers, pp.rank_in_group, pp.world_size
        )
        self._qsa_offload_layers = sum(
            kind == "full_attention" for kind in config.layer_types[local_start:local_end]
        )
        if self._qsa_kv_offload:
            if vllm_config.speculative_config is not None:
                if vllm_config.speculative_config.method != "mtp":
                    raise NotImplementedError("QSA host KV experiment only supports MTP")
                # The V2 runner places the complete drafter on the last PP stage.
                # Every cache on that stage shares the target-plus-draft budget.
                if pp.is_last_rank:
                    self._qsa_offload_layers += getattr(config, "mtp_num_hidden_layers", 1)
            # QKVParallelLinear already shards/replicates KV heads for TP.
            # Each rank owns only self.num_kv_heads in its pinned host pool.
            # When TP exceeds the checkpoint KV-head count, the same logical
            # head is cached independently by each rank that consumes it.
        self._qsa_stage_min_rows = _QSA_STAGE_MIN_ROWS
        self._qsa_stage_arena_bytes = int(
            os.environ.get("VLLM_QSA_KVO_ARENA", str(192 * 1024 * 1024))
        )
        set_default_quant_scales(self, register_buffer=True)

        self.attn_backend = Qwen4ExpQSAFlashAttentionBackend
        self.impl = Qwen4ExpQSAFlashAttentionImpl(
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
            None,
            None,
            self.kv_cache_dtype,
            None,
            AttentionType.DECODER,
            None,
        )
        self.indexer = QSAIndexer(
            vllm_config=vllm_config,
            config=config,
            layer_id=layer_id,
            rotary_emb=self.rotary_emb,
            quant_config=quant_config,
            prefix=f"{prefix}.indexer",
        )
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        # PACKED selection buffer: the trailing column holds each row's
        # valid-entry count (written by the expand kernel) — never a token
        # index; the sparse attention kernel reads it as its loop bound.
        # MTP skip_topk steps reuse rows frozen from step 0; the count is
        # a row column, so compaction/reuse keep it paired with the content.
        self.register_buffer(
            "topk_indices_buffer",
            torch.empty(
                max_tokens,
                self.indexer.packed_output_width,
                dtype=torch.int32,
            ),
            persistent=False,
        )

        static_context = vllm_config.compilation_config.static_forward_context
        if self.layer_name in static_context:
            raise ValueError(f"Duplicate layer name: {self.layer_name}")
        static_context[self.layer_name] = self

    def get_attn_backend(self) -> type[AttentionBackend]:
        return self.attn_backend

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        return FullAttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            head_size_v=self.head_dim,
            dtype=self.kv_cache_torch_dtype,
            kv_quant_mode=get_kv_quant_mode(self.kv_cache_dtype),
            num_head_slots=1 if self._qsa_kv_offload else None,
            state_content_bytes=2 if self._qsa_kv_offload else None,
        )

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        if not self._qsa_kv_offload:
            super().bind_kv_cache(kv_cache)
            return
        from vllm.logger import init_logger
        from vllm.utils.platform_utils import is_uva_available
        from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
        from .host_memory import allocate_registered_host_tensor

        if not is_uva_available():
            raise RuntimeError("QSA host KV requires CUDA UVA")
        if kv_cache.ndim != 4 or kv_cache.shape[1] != 1 or kv_cache.shape[3] != 1:
            raise ValueError("QSA host KV expected [blocks, 1, tokens, 1] GPU slots")
        num_blocks, _, block_size, _ = kv_cache.shape
        shape = (num_blocks, self.num_kv_heads, block_size, 2 * self.head_dim)
        layer_bytes = (
            num_blocks * self.num_kv_heads * block_size * 2 * self.head_dim * 2
        )
        total_bytes = layer_bytes * self._qsa_offload_layers
        budget = float(os.environ.get("VLLM_QSA_KV_OFFLOAD_MAX_GIB", "64")) * 2**30
        if total_bytes > budget:
            raise RuntimeError(
                f"QSA host KV pool would need {total_bytes / 2**30:.2f} GiB "
                f"across {self._qsa_offload_layers} layers, exceeding "
                f"VLLM_QSA_KV_OFFLOAD_MAX_GIB={budget / 2**30:g}. "
                "Reduce --kv-cache-memory-bytes or --num-gpu-blocks-override."
            )
        self._qsa_host_kv = allocate_registered_host_tensor(shape, torch.bfloat16)
        self._qsa_gpu_slots = kv_cache
        self.kv_cache = get_accelerator_view_from_cpu_tensor(self._qsa_host_kv)
        rc_slots = int(os.environ.get("QSA_ROWCACHE_SLOTS", "0"))
        self._qsa_rowcache = None
        if rc_slots > 0:
            rc_reqs = int(os.environ.get("QSA_ROWCACHE_REQS", "8")) + 1  # + dummy row
            dev = kv_cache.device
            row_last = torch.zeros(rc_reqs, dtype=torch.int64, device=dev)
            row_last[-1] = 2**62  # the dummy row is never chosen for a request
            self._qsa_rowcache = (
                torch.empty((rc_reqs, rc_slots, self.num_kv_heads, 2 * self.head_dim), dtype=torch.bfloat16, device=dev),
                torch.full((rc_reqs, rc_slots), -1, dtype=torch.int32, device=dev),   # tags
                torch.zeros(2, dtype=torch.int64, device=dev),                      # [selected rows, misses]
                torch.empty((rc_reqs, rc_slots), dtype=torch.int32, device=dev),    # per-step claims
                torch.full((rc_reqs,), -1, dtype=torch.int32, device=dev),          # row -> owning request
                row_last,                                                           # row -> last step used
                torch.full((1024,), -1, dtype=torch.int32, device=dev),             # batch index -> row
                torch.zeros(1, dtype=torch.int64, device=dev),                      # step counter
            )
            if hasattr(self, "_d3_qsa_layer"):
                self._d3_qsa_stats = torch.zeros(3, dtype=torch.int64, device=dev)
            # Request identity for the row cache: the model runner (gpu_model_runner patch) writes a
            # unique id per live request, in batch order, into this per-process buffer every step.
            # Fixed address, so graphs replay with the current ids.
            import vllm.forward_context as _fc
            if getattr(_fc, "QSA_REQ_UID", None) is None:
                _fc.QSA_REQ_UID = torch.full((1024,), -2, dtype=torch.int32, device=dev)
            init_logger(__name__).info(
                "QSA row cache %s: %d requests x %d slots, %.1f MiB VRAM",
                self.layer_name, rc_reqs, rc_slots,
                self._qsa_rowcache[0].numel() * 2 / 2**20)
        init_logger(__name__).info(
            "QSA host KV %s: %d blocks x %d tokens, %d local KV heads, "
            "%.3f GiB exact-size pinned (UVA); budget is per rank",
            self.layer_name, num_blocks, block_size, self.num_kv_heads,
            layer_bytes / 2**30,
        )

    @eager_break_during_capture
    def _run_qsa(
        self,
        projected_qk: torch.Tensor,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            output.zero_()
            return
        main_metadata = cast(FlashAttentionMetadata, metadata[self.layer_name])
        if self.kv_cache.numel() == 0:
            raise RuntimeError("QSA main K/V cache is not bound")

        num_tokens = main_metadata.num_actual_tokens
        side_metadata = cast(
            QSAForwardMetadata,
            metadata[self.indexer.raw_key_cache.prefix],
        )
        if side_metadata.num_actual_tokens != num_tokens:
            raise RuntimeError("QSA main and side metadata token counts disagree")
        _s5_op = getattr(self, "_flash_s5_operation", None)
        if _s5_op is not None:
            _s5_op.begin_layer(self.layer_name, self._qsa_host_kv)
        selected = self.indexer(
            projected_qk,
            positions,
            self.topk_indices_buffer[:num_tokens],
        )
        if selected.shape != (num_tokens, self.indexer.packed_output_width):
            raise RuntimeError("QSA indexer returned an invalid selection shape")
        _flash_s5_selection(selected)
        impl = cast(Qwen4ExpQSAFlashAttentionImpl, self.impl)
        impl.do_kv_cache_update(
            self,
            key,
            value,
            self.kv_cache,
            main_metadata.slot_mapping,
        )
        _s5_op = getattr(self, "_flash_s5_operation", None)
        if _s5_op is not None:
            _s5_op.producer_submitted(self.layer_name, key, value, self.kv_cache)
        impl.forward_qsa(
            self,
            query,
            key,
            value,
            self.kv_cache,
            main_metadata,
            output,
            token_to_req=side_metadata.token_to_req,
            use_prefill_config=main_metadata.max_query_len > self._max_decode_query_len,
        )
        _s5_op = getattr(self, "_flash_s5_operation", None)
        if _s5_op is not None:
            _s5_op.end_layer(self.layer_name)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v, gate = self._project_qkv_gate(qkv, positions)
        num_tokens = hidden_states.shape[0]
        query = q.view(num_tokens, self.num_heads, self.head_dim)
        key = k.view(num_tokens, self.num_kv_heads, self.head_dim)
        value = v.view(num_tokens, self.num_kv_heads, self.head_dim)
        attn_output = torch.empty_like(query)
        # Keep the index projection outside the eager break.
        projected_qk, _ = self.indexer.index_qk_proj(hidden_states)
        self._run_qsa(
            projected_qk,
            positions,
            query,
            key,
            value,
            attn_output,
        )
        flat_output = attn_output.view(num_tokens, -1)
        if gate is not None:
            flat_output = flat_output * torch.sigmoid(gate)
        output, _ = self.o_proj(flat_output)
        return output

    # --- Flash-Next E3 lane: projections before and the output path after the
    # bounded attention operation.  Byte-copied from forward above; the lane's
    # qsa_driver runs the producer and the one-bucket generator in between.
    def _flash_e3_attention_pre(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> dict:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v, gate = self._project_qkv_gate(qkv, positions)
        num_tokens = hidden_states.shape[0]
        query = q.view(num_tokens, self.num_heads, self.head_dim)
        key = k.view(num_tokens, self.num_kv_heads, self.head_dim)
        value = v.view(num_tokens, self.num_kv_heads, self.head_dim)
        attn_output = torch.empty_like(query)
        projected_qk, _ = self.indexer.index_qk_proj(hidden_states)
        return {
            "query": query,
            "key": key,
            "value": value,
            "gate": gate,
            "attn_output": attn_output,
            "projected_qk": projected_qk,
            "num_tokens": num_tokens,
        }

    def _flash_e3_attention_post(self, state: dict) -> torch.Tensor:
        flat_output = state["attn_output"].view(state["num_tokens"], -1)
        gate = state["gate"]
        if gate is not None:
            flat_output = flat_output * torch.sigmoid(gate)
        output, _ = self.o_proj(flat_output)
        return output


from vllm.v1.flash_e3.lane_comm import register_selection_op
_flash_s5_selection = register_selection_op()

def _flash_s5_staged_operation(
    operation,
    layer,
    query,
    kv_cache,
    logical_indices,
    attn_metadata,
    num_tokens,
    use_prefill_config,
    output,
):
    """Dense staged rows driven by the worker's bounded prefill operation.

    Installed only for a real S5 prefill transaction.  The CPU host metadata is
    mandatory; a missing/fragmented plan, sparse compaction or retained-bucket
    shortcut raises instead of silently reverting to the whole-batch path.
    """
    if not getattr(layer, "_qsa_kv_offload", False):
        raise RuntimeError("S5 operation requires the QSA host-KV path")
    min_rows = getattr(layer, "_qsa_stage_min_rows", 0)
    _observe_shape = getattr(operation, "observe_chunk_shape", None)
    if callable(_observe_shape):
        _observe_shape(num_tokens, min_rows, "dense_staged")
    if min_rows <= 0 or num_tokens < min_rows:
        raise RuntimeError("S5 operation requires the staged dense row threshold")
    host = getattr(attn_metadata, "_qsa_host_meta", None)
    starts = getattr(attn_metadata, "query_start_loc", None)
    seq_lens = getattr(attn_metadata, "seq_lens", None)
    if host is None or starts is None or seq_lens is None:
        raise RuntimeError("S5 operation requires CPU host metadata; no device readback")
    num_requests = int(seq_lens.shape[0])
    if num_requests != 1 or starts.shape[0] != 2:
        raise RuntimeError("S5 operation received invalid request metadata")
    if len(host[0]) < num_requests + 1 or len(host[1]) < num_requests:
        raise RuntimeError("S5 operation requires the complete CPU host metadata")
    offsets = host[0][: num_requests + 1]
    lengths = host[1][: num_requests]
    best = 0  # one admitted request; no mixed-batch UVA remainder
    start, end = offsets[best], offsets[best + 1]
    if start != 0 or end - start < min_rows or end != num_tokens:
        raise RuntimeError("S5 operation cannot stage this request's rows")
    from .ops.qsa import flash_s5_arena_attention, qsa_get_staging_arena
    arena = qsa_get_staging_arena(
        kv_cache, getattr(layer, "_qsa_stage_arena_bytes", 0)
    )
    if arena is None:
        raise RuntimeError("S5 operation has no staging arena")
    page_size = kv_cache.shape[2]
    max_logical_page = (max(int(lengths[best]), 1) - 1) // page_size
    if max_logical_page >= attn_metadata.block_table.shape[1]:
        raise RuntimeError("S5 operation page plan exceeds the block table")
    rows = torch.arange(start, end, device=query.device, dtype=torch.int64)
    operation.bind_plan(
        layer.layer_name,
        attn_metadata.block_table[best],
        max_logical_page + 1,
        int(lengths[best]),
        arena,
    )
    yield from flash_s5_arena_attention(
        query[:num_tokens],
        kv_cache,
        logical_indices,
        attn_metadata.block_table[best],
        rows,
        max_logical_page,
        arena,
        use_prefill_config,
        output[:num_tokens],
        e3op=operation,
    )
    return start, end


def _flash_s5_sparse_staged_operation(
    operation,
    layer,
    query,
    kv_cache,
    logical_indices,
    attn_metadata,
    num_tokens,
    use_prefill_config,
    output,
):
    """Compact-row staged rows driven by the worker's bounded prefill operation.

    Installed only for a real S5 prefill transaction.  The CPU host metadata is
    mandatory; a missing/fragmented plan, an unadmitted sparse route or a
    retained-bucket shortcut raises instead of silently reverting to the whole-batch path.
    """
    if not getattr(layer, "_qsa_kv_offload", False):
        raise RuntimeError("S5 operation requires the QSA host-KV path")
    min_rows = getattr(layer, "_qsa_stage_min_rows", 0)
    _observe_shape = getattr(operation, "observe_chunk_shape", None)
    if callable(_observe_shape):
        _observe_shape(num_tokens, min_rows, "sparse_staged")
    if min_rows <= 0 or num_tokens < min_rows:
        raise RuntimeError("S5 operation requires the staged dense row threshold")
    host = getattr(attn_metadata, "_qsa_host_meta", None)
    starts = getattr(attn_metadata, "query_start_loc", None)
    seq_lens = getattr(attn_metadata, "seq_lens", None)
    if host is None or starts is None or seq_lens is None:
        raise RuntimeError("S5 operation requires CPU host metadata; no device readback")
    num_requests = int(seq_lens.shape[0])
    if num_requests != 1 or starts.shape[0] != 2:
        raise RuntimeError("S5 operation received invalid request metadata")
    if len(host[0]) < num_requests + 1 or len(host[1]) < num_requests:
        raise RuntimeError("S5 operation requires the complete CPU host metadata")
    offsets = host[0][: num_requests + 1]
    lengths = host[1][: num_requests]
    best = 0  # one admitted request; no mixed-batch UVA remainder
    start, end = offsets[best], offsets[best + 1]
    if start != 0 or end - start < min_rows or end != num_tokens:
        raise RuntimeError("S5 operation cannot stage this request's rows")
    from .ops.qsa import flash_s5_sparse_arena_attention, qsa_get_staging_arena
    arena = qsa_get_staging_arena(
        kv_cache, getattr(layer, "_qsa_stage_arena_bytes", 0)
    )
    if arena is None:
        raise RuntimeError("S5 operation has no staging arena")
    page_size = kv_cache.shape[2]
    max_logical_page = (max(int(lengths[best]), 1) - 1) // page_size
    if max_logical_page >= attn_metadata.block_table.shape[1]:
        raise RuntimeError("S5 operation page plan exceeds the block table")
    rows = torch.arange(start, end, device=query.device, dtype=torch.int64)
    operation.bind_plan(
        layer.layer_name,
        attn_metadata.block_table[best],
        max_logical_page + 1,
        int(lengths[best]),
        arena,
    )
    operation.bind_sparse_context(
        layer.layer_name,
        arena,
        attn_metadata.block_table[best],
        min_pages=arena.shape[0],
    )
    # Native row1 qualification binds the original UVA view and the original
    # attention function; both are no-ops unless qualification is enabled.
    operation.bind_row1_uva(layer.layer_name, kv_cache)
    from .ops.qsa import flash_e2_arena_attention
    operation.bind_row1_reference(layer.layer_name, flash_e2_arena_attention)
    yield from flash_s5_sparse_arena_attention(
        query[:num_tokens],
        kv_cache,
        logical_indices,
        attn_metadata.block_table[best],
        rows,
        max_logical_page,
        arena,
        use_prefill_config,
        output[:num_tokens],
        e3op=operation,
    )
    operation.row1_output(
        layer.layer_name,
        query[:num_tokens],
        kv_cache,
        logical_indices,
        attn_metadata.block_table[best],
        rows,
        max_logical_page,
        arena,
        use_prefill_config,
        output[:num_tokens],
    )
    return start, end


__all__ = [
    "QSAIndexer",
    "Qwen4ExpQSAAttention",
    "Qwen4ExpQSAFlashAttentionBackend",
    "Qwen4ExpQSAFlashAttentionImpl",
]
