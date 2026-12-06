"""D3 Phase B (P4-B decode half): GDN metadata batching for spec-decode steps (attn-meta option A under MTP1).

Switch ``FLASH_ATTN_META_GDN_SPEC``: unset or ``0`` off, ``1`` on, anything else refuses at install. It acts only
inside attn_meta_batch's ``GdnBatch`` (``FLASH_ATTN_META_GDN_BATCH=1``, selected per arm by attn_meta_select), and only
on a step for which GdnBatch would fall back with reason ``spec``. Off: ``make`` returns None and GdnBatch is unchanged.

Why. Under a speculative config ``attn_meta_batch.eligible_groups`` returns ``spec`` on every step, so every verify
step runs stock ``prepare_attn``: 18 one-layer GDN builds per rank, each taking the spec branch of
``GDNAttentionMetadataBuilder.build`` (a pinned H2D copy of the mask, two CPU-mask index copies, the align gather, the
CPU query-length arithmetic, the FULL-buffer copies and fills). The c8 MTP serve's startup anatomy (seam
``prep_attn_meta``, decode-like rows) read 8.1-9.5 ms per step on its ranks, against 0.82-1.23 ms on K0.

What it does, on the eligible case only (``plan``): every real row is a spec-decode row with k = 1 draft, the padding
rows have zero length, and every GDN builder would take stock's all-spec FULL branch (``num_prefills == 0``,
``num_decodes == 0``, the FULL copy). Then:

1. stock ``prepare_attn`` for every other group (PLE, QSA ring, QSA compressed, FA) with the GDN groups masked out,
   exactly as GdnBatch's non-spec path does;
2. once for all GDN groups: the align start index, one stacked gather of the 1 + k state columns, the mask, the token
   index, the spec query_start_loc and the accepted counts, each the value stock computes per group;
3. ``_foreach_copy_`` of those into every GDN builder's OWN persistent buffers (stock's ``[:R]`` / ``[:R+1]`` /
   ``[:S]`` ranges, padding rows set to stock's fill values), and per-layer ``GDNAttentionMetadata`` equal to stock's
   field by field, in stock's dict order.

Every other case returns None and GdnBatch calls stock unchanged (its ``spec`` fallback counter). The FULL graph reads
only the builders' persistent buffers, which hold the same values at the same addresses as after stock's build.

Bounded: a fixed counter table, no logging on the step path, no allocation that outlives the call except the returned
metadata. No buffer is shared between native and stock; the native lane never calls ``prepare_attn``.
"""
import os

ENV = 'FLASH_ATTN_META_GDN_SPEC'
SCHEMA = 'attn-meta-gdn-spec/1'
NUM_SPEC = 1         # proved at MTP1 (k = 1) only

# Fallback reasons, a fixed set.
REASONS = ('mode', 'capture', 'ubatch', 'num-spec', 'cache-mode', 'recoverssm', 'dcp', 'empty', 'no-drafts',
           'prefilling', 'not-all-spec', 'qsl', 'padding', 'builder', 'aligned', 'block-size', 'width',
           'few-groups')


class AttnMetaSpecError(RuntimeError):
    pass


def enabled(env=None):
    env = os.environ if env is None else env
    value = env.get(ENV, '0')
    if value not in ('0', '1'):
        raise AttnMetaSpecError(ENV + ' must be 0 or 1')
    return value == '1'


def _gdn_cls():
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
    return GDNAttentionMetadataBuilder


class Plan:
    __slots__ = ('ids', 'n', 'R', 'T', 'S', 'spec_tokens')

    def __init__(self, ids, n, R, T, S, spec_tokens):
        self.ids, self.n, self.R, self.T, self.S, self.spec_tokens = ids, n, R, T, S, spec_tokens


def plan(mstate, input_batch, cudagraph_mode, block_tables, attn_groups, for_capture, ubatch_idx=0):
    """(Plan, None) when every GDN builder would take stock's all-spec FULL branch, else (None, reason)."""
    import numpy as np
    from vllm.config.compilation import CUDAGraphMode
    if cudagraph_mode != CUDAGraphMode.FULL:
        return None, 'mode'
    if for_capture:
        return None, 'capture'
    if ubatch_idx != 0:
        return None, 'ubatch'
    cfg = mstate.vllm_config
    k = cfg.num_speculative_tokens
    if k != NUM_SPEC:
        return None, 'num-spec'
    if cfg.cache_config.mamba_cache_mode != 'align':
        return None, 'cache-mode'
    if getattr(mstate, 'recoverssm', None) is not None:
        return None, 'recoverssm'
    if getattr(input_batch, 'dcp_local_seq_lens', None) is not None:
        return None, 'dcp'
    n = input_batch.num_reqs
    if n == 0:
        return None, 'empty'
    drafts = input_batch.num_draft_tokens_per_req
    if drafts is None:
        return None, 'no-drafts'
    if bool(np.asarray(input_batch.is_prefilling_np[:n]).any()):
        return None, 'prefilling'
    # stock prepare_attn: a row is a spec-decode row when it has drafts and exactly one non-draft token is scheduled.
    drafts = np.asarray(drafts[:n])
    sched = np.asarray(input_batch.num_scheduled_tokens[:n])
    if drafts.shape != (n,) or sched.shape != (n,) or not (drafts == k).all() or not (sched == k + 1).all():
        return None, 'not-all-spec'
    R = input_batch.num_reqs_after_padding          # FULL: stock's num_reqs (the builders' batch_size)
    T = input_batch.num_tokens_after_padding        # FULL: stock's num_actual_tokens
    qsl_np = np.asarray(input_batch.query_start_loc_np)
    if R < n or qsl_np.shape != (R + 1,) or tuple(input_batch.query_start_loc.shape) != (R + 1,):
        return None, 'qsl'
    lens = qsl_np[1:] - qsl_np[:-1]
    # Stock's mask is the first n rows (padding rows carry -1). The all-spec branch needs every non-spec (padding) row
    # at zero length: then num_prefills == num_decodes == 0.
    if (lens[n:] != 0).any():
        return None, 'padding'
    spec_tokens = int(lens.sum())                   # stock: query_lens_cpu.sum() - prefill - decode tokens
    S = min(n * (k + 1), int(qsl_np[-1]))           # stock: spec_token_size
    gdn = _gdn_cls()
    ids, block, width = [], None, None
    for gid, row in enumerate(attn_groups):
        if len(row) != 1 or len(row[0].metadata_builders) != 1:
            continue
        b = row[0].metadata_builders[0]
        if type(b) is not gdn:
            continue
        spec = b.kv_cache_spec
        cap = b.decode_cudagraph_max_bs
        if (not b.use_spec_decode or b.num_spec != k or not b.use_full_cuda_graph or spec.num_speculative_blocks != k
                or n > cap or spec_tokens > cap or R > cap):
            return None, 'builder'
        if hasattr(b, 'mamba_aligned_state_indices'):
            return None, 'aligned'
        if block is None:
            block, width = spec.block_size, block_tables[gid].shape[1]
        if spec.block_size != block:
            return None, 'block-size'
        if block_tables[gid].shape[1] != width or block_tables[gid].shape[0] < R:
            return None, 'width'
        ids.append(gid)
    if len(ids) < 2:
        return None, 'few-groups'
    return Plan(tuple(ids), n, R, T, S, spec_tokens), None


def batched_spec_prepare_attn(stock, mstate, input_batch, cudagraph_mode, block_tables, slot_mappings, attn_groups,
                              kv_cache_config, p):
    import torch
    from vllm.v1.attention.backends import gdn_attn
    GDNAttentionMetadata = gdn_attn.GDNAttentionMetadata
    null_block = gdn_attn.NULL_BLOCK_ID
    k = NUM_SPEC
    ids, n, R, S = p.ids, p.n, p.R, p.S
    idset = set(ids)
    masked = [[] if i in idset else row for i, row in enumerate(attn_groups)]
    rest = stock(mstate, input_batch, cudagraph_mode, block_tables, slot_mappings, masked, kv_cache_config,
                 for_capture=False, ubatch_idx=0)
    builders = [attn_groups[i][0].metadata_builders[0] for i in ids]
    G = len(ids)
    qsl = input_batch.query_start_loc               # [R+1], stock's m.query_start_loc
    dev = qsl.device
    bs = builders[0].kv_cache_spec.block_size
    seq_lens = input_batch.seq_lens[:R]
    # mamba_get_block_table_tensor (align), once for all groups: columns start .. start + k.
    start = (seq_lens - 1) // bs
    start.clamp_(min=0)
    offsets = torch.arange(1 + k, device=dev, dtype=torch.int32)
    index = (start.unsqueeze(1) + offsets).to(torch.int64)
    states = torch.gather(torch.stack([block_tables[i] for i in ids]), 2, index.unsqueeze(0).expand(G, R, 1 + k))
    if R > n:
        states[:, n:].fill_(null_block)             # stock: spec_state_indices_tensor[num_spec_decodes:].fill_
    # stock: spec_sequence_masks[:n] True (the mask), [n:R] False (the fill).
    mask = torch.arange(R, device=dev, dtype=torch.int32) < n
    # stock: spec_token_indx = arange(spec_token_size).
    token_indx = torch.arange(S, dtype=torch.int32, device=dev)
    # stock: spec_query_start_loc[:n+1] = qsl[:n+1], [n+1:R+1] filled with qsl[n].
    qsl_out = torch.empty(R + 1, dtype=qsl.dtype, device=dev)
    qsl_out[:n + 1].copy_(qsl[:n + 1])
    if R > n:
        qsl_out[n + 1:].fill_(qsl[n])
    # stock prepare_attn's num_accepted_tokens; the builder copies its first n rows and fills [n:R] with 1, which
    # new_ones already holds.
    accepted = mstate.num_accepted_tokens_gpu.new_ones(R)
    accepted[:n] = mstate.num_accepted_tokens_gpu[input_batch.idx_mapping]
    dst_states = [b.spec_state_indices_tensor[:R] for b in builders]
    dst_masks = [b.spec_sequence_masks[:R] for b in builders]
    dst_tok = [b.spec_token_indx[:S] for b in builders]
    dst_qsl = [b.spec_query_start_loc[:R + 1] for b in builders]
    dst_acc = [b.num_accepted_tokens[:R] for b in builders]
    torch._foreach_copy_(dst_states, list(states.unbind(0)), non_blocking=True)
    torch._foreach_copy_(dst_masks, [mask] * G, non_blocking=True)
    torch._foreach_copy_(dst_tok, [token_indx] * G, non_blocking=True)
    torch._foreach_copy_(dst_qsl, [qsl_out] * G, non_blocking=True)
    torch._foreach_copy_(dst_acc, [accepted] * G, non_blocking=True)
    gdn = {}
    for i, b, st, ms, tk, ql, ac in zip(ids, builders, dst_states, dst_masks, dst_tok, dst_qsl, dst_acc):
        md = GDNAttentionMetadata(
            num_prefills=0, num_prefill_tokens=0, num_decodes=0, num_decode_tokens=0,
            num_spec_decodes=n, num_spec_decode_tokens=p.spec_tokens, num_actual_tokens=p.T,
            has_initial_state=None, spec_query_start_loc=ql, non_spec_query_start_loc=None,
            spec_state_indices_tensor=st, non_spec_state_indices_tensor=None,
            spec_sequence_masks=ms, spec_token_indx=tk, non_spec_token_indx=b.non_spec_token_indx[:0],
            num_accepted_tokens=ac, chunk_indices=None, chunk_offsets=None, prefill_query_start_loc=None,
            prefill_state_indices=None, prefill_has_initial_state=None, nums_dict=None, batch_ptr=None,
            token_chunk_offset_ptr=None)
        for name in attn_groups[i][0].layer_names:
            gdn[name] = md
    out = {}
    for i, row in enumerate(attn_groups):
        for g in row:
            for name in g.layer_names:
                out[name] = gdn[name] if i in idset else rest[name]
    return out


class SpecBatch:
    """GdnBatch's spec-step path for one model state: the batched build when ``plan`` passes, None otherwise."""

    def __init__(self, mstate, stock):
        self.mstate = mstate
        self.stock = stock
        self.batched = 0
        self.fallback = dict.fromkeys(REASONS, 0)

    def counters(self):
        return dict(schema=SCHEMA, batched=self.batched, fallback=dict(self.fallback))

    def __call__(self, input_batch, cudagraph_mode, block_tables, slot_mappings, attn_groups, kv_cache_config,
                 for_capture=False, ubatch_idx=0):
        p, reason = plan(self.mstate, input_batch, cudagraph_mode, block_tables, attn_groups, for_capture,
                         ubatch_idx)
        if p is None:
            self.fallback[reason] += 1
            return None
        self.batched += 1
        return batched_spec_prepare_attn(self.stock, self.mstate, input_batch, cudagraph_mode, block_tables,
                                         slot_mappings, attn_groups, kv_cache_config, p)


def make(mstate, stock, *, env=None, logger=None):
    """attn_meta_batch.install's call: a SpecBatch when the switch is on and the config is MTP1, None when off."""
    if not enabled(env):
        return None
    cfg = mstate.vllm_config
    k = cfg.num_speculative_tokens
    if logger is None:
        try:
            from vllm.logger import init_logger
            logger = init_logger(__name__)
        except ImportError:
            import logging
            logger = logging.getLogger(__name__)
    if k == 0:
        # A K0 serve with the switch on: no spec step exists, GdnBatch stays as it is.
        logger.info('flash-attn-meta-spec inactive schema=%s num_spec=0', SCHEMA)
        return None
    if k != NUM_SPEC:
        raise AttnMetaSpecError('%s=1 needs num_speculative_tokens=%d, not %r' % (ENV, NUM_SPEC, k))
    if cfg.cache_config.mamba_cache_mode != 'align':
        raise AttnMetaSpecError(ENV + '=1 needs mamba_cache_mode=align')
    batch = SpecBatch(mstate, stock)
    logger.info('flash-attn-meta-spec installed schema=%s num_spec=%d', SCHEMA, NUM_SPEC)
    return batch


__all__ = ['ENV', 'NUM_SPEC', 'REASONS', 'SCHEMA', 'AttnMetaSpecError', 'Plan', 'SpecBatch',
           'batched_spec_prepare_attn', 'enabled', 'make', 'plan']
