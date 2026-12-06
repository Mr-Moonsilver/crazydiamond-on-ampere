"""D3 Phase B (P4-B, lane half): the native lane under a speculative config, and the ``lane-spec-aware`` cap.

What the lane does under MTP1, each part equal to stock's handling of the same prefill row (witness
tests/p4b_spec_witness.py, in the pinned image over the real builders):

* Attention metadata. The lane builds its own through attn_utils.build_attn_metadata with private builders and
  ``MambaHybridAttnMetadata(is_prefilling=ones, num_accepted_tokens=None, num_decode_draft_tokens_cpu=None)``
  (lane_chunk.py build_metadata); it never calls ``model_state.prepare_attn``, so attn_meta_batch's spec fallback
  never reaches it. Stock's spec prepare_attn for the same row passes the draft count -1 and the slot's accepted count;
  every GDN, PLE, QSA and FA builder then returns the same metadata, field for field, for chunks of 1, 2, 3 and 1024
  rows on both PP stages. The one difference is PleShortConvAttentionMetadata.num_decode_draft_tokens_cpu, an input
  the builder carries through (stock [-1], lane None), and no forward reads it (the witness's AST scan of the image).
* Accepted counts. The lane writes ``num_accepted_tokens_gpu[req_index] = 1`` at the chunk's own slot only, before
  the align postprocess; stock's chunked-prefill postprocess writes max(num_sampled, 1) = 1 there, and add_request 1.
* Drafts. A lane chunk carries no draft rows (num_draft_tokens 0, none per request): drafts start after the prompt's
  last row, which stays on stock's handback step (P8), so accept/reject never touches a row the lane wrote.

bind(runner) provides the cap on a worker whose config is the proved one: method mtp, k = 1, mamba_cache_mode align,
no recoverssm. Any other spec config gets no cap, so the scheduler gate keeps refusing native admission (gate-config).
Without a speculative config it does nothing.
"""

SCHEMA = 'd3-lane-spec/1'
CAP = 'lane-spec-aware'


def facts(vllm_config, model_state=None):
    """(ok, detail): whether this worker's spec config is the one the lane-half witness proves."""
    from . import spec_caps
    method, k = spec_caps.spec_shape(vllm_config)
    cache = getattr(vllm_config, 'cache_config', None)
    detail = dict(method=str(method), num_spec=k if type(k) is int else -1,
                  cache_mode=str(getattr(cache, 'mamba_cache_mode', None)))
    if method != 'mtp' or k != 1:
        return False, dict(detail, reason='spec-shape')
    if detail['cache_mode'] != 'align':
        return False, dict(detail, reason='cache-mode')
    if bool(getattr(cache, 'use_kda_recoverssm', False)) or getattr(model_state, 'recoverssm', None) is not None:
        return False, dict(detail, reason='recoverssm')
    return True, detail


def bind(runner):
    """Worker install: provide ``lane-spec-aware`` when the config is the proved one. Returns the detail or None."""
    from . import spec_caps
    vllm_config = getattr(runner, 'vllm_config', None)
    if not spec_caps.spec_on(vllm_config):
        return None
    ok, detail = facts(vllm_config, getattr(runner, 'model_state', None))
    if ok:
        spec_caps.provide(CAP, schema=SCHEMA, num_spec=1, metadata='lane-own', accepted='stock-value')
    return dict(detail, provided=ok)


__all__ = ['CAP', 'SCHEMA', 'bind', 'facts']
