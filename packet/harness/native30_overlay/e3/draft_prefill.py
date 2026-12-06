"""D3 Phase B (P8): draft prefill on the native lane. CPU parts: row maps, lookahead, layer accounting.

What stock does (img v1/worker/gpu/spec_decode/autoregressive/speculator.py, image ad067db5): propose runs on every
step that carries prompt rows, chunked prefill included, so the drafter's layer 48 holds KV for every prompt row.
* _prepare_prefill_inputs_kernel: for a request whose scheduled query is rows [s, e) of its prompt, draft row t in
  [s, e - 1) takes the target token at t + 1. The last row e - 1 takes next_prefill_tokens (the prompt token at e) on
  a chunked step, or the sampled token on the step that ends the prompt. Positions are the target's.
* The draft's hidden input for row t is the target's pre-final-mixer multi stream at t, [T, hc_count*H]
  (e3_sources/model.py: the final mixer's multi_hidden, copied to _mtp_hidden_buffer).
* Images (e3_sources/mm_encoder.py gather_mm_embeddings with draft_lookahead=1): the draft's image window is the
  target window shifted by one row (mm_rows below).

On the native lane a chunk is rows [chunk_start, chunk_end) with chunk_end <= native_end <= prompt_end - 1
(lane_chunk.ChunkAdmission). The lane never holds the prompt's last row: stock's handback step does, and its propose
writes the tail rows, the last one with the sampled token. So every native draft row's next token is a prompt token.
The only token outside the chunk is the lookahead tokens[chunk_end]; under spec the scheduler adds it to the
admission (draft_lookahead).

  lookahead(tokens, chunk_end, native_end, prompt_end)    the admission's draft_lookahead
  DraftRows.of(...)                                        one native chunk's draft rows
  stock_rows(query_ids, query_start, next_token)           the stock kernel for one request (reference)
  prompt_rows(tokens, native_chunks, tail, sampled)        a whole prompt: native chunks plus the stock tail
  mm_rows(features, chunk_start, chunk_end, encoded)       per draft row: token embedding or an image embedding
  qsa_histories(layer_types, local_start, local_end, last_rank, mtp_layers)   host-KV QSA layers on one rank
  draft_qsa_modules(runner)                                the drafter's host-KV QSA attention modules
Reprs hold counts only, never token ids.
"""

SCHEMA = 'd3-draft-prefill/1'
GEOMETRY_TAIL_MAX = 64          # wire_v1.GEOMETRY_TAIL_MAX: native_end leaves stock at most this many rows


class DraftPrefillError(ValueError):
    pass


def _need(ok, why):
    if not ok:
        raise DraftPrefillError(why)


def _token(value, name):
    _need(type(value) is int and value >= 0, name + ' must be a non-negative int')
    return value


def _tokens(values, name):
    _need(type(values) is tuple, name + ' must be a tuple')
    for v in values:
        _token(v, name)
    return values


def lookahead(tokens, chunk_end, native_end, prompt_end):
    """The token at chunk_end: draft row chunk_end - 1's input. Always a prompt token on the lane."""
    _need(type(chunk_end) is int and type(native_end) is int and type(prompt_end) is int, 'bounds must be ints')
    _need(0 < chunk_end <= native_end <= prompt_end - 1, 'chunk must leave the prompt\'s last row to stock')
    _need(len(tokens) >= prompt_end, 'token list is shorter than the prompt')
    return _token(int(tokens[chunk_end]), 'draft_lookahead')


class DraftRows:
    """One native chunk's draft rows: row t (position t) takes token t + 1; the last row takes the lookahead."""
    __slots__ = ('chunk_start', 'chunk_end', 'input_ids')

    def __init__(self, chunk_start, chunk_end, input_ids):
        self.chunk_start, self.chunk_end, self.input_ids = chunk_start, chunk_end, input_ids

    @classmethod
    def of(cls, chunk_start, chunk_end, native_end, prompt_end, input_ids, draft_lookahead):
        _need(all(type(v) is int for v in (chunk_start, chunk_end, native_end, prompt_end)), 'bounds must be ints')
        _need(0 <= chunk_start < chunk_end <= native_end <= prompt_end - 1,
              'chunk must lie inside the prompt and leave the last row')
        _need(1 <= prompt_end - native_end <= GEOMETRY_TAIL_MAX, 'native_end leaves stock more than a geometry tail')
        _tokens(input_ids, 'input_ids')
        _need(len(input_ids) == chunk_end - chunk_start, 'input_ids length differs from the chunk')
        _token(draft_lookahead, 'draft_lookahead')
        return cls(chunk_start, chunk_end, input_ids[1:] + (draft_lookahead,))

    @classmethod
    def of_admission(cls, admission):
        """From a lane_chunk.ChunkAdmission (or wire AdmissionRecord) that carries draft_lookahead."""
        t = admission.transaction
        return cls.of(t.chunk_start, t.chunk_end, admission.native_end, admission.prompt_end, admission.input_ids,
                      getattr(admission, 'draft_lookahead', None))

    @property
    def num_rows(self):
        return self.chunk_end - self.chunk_start

    @property
    def positions(self):
        return range(self.chunk_start, self.chunk_end)

    def __repr__(self):
        return 'DraftRows(rows=%d, start=%d, end=%d)' % (self.num_rows, self.chunk_start, self.chunk_end)


def stock_rows(query_ids, query_start, next_token, num_rejected=0):
    """_prepare_prefill_inputs_kernel for one request: (draft ids, positions, last-token index within the query).

    query_ids are the target's scheduled ids, query_start their first position. next_token is last_sampled when the
    step sampled (num_sampled > 0), else next_prefill_tokens. Rejected rows sit at the query's end and get no draft row.
    """
    _tokens(query_ids, 'query_ids')
    _token(next_token, 'next_token')
    n = len(query_ids) - num_rejected
    _need(n >= 1, 'query has no accepted rows')
    ids = query_ids[1:n] + (next_token,)
    return ids, tuple(range(query_start, query_start + n)), n - 1


def prompt_rows(tokens, native_chunks, tail, sampled):
    """Every prompt row's draft input, built the lane's way: native chunks (DraftRows) then the stock tail step.

    native_chunks: [(chunk_start, chunk_end), ...] in order, covering [0, native_end). tail: (native_end,
    prompt_end), one stock step that samples; its propose takes `sampled` at the prompt's last row.
    Returns a tuple of draft ids, one per prompt row; raises if a row is covered twice or not at all.
    """
    native_end, prompt_end = tail
    _need(len(tokens) >= prompt_end, 'token list is shorter than the prompt')
    out = [None] * prompt_end
    cursor = 0
    for chunk_start, chunk_end in native_chunks:
        _need(chunk_start == cursor, 'native chunks must be contiguous from 0')
        rows = DraftRows.of(chunk_start, chunk_end, native_end, prompt_end, tuple(tokens[chunk_start:chunk_end]),
                            lookahead(tokens, chunk_end, native_end, prompt_end))
        out[chunk_start:chunk_end] = rows.input_ids
        cursor = chunk_end
    _need(cursor == native_end, 'native chunks must end at native_end')
    ids, positions, _ = stock_rows(tuple(tokens[native_end:prompt_end]), native_end, sampled)
    for p, v in zip(positions, ids):
        _need(out[p] is None, 'row covered twice')
        out[p] = v
    _need(None not in out, 'row not covered')
    return tuple(out)


def mm_rows(features, chunk_start, chunk_end, encoded):
    """Per draft row of [chunk_start, chunk_end): ('token',) or ('embed', feature_index, embed_index).

    The port of gather_mm_embeddings(draft_lookahead=1) for one request: the window is [chunk_start + 1,
    chunk_end + 1). features: [(offset, length, is_embed or None), ...] in prompt order (PlaceholderRange: is_embed
    marks which of the span's rows carry an embedding; None means all). encoded: indices of the features whose encoder
    output exists. A feature missing from the cache that starts at or after chunk_end (reached only through the +1
    lookahead) falls back to the token embedding, as stock does; any other miss raises.
    """
    lo, hi = chunk_start + 1, chunk_end + 1
    rows = [('token',)] * (chunk_end - chunk_start)
    for index, (offset, length, is_embed) in enumerate(features):
        if offset >= hi or offset + length <= lo:
            continue
        start_idx, end_idx = max(lo - offset, 0), min(hi - offset, length)
        if index not in encoded:
            if offset + 1 >= hi:        # stock: start_pos + draft_lookahead >= cur_query_end
                continue
            raise DraftPrefillError('encoder cache miss inside the draft window')
        embed_before = 0 if is_embed is None else sum(1 for x in is_embed[:start_idx] if x)
        k = embed_before
        for j in range(start_idx, end_idx):
            if is_embed is None or is_embed[j]:
                rows[offset + j - lo] = ('embed', index, k)
                k += 1
    return tuple(rows)


def qsa_histories(layer_types, local_start, local_end, last_rank, mtp_layers):
    """Host-KV QSA layers on one rank, as qsa.py counts its pool budget: the stage's full-attention layers, plus the
    drafter's layers on the last stage under MTP (mtp_layers 0 without spec)."""
    n = sum(1 for kind in layer_types[local_start:local_end] if kind == 'full_attention')
    return n + (mtp_layers if last_rank else 0)


def draft_qsa_modules(runner):
    """The drafter's host-KV QSA attention modules: runner.speculator.model's modules with _qsa_kv_offload. Empty
    without a draft model."""
    speculator = getattr(runner, 'speculator', None)
    model = getattr(speculator, 'model', None)
    if model is None:
        return ()
    _need(callable(getattr(model, 'modules', None)), 'draft model cannot enumerate its modules')
    out, seen = [], set()
    for module in model.modules():
        if not getattr(module, '_qsa_kv_offload', False):
            continue
        name = getattr(module, 'layer_name', None)
        _need(isinstance(name, str) and name and name not in seen, 'draft QSA layer identity is missing or duplicated')
        _need(getattr(module, '_qsa_host_kv', None) is not None, 'draft QSA layer has no pinned host KV pool: ' + name)
        seen.add(name)
        out.append((name, module))
    return tuple(out)


# -- the store-only draft segment (GPU; run inside LaneForward.finish's scopes) -----------------------------------

class DraftStore:
    """The last stage's draft prefill for one lane chunk: layer 48's K/V and indexer keys for every chunk row.

    Store-only: the KV and the indexer's side caches depend only on the layer's input, and the layer's output is
    discarded on every native row (only the prompt's last row samples, and stock's handback step holds it). So the
    store stops after the producer boundary: no attention buckets, o_proj, MoE or HC post. The steps mirror stock's
    draft forward (d3/mtp.py Qwen4ExpMultiTokenPredictor.forward) up to the layer's pre, then the QSA driver's _pre
    up to the producer:
      1. multi = target final mixer combine_and_mix(hidden, block_output, injection)[0]   ([T, hc*H], pre-final-mixer)
      2. emb = fc_embedding(pre_fc_norm_embedding(embed(draft ids)))                       (host table; lane all-gather)
      3. hid = fc_hidden(pre_fc_norm_hidden(multi.view(T, hc, H).flatten(-2)).view(T, hc, H)).flatten(-2)
      4. block_input = layer._flash_e3_layer_pre(hid, emb, None, ...)[1]
      5. state = attn._flash_e3_attention_pre(positions, block_input)                       (K, V, indexer qk)
      6. operation.begin_layer -> indexer side caches (skip_topk: store, no selection) -> do_kv_cache_update ->
         operation.producer_submitted -> operation.end_layer (zero buckets)
    The operation is never installed on the drafter's module, so decode propose never sees the lane's operation.
    """

    def __init__(self, predictor, target_model, *, metadata_for=None, gather_scope=None):
        layers = getattr(predictor, 'layers', None)
        _need(layers is not None and len(layers) == 1, 'the store supports a one-layer MTP drafter')
        layer = layers[0]
        attn = getattr(layer, 'self_attn', None)
        _need(attn is not None and getattr(attn, '_qsa_kv_offload', False), 'draft layer is not a host-KV QSA layer')
        _need(getattr(attn, '_qsa_host_kv', None) is not None, 'draft layer has no pinned host KV pool')
        _need(callable(getattr(attn, '_flash_e3_attention_pre', None)), 'draft attention lacks the lane pre method')
        _need(callable(getattr(layer, '_flash_e3_layer_pre', None)), 'draft layer lacks the lane pre method')
        _need(getattr(layer, 'ple', None) is None, 'draft layer carries PLE')
        _need(getattr(target_model, 'hyper_connection_mixer', None) is not None, 'target has no final mixer here')
        self.predictor, self.target, self.layer, self.attn = predictor, target_model, layer, attn
        self._metadata_for = metadata_for
        self._gather_scope = gather_scope
        self.runs = 0
        self.rows = 0

    @property
    def layer_name(self):
        return self.attn.layer_name

    @property
    def host_kv(self):
        return self.attn._qsa_host_kv

    def run(self, lane):
        inputs = lane.inputs
        ids = inputs.get('draft_input_ids')
        _need(ids is not None, 'lane chunk has no draft input ids (admission without draft_lookahead)')
        positions = inputs['positions']
        n = int(positions.shape[0])
        _need(int(ids.shape[0]) == n, 'draft ids differ from the chunk rows')
        driver = lane.attention_driver
        operation = getattr(driver, 'operation', None)
        _need(operation is not None, 'draft store needs the transaction QSA operation')
        metadata_for = self._metadata_for
        if metadata_for is None:
            from .qsa_driver import _metadata_for as metadata_for
        pred, attn = self.predictor, self.attn
        hc, size = pred.hc_count, pred.hidden_size
        multi = self.target.hyper_connection_mixer.combine_and_mix(lane.hidden_states, lane.block_output,
                                                                    lane.injection)[0]
        gather = self._gather_scope
        if gather is None:
            from .lane_comm import draft_gather as gather
        emb = pred.embed_input_ids(ids)
        # stock's op order; fc_* gather their TP shards: the one lane all_gather (lane_comm.draft_gather)
        # M16 (c), default off: each temporary goes back to the allocator once read (same values, same order).
        free = getattr(getattr(operation, 'device', None), 'native_m16_draft_free', False) is True
        with gather():
            emb = pred.fc_embedding(pred.pre_fc_norm_embedding(emb))
            hid = multi.view(n, hc, size)
            hid = pred.pre_fc_norm_hidden(hid.flatten(-2)).view(n, hc, size)
            if free:
                del multi
            hid = pred.fc_hidden(hid)
        hid = hid.flatten(-2)
        _, block_input, _ = self.layer._flash_e3_layer_pre(hid, emb, None, input_ids=None, query_start_loc=None,
                                                           ngram_context=None)
        if free:
            del hid, emb
        state = attn._flash_e3_attention_pre(positions, block_input)
        if free:
            # the store reads projected_qk, key and value only (skip-top-k indexer, K/V update)
            del block_input
            state['query'] = state['gate'] = state['attn_output'] = None
        _need(state['num_tokens'] == n, 'draft state rows differ from the chunk rows')
        main, _ = metadata_for(driver.forward_context, attn)
        _need(main.num_actual_tokens == n, 'draft metadata rows differ from the chunk rows')
        kv = getattr(attn, 'kv_cache', None)
        _need(kv is not None and kv.numel() != 0, 'draft layer K/V cache is not bound')
        operation.begin_layer(attn.layer_name, attn._qsa_host_kv)     # as the QSA driver's _pre
        indexer = attn.indexer
        saved = indexer.skip_topk
        # Side caches only: with skip_topk the indexer writes raw/compressed keys and returns before scoring. MTP1
        # never reads prefill top-k (stock compacts it for reuse only when num_speculative_steps > 1). No
        # native_score_scope here: a stray score allocation inside the lane scope raises instead of allocating.
        indexer.skip_topk = True
        try:
            indexer(state['projected_qk'], positions, attn.topk_indices_buffer[:n])
        finally:
            indexer.skip_topk = saved
        attn.impl.do_kv_cache_update(attn, state['key'], state['value'], attn.kv_cache, main.slot_mapping)
        operation.producer_submitted(attn.layer_name, state['key'], state['value'], attn.kv_cache)
        operation.end_layer(attn.layer_name)
        self.runs += 1
        self.rows += n
        return n

    def record(self):
        return dict(schema=SCHEMA, layer=self.layer_name, runs=self.runs, rows=self.rows, mode='store-only')


def _last_stage(model):
    """LaneForward.model_is_last_stage's rule: the model's own probe, else the PP group."""
    probe = getattr(model, '_flash_e3_is_last_stage', None)
    if probe is not None:
        return bool(probe())
    from vllm.distributed.parallel_state import get_pp_group
    return bool(get_pp_group().is_last_rank)


def bind(runner, target_model):
    """The worker's draft store, or None. Under MTP only:
    * last PP stage with one host-KV QSA drafter layer: the store; provides 'draft-prefill-native'
    * last PP stage without one: None and no cap, so the scheduler's rank intersection refuses the lane under spec
      (a counted refusal, not a lane failure mid-chunk)
    * other stages: None; provides the cap (they hold no draft layer)
    Sets runner._flash_d3_draft_store; native_resources registers its layer with each chunk's operation."""
    from . import spec_caps
    vllm_config = getattr(runner, 'vllm_config', None)
    if not spec_caps.spec_on(vllm_config):
        return None
    store = None
    last = _last_stage(target_model)
    if last:
        modules = draft_qsa_modules(runner)
        _need(len(modules) <= 1, 'drafter has more than one host-KV QSA layer')
        if modules:
            store = DraftStore(runner.speculator.model.model, target_model)
            _need(store.layer_name == modules[0][0], 'draft store layer differs from the drafter\'s QSA layer')
    runner._flash_d3_draft_store = store
    if store is not None:
        spec_caps.provide('draft-prefill-native', mode='store-only', layer=store.layer_name)
    elif not last:
        spec_caps.provide('draft-prefill-native', mode='no-draft-layer')
    return store
