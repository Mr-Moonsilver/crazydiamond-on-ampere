# SPDX-License-Identifier: Apache-2.0
"""Host-backed MTP drafter input + target head (Flash-Next D3 Phase A, P7). Shipped as ``e3/mtp_inputs.py``.

Imported only by the rendered ``mtp.py`` and ``spec_decode/speculator.py``, and only while a speculative config is set
and the drafter sits on the last of more than one pipeline stage (``hosted``). K0 never imports it.

* Input table: the draft's own ``HostVocabParallelEmbedding`` (M3, ``host_embedding.py``) with no hot rows, i.e. the
  TP shard in registered host memory behind a UVA view, 0 device bytes. That is the same table stage 2's seam builds.
  The stock draft loader fills it from the view's ``embed_tokens`` and ``process_weights_after_loading`` binds the
  view (``finish_host_load``), inside ``get_model`` inside the real speculator load. Lookups use M3's row kernel.
* Head: an unbound ``PPMissingLayer`` (no allocation, the loader skips it). The stock ``load_eagle_model`` binds the
  target's PP1 ``ParallelLMHead`` (img ``eagle/utils.py:125-143``).
* Side stream: the drafter's MoE ``SharedExperts._stream`` is set to None (the stock
  ``VLLM_DISABLE_SHARED_EXPERTS_STREAM`` state: same kernels on the current stream). The drafter is then single-stream
  in every graph bank and owns nothing ``capture_streams.py`` would have to count.
* ``bind_and_report`` (called by the speculator seam right after ``load_draft_model``) refuses unless all of that
  holds, then logs ``MTP1_DRAFT_INPUT {...}``, ``MTP1_HEAD {...}`` and ``MTP1_DRAFT_STREAMS {...}`` (numbers only).
* ``drafter_input_owner_qualified(vllm_config)``: the predicate ``pp_weights.omit`` calls during target construction
  (config-level, before the drafter exists). True only when this P7 path will run: MTP-1 with the Qwen4Exp drafter
  on PP >= 2, untied weights, and both P7 replacements mounted (``d3/mtp.py`` carries the marker, ``d3/speculator.py``
  the bind hook). The drafter then owns its input table, so the target's own last-stage table is not its input.
  FLASH_HOST_EMBED is not read: the drafter's table is keyed on the speculative config alone.
"""
import json

from vllm.model_executor.models.utils import PPMissingLayer

DRAFT_ARCH = 'Qwen4ExpMTP'
MTP_MODULE = 'vllm.models.qwen4_exp.nvidia.mtp'
MARKER = 'FLASH_D3_P7_DRAFT_INPUTS'      # module constant in the rendered mtp.py
SPEC_MODULE = 'vllm.v1.worker.gpu.spec_decode.speculator'
BIND_HOOK = '_flash_d3_bind_draft'       # function in the rendered spec_decode/speculator.py
DRAFT_FLAG = '_flash_d3_p7'              # set on a hosted Qwen4ExpMTP instance


class DraftInputError(RuntimeError):
    pass


class UnboundDraftHead(PPMissingLayer):
    """The draft's head until ``load_eagle_model`` binds the target's ParallelLMHead."""

    def forward(self, *args, **kwargs):
        raise DraftInputError('MTP draft head used before it was bound to the target head')


def host_input_embedding(config, num_embeddings, embedding_dim):
    """``mtp.py:192`` in hosted mode: the draft's own host-backed table (stage-2 bytes: no hot rows)."""
    if config.tie_word_embeddings:
        raise DraftInputError('hosted MTP draft input requires untied weights')
    from .host_embedding import HostVocabParallelEmbedding
    return HostVocabParallelEmbedding(num_embeddings, embedding_dim, hot_rows=0, hot_ids=())


def drafter_input_owner_check(vllm_config):
    """(qualified, reason). Qualified = the MTP drafter owns a host-backed input table on the last stage."""
    spec = vllm_config.speculative_config
    if spec is None:
        return False, 'no speculative config'
    if spec.method != 'mtp':
        return False, 'speculative method %s' % (spec.method,)
    if getattr(spec, 'num_speculative_tokens', None) != 1:
        return False, 'num_speculative_tokens %s (Phase A is MTP-1)' % (getattr(spec, 'num_speculative_tokens', None),)
    archs = list(getattr(spec.draft_model_config, 'architectures', None) or ())
    if archs != [DRAFT_ARCH]:
        return False, 'draft architecture %s' % (archs,)
    if vllm_config.parallel_config.pipeline_parallel_size < 2:
        return False, 'one pipeline stage'
    if vllm_config.model_config.hf_text_config.tie_word_embeddings:
        return False, 'tied weights'
    import importlib
    if getattr(importlib.import_module(MTP_MODULE), MARKER, None) != 1:
        return False, 'mounted mtp.py lacks the D3 P7 seam'
    if not callable(getattr(importlib.import_module(SPEC_MODULE), BIND_HOOK, None)):
        return False, 'mounted spec_decode/speculator.py lacks the D3 P7 bind hook'
    return True, ''


def drafter_input_owner_qualified(vllm_config):
    return drafter_input_owner_check(vllm_config)[0]


def _ranks(pp_group):
    import torch.distributed as dist
    from vllm.distributed import get_tensor_model_parallel_rank
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else -1
    return dict(rank=int(rank), pp_rank=int(pp_group.rank_in_group), tp_rank=int(get_tensor_model_parallel_rank()))


def _emit(name, payload):
    from vllm.logger import init_logger
    init_logger(__name__).info('%s %s', name, json.dumps(payload, sort_keys=True, separators=(',', ':')))


def bind_and_report(vllm_config, draft_model, target_model, pp_group=None, log=True):
    """After ``load_draft_model``: check the hosted draft's bindings, take its side streams off, emit the lines."""
    if vllm_config.speculative_config is None or not getattr(draft_model, DRAFT_FLAG, False):
        return None
    if pp_group is None:
        from vllm.distributed import get_pp_group
        pp_group = get_pp_group()
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.v1.worker.gpu.spec_decode.eagle.utils import get_target_lm_head
    from .capture_streams import pinned_types
    from .host_embedding import HostVocabParallelEmbedding
    language = target_model.get_language_model() if hasattr(target_model, 'get_language_model') else target_model
    target_head = get_target_lm_head(target_model, language)

    emb = draft_model.model.embed_tokens
    if type(emb) is not HostVocabParallelEmbedding:
        raise DraftInputError('MTP draft input is %s, not the host-backed table' % type(emb).__name__)
    if emb is getattr(language.model, 'embed_tokens', None):
        raise DraftInputError('MTP draft input is the target table, not the drafter-owned host table')
    if emb._table is None:
        raise DraftInputError('MTP draft host table was not finished (process_weights_after_loading)')
    emb._check_owner()

    head = draft_model.lm_head
    if isinstance(head, UnboundDraftHead) or not isinstance(head, ParallelLMHead):
        raise DraftInputError('MTP draft head was not bound to a ParallelLMHead (%s)' % type(head).__name__)
    if target_head is None or head.weight.data_ptr() != target_head.weight.data_ptr():
        raise DraftInputError('MTP draft head storage is not the target head')
    layers = getattr(draft_model.model, 'layers', None) or ()
    for layer in (layers.values() if hasattr(layers, 'values') else layers):
        sh = getattr(layer, 'shared_head', None)
        if sh is not None and getattr(sh, 'head', head).weight.data_ptr() != head.weight.data_ptr():
            raise DraftInputError('MTP layer shared_head is not the target head')

    shared_type, _ = pinned_types()
    shared = [m for m in draft_model.modules() if type(m) is shared_type]
    turned_off = 0
    for m in shared:
        if getattr(m, '_stream', None) is not None:
            m._stream = None
            turned_off += 1

    ranks = _ranks(pp_group)
    si = emb.shard_indices
    draft_input = dict(ranks, host_backed=1, pinned=int(bool(emb.weight.is_pinned())),
                       uva=int(emb._table.device.type == 'cuda'), rows=int(emb.weight.shape[0]),
                       vocab_start=int(si.org_vocab_start_index), vocab_end=int(si.org_vocab_end_index),
                       host_bytes=int(emb.host_bytes), device_bytes=int(emb.device_bytes), hot_rows=int(emb.hot_row_count))
    head_line = dict(ranks, head_is_target=1, head_bytes=int(head.weight.numel() * head.weight.element_size()),
                     draft_own_head_bytes=0)
    streams = dict(ranks, shared_experts=len(shared), side_streams_off=turned_off,
                   side_streams_left=sum(getattr(m, '_stream', None) is not None for m in shared))
    if log:
        _emit('MTP1_DRAFT_INPUT', draft_input)
        _emit('MTP1_HEAD', head_line)
        _emit('MTP1_DRAFT_STREAMS', streams)
    return dict(draft_input=draft_input, head=head_line, streams=streams)
