"""Generated-source seams for E3 fixed-split graph routing (B).

Composition order is ``pinned -> E2 (optional) -> A lane_hooks -> B graph_hooks``.
The accepted inputs are exactly A's three reviewed full-file compositions; a
pinned or E2-only file is refused because A must install its lane identities
first.  Every transform has one unique anchor, is reversible byte-for-byte and
changes no stock code path when no graph router is installed.

The seams are deliberately narrow:

``check_route``      before the zero-token early return, queries the route and
                     refuses an impossible overlap route without waiting;
``replay_fullgraph`` wraps only the existing FULL replay call (ordinary mode
                     still executes the stock manager method unchanged);
``capture_banks``    after the stock graph capture, captures the declared split
                     bank through C's backend;
``shutdown_banks``   inside the stock shutdown, after the device synchronize
                     that C's lifecycle requires and before the stock graph
                     manager is dropped.

B never installs a forward context, workspace, stream or dispatch owner.  C
supplies the backend, the context/stream probe and the operation tickets.
"""
import ast
import hashlib
import os

from .e3_types import OperationTicket, TransactionId
from .graph_router import DecodeProbeRouter, ExecutionDescriptor, GraphRouter, GraphRoutingError

PINNED_SHA256 = 'a49588ad1ab173b1b5b1695d28fa64da7bbfc5a13d7d32d7aaaf9781879069a2'
PROBE_ENV = 'FLASH_S5_DECODE_ONLY_PROBE'

# Reviewed A-generated runner compositions (pinned, E2 execution, E2 startup).
A_SOURCE_SHA256 = {
    'e3': '761e67eaa8a107739846810307f2b7a1f77d3775036a20ede19c6c27be82e0c7',
    'e3-e2-exec': '40b24aee9e446d188cabe5e88aedea1efe7813960231d019ab46fbb245a87064',
    'e3-e2-startup': '08c0efde0b7a133b553ad2a40d44c44fec44066d0cc53d3fc3509ebeb7335918',
}

_IMPORT_OLD = 'import vllm.v1.flash_e3.lane_hooks as _flash_e3_hooks\n'
_IMPORT_NEW = _IMPORT_OLD + '\nimport vllm.v1.flash_e3.graph_hooks as _flash_e3_graph\n'

_CHECK_OLD = '        if batch_desc.num_tokens == 0:\n'
_CHECK_NEW = ('        _flash_e3_graph.check_route(\n'
              '            self, scheduler_output, batch_desc,\n'
              '            num_reqs, num_toks, uniform_tok_count, batch_req_state,\n'
              '        )\n' + _CHECK_OLD)

# lane-o3 (7 Nov 2026): the one-row handback on the split bank. The pinned gather_batch_req_state counts a row at
# prompt_len-1 as prefilling, so stock's handback batch has no uniform count and dispatches eager (NONE) under the box's
# FULL_DECODE_ONLY (parity-b/scratch/o3/dispatch_probe.out). handback_uniform returns 1 for exactly that batch on the
# split route with FLASH_S5_O3=1; batch_req_state.has_prefill is untouched, so prepare_prefill_inputs still writes the
# prompt token. Off, on the full route, or any other batch: the stock value.
_UNIFORM_OLD = ('        batch_req_state, uniform_tok_count = self.gather_batch_req_state(\n'
                '            scheduler_output, dummy_run\n'
                '        )\n')
_UNIFORM_NEW = (_UNIFORM_OLD +
                '        uniform_tok_count = _flash_e3_graph.handback_uniform(\n'
                '            self, scheduler_output, batch_req_state, uniform_tok_count,\n'
                '        )\n')
O3_ENV = 'FLASH_S5_O3'

_EARLY_OLD = '            if scheduler_output.total_num_scheduled_tokens == 0:\n'
_EARLY_NEW = ('            _flash_e3_graph.check_empty(self, scheduler_output)\n' + _EARLY_OLD)

_REPLAY_OLD = '            model_output = self.cudagraph_manager.run_fullgraph(batch_desc)\n'
_REPLAY_NEW = ('            model_output = _flash_e3_graph.replay_fullgraph(\n'
               '                self, scheduler_output, batch_desc,\n'
               '                self.cudagraph_manager.run_fullgraph,\n'
               '            )\n')

_CAPTURE_OLD = '''                        lora_capture_hook=create_lora_capture_hook(
                            self.lora_config, self
                        ),
                    )
'''
_CAPTURE_NEW = _CAPTURE_OLD + '                    _flash_e3_graph.capture_banks(self, profile_only=profile_only)\n'

_SHUTDOWN_PLAIN_OLD = ('        torch.accelerator.synchronize()\n'
                       '        self.cudagraph_manager = None\n')
_SHUTDOWN_PLAIN_NEW = ('        torch.accelerator.synchronize()\n'
                       '        _flash_e3_graph.shutdown_banks(self)\n'
                       '        self.cudagraph_manager = None\n')

_SHUTDOWN_E2_OLD = ('        torch.accelerator.synchronize()\n'
                    '        _e2 = getattr(self, "_flash_e2_lifecycle", None)\n')
_SHUTDOWN_E2_NEW = ('        torch.accelerator.synchronize()\n'
                    '        _flash_e3_graph.shutdown_banks(self)\n'
                    '        _e2 = getattr(self, "_flash_e2_lifecycle", None)\n')


def _replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError('source anchor changed or duplicated: ' +
                         old[:80].replace('\n', '\\n'))
    return text.replace(old, new, 1)


def source_kind(source):
    """Return the A composition kind; reject pinned/drifted/double-applied."""
    if '_flash_e3_graph' in source:
        raise ValueError('source already carries E3 graph hooks')
    digest = hashlib.sha256(source.encode()).hexdigest()
    if digest == PINNED_SHA256:
        raise ValueError('E3 graph routing composes after E3 lane hooks')
    for kind, pinned in A_SOURCE_SHA256.items():
        if digest == pinned:
            return kind
    raise ValueError('unreviewed E3 lane source: ' + digest)


def _forward(source):
    """Ordered B transforms on top of an A-composed runner."""
    text = _replace(source, _IMPORT_OLD, _IMPORT_NEW)
    text = _replace(text, _UNIFORM_OLD, _UNIFORM_NEW)
    text = _replace(text, _CHECK_OLD, _CHECK_NEW)
    text = _replace(text, _EARLY_OLD, _EARLY_NEW)
    text = _replace(text, _REPLAY_OLD, _REPLAY_NEW)
    text = _replace(text, _CAPTURE_OLD, _CAPTURE_NEW)
    if '_flash_e2_lifecycle' in source:
        text = _replace(text, _SHUTDOWN_E2_OLD, _SHUTDOWN_E2_NEW)
    else:
        text = _replace(text, _SHUTDOWN_PLAIN_OLD, _SHUTDOWN_PLAIN_NEW)
    return text


def generate(source):
    """Return the B-transformed runner source on top of A's review pins."""
    source_kind(source)
    text = _forward(source)
    try:
        ast.parse(text)
    except SyntaxError as exc:
        raise ValueError('generated runner syntax invalid') from exc
    return text


def revert(source, expected=None):
    """Exact inverse; the result must be one of A's reviewed compositions."""
    if '_flash_e3_graph' not in source:
        raise ValueError('source does not carry E3 graph hooks')
    text = source
    if '_flash_e2_lifecycle' in text:
        text = _replace(text, _SHUTDOWN_E2_NEW, _SHUTDOWN_E2_OLD)
    else:
        text = _replace(text, _SHUTDOWN_PLAIN_NEW, _SHUTDOWN_PLAIN_OLD)
    text = _replace(text, _CAPTURE_NEW, _CAPTURE_OLD)
    text = _replace(text, _REPLAY_NEW, _REPLAY_OLD)
    text = _replace(text, _EARLY_NEW, _EARLY_OLD)
    text = _replace(text, _CHECK_NEW, _CHECK_OLD)
    text = _replace(text, _UNIFORM_NEW, _UNIFORM_OLD)
    text = _replace(text, _IMPORT_NEW, _IMPORT_OLD)
    if expected is not None:
        if text != expected:
            raise ValueError('revert did not recover the supplied source')
    else:
        source_kind(text)
    return text


def _overlap_enabled():
    return os.environ.get('FLASH_S5_OVERLAP', '0') == '1'


def _probe_enabled():
    return os.environ.get(PROBE_ENV, '0') == '1'


def _router(runner):
    router = getattr(runner, '_flash_e3_graph_router', None)
    if router is not None and not isinstance(router, (GraphRouter, DecodeProbeRouter)):
        raise GraphRoutingError('runner E3 graph router is not a GraphRouter')
    return router


def _probe(runner):
    """The decode-only probe, when this runner started in that diagnostic mode."""
    probe = getattr(runner, '_flash_s5_decode_probe', None)
    if probe is None:
        return None
    from .decode_probe import DecodeProbe

    if not isinstance(probe, DecodeProbe):
        raise GraphRoutingError('runner decode probe is not a DecodeProbe')
    if not isinstance(getattr(runner, '_flash_e3_graph_router', None), DecodeProbeRouter):
        raise GraphRoutingError('decode probe runner has no split-only router')
    return probe


def _native_decode(router):
    """The real retained-storage decode route, installed by native startup.

    It is distinguished from the separately named decode-only diagnostic by the
    persistent storage owner E's bootstrap binds; no request transaction or
    per-step ticket exists on this path.
    """
    return (isinstance(router, GraphRouter)
            and getattr(getattr(router, 'worker', None), 'decode_owner', None) is not None
            and callable(getattr(router, 'native_decode_route', None)))


def _transaction(scheduler_output, router):
    if isinstance(router, DecodeProbeRouter):
        if getattr(scheduler_output, 'flash_e3_transaction', None) is not None:
            raise GraphRoutingError('decode-only probe has no prefill transaction')
        # Typed no-prefill guard in place of the anchor transaction.
        return router.no_prefill_guard()
    transaction = getattr(scheduler_output, 'flash_e3_transaction', None)
    if (transaction is None and not _native_decode(router)
            and (router.worker.active_prefill is not None
                 or router.current_mode != 'ordinary')):
        raise GraphRoutingError('split/active prefill requires an explicit decode transaction')
    return transaction


def _descriptor(batch_desc, num_reqs, num_tokens, uniform_tokens):
    for name, value in (('num_reqs', num_reqs), ('num_tokens', num_tokens)):
        if type(value) is not int or value < 0:
            raise GraphRoutingError(f'dispatched {name} is not a non-negative int')
    if uniform_tokens is not None and (type(uniform_tokens) is not int or uniform_tokens < 0):
        raise GraphRoutingError('dispatched uniform token count is invalid')
    return ExecutionDescriptor.from_vllm(batch_desc)


def _is_prefill(router, transaction):
    active = router.worker.active_prefill
    return active is not None and transaction == active


def o3_enabled():
    value = os.environ.get(O3_ENV, '0')
    if value not in ('0', '1'):
        raise GraphRoutingError('invalid boolean setting: ' + O3_ENV)
    return value == '1'


def handback_shaped(batch_state):
    """True for a batch whose only prefilling row is one row short of its prompt and scheduled for exactly that row, every
    other row a one-token decode, no drafts: stock's one-row handback beside the decoders. Two prefilling rows: False."""
    try:
        rows = [int(n) for n in batch_state.num_scheduled_tokens]
        prefilling = [bool(p) for p in batch_state.is_prefilling_np]
        done = batch_state.num_computed_prefill_tokens_np
        need = batch_state.prefill_len_np
        if (not rows or any(n != 1 for n in rows) or len(prefilling) != len(rows)
                or int(batch_state.num_tokens) != len(rows)):
            return False
        index = [i for i, p in enumerate(prefilling) if p]
        return len(index) == 1 and int(done[index[0]]) + 1 == int(need[index[0]])
    except (AttributeError, TypeError, ValueError, IndexError):
        return False


def handback_uniform(runner, scheduler_output, batch_state, uniform):
    """lane-o3: the uniform count stock's dispatch reads; 1 only for the split route's one-row handback batch."""
    if uniform is not None or batch_state is None or not o3_enabled():
        return uniform
    router = _router(runner)
    if (router is None or isinstance(router, DecodeProbeRouter) or not _native_decode(router)
            or router.current_mode == 'ordinary'
            or getattr(scheduler_output, 'flash_e3_transaction', None) is not None
            or getattr(scheduler_output, 'scheduled_spec_decode_tokens', None)
            or getattr(runner, 'decode_query_len', None) != 1
            or not batch_state.has_prefill or not handback_shaped(batch_state)):
        return uniform
    census = getattr(runner, '_flash_s5_native_census', None)
    if census is not None:
        census.o3_handbacks = getattr(census, 'o3_handbacks', 0) + 1
    return 1


def check_empty(runner, output):
    probe = _probe(runner)
    if probe is not None and output.total_num_scheduled_tokens == 0:
        probe.observe_empty(output)
        if probe.route == 'split':
            probe.invalidate('empty_batch')
            from .decode_probe import DecodeProbeInvalidated
            raise DecodeProbeInvalidated('empty batch invalidates split interval')


def check_green_verify(runner, output, desc, state, owners, tokens):
    """Admit only a scheduler-owned mixed MTP-1 verify on its retained generation."""
    widths = output.num_scheduled_tokens
    drafts = output.scheduled_spec_decode_tokens
    marker = output._flash_w2_decode
    router = _router(runner)
    ids = tuple(state.req_ids)
    marked = getattr(output, '_flash_w2_padded_tails', ())
    released = os.environ.get('FLASH_D3_W2R_RELEASED') == '1'
    # The scheduler pads a final prompt row with one invalid draft. Verify the worker frontier independently.
    prefills = tuple(zip(ids, state.is_prefilling_np, state.num_computed_prefill_tokens_np,
                         state.prefill_len_np, strict=True))
    padded = {u for u, p, done, end in prefills if p and done + 1 == end
              and widths.get(u) == 2 and drafts.get(u) == [-1]}
    if (os.environ.get('FLASH_D3_GREEN_EAGER') != '1'
            or not _native_decode(router) or _transaction(output, router) is not None
            or not getattr(runner, '_w2_dispatch', None) or marker[2] != 'SPLIT'
            or runner.dp_size != 1 or runner.decode_query_len != 2
            or not 1 <= owners <= 8 or len(widths) != len(ids) or len(ids) != owners
            or set(ids) != set(widths) or not (
                set(widths.values()) == {1, 2} or
                (released and (set(widths.values()) == {1} or (padded and set(widths.values()) == {2}))))
            or set(marked) != padded or len(marked) != len(padded) or (padded and not released)
            or sum(widths.values()) != tokens or desc.num_tokens != tokens
            or tuple(state.num_scheduled_tokens) != tuple(widths[u] for u in ids)
            or any(len(drafts.get(u, ())) != widths[u]-1 for u in ids)
            or any(p and (done + 1 != end or (widths[u] != 1 and u not in padded))
                   for u, p, done, end in prefills)
            or desc.cg_mode.name != 'NONE' or desc.num_reqs != owners or desc.uniform_token_count is not None
            or desc.num_active_loras or desc.num_ubatches != 1):
        raise GraphRoutingError('retained eager verify shape or owner differs')
    router.green_eager_bank(marker[0], output._flash_green_generation)
    runner._w2_dispatch['green_generation'] = output._flash_green_generation
    if padded:
        runner._w2_dispatch['padded_tail_owners'] = len(padded)


def green_target(runner, output, batch, model_inputs):
    row = runner._w2_dispatch
    if runner.is_last_pp_rank and getattr(runner, '_green_eager_batch', None) is not None:
        raise GraphRoutingError('retained eager draft for previous execute is outstanding')
    if tuple(output.num_scheduled_tokens[u] for u in batch.req_ids) != tuple(batch.num_scheduled_tokens):
        raise GraphRoutingError('retained eager target owner order differs')
    router = _router(runner)
    bank = router.green_eager_bank(row['epoch'], row['green_generation'])
    physical = runner._flash_s5_split_bank
    with physical.capture_streams.eager():
        result = router.green_eager_target(bank, physical.record_completion_event, lambda:
            w2_host(runner, 'target_eager', runner.model, **model_inputs))
    if runner.is_last_pp_rank:
        runner._green_eager_batch = batch
    return result


def green_propose(runner, fn, batch, *args, **kwargs):
    row = runner._w2_dispatch
    router = _router(runner)
    bank = router.green_eager_bank(row['epoch'], row['green_generation'])
    physical = runner._flash_s5_split_bank
    if (getattr(runner, '_green_eager_batch', None) is not batch
            or (batch.num_reqs, batch.num_tokens, batch.num_tokens_after_padding)
                != (row['owners'], row['tokens'], row['tokens'])
            or runner.speculator.prefill_cudagraph_manager is not physical.draft_managers[1]):
        raise GraphRoutingError('retained eager drafter batch or bank differs')
    runner._green_eager_batch = None
    runner._green_draft_shape = (batch.num_reqs, batch.num_tokens)
    try:
        with physical.draft_streams.eager():
            result = fn(batch, *args, **kwargs)
        if runner._green_draft_shape is not None:
            raise GraphRoutingError('retained eager draft dispatch missing')
        row['draft_eager'] = True
        return result
    except BaseException:
        router._quarantine_bank(bank, 'retained eager draft incomplete')
        raise
    finally:
        runner._green_draft_shape = None

def note_w2_dispatch(runner, output, desc, owners, tokens):
    """The engine marks measured steps before the all-worker execute RPC."""
    if not hasattr(runner, '_w2_dispatch'):
        return
    marker = getattr(output, '_flash_w2_decode', None)
    runner._w2_dispatch = None
    if marker is None:
        return
    epoch, seq, bank = marker
    router = _router(runner)
    actual = 'FULL' if router.current_mode == 'ordinary' else 'SPLIT'
    if bank != actual:
        raise GraphRoutingError('W2 scheduler and worker route disagree')
    runner._w2_dispatch = dict(epoch=epoch, seq=seq, bank=actual,
                               rank=router.handle.worker_rank, owners=owners, tokens=tokens,
                               target=desc.cg_mode.name, uniform=desc.uniform_token_count, host_ns={})


def w2_host(runner, op, function, *args, **kwargs):
    row = getattr(runner, '_w2_dispatch', None)
    if row is None:
        return function(*args, **kwargs)
    import json
    import time
    import logging
    started = time.monotonic_ns()
    if op == 'propose' and 'green_generation' in row:
        result = green_propose(runner, function, *args, **kwargs)
    else:
        result = function(*args, **kwargs)
    if op in row['host_ns']:
        raise GraphRoutingError('duplicate W2 phase on one worker')
    row['host_ns'][op] = time.monotonic_ns() - started
    if op in ('pp_receive', 'pp_send'):
        logging.getLogger('vllm.v1.flash_e3').info('MTP1_DECODE_WORKER %s', json.dumps(row))
        runner._w2_dispatch = None
    return result




def w2_execute(runner, execute, stock, output, *args):
    marker = getattr(output, '_flash_w2_decode', None)
    if marker is None:
        return execute(runner, stock, output, *args)
    import time
    start = time.monotonic_ns()
    result = execute(runner, stock, output, *args)
    receipt = runner._w2_dispatch
    if receipt is None or (receipt['epoch'], receipt['seq'], receipt['bank']) != marker:
        raise GraphRoutingError('scheduled W2 step missed worker dispatch')
    receipt['host_ns']['execute'] = time.monotonic_ns() - start
    return result

def check_route(runner, scheduler_output, batch_desc,
                num_reqs, num_tokens, uniform_tokens, batch_state=None):
    """Query the route before the engine commits to a graph dispatch."""
    router = _router(runner)
    if router is None:
        return None
    if batch_desc is None:
        raise GraphRoutingError("router dispatch requires a descriptor")
    note_w2_dispatch(runner, scheduler_output, batch_desc, num_reqs, num_tokens)
    if isinstance(router, DecodeProbeRouter):
        probe = _probe(runner)
        if probe is None:
            raise GraphRoutingError('decode probe router installed without the probe')
        probe.check_batch(num_reqs, num_tokens, uniform_tokens, batch_state)
        descriptor = _descriptor(batch_desc, num_reqs, num_tokens, uniform_tokens)
        return probe.check_route(descriptor, _transaction(scheduler_output, router))
    census = getattr(runner, '_flash_s5_native_census', None)
    if census is not None and _native_decode(router) and num_tokens > 0:
        descriptor = _descriptor(batch_desc, num_reqs, num_tokens, uniform_tokens)
        census.observe_dispatch(num_reqs, num_tokens, uniform_tokens, batch_state,
                                descriptor.cg_mode == 'full')
    transaction = _transaction(scheduler_output, router)
    if transaction is None:
        if not _native_decode(router):
            return None
        descriptor = _descriptor(batch_desc, num_reqs, num_tokens, uniform_tokens)
        # A zero-token descriptor is a declared no-op: the stock engine returns
        # before dispatch, so no bank is touched and no watermark moves.
        if hasattr(scheduler_output, '_flash_green_generation'):
            return check_green_verify(runner, scheduler_output, batch_desc, batch_state, num_reqs, num_tokens)
        return router.native_decode_route(descriptor)
    if type(transaction) is not TransactionId:
        raise GraphRoutingError('scheduler output carries an invalid E3 transaction')
    descriptor = _descriptor(batch_desc, num_reqs, num_tokens, uniform_tokens)
    if descriptor.num_tokens == 0:
        # The stock engine returns before dispatch; no graph can be replayed.
        return None
    if _is_prefill(router, transaction):
        # A prefill never replays a decode FULL graph and never touches the
        # decode sampling ring; piecewise/eager prefill still runs stock.
        if descriptor.cg_mode == 'full':
            raise GraphRoutingError('prefill cannot replay a decode FULL graph')
        return None
    decision = router.supported_route(transaction, descriptor)
    if decision.mode == 'split' and descriptor.num_tokens > 0:
        if type(getattr(scheduler_output, 'flash_e3_decode_ticket', None)) is not OperationTicket:
            raise GraphRoutingError('split route needs C\'s registered decode ticket')
    return decision


def replay_fullgraph(runner, scheduler_output, batch_desc, stock):
    return w2_host(runner, 'target_replay', _replay_fullgraph, runner, scheduler_output, batch_desc, stock)


def _replay_fullgraph(runner, scheduler_output, batch_desc, stock):
    """Replay the split bank, or run exactly the stock FULL call."""
    router = _router(runner)
    if router is None:
        return stock(batch_desc)
    if batch_desc is None:
        raise GraphRoutingError("router replay requires a descriptor")
    if isinstance(router, DecodeProbeRouter):
        probe = _probe(runner)
        if probe is None:
            raise GraphRoutingError('decode probe router installed without the probe')
        probe._require_not_down()
        if probe.route != 'split':
            return stock(batch_desc)
        return probe.replay(ExecutionDescriptor.from_vllm(batch_desc))
    transaction = _transaction(scheduler_output, router)
    if transaction is None:
        if not _native_decode(router):
            return stock(batch_desc)
        descriptor = ExecutionDescriptor.from_vllm(batch_desc)
        decision = router.native_decode_route(descriptor)
        if decision is None or decision.mode == 'ordinary':
            # The full route is restored (or this is a declared no-op); only
            # the stock FULL manager may run, never a green-stream graph.
            return stock(batch_desc)
        probe = getattr(router, 'probe', None)
        if not callable(probe):
            raise GraphRoutingError('native split replay needs C\'s context/stream probe')
        observed = probe()
        if (type(observed) is not tuple or len(observed) != 2
                or type(observed[0]) is not int or type(observed[1]) is not int):
            raise GraphRoutingError('C context/stream probe returned an invalid pair')
        result = router.native_replay(descriptor,
                                      observed_context=observed[0],
                                      observed_stream=observed[1])
        return result.output
    if type(transaction) is not TransactionId:
        raise GraphRoutingError('scheduler output carries an invalid E3 transaction')
    descriptor = ExecutionDescriptor.from_vllm(batch_desc)
    if _is_prefill(router, transaction):
        if descriptor.cg_mode == 'full':
            raise GraphRoutingError('prefill cannot replay a decode FULL graph')
        return stock(batch_desc)
    decision = router.supported_route(transaction, descriptor)
    if decision.mode == 'ordinary':
        return stock(batch_desc)
    ticket = getattr(scheduler_output, 'flash_e3_decode_ticket', None)
    if type(ticket) is not OperationTicket:
        raise GraphRoutingError('split replay needs C\'s registered decode ticket')
    probe = getattr(router, 'probe', None)
    if not callable(probe):
        raise GraphRoutingError('split replay needs C\'s context/stream probe')
    observed = probe()
    if (type(observed) is not tuple or len(observed) != 2
            or type(observed[0]) is not int or type(observed[1]) is not int):
        raise GraphRoutingError('C context/stream probe returned an invalid pair')
    result = router.replay(transaction, descriptor, ticket,
                           observed_context=observed[0],
                           observed_stream=observed[1])
    return result.output



def captured_verify_counts(runner, router):
    """Prove every owner count against captured objects, including stock padding."""
    manager = runner.cudagraph_manager
    bank = router.banks.get('decode-split')
    full, split = [], []
    for owners in range(1, 9):
        local = manager.dispatch(owners, 2 * owners, 2, 0, max_query_len=2)
        descriptor = ExecutionDescriptor.from_vllm(local)
        if (descriptor.cg_mode != 'full' or descriptor.uniform_token_count != 2
                or descriptor.num_reqs is None or descriptor.num_reqs < owners
                or descriptor.num_tokens != 2 * descriptor.num_reqs
                or manager.graphs.get(local) is None):
            continue
        full.append(owners)
        if bank is not None and bank.graph_for(
                descriptor, storage_epoch=router.handle.storage_epoch,
                worker_rank=router.handle.worker_rank) is not None:
            split.append(owners)
    return tuple(full), tuple(split)

def capture_banks(runner, *, profile_only=False):
    """Capture the declared split bank after the ordinary engine capture."""
    if profile_only and _probe_enabled():
        return None  # ephemeral profiling capture is not the measured bank
    router = _router(runner)
    if router is None:
        if _probe_enabled():
            from .native_startup import install_decode_probe

            probe = install_decode_probe(runner)
            if getattr(runner, '_flash_e3_graph_captured', False):
                raise GraphRoutingError('graph banks were already captured')
            runner._flash_e3_graph_captured = True
            return probe.router
        if not _overlap_enabled():
            return None
        builder = getattr(runner, '_flash_e3_graph_builder', None)
        if builder is None:
            raise GraphRoutingError('FLASH_S5_OVERLAP=1 without C graph builder')
        router = builder(runner)
        if not isinstance(router, GraphRouter):
            raise GraphRoutingError('C graph builder did not return a GraphRouter')
        runner._flash_e3_graph_router = router
    if isinstance(router, DecodeProbeRouter):
        probe = _probe(runner)
        if probe is None:
            raise GraphRoutingError('decode probe router installed without the probe')
        if getattr(runner, '_flash_e3_graph_captured', False):
            raise GraphRoutingError('graph banks were already captured')
        if probe.router.state == 'empty':
            probe.capture()
        elif probe.router.state != 'ready':
            raise GraphRoutingError('decode probe bank is not capturable')
        runner._flash_e3_graph_captured = True
        return router
    if getattr(runner, '_flash_e3_graph_captured', False):
        raise GraphRoutingError('graph banks were already captured')
    native = getattr(runner, '_flash_s5_native', None)
    private = getattr(native, 'private_bindings', None)
    if private is not None:
        # Stock profile/warmup and ordinary capture established the real bound.
        # Fund the extra lane before capture_model locks the workspace manager.
        private.prepare_workspace()
    router.capture_at_startup()
    if (not profile_only and _native_decode(router)
            and getattr(runner.vllm_config, 'speculative_config', None) is not None):
        from . import spec_caps
        if (spec_caps.spec_shape(runner.vllm_config) == ('mtp', 1)
                and runner.decode_query_len == 2 and runner.max_num_reqs == 8):
            full, split = captured_verify_counts(runner, router)
            if len(full) == 8:
                spec_caps.provide('verify-dql2-full', max_owners=8, max_tokens=16)
            if len(full) == len(split) == 8 and os.environ.get('FLASH_D3_W2_DECODE') == '1':
                spec_caps.provide('verify-dql2-split', max_owners=8, max_tokens=16)
            runner._w2_dispatch = None
    runner._flash_e3_graph_captured = True
    return router


def shutdown_banks(runner):
    """Destroy graph banks after C has drained; idempotent once complete."""
    probe = _probe(runner)
    if probe is not None:
        if getattr(runner, '_flash_e3_graph_shutdown', False):
            return None
        record = probe.shutdown()
        runner._flash_e3_graph_shutdown = True
        return record
    router = _router(runner)
    if router is None:
        return None
    if getattr(runner, '_flash_e3_graph_shutdown', False):
        return None
    record = router.shutdown()
    runner._flash_e3_graph_shutdown = True
    return record


__all__ = [
    'A_SOURCE_SHA256', 'PINNED_SHA256', 'PROBE_ENV', 'capture_banks', 'check_route',
    'generate', 'replay_fullgraph', 'revert', 'shutdown_banks', 'source_kind',
]
