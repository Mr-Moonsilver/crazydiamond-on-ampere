"""C1: two chunks in flight, one command in flight per stage (``FLASH_S5_STAGE_OVERLAP=1``).

Rests on C0 (:mod:`stage_progress`): per-stage cursors, target-only replies and a
local release per stage.  C1 adds one thing: chunk n+1 of the same request is
admitted once stage 0 has locally released chunk n, so stage 0 runs n+1 while
stage 1 still runs n.  Never more than two chunks, never more than one command in
flight per stage, and each rank still receives its device commands in the serial
order (stage 0: all of n, then all of n+1; stage 1 likewise), so the numerics do
not change.

Allocation (provisional, chosen before admission).  n+1 is allocated by the real
admission path while n is still parked, with the request's
``num_computed_tokens`` set to n's end and ``num_in_flight_tokens`` raised by
n's width for the duration of the call.  The real KV manager then allocates
exactly what it would after commit(n) (``tmp/c0c1/c1/alloc_diff.py``), provided
``cache_blocks(n)`` is inert for n+1's allocation.  :func:`overlap_refusal` names
the chunks where it is not; such a chunk waits for commit(n) and is admitted the
ordinary way.  Nothing is decided after admission and nothing falls back after
partial execution.

Lanes.  Stage 0's PREPARE needs source owners for all four ranks and its peer
binding needs the receiver's lane, but stage 1 opens n+1 only after releasing n.
A worker's prefill lane epoch rises by exactly one per open
(``lane_state.LaneState.reserve``), so stage 0 binds n+1 against stage 1's
*expected* lanes (n's lanes, epoch + 1).  Stage 1's open must return exactly
those lanes, before any PP send of n+1; anything else is a DriverError, and the
real source hold also refuses a changed owner set.

Commit stays the frozen commit, in chunk order, once per chunk.  Stop: see
:meth:`OverlapSegmentDriver._stop_frame`.
"""
from contextlib import contextmanager
from dataclasses import replace
import json
import logging
import os
import time

from .e3_types import E3ContractError, E3Pending
from .engine_driver import DriverError, NativeSegmentDriver, _progress_logger
from .native_measurement import INWAIT_ENV, PROGRESS_DIRECT_INWAIT_METHODS
from .reply_transport import Backpressure
from .scheduler_hooks import PrefillAdmissionController, _ProjectedPrefillRequest, bounded_limit, native_chunk_cap, staged_chunk_plan
from .stage_progress import StagedSegmentDriver, stage_local_enabled
from .wire_v1 import CancelRequest, PollRequest, ReleaseAck, SegmentKind

STAGE_OVERLAP_ENV = 'FLASH_S5_STAGE_OVERLAP'
REFUSALS = ('older-terminal', 'successor-may-be-terminal', 'older-at-last-hash-boundary',
            'older-at-shared-prefix-boundary', 'partial-tail-pending', 'manager-shape')
# alpha-next composition: per-chunk fields the composed base driver keeps on ``self`` (held-g L4 lean replies,
# Step A fused QSA, Step B layer groups), set at each chunk's begin and read by that chunk's handlers.  C0 runs one
# frame, so its swap (stage_progress._CHUNK_FIELDS) never needed them; with two frames each keeps its own here, or
# n+1's begin and n's reset would overwrite the other chunk's values (n's commit set _tx_group to 1 under a grouped
# n+1).  ``_fused_stop_at`` is not here: the stop bound runs over the whole stop, both frames, as the base driver's.
COMPOSED_CHUNK_FIELDS = ('_replies', '_lean_streams', '_tx_fused', '_tx_group', '_fused_mark', '_fused_mark_at')


class _ProgressNoBegin:
    """The engine progress recorder seen by the successor's frozen ``_begin``: every read is the real recorder's
    (so ``_open_replies`` picks the arm's reply format, lean included, and the lean chunk counter counts it), only
    ``begin`` does nothing (one engine progress line per commit; see OverlapSegmentDriver._reset)."""

    def __init__(self, progress):
        self.__dict__['_progress'] = progress

    def begin(self, *args, **kwargs):
        return None

    def __getattr__(self, name):
        return getattr(self.__dict__['_progress'], name)

    def __setattr__(self, name, value):
        setattr(self.__dict__['_progress'], name, value)


def stage_overlap_enabled(env):
    value = env.get(STAGE_OVERLAP_ENV, '0')
    if value not in ('0', '1'):
        raise DriverError(STAGE_OVERLAP_ENV + ' must be 0 or 1')
    if value == '1' and not stage_local_enabled(env):
        raise DriverError(STAGE_OVERLAP_ENV + ' needs FLASH_S5_STAGE_LOCAL=1')
    return value == '1'


def ahead_nosync_enabled(env):
    """parity-ahead: FLASH_S5_AHEAD_NOSYNC; the staged successor's copies without a synchronize, selected per arm."""
    from .stage_wire import ahead_nosync_installed
    from .e3_types import E3ContractError
    try:
        return ahead_nosync_installed(env)
    except E3ContractError as error:
        raise DriverError(str(error))


def prepare_ahead_enabled(env):
    """coverage-throughput build-2 (a): FLASH_S5_PREPARE_AHEAD; successor frames exist only with the stage overlap."""
    from .lane_chunk import prepare_ahead_from_env, LaneChunkError
    try:
        value = prepare_ahead_from_env(env)
    except LaneChunkError as error:
        raise DriverError(str(error))
    if value and not stage_overlap_enabled(env):
        raise DriverError('FLASH_S5_PREPARE_AHEAD needs FLASH_S5_STAGE_OVERLAP=1')
    return value


# C1 rebind (review 2 Nov, section 2, option (a)): stage 0 binds n+1's PP consumer just before n+1's PP_SEND,
# not at its early open, so n+1's PREPARE/PREFIX/layers/SUFFIX need not wait for n's consumer proof.  Default off.
DEFER_BIND_ENV = 'FLASH_S5_STAGE_OVERLAP_DEFER_BIND'


def stage_overlap_defer_bind_enabled(env):
    value = env.get(DEFER_BIND_ENV, '0')
    if value not in ('0', '1'):
        raise DriverError(DEFER_BIND_ENV + ' must be 0 or 1')
    if value == '1' and not stage_overlap_enabled(env):
        raise DriverError(DEFER_BIND_ENV + ' needs FLASH_S5_STAGE_OVERLAP=1')
    return value == '1'


# stage1-step (results/hub/stage1-step/DESIGN-stage1-step.md).  L1 lazy PP receive and L2 decode merge, one switch each,
# both default off; the startup flag installs the mechanism and ``lazy_recv`` / ``decode_merge`` on native_stage_local
# select it per arm, while paused idle FULL.  Installed and unselected is the C1 defer base.
LAZY_RECV_ENV = 'FLASH_S5_LAZY_RECV'
DECODE_MERGE_ENV = 'FLASH_S5_DECODE_MERGE'
DECODE_MERGE_MODES = ('off', 'chunk', 'always', 'off-small')
# decode-merge probe (12 Nov 2026): 'off-small' merges as 'chunk' does, but only while the open piece has at least
# OFF_SMALL_MIN_ROWS rows; a smaller piece, or none, runs stock's two parity cohorts.
OFF_SMALL_MIN_ROWS = 1536
# decode-merge probe: the liveness observer, installed by FLASH_S5_DECODE_LIVENESS=1 (default 0: never created, no status
# key). Host clock only, no sync, never changes a schedule. A running request with output that has not grown for
# LIVENESS_STALL_NS is one trip (one line per episode).
DECODE_LIVENESS_ENV = 'FLASH_S5_DECODE_LIVENESS'
LIVENESS_STALL_NS = 10_000_000_000
LIVENESS_LINE = 'flash-s5 decode-liveness '


class DecodeLiveness:
    """Per running decoder, the monotonic time its output count last grew; bounded by the scheduler's running list."""

    def __init__(self, stall_ns=LIVENESS_STALL_NS):
        self.stall_ns = stall_ns
        self.seen = {}
        self.counters = dict(checked_steps=0, trips=0, max_stall_ms=0, live_max_stall_ms=0, tracked_max=0)

    def check(self, scheduler, mode, now_ns=None):
        now = time.monotonic_ns() if now_ns is None else now_ns
        seen, fresh, live_max, tripped = self.seen, {}, 0, []
        for request in getattr(scheduler, 'running', ()):
            count = getattr(request, 'num_output_tokens', 0)
            if type(count) is not int or count < 1:
                continue
            rid = request.request_id
            last = seen.get(rid)
            if last is None or last[0] != count:
                fresh[rid] = [count, now, False]
                continue
            stall = now - last[1]
            if stall >= self.stall_ns and not last[2]:
                last[2] = True
                tripped.append((rid, count, stall))
            live_max = max(live_max, stall)
            fresh[rid] = last
        self.seen = fresh
        c = self.counters
        c['checked_steps'] += 1
        c['live_max_stall_ms'] = live_max // 1_000_000
        c['max_stall_ms'] = max(c['max_stall_ms'], c['live_max_stall_ms'])
        c['tracked_max'] = max(c['tracked_max'], len(fresh))
        for rid, count, stall in tripped:
            c['trips'] += 1
            try:
                _progress_logger().warning(LIVENESS_LINE + json.dumps(dict(request=str(rid)[:80], output_tokens=count,
                                                               stall_ms=stall // 1_000_000, mode=mode,
                                                               running=len(fresh), trips=c['trips']),
                                                          sort_keys=True, separators=(',', ':')))
            except Exception:  # noqa: BLE001 - an observer never raises into the step
                c['line_errors'] = c.get('line_errors', 0) + 1
        return tripped

    def status(self):
        return dict(self.counters, stall_ms=self.stall_ns // 1_000_000)


def _step_switch(env, name):
    value = env.get(name, '0')
    if value not in ('0', '1'):
        raise DriverError(name + ' must be 0 or 1')
    if value == '1' and not stage_overlap_defer_bind_enabled(env):
        raise DriverError(name + ' needs ' + DEFER_BIND_ENV + '=1')
    return value == '1'


def lazy_recv_enabled(env):
    return _step_switch(env, LAZY_RECV_ENV)


def decode_merge_enabled(env):
    return _step_switch(env, DECODE_MERGE_ENV)


def decode_liveness_enabled(env):
    """decode-merge probe: 0 (default) or 1; 1 needs the decode merge switch installed."""
    value = env.get(DECODE_LIVENESS_ENV, '0')
    if value not in ('0', '1'):
        raise DriverError(DECODE_LIVENESS_ENV + ' must be 0 or 1')
    if value == '1' and not decode_merge_enabled(env):
        raise DriverError(DECODE_LIVENESS_ENV + ' needs ' + DECODE_MERGE_ENV + '=1')
    return value == '1'


# inwait (results/hub/inwait/DESIGN.md).  One switch, default off; the startup flag installs it and ``inwait`` on
# native_stage_local selects it per arm, while paused idle FULL.  Selected, a stock wait applies every chunk reply and
# drives every stage as a tick does; commit, successor begin, control, route and stop stay on the tick.
INWAIT_APPLY_KINDS = frozenset(('open', 'bind', 'segment', 'profile', 'poll', 'receipt', 'release'))
# A stage's in-wait polls are at least this far apart: applied in the wait, an idle stage would re-poll at round-trip
# speed, fill the ring and take the slots of real commands.
INWAIT_POLL_GAP_NS = 2_000_000


def inwait_enabled(env):
    return _step_switch(env, INWAIT_ENV)


class _PollPaced(Backpressure):
    """An in-wait poll inside its stage's gap: nothing was sent and the ring was not asked."""


# C1 overlap observation (default off): per chunk command, device-completion bounds read from the reports the
# engine already ingests (no extra RPC, poll or event query), on the engine's CLOCK_MONOTONIC.  A read, never a gate.
OBSERVE_ENV = 'FLASH_S5_STAGE_OVERLAP_OBSERVE'
OBSERVE_LINE = 'flash-s5 overlap-observe '
OBSERVE_SCHEMA = 's5-overlap-observe/1'
OBSERVE_OPS_PER_LINE = 64
OBSERVE_SUBMITS_MAX = 16


def stage_overlap_observe_enabled(env):
    value = env.get(OBSERVE_ENV, '0')
    if value not in ('0', '1'):
        raise DriverError(OBSERVE_ENV + ' must be 0 or 1')
    if value == '1' and not stage_overlap_enabled(env):
        raise DriverError(OBSERVE_ENV + ' needs FLASH_S5_STAGE_OVERLAP=1')
    return value == '1'


class OverlapObserver:
    """Device-completion bounds per (rank, op_seq) of each chunk, from ingested reports only.

    For a reply applied at ``t_apply`` to a command submitted at ``t_submit``, the reply's
    report was built by the worker in between.  An op the report lists pending completed
    after ``t_submit`` (``lo`` keeps the latest such time); an op it lists completed first
    completed before ``t_apply`` (``hi``).  Both are host CLOCK_MONOTONIC ns, the clock of
    the 'n' progress rows.  The PP consumer marker names the reply (transport sequence) whose
    report first carried a sender's PP_CONSUMER proof.  Storage lives on the chunk's frame
    (``stats['obs']``) and leaves with it: ops are the chunk's accepted ops, at most two
    consumer marks.
    """

    def __init__(self, clock=time.monotonic_ns):
        self.clock = clock
        self.current = None     # (sequence, t_submit, t_apply) of the reply being applied
        self.submits = {}       # sequence -> t_submit, for chunk commands in flight only
        self.counters = dict(reports=0, ops=0, consumer_marks=0, lines=0, line_bytes=0,
                             submits_dropped=0, host_ns=0)

    def note_submit(self, sequence):
        self.submits[sequence] = self.clock()
        while len(self.submits) > OBSERVE_SUBMITS_MAX:
            # One command in flight per stage, two frames: more is a reply that never applied.
            self.submits.pop(next(iter(self.submits)))
            self.counters['submits_dropped'] += 1

    def begin_apply(self, sequence):
        self.current = (sequence, self.submits.pop(sequence, None), self.clock())

    def end_apply(self):
        self.current = None

    def note_report(self, frame, report, descriptors, consumer_before, consumer_after):
        started = time.perf_counter_ns()
        current = self.current
        if current is None or current[1] is None:
            return
        sequence, t_submit, t_apply = current
        obs = frame.stats.setdefault('obs', dict(ops={}, consumer=[]))
        ops = obs['ops']
        rank = report.worker_rank
        for op in report.pending_op_seqs:
            row = ops.get((rank, op))
            if row is None:
                descriptor = descriptors.get((rank, op))
                row = ops[(rank, op)] = [getattr(getattr(descriptor, 'kind', None), 'value', None),
                                         getattr(descriptor, 'layer_start', None), None, None]
                self.counters['ops'] += 1
            if row[3] is None and (row[2] is None or t_submit > row[2]):
                row[2] = t_submit
        for op in report.completed_op_seqs:
            row = ops.get((rank, op))
            if row is None:
                descriptor = descriptors.get((rank, op))
                row = ops[(rank, op)] = [getattr(getattr(descriptor, 'kind', None), 'value', None),
                                         getattr(descriptor, 'layer_start', None), None, None]
                self.counters['ops'] += 1
            if row[3] is None:
                row[3] = t_apply
        for sender in sorted(set(consumer_after) - set(consumer_before)):
            obs['consumer'].append([sequence, sender, rank, t_apply])
            self.counters['consumer_marks'] += 1
        self.counters['reports'] += 1
        self.counters['host_ns'] += time.perf_counter_ns() - started

    def lines(self, transaction, stats, frame_info):
        """The chunk's observation as bounded log lines (parts of at most OBSERVE_OPS_PER_LINE ops)."""
        obs = stats.get('obs') or dict(ops={}, consumer=[])
        ops = [[rank, op] + row for (rank, op), row in sorted(obs['ops'].items())]
        parts = [ops[i:i + OBSERVE_OPS_PER_LINE] for i in range(0, len(ops), OBSERVE_OPS_PER_LINE)] or [[]]
        out = []
        for index, part in enumerate(parts):
            body = dict(schema=OBSERVE_SCHEMA, txn=transaction.txn_seq,
                        chunk=[transaction.chunk_start, transaction.chunk_end],
                        part=index, parts=len(parts),
                        fields=['rank', 'op_seq', 'kind', 'layer', 'lo_ns', 'hi_ns'], ops=part)
            if 'engine_epoch' in frame_info:
                body.update(engine_epoch=transaction.engine_epoch, generation=transaction.request_generation)
            if index == 0:
                body.update(frame_info, seqs=_ranges(stats.get('seqs', ())), consumer=obs['consumer'])
            text = OBSERVE_LINE + json.dumps(body, separators=(',', ':'), sort_keys=True)
            self.counters['lines'] += 1
            self.counters['line_bytes'] += len(text)
            out.append(text)
        return out


def overlap_refusal(manager, request, older_end, older_terminal, cap):
    """Why n+1 must wait for commit(n), or None.  Pure; read before any allocation.

    ``cache_blocks(n)`` must not change what ``allocate_slots(n+1)`` does:
    * it publishes the partial prompt tail when n reaches the last hash boundary
      (eagle: one hash block lower), which forces a CoW in the next allocation;
    * the same at the request's shared prefix boundary;
    * a partial hit or an internal checkpoint still pending on the request.
    A successor that may be terminal also waits: ``remaining <= cap`` is the
    conservative stand-in for the exact plan.  At cap 1024 it also covers the
    hash boundary rule, which stays explicit.
    """
    if older_terminal:
        return 'older-terminal'
    coordinator = getattr(manager, 'coordinator', None)
    groups = getattr(coordinator, 'single_type_managers', None)
    hash_size = getattr(getattr(manager, 'block_pool', None), 'hash_block_size', None)
    prompt = getattr(request, 'num_prompt_tokens', None)
    total = getattr(request, 'num_tokens', None)
    if (groups is None or type(hash_size) is not int or hash_size < 1
            or type(prompt) is not int or type(total) is not int):
        return 'manager-shape'
    if total - 1 - older_end <= cap:
        return 'successor-may-be-terminal'
    boundary = prompt // hash_size * hash_size
    if any(getattr(group, 'use_eagle', False) for group in groups):
        boundary = max(boundary - hash_size, 0)
    if older_end >= boundary:
        return 'older-at-last-hash-boundary'
    if older_end == getattr(request, 'shared_prefix_boundary', None):
        return 'older-at-shared-prefix-boundary'
    uid = request.request_id
    for group in groups:
        if uid in getattr(group, '_partial_hit_reqs', ()) or uid in getattr(group, '_checkpoints', {}):
            return 'partial-tail-pending'
    return None


@contextmanager
def provisional_fields(request, older):
    """n+1 sees n as computed and still in flight, for one allocation call only."""
    held = request.num_computed_tokens, request.num_in_flight_tokens
    request.num_computed_tokens = older.transaction.chunk_end
    request.num_in_flight_tokens = held[1] + (older.transaction.chunk_end - older.transaction.chunk_start)
    try:
        yield
    finally:
        request.num_computed_tokens, request.num_in_flight_tokens = held


class _OneRequestQueue:
    """The waiting-queue view for a successor: the parked request, never requeued."""

    def __init__(self, request):
        self.request = request

    def peek_request(self):
        return self.request

    def remove_request(self, request):
        if request is not self.request:
            raise E3ContractError('successor admission removed another request')

    def prepend_request(self, request):
        raise E3ContractError('a request with a chunk in flight is not requeued')

    def __iter__(self):
        yield self.request

    def __len__(self):
        return 1


class _NoRequeue:
    """Commit(n) with n+1 in flight: the request stays parked, so nothing is requeued."""

    def __init__(self):
        self.prepended = 0

    def prepend_request(self, request):
        self.prepended += 1


class StagedAdmissionController(PrefillAdmissionController):
    """The frozen controller with one successor record beside ``parked``.

    ``parked`` stays the oldest chunk, so ``active``, ``parked_count`` and every
    frozen reader keep their meaning.  Lookups by transaction cover both records.
    """

    def __init__(self, scheduler, **kwargs):
        super().__init__(scheduler, **kwargs)
        self.successor = None
        flag = os.environ.get('FLASH_S5_B2_K0_TERMINAL', '0')
        if flag not in ('0', '1'):
            raise E3ContractError('invalid FLASH_S5_B2_K0_TERMINAL')
        self.b2_terminal = flag == '1'
        if self.b2_terminal and getattr(getattr(scheduler, 'vllm_config', None), 'speculative_config', None) is not None:
            raise E3ContractError('B2 terminal switches require K0')
        self._view = None
        self._successor_queue = None
        self.overlap_counters = dict(successors=0, promoted=0, successor_cancels=0,
                                     partial_successor_retires=0, alloc_wait=0)
        self.overlap_refusals = dict.fromkeys(REFUSALS, 0)
        self.last_successor_refusal = None
        self.exact_counters = dict(exact_admits=0, exact_terminal=0)
        # parity-2 A (READING-lane-pace.md §2): the terminal successor admitted beside commit(n). Its own counters, so the
        # exact pair keeps its two keys; ``terminal_mismatch``: the plan named n+1 terminal and admission did not (admitted as
        # an ordinary successor, counted, never raised).
        self.terminal_counters = dict(terminal_admits=0, terminal_mismatch=0)

    def parked_count(self):
        count = super().parked_count()
        if self._foreign_successor():
            return count + 1
        return count

    def _foreign_successor(self):
        older, newer = self.parked, self.successor
        if older is None or newer is None or older.transaction.same_request(newer.transaction):
            return False
        if (not self.b2_terminal or older.transaction.request_uid == newer.transaction.request_uid
                or older.transaction.engine_epoch != newer.transaction.engine_epoch
                or newer.transaction.txn_seq <= older.transaction.txn_seq or not older.admission.terminal
                or older.admission.remaining_tokens != 1):
            raise E3ContractError('invalid cross-request terminal successor')
        return True

    def _native_admission_disabled(self, scheduler):
        owner = getattr(scheduler, '_flash_s5_driver', None)
        offer = getattr(self.successor, 'b2_window', None)
        if offer and offer[1] == 'outside' and getattr(owner, '_b2_abort_pair', None):
            # Stock can unlink A before the last abort acknowledgement. Its old
            # intent grants no further admission while this specific pair drains.
            return True
        return super()._native_admission_disabled(scheduler)

    def _b2_prefix_stable(self, scheduler, older, request, hit):
        """Could publishing A extend B's current hit? Test the first still-missing chained hash."""
        unit = getattr(scheduler, 'hash_block_size', None)
        if type(unit) is not int or unit < 1 or type(hit) is not int or hit < 0:
            return False
        boundary = (hit // unit + 1) * unit
        if boundary > min(older.transaction.chunk_end, request.num_tokens - 1):
            return True
        index = boundary // unit - 1
        left = getattr(older.request, 'block_hashes', None)
        right = getattr(request, 'block_hashes', None)
        if left is None or right is None or min(len(left), len(right)) <= index:
            return False
        return left[index] != right[index]

    def _b2_reserve(self, scheduler, request):
        """Park B through the normal allocator on its original queue, with its own history."""
        older = self.parked
        if (not self.b2_terminal or scheduler is not self._scheduler or older is None
                or older.failed or self.successor is not None or older.admission is None
                or not older.admission.terminal or older.admission.remaining_tokens != 1
                or request.request_id == older.transaction.request_uid
                or scheduler.requests.get(request.request_id) is not request
                or scheduler.requests.get(older.request.request_id) is not older.request
                or self._environment_refuses(scheduler)
                or len(scheduler.running) + getattr(scheduler, 'num_waiting_for_streaming_input', 0) + 2
                > scheduler.max_num_running_reqs):
            return None
        owner = getattr(scheduler, '_flash_s5_driver', None)
        if owner is None or not owner.b2_reservation_allowed(older):
            return None
        queue = self._queue(scheduler)
        found = self._waiting_object(scheduler, queue, request) if queue else None
        if found is None:
            return None
        self.parked = None
        try:
            return self._admit_selected(scheduler, owner, found[0], request, None, predecessor=older)
        finally:
            self.successor, self.parked = self.parked, older

    # -- successor admission ------------------------------------------------
    def _queue(self, scheduler):
        if self._successor_queue is not None:
            return self._successor_queue
        return super()._queue(scheduler)

    def _admit_observed(self, scheduler):
        parked = self.parked
        if parked is None:
            return super()._admit_observed(scheduler)
        if self.successor is not None or parked.failed or parked.admission is None:
            return None
        owner = getattr(scheduler, '_flash_s5_driver', None)
        if self.b2_terminal and parked.admission.terminal and owner is not None:
            return owner.b2_window_reserve(parked)
        query = getattr(owner, 'successor_admissible', None)
        if not callable(query) or not query(parked.transaction):
            return None
        request = parked.request
        cap = native_chunk_cap(self.chunk_tokens, getattr(scheduler, 'max_num_scheduled_tokens', self.chunk_tokens))
        cap = bounded_limit(getattr(self, 'chunk_bound', None), parked.transaction.chunk_end, cap)     # decode-phase dp6: the rows the successor may really take
        reason = overlap_refusal(scheduler.kv_cache_manager, request, parked.transaction.chunk_end,
                                 parked.admission.terminal, cap)
        exact = reason == 'successor-may-be-terminal' and getattr(owner, 'exact_successor', False) is True
        terminal = False
        if exact:
            # inwait build-5: the exact plan in place of the stand-in. cap 0 turns only that clause off, the others still read.
            if self._successor_reaches_end(scheduler, request, parked.transaction.chunk_end, cap):
                self.exact_counters['exact_terminal'] += 1
                exact = False
                if getattr(owner, 'terminal_successor', False) is True:
                    # parity-2 A: the terminal n+1 is admitted too. It commits after n (commit order), alone, on the
                    # ordinary path: its release closes the row and its commit hands back on FULL, as a serial terminal
                    # chunk's. The hash-boundary, shared-prefix and partial-tail clauses still read (cap 0).
                    terminal = True
                    reason = overlap_refusal(scheduler.kv_cache_manager, request, parked.transaction.chunk_end,
                                             parked.admission.terminal, 0)
            else:
                reason = overlap_refusal(scheduler.kv_cache_manager, request, parked.transaction.chunk_end,
                                         parked.admission.terminal, 0)
        if reason is not None:
            self.overlap_refusals[reason] += 1
            self.last_successor_refusal = dict(reason=reason, transaction=parked.transaction.txn_seq)
            return None
        receipts = (self.refused, self.alloc_failures, self.refusal_seq, self.last_refusal)
        self.parked = None
        self._successor_queue = _OneRequestQueue(request)
        try:
            with provisional_fields(request, parked):
                record = super()._admit_observed(scheduler)
        finally:
            successor = self.parked
            self.parked = parked
            self._successor_queue = None
            if successor is not None:
                self.successor = successor
        if record is None:
            if successor is not None:
                raise E3ContractError('successor admission parked a record without admitting it')
            # Allocation (or a plan refusal) at this moment is not a serial event:
            # the chunk waits for commit(n), and the serial receipts are kept as they were.
            self.refused, self.alloc_failures, self.refusal_seq, self.last_refusal = receipts
            self.overlap_counters['alloc_wait'] += 1
            return None
        if exact:
            if successor.admission.terminal:
                raise E3ContractError('exact successor plan named a terminal chunk not terminal')
            self.exact_counters['exact_admits'] += 1
        if terminal:
            self.terminal_counters['terminal_admits' if successor.admission.terminal else 'terminal_mismatch'] += 1
        self.overlap_counters['successors'] += 1
        return record

    def _successor_reaches_end(self, scheduler, request, start, cap):
        """Pure: the admission's own plan from n's end, before any allocation. True when n+1 would be terminal, or when no plan exists."""
        end = self.native_end(scheduler, request)       # coverage-soak-fix: the block boundary on a geometry tail
        if self.minimum_stage_rows <= 1:
            return start + self._aligned_split(scheduler, _ProjectedPrefillRequest(request, start), min(cap, end - start)) >= end
        # coverage-throughput: the admission's own view (plan_view), so this answer is the plan admit() would make.  The
        # parked chunk asks once per engine tick with the same inputs, so the last answer is kept per those inputs.
        view = self.plan_view(scheduler, request)
        bound = getattr(self, 'chunk_bound', None)
        key = (start, end, cap, self.minimum_stage_rows, tuple(bound) if bound else None, view is request, request.num_tokens)
        memo = getattr(self, '_successor_end_memo', None)
        if memo is not None and memo[0] is request and memo[1] == key:
            return memo[2]
        plan = staged_chunk_plan(start, end, cap, self.minimum_stage_rows,
                                 lambda position, limit: self._aligned_split(scheduler, _ProjectedPrefillRequest(view, position), bounded_limit(bound, position, limit)))
        answer = not plan or start + plan[0] >= end
        self._successor_end_memo = (request, key, answer)
        return answer

    # -- lookups by transaction ---------------------------------------------
    def _record_for(self, transaction):
        successor = self.successor
        if successor is not None and transaction is not None and transaction == successor.transaction:
            return successor
        return None

    @contextmanager
    def begin_view(self, record):
        """``admission()`` names ``record`` while the driver begins its frame."""
        if record is not self.successor or self._view is not None:
            raise E3ContractError('a begin view needs the current successor')
        self._view = record
        try:
            yield record
        finally:
            self._view = None

    def _parked_for(self, transaction):
        record = self._record_for(transaction)
        return record if record is not None else super()._parked_for(transaction)

    def admission(self, transaction=None):
        if transaction is None and self._view is not None:
            return self._view.admission
        record = self._record_for(transaction)
        return record.admission if record is not None else super().admission(transaction)

    def request(self, transaction=None):
        record = self._record_for(transaction)
        return record.request if record is not None else super().request(transaction)

    def source_hold(self, transaction=None):
        record = self._record_for(transaction)
        return record.source_hold if record is not None else super().source_hold(transaction)

    def _source_is_current(self, transaction):
        record = self._record_for(transaction)
        if record is None:
            return super()._source_is_current(transaction)
        return not record.failed and not record.cache_published

    # -- retirement -----------------------------------------------------------
    def commit(self, transaction, proof):
        successor = self.successor
        if successor is None:
            return super().commit(transaction, proof)
        parked = self.parked
        if parked is None or parked.transaction != transaction:
            raise E3ContractError('chunks commit in order: the oldest first')
        if self._foreign_successor():
            # A hands its real queue the remaining decode row. B keeps its original queue.
            request = super().commit(transaction, proof)
            self.parked, self.successor = successor, None
            self.overlap_counters['promoted'] += 1
            return request
        queue, parked.queue = parked.queue, _NoRequeue()
        try:
            request = super().commit(transaction, proof)
        finally:
            requeue, parked.queue = parked.queue, queue
        if self.parked is not None or requeue.prepended != 1:
            raise E3ContractError('commit with a successor left the request in an unexpected place')
        successor.queue = queue
        self.parked, self.successor = successor, None
        self.overlap_counters['promoted'] += 1
        return request

    def cancel(self, transaction, *, proof=None, never_submitted=False):
        successor = self.successor
        if successor is None:
            return super().cancel(transaction, proof=proof, never_submitted=never_submitted)
        if transaction != successor.transaction:
            if (self._foreign_successor() and transaction == self.parked.transaction
                    and transaction == getattr(self, '_b2_abort_predecessor', None)):
                request = super().cancel(transaction, proof=proof, never_submitted=never_submitted)
                self.parked, self.successor = successor, None
                return request
            raise E3ContractError('the successor is retired before the older chunk')
        older = self.parked
        identities = None if self._foreign_successor() else dict(self._request_identities)
        self.parked = successor
        try:
            request = super().cancel(transaction, proof=proof, never_submitted=never_submitted)
        except BaseException:
            self.parked = older
            raise
        # The older chunk of the same request is still live and keeps its identity.
        self.parked, self.successor = older, None
        if identities is not None:
            self._request_identities = identities
        self.overlap_counters['successor_cancels'] += 1
        return request

    def retire_successor(self, transaction, *, proof, releases, unopened):
        """Cancel a successor that some stage never opened; no publication.

        ``releases`` are the closed rows of every rank that opened it; ``unopened``
        the ranks the engine never sent its open to.  Those ranks hold no
        operation, report or source binding of this chunk, so the source lease is
        released over the opened ranks' barrier only.  The frozen source hold
        takes no partial barrier and is left unreleased, its record dropped with
        the chunk.
        """
        record = self.successor
        if record is None or record.transaction != transaction:
            raise E3ContractError('partial retirement is for the current successor only')
        unopened = frozenset(unopened)
        opened = tuple(rank for rank in self.ranks if rank not in unopened)
        if not unopened or not opened or not unopened <= set(self.ranks):
            raise E3ContractError('partial retirement needs opened and unopened ranks')
        if not record.pp_sent <= record.pp_consumed:
            raise E3ContractError('a cancelled chunk still owns PP transfers')
        if not record.bound or proof is None or proof.ticket != record.ticket:
            raise E3ContractError('partial retirement needs the bound producer proof')
        if set(record.reports) & unopened:
            raise E3ContractError('an unopened rank reported work for this chunk')
        if type(releases) is not dict or set(releases) != set(opened):
            raise E3ContractError('partial retirement needs every opened rank closed')
        for rank in opened:
            ack = releases[rank]
            if type(ack) is not ReleaseAck or not ack.request_closed:
                raise E3ContractError('partial retirement needs closed typed rows')
            self.note_worker_release(ack)
        foreign = self._foreign_successor()
        if foreign:
            identity = self._request_identities.get(transaction.request_uid)
            if identity is None or identity[0] is not record.request or identity[1] != transaction.request_generation:
                raise E3ContractError('partial retirement has a stale successor identity')
        self.leases.release_after_workers(record.ticket, releases, opened)
        self.frontier.cancel(transaction)
        self._g2_release(record, 'freed_retire')        # G2: no-op without a checkpoint
        if record.capture is not None and record.capture.release_retained(self._scheduler):
            self.retained_releases += 1
        if foreign:
            del self._request_identities[transaction.request_uid]
        self.successor = None
        self.cancels += 1
        self.overlap_counters['partial_successor_retires'] += 1
        return record.request

    def summary(self):
        result = super().summary()
        result['successor'] = 0 if self.successor is None else 1
        return result


class OverlapSegmentDriver(StagedSegmentDriver):
    """C0's staged driver with one successor frame; see the module docstring."""
    CONTROLLER_CLASS = StagedAdmissionController

    def __init__(self, controller, **kwargs):
        super().__init__(controller, **kwargs)
        self.overlap_selected = True
        self.overlap_counters = dict(successor_frames=0, overlapped_commits=0, early_opens=0,
                                     lane_checks=0, closed_by_successor=0, successor_retires=0,
                                     unbegun_successor_cancels=0, partial_replays=0)
        self.defer_bind = stage_overlap_defer_bind_enabled(os.environ)
        self.defer_counters = dict(deferred_opens=0, deferred_binds=0)
        # alpha-next-c1: the startup flag installs the deferred bind (selected, as the rebind has it); the typed per-arm field
        # ``defer_bind`` of native_stage_local selects it per arm while paused idle FULL, as fused and layer groups are.
        self.defer_bind_installed = self.defer_bind
        self.overlap_observer = OverlapObserver() if stage_overlap_observe_enabled(os.environ) else None
        # stage1-step: off until selected, so an installed engine with no selection is the base.
        self.lazy_recv_installed = lazy_recv_enabled(os.environ)
        self.decode_merge_installed = decode_merge_enabled(os.environ)
        self.lazy_recv = False
        self.decode_merge = 'off'
        self.decode_step_counters = dict(lazy_marked=0, merge_steps=0, merge_on=0, merge_off=0)
        self._merge_active = False
        # decode-merge probe: None unless FLASH_S5_DECODE_LIVENESS=1.
        self.decode_liveness = DecodeLiveness() if decode_liveness_enabled(os.environ) else None
        # inwait: off until selected, so an installed engine with no selection is the base.
        self.inwait_installed = inwait_enabled(os.environ)
        self.inwait = False
        self.inwait_counters = dict(direct_opens=0, direct_releases=0, polls_paced=0, refused_releases=0,
                                    refused_in_wait=0, early_begins=0, wait_applied={}, wait_sent={})
        # inwait build-2 (DESIGN-2): admit n+1 once n's stage 0 reached its finalize, not at its release.  Off until selected;
        # _frame_ready still holds n+1's open until stage 0 released n, so only the engine's frame comes earlier.
        self.early_successor = False
        self._b2_abort_pair = None
        self.exact_successor = False
        # parity-2 A: off until selected, so an installed engine with no selection is the base; needs the exact successor.
        self.terminal_successor = False
        # parity-ahead: FLASH_S5_AHEAD_NOSYNC=1 installs the per-arm ahead_nosync (off until selected; needs prepare-ahead).
        self.ahead_nosync_installed = ahead_nosync_enabled(os.environ)
        self.ahead_nosync = False
        self.ahead_nosync_counters = dict(sent=0)
        self.inwait_refused = {}          # refused sends per worker method, on every arm of an installed engine
        self._inwait_refused_chunk = {}
        self._inwait_poll_ns = {0: None, 1: None}

    # -- the composed per-chunk fields, per frame -------------------------------
    def install(self):
        result = super().install()
        cfg = getattr(self.scheduler, 'vllm_config', None)
        disc_gdn = os.environ.get('FLASH_D3_FRESH_DISC_GDN', '0')
        if disc_gdn not in ('0','1') or (disc_gdn == '1' and
                (os.environ.get('FLASH_D3_W2R_RELEASED'), os.environ.get('FLASH_ATTN_META_GDN_SPEC')) != ('1','1')):
            raise DriverError('invalid fresh-disc GDN permission')
        if disc_gdn == '1' and os.environ.get('FLASH_ATTN_META_GDN_BATCH') != '1':
            raise DriverError('fresh-disc GDN needs the registered attn-meta builder')
        if os.environ.get('FLASH_D3_W2R_RELEASED') == '1':
            from . import spec_caps
            if spec_caps.spec_shape(cfg) != ('mtp', 1) or os.environ.get('FLASH_ATTN_META_GDN_SPEC','0') != disc_gdn:
                raise DriverError('w2r requires MTP-1 and ordinary attention metadata')
        if getattr(cfg, 'speculative_config', None) is None:
            return result
        from . import spec_caps
        if spec_caps.spec_shape(cfg) != ('mtp', 1):
            return result
        self._w2_lease = os.environ.get('FLASH_D3_W2_DECODE', '0') == '1'
        if not self._w2_lease:
            if os.environ.get('FLASH_D3_W2R_RELEASED') == '1':
                raise DriverError('released MTP requires W2 decode')
            return result
        self._w2_released = os.environ.get('FLASH_D3_W2R_RELEASED') == '1'
        if self._w2_released and os.environ.get('FLASH_D3_GREEN_EAGER') != '1':
            raise DriverError('released MTP requires the green fallback for uncaptured verify shapes')
        self._w2_entered = False
        self._w2_seq = 0
        self._w2_done = 0
        self._w2_pending = {}
        self._w2_rejected = set()
        self._w2_last_owners = set()
        update = self.scheduler.update_from_output

        def complete(output, model_runner_output):
            updated = update(output, model_runner_output)
            if getattr(self.scheduler, '_w2r', None) is not None:
                self.scheduler._w2r.tick(self.scheduler)
            receipt = self._w2_pending.pop(id(output), None)
            if receipt is not None:
                ended_ns = time.monotonic_ns()
                seq, bank, cause, start_ns, owners, tokens, returned = receipt
                self._w2_done += 1
                for uid, drafts in output.scheduled_spec_decode_tokens.items():
                    self._w2_rejected.discard(uid)
                    index = model_runner_output.req_id_to_index.get(uid)
                    if (drafts and index is not None and model_runner_output.sampled_token_ids
                            and not (getattr(output, 'num_invalid_spec_tokens', None) or {}).get(uid)):
                        if len(model_runner_output.sampled_token_ids[index]) == 1:
                            self._w2_rejected.add(uid)
                self._w2_rejected.intersection_update(self.scheduler.requests)
                if self._w2_entered and not self._w2_pending and not self.scheduler.has_requests() and not getattr(self.engine, 'batch_queue', ()):
                    if self._split_ready:
                        self._w2_switch(False, 'idle-closeout')
                    self._w2_entered = False
                _progress_logger().info('MTP1_DECODE_STEP %s', json.dumps(dict(
                    epoch=self.engine_epoch, seq=seq, bank=bank, cause=cause, owners=owners,
                    tokens=tokens, mixed_return=returned, begin_ns=start_ns, end_ns=ended_ns,
                    **({'padded_tail_owners': len(output._flash_w2_padded_tails)}
                       if hasattr(output, '_flash_w2_padded_tails') else {}),
                    **({'green_generation': output._flash_green_generation}
                       if hasattr(output, '_flash_green_generation') else {}))))
            return updated

        self.scheduler.update_from_output = complete
        return result

    def _w2_switch(self, split, reason):
        from .engine_driver import ROUTE_BANK_SPLIT
        if (self.tx is not None or self._retained is not None or self.controller.active
                or self._control is not None or self._route_exchange() is not None):
            raise DriverError('W2 transition conflicts with a live route owner')
        generation = self.route_generation
        deadline = self.clock() + self.reply_timeout_s
        if not split:
            self.o3_return_full(reason)
        while self._split_ready != split:
            if self.clock() >= deadline:
                raise DriverError('W2 coordinated bank acknowledgement timeout')
            if split and self._route_exchange() is None:
                if not self._inflight:
                    try:
                        self._issue_transition(ROUTE_BANK_SPLIT)
                    except E3Pending:
                        pass  # the original worker drain has not retired
            else:
                self._drive_route()
            self._drain()
            if self._split_ready != split:
                time.sleep(0.001)
        if self.route_generation != generation + 1 or self._return_pending is not None:
            raise DriverError('W2 bank generation mismatch')

    def _w2_quiet_lease(self):
        return (self.auto_arm.manual_owned and not self.scheduler.waiting
                and not getattr(self.scheduler, 'skipped_waiting', ())
                and bool(self.scheduler.running)
                and all(r.num_computed_tokens >= r.num_prompt_tokens
                        for r in self.scheduler.running))

    def park(self, output):
        parked = super().park(output)
        if (getattr(self, '_w2_entered', False) and not output.num_scheduled_tokens
                and not self.scheduler.has_unfinished_requests() and not self._w2_pending):
            if self._split_ready:
                self._w2_switch(False, 'idle-closeout')
            self._w2_entered = False
        if parked or not hasattr(self, '_w2_pending') or not output.num_scheduled_tokens:
            return parked
        widths = output.num_scheduled_tokens
        # schedule() advances the frontier before returning SchedulerOutput.
        before = {uid: self.scheduler.requests[uid].num_computed_tokens - n
                  for uid, n in widths.items()}
        handback = {uid for uid, n in widths.items() if n == 1
                    and before[uid] + 1 == self.scheduler.requests[uid].num_prompt_tokens}
        released = getattr(self, '_w2_released', False) and not self.auto_arm.manual_owned
        padded_tails = ()
        if released and self._split_ready:
            padded_tails = tuple(uid for uid, n in widths.items() if n == 2
                                 and before[uid] + 1 == self.scheduler.requests[uid].num_prompt_tokens
                                 and output.scheduled_spec_decode_tokens.get(uid) == [-1])
            handback.update(padded_tails)
        decode = {uid for uid in widths
                  if before[uid] >= self.scheduler.requests[uid].num_prompt_tokens}
        if not (handback or decode):
            return parked  # prefill-only step
        prefill = len(widths) - len(handback | decode)
        if prefill and self._split_ready:
            raise DriverError('ordinary prefill reached a retained decode bank')
        started = time.monotonic_ns()
        mixed = not prefill and set(widths.values()) == {1, 2}
        cause = 'other'
        if handback:
            cause = 'first token after prefill handback'
        elif self._w2_last_owners.intersection(output.finished_req_ids):
            cause = 'finish'
        elif mixed and any(uid in self._w2_rejected and n == 1 for uid, n in widths.items()):
            cause = 'rejection-shape'
        returned = mixed and self._split_ready
        native_eager = (released and self._split_ready and not prefill
                        and self._return_pending is None and self._route_exchange() is None
                        and (set(widths.values()) in ({1}, {1, 2}) or (padded_tails and set(widths.values()) == {2}))
                        and getattr(output, 'flash_e3_transaction', None) is None
                        and all(len(output.scheduled_spec_decode_tokens.get(uid, ())) == n-1
                                for uid, n in widths.items()))
        if released and self._split_ready and (set(widths.values()) != {2} or padded_tails) and not native_eager:
            raise DriverError('released verify without a proven stable SPLIT owner')
        keep_mixed = (returned and os.environ.get('FLASH_D3_GREEN_EAGER') == '1'
                      and self._w2_lease and self.auto_arm.manual_owned
                      and len(widths) <= 8 and self.tx is None and self._route_exchange() is None
                      and all(len(output.scheduled_spec_decode_tokens.get(uid, ())) == n-1
                              for uid,n in widths.items()))
        if keep_mixed or native_eager:
            if padded_tails:
                output._flash_w2_padded_tails = padded_tails
            output._flash_green_generation = self.route_generation
            if not released:
                self._w2_after_green = self.route_generation
            returned = False
        elif (getattr(self, '_w2_after_green', None) == self.route_generation and self._split_ready
              and set(widths.values()) == {1}):
            self._w2_switch(False, 'one-token-after-mixed')
            self._w2_entered = False
        if returned:
            self._w2_switch(False, 'mixed-verify')
            self._w2_entered = False
        elif (not released and self._w2_lease and not self._split_ready and not handback and not prefill
                and set(widths.values()) == {2}
                and all(len(output.scheduled_spec_decode_tokens.get(uid, ())) == 1 for uid in widths)
                and self._w2_quiet_lease()):
            self._w2_switch(True, 'quiet-verify')
            self._w2_entered = True
        self._w2_last_owners = set(widths)
        self._w2_seq += 1
        bank = 'SPLIT' if self._split_ready else 'FULL'
        output._flash_w2_decode = (self.engine_epoch, self._w2_seq, bank)
        self._w2_pending[id(output)] = (self._w2_seq, bank, cause if bank == 'FULL' else None,
                                        started, len(widths), sum(widths.values()), returned)
        return parked

    def _new_frame(self):
        frame = super()._new_frame()
        if self.controller.b2_terminal:
            # Both frame creation paths append this frame before any other can begin.
            frame.stats['b2_begin_depth'] = len(self._frames) + 1
        attrs = self.__dict__
        frame.composed = {name: attrs[name] for name in COMPOSED_CHUNK_FIELDS if name in attrs}
        return frame

    @contextmanager
    def _scope(self, frame, stage=None):
        with super()._scope(frame, stage) as bound:
            attrs = self.__dict__
            composed = getattr(frame, 'composed', None)
            if composed is not None:
                attrs.update(composed)
            try:
                yield bound
            finally:
                if composed is not None and not frame.dead:
                    frame.composed = {name: attrs[name] for name in composed}

    def _show_rest(self):
        super()._show_rest()
        if self._frames:
            composed = getattr(self._frames[0], 'composed', None)
            if composed is not None:
                self.__dict__.update(composed)

    # -- admission query (scheduler side) --------------------------------------
    def successor_admissible(self, transaction):
        """True when n+1 may be admitted now: stage 0 locally released n, nothing else pending."""
        if not (self.stage_selected and self.overlap_selected):
            return False
        # a1-trunk (review 4 Nov, section 8): a pending yield admits no further bulk chunk.  The offer runs here, in the
        # admission pass, so a request that arrived since the tick is seen before the lookahead takes the next chunk.
        if self._yield is None:
            self._yield_offer()
        if self._yield is not None and not (self._yield['phase'] == 'append'
                                            and transaction.request_uid == self._yield['append'].request_id):
            return False
        if (self.error is not None or self.stop_kind is not None or self._native43 is not None
                or self._control is not None or self._control_orphans
                or self._route_exchange() is not None or self._return_pending is not None
                or not self._split_ready or self._profile_failure is not None):
            return False
        if len(self._frames) != 1:
            return False
        frame = self._frames[0]
        stage0 = 0 in frame.released or (self.early_successor and frame.stage[0]['phase'] in ('finalize', 'release'))
        return (not frame.dead and frame.chunk['tx'] == transaction and stage0
                and frame.chunk['admission'] is not None and not frame.chunk['admission'].terminal)

    # -- a1-trunk: the arrival classes of a pending yield (a read, see _yield_offer) ---
    def _yield_foreign_command(self):
        if not self._frames:
            return super()._yield_foreign_command()
        return any(kind != 'poll' and sequence not in self._seq_route for sequence, kind in self._inflight.items())

    def _yield_arrival(self, records):
        if not records:
            return 'before-admission'
        newest = self._frames[-1] if self._frames else None
        if (newest is None or newest.chunk['tx'] != records[-1].transaction
                or not newest.opened):
            return 'reserved-unopened'
        if len(self._frames) == 2:
            older = self._frames[0]
            return 'stage0-ahead' if older.released != {0, 1} else 'transfer-retirement'
        if newest.released or set(newest.chunk['_receipts']) - set(newest.chunk['_receipt_acked']):
            return 'transfer-retirement'
        return 'in-chunk'

    # -- successor frame ------------------------------------------------------
    def _begin_successor(self):
        controller = self.controller
        record = controller.successor
        older = self._frames[0]
        attrs = self.__dict__
        progress = attrs['progress']
        with controller.begin_view(record):
            # One progress line per commit (see _reset); the recorder is still read, so a lean arm opens n+1 lean.
            attrs['progress'] = None if progress is None else _ProgressNoBegin(progress)
            try:
                NativeSegmentDriver._begin(self)
            finally:
                attrs['progress'] = progress
        frame = self._new_frame()
        frame.successor_of = older
        if controller._foreign_successor():
            frame.b2_predecessor_request = controller.parked.request
        frame.early = False
        if 0 not in older.released:
            self.inwait_counters['early_begins'] += 1
        if self.overlap_observer is not None:
            frame.stats['obs_successor_of'] = older.chunk['tx'].txn_seq
        frame.expected_lanes = {rank: replace(older.chunk['lanes'][rank],
                                              storage_epoch=older.chunk['lanes'][rank].storage_epoch + 1)
                                for rank in self.stage_ranks[1]}
        older.closed_by_successor = {}
        self._frames.append(frame)
        self.overlap_counters['successor_frames'] += 1
        self._show_rest()

    def b2_window_reserve(self, predecessor):
        # A refused proof fixes this switch on the serial path for the rest of the transaction.
        if getattr(predecessor, 'b2_window_checked', False) or not self.b2_reservation_allowed(predecessor):
            return None
        predecessor.b2_window_checked = True
        outside_plan = None
        if self._yield is None:
            outside = self.auto_arm.b2_outside_choice(predecessor)
            if outside is None:
                offer = None
            else:
                request, outside_plan = outside
                offer = ('outside', request)
        else:
            offer = self.auto_arm.b2_window_choice(predecessor)
        if offer is None:
            predecessor.b2_decision = 'serial-policy'
            return None
        path, request = offer
        self._b2_window_append = request if path == 'between' else None
        try:
            admission = self.controller._b2_reserve(self.scheduler, request)
        finally:
            self._b2_window_append = None
        predecessor.b2_decision = (path + '-reserved' if admission is not None else path + '-admission-refused')
        if admission is not None:
            if path == 'outside':
                self.controller.successor.b2_outside_plan = outside_plan
                self.controller.successor.b2_outside_owner = predecessor.request
            self.controller.successor.b2_window = (
                self._yield, path, predecessor.transaction, dict(self._admission_intent))
        return admission

    def _note_yield_begin(self, transaction):
        # The speculative begin cannot change A's window. Replay this receipt after A's ordered commit.
        record = self.controller._view
        if record is not None and record.transaction == transaction and getattr(record, 'b2_window', None):
            return
        super()._note_yield_begin(transaction)

    def b2_reservation_allowed(self, predecessor):
        """Prove A owns this precise split residency before B can allocate or leave its scheduler queue."""
        if (not self.stage_selected or not self.overlap_selected or not self.b1_fast or not self._split_ready
                or self.stop_kind is not None or self.error is not None or self._native43 is not None
                or self._control is not None or self._control_orphans or self._route_exchange() is not None
                or self._return_pending is not None or self._profile_failure is not None
                or self._retained is not None or self._o3_handback is not None
                or self._b1_pending() is not None or len(self._frames) != 1):
            return False
        frame = self._frames[0]
        if (frame.dead or frame.released != {0} or frame.chunk['tx'] != predecessor.transaction
                or frame.chunk['admission'] is not predecessor.admission
                or any(self._seq_route.get(seq, (None,))[0] is not frame
                       for seq, kind in self._inflight.items() if kind != 'poll')):
            return False
        failure = self._b2_closure_failure(frame, 0)
        if failure is not None:
            rank, clause = failure
            predecessor.b2_window_checked = True
            predecessor.b2_decision = 'serial-closure-' + clause
            _progress_logger().info('flash-s5 b2-reservation-refused %s', json.dumps(dict(
                txn=predecessor.transaction.txn_seq, stage=0, rank=rank, clause=clause,
                remaining_tokens=predecessor.admission.remaining_tokens)))
            return False
        policy = getattr(self, 'auto_arm', None)
        return (callable(getattr(policy, '_o3_keeps_split', None)) and not policy.manual_owned and
                policy._o3_keeps_split(predecessor.transaction.request_uid, predecessor.admission.remaining_tokens,
                                       before_commit=True) is None)

    def _b2_closure_failure(self, older, stage):
        tx = older.chunk['tx']
        adm = older.chunk['admission']
        if stage not in older.released:
            return None, 'stage-not-released'
        if not adm.terminal:
            return None, 'nonterminal'
        if adm.remaining_tokens != 1:
            return None, 'remaining-not-one'
        for rank in self.stage_ranks[stage]:
            ack = older.chunk['_release_acks'].get(rank)
            if ack is None:
                return rank, 'missing-ack'
            if type(ack) is not ReleaseAck:
                return rank, 'ack-type'
            if not ack.closed:
                return rank, 'ack-not-closed'
            if ack.transaction != tx:
                return rank, 'ack-transaction'
            if ack.worker_rank != rank:
                return rank, 'ack-rank'
            if ack.state_epoch != adm.state_epoch:
                return rank, 'ack-state-epoch'
            report = older.chunk['reports'].get(rank)
            if report is None:
                return rank, 'missing-report'
            if ack.completed_sequence != report.completed_sequence:
                return rank, 'completed-sequence'
        return None

    def _b2_predecessor_closed(self, older, stage):
        # A successor already owns a reservation at these call sites.
        failure = self._b2_closure_failure(older, stage)
        if failure is not None:
            rank, clause = failure
            raise DriverError(f'cross-request predecessor lacks its own closed row: '
                              f'txn={older.chunk["tx"].txn_seq} stage={stage} rank={rank} clause={clause}')

    def _b2_handoff_peer(self, transaction, admission):
        """After A's ordered commit, only its own promoted B may share the SPLIT handback."""
        older = self._scoped_frame
        if (not self.b1_fast or older is None or not older.dead or older.chunk['tx'] != transaction
                or older.chunk['admission'] is not admission or len(self._frames) != 1
                or self.stop_kind is not None or self._return_pending is not None
                or self._route_exchange() is not None):
            return None
        newer = self._frames[0]
        request = getattr(newer, 'b2_predecessor_request', None)
        record = self.controller.parked
        if (request is None or newer.successor_of is not older or record is None or record.failed
                or record.transaction != newer.chunk['tx'] or self.controller.successor is not None
                or self.scheduler.requests.get(transaction.request_uid) is not request
                or self.scheduler.requests.get(record.transaction.request_uid) is not record.request):
            return None
        for stage in (0, 1):
            self._b2_predecessor_closed(older, stage)
        return request, record.transaction

    def _frame_ready(self, frame, stage):
        """A successor's stage starts only after that stage released the older chunk."""
        older = getattr(frame, 'successor_of', None)
        if older is None or older.dead or older not in self._frames:
            return True
        if stage not in older.released:
            return False
        if getattr(frame, 'b2_predecessor_request', None) is not None and frame.stage[stage]['phase'] == 'open':
            self._b2_predecessor_closed(older, stage)
        if stage == 0 and frame.stage[0]['phase'] == 'bind':
            # The sender's PP channel may be rebound only after n's tickets retired.
            # With the deferred bind this is the same gate, reached just before n+1's PP_SEND.
            chunk = older.chunk
            return (chunk['_receipt_inflight'] is None
                    and set(chunk['_receipt_acked']) == set(self.pp_peers))
        return True

    def abort_terminal_peer(self, request_ids):
        controller = self.controller
        if not controller._foreign_successor():
            return False
        older, newer = controller.parked.transaction, controller.successor.transaction
        targets = [tx for tx in (older, newer) if tx.request_uid in request_ids]
        if not targets:
            return False
        if self.stop_kind is not None or len(targets) == 2:
            self.stop('abort', drain=False)
            return True
        target = targets[0]
        survivor = newer if target == older else older
        if self._b2_abort_pair and self._b2_abort_pair != (target, survivor):
            self.stop('abort', drain=False)
        else:
            self._b2_abort_pair = (target, survivor)
        return True

    def _drive_peer_abort(self):
        target, survivor = self._b2_abort_pair
        controller = self.controller
        if not controller._foreign_successor():
            raise DriverError('selective abort lost its request pair')
        if any(kind != 'poll' for kind in self._inflight.values()):
            return
        frame = next((frame for frame in self._frames if frame.chunk['tx'] == target), None)
        if frame is None:
            if controller.successor.transaction != target:
                raise DriverError('selective abort lost the predecessor frame')
            controller.cancel(target, never_submitted=True)
        else:
            # Reuse the owned transport drain and rank closure checks for this frame alone.
            self.stop_kind = 'abort'
            controller._b2_abort_predecessor = target
            try:
                self._stop_frame(frame)
            finally:
                controller._b2_abort_predecessor = None
                self.stop_kind = None
            if not frame.dead:
                return
        if (controller.parked is None or controller.parked.transaction != survivor
                or controller.successor is not None):
            raise DriverError('selective abort did not retain the surviving lease')
        record = controller.parked
        offer = getattr(record, 'b2_window', None)
        if offer is not None and offer[2] == target:
            begun = any(frame.chunk['tx'] == survivor for frame in self._frames)
            self.auto_arm.b2_cancelled_predecessor(record, begun)
        self._b2_abort_pair = None
        self._stop_rounds = self._stop_ticks = 0

    def _note_terminal_route(self, reason, transaction=None, admission=None):
        if reason == 'cancel' and self._b2_abort_pair is not None:
            survivor = self._b2_abort_pair[1]
            if self.controller.parked is None or self.controller.parked.transaction != survivor:
                raise DriverError('selective abort lost the live SPLIT owner')
            return
        drain = getattr(self, '_b2_drain_return', None)
        if drain is not None and transaction == drain:
            self._return_pending = reason
            return
        record = self.controller.parked
        offer = getattr(record, 'b2_window', None)
        owns_pair = reason == 'handback' and offer is not None and offer[2] == transaction
        peer = self._b2_handoff_peer(transaction, admission) if owns_pair else None
        super()._note_terminal_route(reason, transaction, admission)
        if not owns_pair or self._return_pending is None:
            return
        # O3 declined after B was reserved (e.g. the caller cancelled the window's bulk).
        # A is already requeued. Drain B's one admitted chunk on SPLIT before FULL; admit no next chunk.
        if peer is None:
            raise DriverError('lost terminal peer at deferred FULL return')
        self._b2_drain_return = record.transaction
        self._return_pending = self._admission_intent = None
        record.b2_window = None
        if self._yield is not None:
            self._end_yield('b2-drain-to-full')
        self._record('b2_full_deferred', transaction=record.transaction.txn_seq,
                     predecessor=transaction.txn_seq, route_generation=self.route_generation)

    def _drive(self):
        if self._b2_abort_pair is not None:
            self._drive_peer_abort()
            return
        if not self._frames:
            return super()._drive()
        if self._chunk_command_blocked():
            return
        controller = self.controller
        # Capture the reserved frame before an already-complete A can commit and promote it.
        if (controller.successor is not None and getattr(controller.successor, 'b2_window', None)
                and len(self._frames) == 1):
            self._begin_successor()
        self._maybe_commit()
        if (controller.successor is not None and self._frames
                and not any(frame.chunk['tx'] == controller.successor.transaction for frame in self._frames)):
            self._begin_successor()
        if self.defer_bind:
            for frame in tuple(self._frames):
                self._deferred_bind_due(frame)
        polls = []
        for frame in tuple(self._frames):
            for stage in (0, 1):
                if frame.dead or not self._frame_ready(frame, stage):
                    continue
                if self._drive_stage(frame, stage):
                    polls.append((frame, stage))
        for frame, stage in polls:
            if any(self._route_stage(sequence) == stage for sequence in self._inflight):
                continue   # another frame's command took this stage meanwhile
            with self._scope(frame, stage):
                self._submit('poll', ('flash_s5_poll',
                                      (PollRequest(self.tx, self.admission.state_epoch,
                                                   self.poll_budget),), {}, None), self.ranks)

    def _submit_observed(self, kind, envelope, ranks, *, timeout_s=None):
        in_wait = self.inwait and self._in_wait
        if in_wait and kind == 'poll':
            self._pace_wait_poll()
        frame = self._scoped_frame
        stamp_finalize = (self.controller.b2_terminal and frame is not None and self._scoped_stage == 1
                          and kind == 'segment' and self._command.kind == SegmentKind.STATE_FINALIZE)
        if stamp_finalize:
            before_send = time.monotonic_ns()
        sequence = super()._submit_observed(kind, envelope, ranks, timeout_s=timeout_s)
        if stamp_finalize:
            # Capture before transport; a failed submission never reaches this point.
            stamps = frame.stats.setdefault('b2_finalize_submit', {})
            for rank in self._command.ranks:
                stamps.setdefault(rank, before_send)
        if in_wait:
            self._note_wait('wait_sent', self._wait_kind(kind, self._command))
            if kind == 'poll':
                self._inwait_poll_ns[self._scoped_stage] = time.monotonic_ns()
        frame = self._scoped_frame
        if frame is not None:
            frame.stats.setdefault('seqs', []).append(sequence)
            if self.overlap_observer is not None and self._scoped_stage is not None:
                self.overlap_observer.note_submit(sequence)
        return sequence

    # -- stage1-step ---------------------------------------------------------------
    def mark_lazy_recv(self, scheduler_output):
        """L1: the mark rides on the broadcast scheduler output, as the decode ticket does; both TP peers see one value."""
        if self.lazy_recv and scheduler_output.total_num_scheduled_tokens > 0:
            scheduler_output.flash_s5_lazy_recv = True
            self.decode_step_counters['lazy_marked'] += 1

    def _decode_merge_wanted(self):
        if (getattr(self, '_w2_entered', False) and self._split_ready
                and self.auto_arm.manual_owned and self.decode_merge == 'chunk'):
            return True  # W2's explicitly leased decode interval uses the ordinary merged cadence
        if self.decode_merge == 'always':
            return True
        if self.decode_merge not in ('chunk', 'off-small'):
            return False
        # The policy's native phase spans the chunks of one prefill, handoffs included.
        policy = getattr(self, 'auto_arm', None)
        if self.append_yield_phase() == 'handback':
            return False                         # a1-trunk: the yield's FULL window is FULL, as a prefill's tail is
        native = policy is not None and not policy.manual_owned and policy.phase == 'native'
        if native and self.decode_merge == 'off-small':
            # decode-merge probe: merged only while a piece of at least OFF_SMALL_MIN_ROWS rows is open.
            tx = getattr(self, 'tx', None)
            return tx is not None and tx.chunk_end - tx.chunk_start >= OFF_SMALL_MIN_ROWS
        return native

    def sync_decode_merge(self, scheduler):
        """L2: set before each schedule() from the arm's selection and the policy's phase."""
        if getattr(self, 'decode_liveness', None) is not None:
            # decode-merge probe (FLASH_S5_DECODE_LIVENESS=1): observe only, every step, every selection.
            try:
                self.decode_liveness.check(scheduler, self.decode_merge)
            except Exception:  # noqa: BLE001 - an observer never raises into the step
                self.decode_liveness.counters['observer_errors'] = self.decode_liveness.counters.get('observer_errors', 0) + 1
        if getattr(self, '_w2_entered', False):
            # Queued work cannot force a speculative handback. Existing stock-prefill
            # hold/return policy remains the sole owner of that ordinary return.
            if self._split_ready and not scheduler.has_requests() and not self._w2_pending:
                self._w2_switch(False, 'idle-closeout')  # idle closeout of our explicit witness lease
            self._w2_entered = self._split_ready
        wanted = self._decode_merge_wanted()
        counters = self.decode_step_counters
        if wanted is not self._merge_active:
            self._merge_active = wanted
            counters['merge_on' if wanted else 'merge_off'] += 1
        if wanted:
            counters['merge_steps'] += 1
        if wanted or getattr(scheduler, 'flash_s5_decode_merge', False):
            scheduler.flash_s5_decode_merge = wanted

    # -- inwait (FLASH_S5_INWAIT) ---------------------------------------------------
    @staticmethod
    def _wait_kind(kind, command):
        return kind if kind != 'segment' or command is None else command.kind.value

    def _note_wait(self, field, key):
        row = self.inwait_counters[field]
        row[key] = row.get(key, 0) + 1

    def _pace_wait_poll(self):
        last = self._inwait_poll_ns[self._scoped_stage]
        if last is not None and time.monotonic_ns() - last < INWAIT_POLL_GAP_NS:
            self.inwait_counters['polls_paced'] += 1
            raise _PollPaced('in-wait poll gap')

    def _check_headroom(self, real, envelope):
        try:
            super()._check_headroom(real, envelope)
        except Backpressure:
            if self.inwait_installed:
                method = envelope[0]
                self.inwait_refused[method] = self.inwait_refused.get(method, 0) + 1
                self._inwait_refused_chunk[method] = self._inwait_refused_chunk.get(method, 0) + 1
            raise

    def _progress_direct(self, kind, envelope, progress):
        """stage1-handoff's L2: stage 1's open and non-terminal local release, on a live chunk with no stop."""
        if (self.inwait and kind in ('open', 'release') and self._scoped_stage == 1 and self._scoped_frame is not None
                and self.stop_kind is None and progress.burst() and envelope[0] in PROGRESS_DIRECT_INWAIT_METHODS
                and not self.admission.terminal):
            self.inwait_counters['direct_opens' if kind == 'open' else 'direct_releases'] += 1
            return True
        return super()._progress_direct(kind, envelope, progress)

    def _send_release(self):
        """A send the ring refused is not an attempt: wait and tick together would burn the bound on a busy ring."""
        if not self.inwait:
            return super()._send_release()
        try:
            return super()._send_release()
        except Backpressure:
            self._release_attempts -= 1
            self.inwait_counters['refused_releases'] += 1
            raise

    def _stage_wait_ok(self, frame, stage):
        if not self.inwait:
            return super()._stage_wait_ok(frame, stage)
        inflight = tuple(kind for sequence, kind in self._inflight.items() if self._route_stage(sequence) == stage)
        if inflight:
            return len(inflight) == 1 and inflight[0] in INWAIT_APPLY_KINDS
        if not self._frame_ready(frame, stage):
            return False
        phase = frame.stage[stage]['phase']
        if phase == 'opened':
            return False
        if phase == 'released':
            chunk = frame.chunk
            return (stage == 0 and chunk['_receipt_inflight'] is None
                    and bool(set(chunk['_receipts']) - set(chunk['_receipt_acked'])))
        return True

    def _drain_observed(self):
        if not (self.inwait and self._in_wait and self._frames):
            return super()._drain_observed()
        # Only a route, control, stop or stage-less reply stays on the tick.
        held = {sequence: kind for sequence, kind in self._inflight.items()
                if sequence not in self._seq_route or kind not in INWAIT_APPLY_KINDS}
        for sequence in held:
            del self._inflight[sequence]
        try:
            return NativeSegmentDriver._drain_observed(self)
        finally:
            self._inflight.update(held)

    def _wait_stage(self, frame, stage):
        """This tick's stage step, in the wait; (commands that were not polls, True when it only wants a poll)."""
        before = set(self._inflight)
        wants_poll = False
        try:
            wants_poll = self._drive_stage(frame, stage)
        except _PollPaced:
            pass
        return sum(kind != 'poll' for sequence, kind in self._inflight.items() if sequence not in before), wants_poll

    def progress_in_wait(self):
        """_drive without _maybe_commit and _begin_successor, under the permit.  Polls are not counted as sends."""
        if self._b2_abort_pair is not None:
            return None
        if not (self.inwait and self._frames):
            return super().progress_in_wait()
        if not self._wait_permit() or not self.progress.wait_allowed():
            return None
        self._in_wait = True
        self._progress_origin = 'wait'
        sent = 0
        try:
            self._drain()
            if not self._wait_permit(nested=True) or not self.progress.wait_allowed():
                return 0
            polls = []
            for frame in tuple(self._frames):
                if self.defer_bind:
                    self._deferred_bind_due(frame)
                for stage in (0, 1):
                    if (frame.dead or not self._stage_wait_ok(frame, stage)
                            or any(self._route_stage(sequence) == stage for sequence in self._inflight)):
                        continue
                    count, wants_poll = self._wait_stage(frame, stage)
                    sent += count
                    if wants_poll:
                        polls.append((frame, stage))
            for frame, stage in polls:
                if any(self._route_stage(sequence) == stage for sequence in self._inflight):
                    continue
                try:
                    with self._scope(frame, stage):
                        self._submit('poll', ('flash_s5_poll', (PollRequest(self.tx, self.admission.state_epoch,
                                                                            self.poll_budget),), {}, None), self.ranks)
                except _PollPaced:
                    pass
            return sent
        except Backpressure:
            # The ring refused: keep draining, the wait retries in 1 ms (the frozen path ends the wait here).
            self.inwait_counters['refused_in_wait'] += 1
            return sent
        except E3Pending:
            raise
        except BaseException:
            self.error = 'native driver failed; ownership retained'
            raise
        finally:
            self._in_wait = False
            self._progress_origin = 'tick'

    # -- overlap observation (FLASH_S5_STAGE_OVERLAP_OBSERVE) ---------------------
    def _apply(self, kind, values, sequence=None):
        if self.inwait and self._in_wait:
            route = self._seq_route.get(sequence)
            command = None if route is None else route[0].stage[route[1]]['_command']
            self._note_wait('wait_applied', self._wait_kind(kind, command))
        observer = self.overlap_observer
        if observer is None:
            return super()._apply(kind, values, sequence)
        observer.begin_apply(sequence)
        try:
            return super()._apply(kind, values, sequence)
        finally:
            observer.end_apply()

    def _ingest_report(self, report):
        observer = self.overlap_observer
        frame = self._scoped_frame
        if frame is None:
            return super()._ingest_report(report)
        before = tuple(self._consumer_proofs) if observer is not None else ()
        super()._ingest_report(report)
        if observer is not None:
            observer.note_report(frame, report, self._accepted_descriptors, before, tuple(self._consumer_proofs))
        if self.controller.b2_terminal and report.worker_rank in self.stage_ranks[0] and not report.failed:
            proven = frame.stats.setdefault('b2_work_proven', {})
            if report.worker_rank not in proven:
                for seq in report.completed_op_seqs:
                    descriptor = self._accepted_descriptors.get((report.worker_rank, seq))
                    if descriptor is not None and descriptor.kind == SegmentKind.LAYER:
                        proven[report.worker_rank] = time.monotonic_ns()
                        break

    # -- open -----------------------------------------------------------------
    def _apply_stage_open(self, values):
        frame, stage = self._scoped_frame, self._scoped_stage
        expected = getattr(frame, 'expected_lanes', None)
        super()._apply_stage_open(values)
        if expected is None:
            return
        if stage == 1:
            self.overlap_counters['lane_checks'] += 1
            if any(self.lanes[rank] != expected[rank] for rank in self.stage_ranks[1]):
                raise DriverError('stage 1 opened another lane than the successor was bound to')
        elif frame.opened == {0}:
            self._early_open(frame)

    def _early_open(self, frame):
        """Stage 0 opened n+1 before stage 1: plan, owners and binding on the expected lanes."""
        lanes = dict(self.lanes)
        lanes.update(frame.expected_lanes)
        plans = {0: [], 1: []}
        for entry in self._build_plan():
            plans[entry['stage']].append(entry)
        self.controller.note_source_owners(self.tx, lanes, self.layer_count)
        self.lanes.update(frame.expected_lanes)
        self._bindings = {}
        self._bind_index = 0
        self._pending_binding = None
        self.plan, self.index, self.phase = plans[0], 0, 'bind'
        if self.defer_bind:
            # n+1's own compute needs no PP binding; the bind waits in front of its PP_SEND.
            self.phase = 'segments'
            frame.deferred_bind = True
            self.defer_counters['deferred_opens'] += 1
        other = frame.stage[1]
        other['plan'], other['index'] = plans[1], 0
        frame.early = True
        self.overlap_counters['early_opens'] += 1
        if self.overlap_observer is not None:
            frame.stats['obs_early'] = True
            frame.stats['obs_deferred'] = bool(getattr(frame, 'deferred_bind', False))
        self._record('chunk_open_stage0', transaction=self.tx.txn_seq,
                     chunk_start=self.tx.chunk_start, chunk_end=self.tx.chunk_end,
                     state_epoch=frame.open_state_epoch,
                     expected_lanes=[[rank, lane.storage_epoch, lane.context_id]
                                     for rank, lane in sorted(frame.expected_lanes.items())])

    # -- deferred PP binding (FLASH_S5_STAGE_OVERLAP_DEFER_BIND) -----------------
    def _deferred_send_next(self, cursor, chunk):
        """Stage 0's next command is the PP_SEND and this frame's senders are not all bound."""
        return (cursor['_retry'] is None and cursor['index'] < len(cursor['plan'])
                and cursor['plan'][cursor['index']]['kind'] is SegmentKind.PP_SEND
                and len(chunk['_bindings']) < len(self.stage_ranks[0]))

    def _segment_gate(self, frame, stage):
        """A deferred frame's PP_SEND never leaves before its own binding (tick or in-wait)."""
        if (stage == 0 and getattr(frame, 'deferred_bind', False)
                and self._deferred_send_next(self.__dict__, self.__dict__)):
            return True
        return super()._segment_gate(frame, stage)

    def _deferred_bind_due(self, frame):
        """Move a deferred frame's stage 0 into ``bind`` once its PP_SEND is next.

        From there the frozen bind path runs unchanged: ``_frame_ready`` holds it until n's
        receipts are all acked (n's retained send retired under n's own binding), then
        ``_next_binding`` binds n+1's receiver lanes and ``_apply_bind`` returns to segments.
        """
        if frame.dead or not getattr(frame, 'deferred_bind', False) or self._scoped_frame is not None:
            return False
        cursor = frame.stage[0]
        if cursor['phase'] != 'segments' or not self._deferred_send_next(cursor, frame.chunk):
            return False
        if any(route == (frame, 0) for route in self._seq_route.values()):
            return False
        cursor['phase'] = 'bind'
        self.defer_counters['deferred_binds'] += 1
        return True

    def _chunk_opened(self, frame):
        if not getattr(frame, 'early', False):
            return super()._chunk_opened(frame)
        # Plan, owners and binding were set at stage 0's open; stage 1 joins.  The
        # retained-row move is C0's, word for word.
        ranks = self._all_ranks
        if self._retained is not None:
            row = self._retained
            if (not row['transaction'].same_request(self.tx)
                    or row['transaction'] == self.tx):
                raise DriverError('open does not continue the retained request row')
            self._record('request_row_continued', transaction=self.tx.txn_seq,
                         previous_transaction=row['transaction'].txn_seq,
                         request_generation=self.tx.request_generation,
                         state_epoch=self.admission.state_epoch,
                         previous_state_epoch=row['state_epoch'],
                         chunk_start=self.tx.chunk_start, chunk_end=self.tx.chunk_end,
                         ranks=list(ranks))
            self._retained = None
            self._retained_cancel_request = None
            self._retained_cancel_acks = {}
        self._stage_fields(frame, 1)['phase'] = 'segments'
        self._record('chunk_open', transaction=self.tx.txn_seq, request=self.tx.request_uid,
                     request_generation=self.tx.request_generation,
                     chunk_start=self.tx.chunk_start, chunk_end=self.tx.chunk_end,
                     state_epoch=frame.open_state_epoch,
                     committed_end=self.admission.committed_end,
                     prompt_end=self.admission.prompt_end,
                     remaining_tokens=self.admission.remaining_tokens,
                     terminal=self.admission.terminal,
                     native_end=getattr(self.admission, 'native_end', self.admission.prompt_end - 1),
                     stages=[self.stage_of[rank] for rank in sorted(self.lanes)],
                     lane_storage_epochs=[self.lanes[rank].storage_epoch
                                          for rank in sorted(self.lanes)])

    # -- commit ---------------------------------------------------------------
    def _maybe_commit(self):
        oldest = self._frames[0] if self._frames else None
        super()._maybe_commit()
        drain = getattr(self, '_b2_drain_return', None)
        if drain is not None and oldest is not None and oldest.dead and oldest.chunk['tx'] == drain:
            if self._frames or self.controller.active:
                raise DriverError('deferred FULL found an unrelated owner')
            self._b2_drain_return = None
            self._return_pending = 'handback'
            if self._retained is not None:
                if self._retained['transaction'] != drain:
                    raise DriverError('deferred FULL retained a different request')
                # A nonterminal B already committed and requeued. Close its retained row on the normal all-rank path.
                self.stop_kind = 'pause'
        if oldest is None or not oldest.dead or not self._frames:
            return
        successor = self._frames[0]
        self.overlap_counters['overlapped_commits'] += 1
        # C0 resets these at a chunk's begin; a successor began before this commit.
        self._both_ns = 0
        self._headroom_chunk = 0
        if self._retained is not None and successor.opened == {0, 1}:
            # Both stages already moved the row into n+1 before n committed.
            row = self._retained
            if (not row['transaction'].same_request(successor.chunk['tx'])
                    or row['transaction'] == successor.chunk['tx']):
                raise DriverError('a successor does not continue the committed row')
            self._record('request_row_continued', transaction=successor.chunk['tx'].txn_seq,
                         previous_transaction=row['transaction'].txn_seq,
                         request_generation=successor.chunk['tx'].request_generation,
                         state_epoch=successor.chunk['admission'].state_epoch,
                         previous_state_epoch=row['state_epoch'],
                         chunk_start=successor.chunk['tx'].chunk_start,
                         chunk_end=successor.chunk['tx'].chunk_end,
                         ranks=list(self._all_ranks), moved_before_commit=True)
            self._retained = None
            self._retained_cancel_request = None
            self._retained_cancel_acks = {}

    def _apply_release(self, values):
        if self.controller.b2_terminal and self._scoped_frame is not None and self.stop_kind is None:
            # Capture the actual accepted worker/PP identities before commit resets the frame.
            # Timestamps and the gated source rows are emitted together only after G2 commit.
            record = self.controller._parked_for(self.tx)
            self._scoped_frame.stats['b2_decision'] = getattr(record, 'b2_decision',
                'outside-window' if self._yield is None else 'precommit-boundary-not-observed')
            self._scoped_frame.stats['b2_owner'] = dict(
                state=self.admission.state_epoch, route=self.route_generation, split=self._split_ready,
                rows=[[a.worker_rank, a.transaction == self.tx, a.state_epoch, a.released, a.request_closed]
                      for a in values],
                binds=[[rank, a.transaction == self.tx, a.sender_rank, a.receiver_lane.worker_rank,
                        a.receiver_lane == self.lanes.get(a.receiver_lane.worker_rank), a.bound,
                        a.route_generation] for rank, a in self._bindings.items()],
                pp_acked=sorted(self._receipt_acked),
                reports=[[rank, r.transaction == self.tx, r.failed_code] for rank, r in self.reports.items()])
        return super()._apply_release(values)

    def _stage_line(self, transaction, stats, both_ns):
        super()._stage_line(transaction, stats, both_ns)
        if self.controller.b2_terminal:
            # Raw timestamps, no timing inference from a frame open or a queued PP command.
            _progress_logger().info('flash-s5 b2-terminal %s', json.dumps(dict(
                engine_epoch=transaction.engine_epoch, txn=transaction.txn_seq,
                generation=transaction.request_generation, start=transaction.chunk_start, end=transaction.chunk_end,
                pp0_work_proven_ns=stats.get('b2_work_proven', {}),
                pp1_finalize_submit_ns=stats.get('b2_finalize_submit', {}),
                frame_begin_depth=stats.get('b2_begin_depth'), terminal_offer=stats.get('b2_decision'),
                owner=stats.get('b2_owner')), separators=(',', ':')))
        refused, self._inwait_refused_chunk = self._inwait_refused_chunk, {}
        if refused and self.progress is not None:
            # Between commits, so it may name the older chunk for a successor's refusal.  A read: a retried receipt shows here.
            try:
                _progress_logger().info('flash-s5 inwait txn=%d selected=%d refused=%s', transaction.txn_seq, int(self.inwait),
                                        json.dumps(refused, sort_keys=True))
            except Exception:
                logging.getLogger(__name__).debug('inwait line failed', exc_info=True)
        observer = self.overlap_observer
        if observer is not None:
            info = dict(successor_of=stats.get('obs_successor_of'), early=stats.get('obs_early'),
                        deferred_bind=stats.get('obs_deferred'), stage_ranks=[list(self.stage_ranks[0]),
                                                                             list(self.stage_ranks[1])])
            if self.controller.b2_terminal:
                info.update(engine_epoch=transaction.engine_epoch, generation=transaction.request_generation)
            try:
                logger = _progress_logger()
                for line in observer.lines(transaction, stats, info):
                    logger.info('%s', line)
            except Exception:
                logging.getLogger(__name__).debug('overlap observation line failed', exc_info=True)
        if self.progress is None or not self.overlap_selected:
            return   # a local or serial arm logs exactly C0's lines
        try:
            _progress_logger().info('flash-s5 stage-overlap txn=%d seqs=%s successor=%s',
                                    transaction.txn_seq, _ranges(stats.get('seqs', ())),
                                    'none' if not self._frames else self._frames[0].chunk['tx'].txn_seq)
        except Exception:
            logging.getLogger(__name__).debug('overlap line failed', exc_info=True)

    def _reset(self):
        frame = self._scoped_frame
        rest = [item for item in self._frames if item is not frame and not item.dead]
        progress = self.progress
        carry = None
        if rest and progress is not None and progress.recording:
            carry = dict(progress.native)
        stop = (self.stop_kind, self._stop_rounds, self._stop_ticks)
        super()._reset()
        if not rest:
            return
        self.stop_kind, self._stop_rounds, self._stop_ticks = stop
        if carry is not None and progress is not None and self._progress_owned():
            # One engine progress line per commit: the remaining chunk starts the next line,
            # keeping the rows of its commands still in flight.
            nxt = rest[0].chunk['tx']
            progress.begin(dict(txn=nxt.txn_seq, request_generation=nxt.request_generation,
                                chunk_start=nxt.chunk_start, chunk_end=nxt.chunk_end,
                                decode_live=self._progress_decode_live()))
            progress.native.update(carry)

    # -- stop -----------------------------------------------------------------
    def _drive_stop(self):
        self._b2_drain_return = None
        self._b2_abort_pair = None
        controller = self.controller
        successor = controller.successor
        if (successor is not None and self._frames
                and not any(frame.chunk['tx'] == successor.transaction for frame in self._frames)):
            # Admitted, never begun: nothing was sent for it.
            controller.cancel(successor.transaction, never_submitted=True)
            self.overlap_counters['unbegun_successor_cancels'] += 1
            self._record('successor_cancel', transaction=successor.transaction.txn_seq,
                         never_begun=True, reason=self.stop_kind)
            return
        super()._drive_stop()

    def _stop_frame(self, frame):
        """Newest first.  One cancel per rank, for the chunk that rank holds.

        Per stage s, with frames [n, n+1]:
        * s still on n, or released n without opening n+1: n's cancel closes the row
          there (the worker's open or retained row); n+1 never reached s.
        * s opened n+1: n+1's cancel closes the row there; n's row on s had moved
          into n+1, so n's closed row on s is its local release bound to that cancel.
        n+1 retires first; n never commits during a stop.
        """
        # Every frame: finish a half-accepted command before any cancel (finding 2 on the
        # frozen trunk; the serial path, with no frame, keeps the frozen stop).
        if self._stop_obligations(frame) or self._stop_partial_segment(frame):
            return
        older = getattr(frame, 'successor_of', None)
        if older is None or older.dead:
            return super()._stop_frame(frame)
        closed = self._frame_closed_rows(frame)
        opened_ranks = {rank for stage in frame.opened for rank in self.stage_ranks[stage]}
        if opened_ranks <= set(closed):
            self._retire_successor(frame, closed, opened_ranks)
            return
        request = CancelRequest(frame.chunk['tx'], frame.chunk['admission'].state_epoch, self.stop_kind)
        self._stop_round()
        for stage in sorted(frame.opened):
            with self._scope(frame, stage):
                if set(self.ranks) <= set(closed) or self._inflight:
                    continue
                self._cancel_targets = frozenset(self.ranks)
                self._submit('cancel', ('flash_s5_cancel', (request,), {}, None), self.ranks)

    def _stop_partial_segment(self, frame):
        """Finish a frame's command one TP peer accepted and the other answered pending.

        The exact retained command (same transaction, op_seq, descriptor) is replayed to the
        stage's targets under the stop-round bound, as the frozen path does for tail and PP
        obligations, so both peers hold it before the cancel; never a new command.
        """
        for stage in sorted(frame.opened):
            with self._scope(frame, stage):
                command = self._retry
                if command is None:
                    continue
                # op_seq repeats across stages and accepted_tickets is the chunk's (both stages'):
                # only this command's own targets count (as the trunk fix, alpha-trunk-stopfix 5c7dbb5).
                targets = set(self._targets)
                accepted = {rank for rank, op_seq in self.accepted_tickets
                            if op_seq == command.op_seq and rank in targets}
                if not accepted or targets <= accepted:
                    continue
                if command.transaction != self.tx:
                    raise DriverError('stop found a foreign partially accepted command')
                self._stop_round()
                self._send_segment(command, self._targets)
                self.overlap_counters['partial_replays'] += 1
                return True
        return False

    def _frame_closed_rows(self, frame):
        with self._scope(frame):
            return self._closed_rows()

    def _retire_successor(self, frame, closed, opened_ranks):
        older = frame.successor_of
        foreign = self.controller._foreign_successor()
        if foreign:
            # Before retiring B, require A's own typed terminal closure on each advanced rank.
            for stage in {self.stage_of[rank] for rank in opened_ranks}:
                self._b2_predecessor_closed(older, stage)
        with self._scope(frame):
            unopened = frozenset(self._all_ranks) - opened_ranks
            accepted = {rank for rank, _ in self.accepted_tickets}
            if accepted & unopened:
                raise DriverError('an unopened rank has accepted operations')
            rows = {}
            for rank in sorted(opened_ranks):
                ack = closed[rank]
                report = getattr(ack, 'report', None) or self.reports.get(rank)
                if report is None or report.pending_op_seqs or report.failed \
                        or report.completed_sequence != ack.completed_sequence:
                    raise DriverError('successor cancellation is not a clean terminal row')
                rows[rank] = ack if type(ack) is ReleaseAck else ack.release_ack(report.completed_sequence)
            if self.bound_ticket is None:
                if self.accepted_tickets:
                    raise DriverError('accepted operations exist without a bound producer')
                self.controller.cancel(self.tx, never_submitted=True)
                path = 'never-submitted'
            elif not unopened:
                for rank in self._all_ranks:
                    self.controller.note_worker_release(rows[rank])
                self.controller.cancel(self.tx, proof=self._producer_proof())
                path = 'all-ranks'
            else:
                self.controller.retire_successor(self.tx, proof=self._producer_proof(),
                                                 releases=rows, unopened=unopened)
                path = 'partial'
            transaction = self.tx
            for rank in opened_ranks:
                if self.stage_of[rank] not in older.released:
                    raise DriverError('a stage opened the successor before releasing the older chunk')
                # This rank's row of n had moved into n+1 and closed with it.
                if not foreign:
                    older.closed_by_successor[rank] = rows[rank]
            # No closure memory here: that record is the all-rank close of the older chunk.
            self._record('cancel', transaction=transaction.txn_seq, never_submitted=path == 'never-submitted',
                         closed_ranks=sorted(opened_ranks), unopened_ranks=sorted(unopened),
                         successor=True, path=path, reason=self.stop_kind)
            self.overlap_counters['successor_retires'] += 1
            self._reset()

    def _closed_rows(self):
        rows = super()._closed_rows()
        # The older frame carries the rows its retired successor closed.
        moved = getattr(self._scoped_frame, 'closed_by_successor', None) or {}
        for rank, successor_row in moved.items():
            if rank in rows:
                continue
            local = self._release_acks.get(rank)
            if local is None or not local.released or local.request_closed:
                raise DriverError('a row closed by the successor lacks the local release')
            rows[rank] = replace(local, request_closed=True)
            self.overlap_counters['closed_by_successor'] += 1
        return rows

    # -- per-arm selection ------------------------------------------------------
    def _stage_control(self, command):
        """C0's control with one more field, ``overlap``.

        Overlap needs local: ``overlap=True`` with ``local`` not True is refused before anything
        is applied, and selecting serial selects no overlap.  Without the field, a local
        selection keeps the current overlap choice.
        """
        if type(command) is not dict:
            return super()._stage_control(command)
        overlap = command.get('overlap', None)
        if 'overlap' in command:
            if type(overlap) is not bool:
                raise DriverError('native-stage-overlap-invalid')
            if overlap and command.get('local') is not True:
                raise DriverError('native-stage-overlap-needs-local')
        # alpha-next-c1: ``defer_bind`` (installed only) is checked before anything is applied; it needs overlap in the
        # same command, and C0's paused idle FULL rule (super()) refuses it mid-chunk like the other fields.
        defer = command.get('defer_bind', None)
        if 'defer_bind' in command:
            if type(defer) is not bool:
                raise DriverError('native-stage-overlap-defer-bind-invalid')
            if not self.defer_bind_installed:
                raise DriverError('native-stage-overlap-defer-bind-not-installed')
            if defer and overlap is not True:
                raise DriverError('native-stage-overlap-defer-bind-needs-overlap')
        # stage1-step: each field needs its own switch at startup, and overlap with the deferred bind when it selects
        # anything.  Checked before anything is applied.
        lazy = command.get('lazy_recv', None)
        merge = command.get('decode_merge', None)
        if 'lazy_recv' in command:
            if not self.lazy_recv_installed:
                raise DriverError('native-stage-lazy-recv-not-installed')
            if type(lazy) is not bool:
                raise DriverError('native-stage-lazy-recv-invalid')
            if lazy and (overlap is not True or defer is not True):
                raise DriverError('native-stage-lazy-recv-needs-defer-bind')
        if 'decode_merge' in command:
            if not self.decode_merge_installed:
                raise DriverError('native-stage-decode-merge-not-installed')
            if type(merge) is not str or merge not in DECODE_MERGE_MODES:
                raise DriverError('native-stage-decode-merge-invalid')
            if merge != 'off' and (overlap is not True or defer is not True):
                raise DriverError('native-stage-decode-merge-needs-defer-bind')
        inwait = command.get('inwait', None)
        if 'inwait' in command:
            if not self.inwait_installed:
                raise DriverError('native-stage-inwait-not-installed')
            if type(inwait) is not bool:
                raise DriverError('native-stage-inwait-invalid')
            if inwait and (overlap is not True or defer is not True):
                raise DriverError('native-stage-inwait-needs-defer-bind')
        early = command.get('early_successor', None)
        if 'early_successor' in command:
            if not self.inwait_installed:
                raise DriverError('native-stage-inwait-not-installed')
            if type(early) is not bool:
                raise DriverError('native-stage-early-successor-invalid')
            if early and inwait is not True:
                raise DriverError('native-stage-early-successor-needs-inwait')
        exact = command.get('exact_successor', None)
        if 'exact_successor' in command:
            if not self.inwait_installed:
                raise DriverError('native-stage-inwait-not-installed')
            if type(exact) is not bool:
                raise DriverError('native-stage-exact-successor-invalid')
            if exact and inwait is not True:
                raise DriverError('native-stage-exact-successor-needs-inwait')
        nosync = command.get('ahead_nosync', None)
        if 'ahead_nosync' in command:
            # parity-ahead: per arm, in the same pause; it changes how the worker stages the successor, so prepare-ahead first.
            if getattr(self, 'ahead_nosync_installed', False) is not True:
                raise DriverError('native-stage-ahead-nosync-not-installed')
            if type(nosync) is not bool:
                raise DriverError('native-stage-ahead-nosync-invalid')
            if nosync and getattr(self, 'prepare_ahead', False) is not True:
                raise DriverError('native-stage-ahead-nosync-needs-prepare-ahead')
        terminal = command.get('terminal_successor', None)
        if 'terminal_successor' in command:
            # parity-2 A: per arm, in the same pause; it replaces the exact plan's terminal refusal, so it needs that plan.
            if not self.inwait_installed:
                raise DriverError('native-stage-inwait-not-installed')
            if type(terminal) is not bool:
                raise DriverError('native-stage-terminal-successor-invalid')
            if terminal and exact is not True:
                raise DriverError('native-stage-terminal-successor-needs-exact')
        o3_split = command.get('o3_split', False)
        if 'o3_split' in command:
            # lane-o3: per arm, in the same pause; installed by FLASH_S5_O3=1 for the whole run. A command without it turns it off.
            if os.environ.get('FLASH_S5_O3', '0') != '1':
                raise DriverError('native-stage-o3-not-installed')
            if type(o3_split) is not bool:
                raise DriverError('native-stage-o3-split-invalid')
        k2_settle = command.get('k2_settle', False)
        if 'k2_settle' in command:
            # lane-o3-fix (c): per arm, in the same pause; a bool. A command without it turns it off (today's K2).
            if not self.inwait_installed:
                raise DriverError('native-stage-inwait-not-installed')
            if type(k2_settle) is not bool:
                raise DriverError('native-stage-k2-settle-invalid')
        if 'chunk_bound' in command:
            # decode-phase dp6: per arm, in the same pause. None is today's plan.
            if not self.inwait_installed:
                raise DriverError('native-stage-inwait-not-installed')
            bound = command['chunk_bound']
            if bound is not None and not (type(bound) in (list, tuple) and len(bound) == 2 and all(type(v) is int for v in bound)
                                          and bound[0] >= 0 and 1024 <= bound[1] <= self.controller.chunk_tokens):
                raise DriverError('native-stage-chunk-bound-invalid')
        if 'native_hold' in command:
            # decode-phase hold: per arm, in the same pause, seconds; 0 is today's behaviour.
            if not self.inwait_installed:
                raise DriverError('native-stage-inwait-not-installed')
            hold = command['native_hold']
            if type(hold) is not int or not 0 <= hold <= 600:
                raise DriverError('native-stage-native-hold-invalid')
        if 'native_residue' in command:
            # coverage-residue: per arm, in the same pause, 0 or 1; it acts only with the hold (native_auto_arm._residue).
            if not self.inwait_installed:
                raise DriverError('native-stage-inwait-not-installed')
            if command['native_residue'] not in (0, 1) or type(command['native_residue']) is not int:
                raise DriverError('native-stage-native-residue-invalid')
        reply = super()._stage_control({k: v for k, v in command.items()
                                        if k not in ('overlap', 'defer_bind', 'lazy_recv', 'decode_merge', 'inwait', 'early_successor', 'exact_successor', 'chunk_bound',
                                                     'native_hold', 'native_residue', 'terminal_successor', 'o3_split', 'ahead_nosync', 'k2_settle')})
        previous = self.overlap_selected
        if not reply['local']:
            overlap = False
        elif overlap is None:
            overlap = previous
        self.overlap_selected = overlap
        reply.update(overlap=overlap, previous_overlap=previous)
        if self.defer_bind_installed:
            previous_defer = self.defer_bind
            if not overlap:
                defer = False
            elif defer is None:
                defer = previous_defer
            self.defer_bind = defer
            reply.update(defer_bind=defer, previous_defer_bind=previous_defer)
        if self.lazy_recv_installed:
            previous_lazy = self.lazy_recv
            if not overlap or not self.defer_bind:
                lazy = False
            elif lazy is None:
                lazy = previous_lazy
            self.lazy_recv = lazy
            reply.update(lazy_recv=lazy, previous_lazy_recv=previous_lazy)
        if self.decode_merge_installed:
            previous_merge = self.decode_merge
            if not overlap or not self.defer_bind:
                merge = 'off'
            elif merge is None:
                merge = previous_merge
            self.decode_merge = merge
            reply.update(decode_merge=merge, previous_decode_merge=previous_merge)
        if self.inwait_installed:
            previous_inwait = self.inwait
            if not overlap or not self.defer_bind:
                inwait = False
            elif inwait is None:
                inwait = previous_inwait
            self.inwait = inwait
            self._inwait_poll_ns = {0: None, 1: None}
            reply.update(inwait=inwait, previous_inwait=previous_inwait)
            self.early_successor = bool(inwait and early)
            reply.update(early_successor=self.early_successor)
            self.exact_successor = bool(inwait and exact)
            reply.update(exact_successor=self.exact_successor)
            # parity-2 A: a command without the field turns it off, as the exact successor's.
            self.terminal_successor = bool(self.exact_successor and terminal)
            reply.update(terminal_successor=self.terminal_successor)
        if 'chunk_bound' in command:
            self.controller.chunk_bound = None if command['chunk_bound'] is None else tuple(command['chunk_bound'])
            reply.update(chunk_bound=command['chunk_bound'])
        if 'native_hold' in command:
            self.controller.native_hold_s = command['native_hold']
            reply.update(native_hold=command['native_hold'])
        if 'native_residue' in command:
            self.controller.native_residue = command['native_residue']
            reply.update(native_residue=command['native_residue'])
        self.controller.o3_selected = o3_split
        reply.update(o3_split=o3_split)
        self.controller.k2_settle = k2_settle
        reply.update(k2_settle=k2_settle)
        if getattr(self, 'ahead_nosync_installed', False) is True:
            # parity-ahead: a command without the field turns it off. (getattr: a driver built without __init__, as the bound
            # tests build one, is not installed.)
            previous_nosync = self.ahead_nosync
            self.ahead_nosync = nosync is True
            reply.update(ahead_nosync=self.ahead_nosync, previous_ahead_nosync=previous_nosync)
        return reply

    def stage_status(self):
        result = super().stage_status()
        if hasattr(self, '_w2_pending'):
            result['w2_decode'] = dict(epoch=self.engine_epoch, started=self._w2_seq,
                                       ended=self._w2_done, pending=len(self._w2_pending))
        if getattr(self.scheduler, '_w2r', None) is not None:
            probe = getattr(self.scheduler.kv_cache_manager.block_pool, '_p11w', None)
            if (probe is not None and probe.compressed is not None and not probe.compressed.pending
                    and self.scheduler.get_request_counts() == (0, 0)):
                probe.summary()
            result['w2_decode']['admission'] = self.scheduler._w2r.snapshot(self.scheduler)
        result['overlap'] = dict(selected=self.overlap_selected, counters=dict(self.overlap_counters),
                                 controller=dict(self.controller.overlap_counters),
                                 refusals=dict(self.controller.overlap_refusals))
        if self.defer_bind_installed:
            result['overlap']['defer_bind'] = dict(installed=True, selected=self.defer_bind,
                                                   counters=dict(self.defer_counters))
        if self.lazy_recv_installed or self.decode_merge_installed:
            result['overlap']['decode_step'] = dict(lazy_recv_installed=self.lazy_recv_installed, lazy_recv=self.lazy_recv,
                                                    decode_merge_installed=self.decode_merge_installed,
                                                    decode_merge=self.decode_merge,
                                                    counters=dict(self.decode_step_counters))
            if getattr(self, 'decode_liveness', None) is not None:
                # decode-merge probe: present only under FLASH_S5_DECODE_LIVENESS=1.
                result['overlap']['decode_step']['liveness'] = self.decode_liveness.status()
        if self.inwait_installed:
            counters = self.inwait_counters
            result['overlap']['inwait'] = dict(installed=True, selected=self.inwait, early_successor=self.early_successor,
                                               exact_successor=self.exact_successor,
                                               refused=dict(self.inwait_refused),
                                               counters=dict(counters, **getattr(self.controller, 'exact_counters', {}),
                                                             **getattr(self.controller, 'terminal_counters', {}), wait_applied=dict(counters['wait_applied']),
                                                             wait_sent=dict(counters['wait_sent'])))
            # parity-2 A: the terminal counters ride in the inwait counters (so arm records' stage_delta carries them) and
            # under their own key with the selection.
            result['overlap']['terminal_successor'] = dict(selected=self.terminal_successor,
                                                           counters=dict(getattr(self.controller, 'terminal_counters', {})))
        result['overlap']['o3'] = dict(installed=os.environ.get('FLASH_S5_O3', '0') == '1',
                                       selected=getattr(self.controller, 'o3_selected', False) is True)
        result['overlap']['k2_settle'] = dict(selected=getattr(self.controller, 'k2_settle', False) is True)
        if getattr(self, 'ahead_nosync_installed', False) is True:
            result['overlap']['ahead_nosync'] = dict(installed=True, selected=self.ahead_nosync,
                                                     counters=dict(self.ahead_nosync_counters))
        if self.overlap_observer is not None:
            result['overlap']['observe'] = dict(counters=dict(self.overlap_observer.counters))
        return result


def _ranges(values):
    """Sorted ints as 'a-b,c' runs; the grade attributes interleaved rows by sequence."""
    out, run = [], None
    for value in sorted(values):
        if run is not None and value == run[1] + 1:
            run[1] = value
            continue
        if run is not None:
            out.append(run)
        run = [value, value]
    if run is not None:
        out.append(run)
    return ','.join(str(a) if a == b else '%d-%d' % (a, b) for a, b in out) or '-'


__all__ = ['INWAIT_APPLY_KINDS', 'inwait_enabled', 'DECODE_MERGE_ENV', 'DECODE_MERGE_MODES', 'DECODE_LIVENESS_ENV', 'DecodeLiveness', 'decode_liveness_enabled', 'OFF_SMALL_MIN_ROWS', 'LAZY_RECV_ENV', 'decode_merge_enabled', 'lazy_recv_enabled', 'DEFER_BIND_ENV', 'OBSERVE_ENV', 'OBSERVE_LINE', 'OBSERVE_SCHEMA', 'OverlapObserver', 'OverlapSegmentDriver', 'REFUSALS', 'STAGE_OVERLAP_ENV', 'StagedAdmissionController',
           'overlap_refusal', 'provisional_fields', 'stage_overlap_defer_bind_enabled', 'stage_overlap_enabled',
           'stage_overlap_observe_enabled']
