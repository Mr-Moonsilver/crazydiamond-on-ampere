"""Bounded prefill-lane scheduler state machine (zero GPU dependencies).

Owns work identity (req_id + generation), chunked admission, yield/handback fairness
(bulk shortest-first, append yield, fast handback), and generation-fenced cancellation
so blocks are never freed while an in-flight chunk is still executing (V2 §3, §8.G).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

# Under "vllm." so WARNING lines inherit vLLM's configured handler in EngineCore.
logger = logging.getLogger(f"vllm.{__name__}")


class PrefillLaneDeadlineError(RuntimeError):
    """Raised when an in-flight prefill-lane chunk exceeds its completion deadline."""


class JobState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    CANCELLING = "cancelling"
    DONE = "done"
    FAILED = "failed"


@dataclass(frozen=True)
class PrefillLanePolicy:
    min_tokens: int = 4096
    chunk_tokens: int = 4096
    max_inflight_chunks: int = 1
    yield_max_new_tokens: int = 8192
    yield_handback_steps: int = 16
    fast_handback: bool = True
    bulk_shortest_first: bool = True
    max_append_yield_chunks: int = 4  # Bound consecutive short-append yields while a bulk job waits.
    block_align_tokens: int = 0  # When > 0 (e.g. Mamba/GDN block_size), chunks never cross a block boundary.
    fold_tail: bool = False  # Fold trailing <block_align_tokens tails onto the lane (leave 1 fg token, or 2 if r==1).
    chunk_deadline_s: float = 60.0  # Max wall seconds per in-flight chunk before loud lane failure.


@dataclass(frozen=True)
class ChunkDispatch:
    req_id: str
    generation: int
    start_token: int
    num_tokens: int
    block_ids: tuple[int, ...]
    is_final_chunk: bool
    token_ids: tuple[int, ...] = ()
    block_ids_by_group: tuple[tuple[int, ...], ...] = ()
    ple_prefix_tokens: tuple[int, ...] = ()


@dataclass
class PrefillJob:
    req_id: str
    generation: int
    prompt_len: int
    start_computed: int
    target_tokens: int  # Always prompt_len - 1 so vLLM runs the last token through sampling/XGrammar/MTP.
    block_ids: tuple[int, ...]
    prompt_token_ids: tuple[int, ...] = ()
    block_ids_by_group: tuple[tuple[int, ...], ...] = ()
    completed_tokens: int = 0
    dispatched_tokens: int = 0
    inflight_chunks: dict[int, list[Any]] = field(default_factory=dict)  # end_token -> [seen_ranks, failed, sent_ts]
    failed: bool = False
    state: JobState = JobState.QUEUED

    @property
    def inflight_end(self) -> int | None:
        return max(self.inflight_chunks) if self.inflight_chunks else None

    @property
    def remaining(self) -> int:
        return max(0, self.target_tokens - (self.start_computed + self.completed_tokens))

    @property
    def undispatched(self) -> int:
        return max(0, self.target_tokens - (self.start_computed + self.dispatched_tokens))

    @property
    def is_append_turn(self) -> bool:
        return self.start_computed > 0


class PrefillLaneScheduler:
    """Single-threaded scheduler-side state machine for the prefill lane."""

    def __init__(
        self,
        policy: PrefillLanePolicy,
        expected_workers: int = 1,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.policy = policy
        self._expected_workers = max(1, int(expected_workers))
        self._clock = clock or time.monotonic
        self._gen_counter = 0
        self._jobs: dict[str, PrefillJob] = {}
        self._finished_ready: set[str] = set()
        self._failed_ready: set[str] = set()
        self._deferred_free_ready: set[str] = set()
        self._steps_since_handback = 0
        self._active_owner: str | None = None
        self._consecutive_append_yields = 0

    def eligible_tokens(self, prompt_len: int, num_computed_tokens: int) -> int:
        """Return how many tokens the prefill lane will compute (leaving tail for vLLM)."""
        # Keep the last prompt token on the regular vLLM path so logits, sampling,
        # structured-output grammar, and MTP drafting run untouched; when Mamba/HMA
        # block alignment is active, stop at the last full block boundary so MambaManager
        # keeps a non-null checkpoint block and prefix caching reuses 100% of full blocks.
        target = prompt_len - 1
        align = self.policy.block_align_tokens
        if align > 0:
            u = (target // align) * align
            if self.policy.fold_tail:
                # Skip a 1-row tail chunk (legacy G2_MIN_SEGMENT=2): 1-row GDN/QSA can
                # classify as decode, so leave 2 foreground tokens when target - u == 1.
                if target - u == 1:
                    target = u
            else:
                target = u
        uncomputed = target - num_computed_tokens
        if uncomputed < self.policy.min_tokens:
            return 0
        return uncomputed

    def register(
        self,
        req_id: str,
        prompt_len: int,
        num_computed_tokens: int,
        num_lane_tokens: int,
        block_ids: tuple[int, ...],
        prompt_token_ids: tuple[int, ...] = (),
        block_ids_by_group: tuple[tuple[int, ...], ...] = (),
    ) -> PrefillJob:
        if req_id in self._jobs and self._jobs[req_id].state not in (JobState.DONE, JobState.FAILED):
            raise ValueError(f"prefill job already active for {req_id}")
        self._gen_counter += 1
        groups = block_ids_by_group or ((block_ids,) if block_ids else ())
        job = PrefillJob(
            req_id=req_id,
            generation=self._gen_counter,
            prompt_len=prompt_len,
            start_computed=num_computed_tokens,
            target_tokens=num_computed_tokens + num_lane_tokens,
            block_ids=block_ids,
            prompt_token_ids=prompt_token_ids,
            block_ids_by_group=groups,
        )
        self._jobs[req_id] = job
        return job

    def has_job(self, req_id: str) -> bool:
        return req_id in self._jobs

    def has_active_work(self) -> bool:
        return any(j.state in (JobState.QUEUED, JobState.RUNNING, JobState.CANCELLING) for j in self._jobs.values())

    def inflight_count(self) -> int:
        return sum(len(j.inflight_chunks) for j in self._jobs.values())

    def _pick_next_job(self) -> PrefillJob | None:
        ready = [
            j
            for j in self._jobs.values()
            if j.state in (JobState.QUEUED, JobState.RUNNING)
            and not j.failed
            and j.undispatched > 0
        ]
        if not ready:
            return None

        # Returning short append turns yield ahead of long fresh prompts (SB2 yield policy),
        # bounded by max_append_yield_chunks when a bulk job is waiting so fresh jobs never starve.
        short_appends = [
            j for j in ready if j.is_append_turn and j.undispatched <= self.policy.yield_max_new_tokens
        ]
        bulk_ready = [j for j in ready if j not in short_appends]
        cap = int(self.policy.max_append_yield_chunks)
        if short_appends and (not bulk_ready or cap <= 0 or self._consecutive_append_yields < cap):
            short_appends.sort(key=lambda j: (j.undispatched, j.generation))
            return short_appends[0]

        # Fast handback: keep serving current bulk owner until done or yield cadence triggers.
        owner = self._jobs.get(self._active_owner) if self._active_owner is not None else None
        if (
            owner is not None
            and owner in bulk_ready
            and (self.policy.fast_handback or self._steps_since_handback < self.policy.yield_handback_steps)
        ):
            return owner

        pool = bulk_ready or ready
        if self.policy.bulk_shortest_first:
            pool.sort(key=lambda j: (j.undispatched, j.generation))
        else:
            pool.sort(key=lambda j: j.generation)
        return pool[0]

    def plan_dispatches(self) -> list[ChunkDispatch]:
        """Select up to max_inflight_chunks bounded chunk dispatches for this step."""
        dispatches: list[ChunkDispatch] = []
        while self.inflight_count() < self.policy.max_inflight_chunks:
            job = self._pick_next_job()
            if job is None:
                break
            start = job.start_computed + job.dispatched_tokens
            n = min(self.policy.chunk_tokens, job.undispatched)
            align = self.policy.block_align_tokens
            if align > 0:
                to_boundary = align - (start % align)
                n = min(n, to_boundary)
            is_short_append = job.is_append_turn and job.undispatched <= self.policy.yield_max_new_tokens
            has_waiting_bulk = any(
                j is not job
                and j.state in (JobState.QUEUED, JobState.RUNNING)
                and not j.failed
                and j.undispatched > 0
                and not (j.is_append_turn and j.undispatched <= self.policy.yield_max_new_tokens)
                for j in self._jobs.values()
            )
            job.state = JobState.RUNNING
            job.dispatched_tokens += n
            job.inflight_chunks[start + n] = [set(), False, self._clock()]
            if is_short_append:
                if has_waiting_bulk:
                    self._consecutive_append_yields += 1
            else:
                self._active_owner = job.req_id
                self._steps_since_handback += 1
                self._consecutive_append_yields = 0
            tok_slice = job.prompt_token_ids[start : start + n] if job.prompt_token_ids else ()
            # Carry up to 16 tokens immediately before start_token for Qwen4 PLE n-gram context.
            ple_prefix = job.prompt_token_ids[max(0, start - 16) : start] if (job.prompt_token_ids and start > 0) else ()
            dispatches.append(
                ChunkDispatch(
                    req_id=job.req_id,
                    generation=job.generation,
                    start_token=start,
                    num_tokens=n,
                    block_ids=job.block_ids,
                    is_final_chunk=(start + n >= job.target_tokens),
                    token_ids=tok_slice,
                    block_ids_by_group=job.block_ids_by_group,
                    ple_prefix_tokens=ple_prefix,
                )
            )
        return dispatches

    def check_deadlines(self, now: float | None = None) -> str | None:
        """Return a fatal diagnostic string if any in-flight chunk exceeded chunk_deadline_s."""
        limit = float(self.policy.chunk_deadline_s)
        if limit <= 0:
            return None
        cur = self._clock() if now is None else now
        for job in self._jobs.values():
            for end_tok, slot in job.inflight_chunks.items():
                elapsed = cur - float(slot[2])
                if elapsed >= limit:
                    return (
                        f"prefill-lane chunk deadline exceeded ({elapsed:.1f}s >= {limit:.1f}s): "
                        f"req_id={job.req_id} gen={job.generation} end_token={end_tok} "
                        f"ranks={sorted(slot[0])}/{self._expected_workers}"
                    )
        return None

    def on_chunk_complete(
        self,
        req_id: str,
        generation: int,
        end_token: int,
        ok: bool = True,
        rank: int | None = None,
    ) -> None:
        """Apply a worker completion receipt, fenced by (generation, end_token, global_rank)."""
        job = self._jobs.get(req_id)
        if job is None or job.generation != generation:
            return  # Stale receipt from a retired/cancelled generation — ignore safely.
        slot = job.inflight_chunks.get(end_token)
        if slot is None:
            return  # Duplicate or out-of-window receipt for an already-retired chunk.
        if isinstance(rank, bool) or not isinstance(rank, int) or not (0 <= rank < self._expected_workers):
            logger.warning(
                "[FLASH_RECEIPT_INVALID_RANK] req_id=%s gen=%d end_token=%d rank=%r expected_workers=%d",
                req_id,
                generation,
                end_token,
                rank,
                self._expected_workers,
            )
            return
        seen_ranks: set[int] = slot[0]
        if rank in seen_ranks:
            logger.warning(
                "[FLASH_RECEIPT_DUP_RANK] req_id=%s gen=%d end_token=%d rank=%d",
                req_id,
                generation,
                end_token,
                rank,
            )
            return

        seen_ranks.add(rank)
        if not ok:
            slot[1] = True
            job.failed = True  # Immediately halt further dispatches while sibling chunks drain.
        # Always wait for all workers to finish the in-flight chunk before retiring it,
        # even on failure, so blocks are never released while sibling ranks still write.
        if len(seen_ranks) < self._expected_workers:
            return

        if slot[1]:
            job.failed = True
        job.inflight_chunks.pop(end_token, None)

        # Wait for all pipelined chunks of this job to drain before signalling cancel/fail/done.
        if job.inflight_chunks:
            if not job.failed and job.state != JobState.CANCELLING:
                job.completed_tokens = max(job.completed_tokens, end_token - job.start_computed)
            return

        if job.state == JobState.CANCELLING:
            job.state = JobState.FAILED
            self._deferred_free_ready.add(req_id)
            if self._active_owner == req_id:
                self._active_owner = None
            return

        if job.failed:
            job.state = JobState.FAILED
            self._failed_ready.add(req_id)
            if self._active_owner == req_id:
                self._active_owner = None
            return

        job.completed_tokens = max(job.completed_tokens, end_token - job.start_computed)
        if job.remaining == 0:
            job.state = JobState.DONE
            self._finished_ready.add(req_id)
            if self._active_owner == req_id:
                self._active_owner = None
                self._steps_since_handback = 0
        else:
            job.state = JobState.QUEUED

    def cancel(self, req_id: str) -> bool:
        """Cancel a request. Returns True if block freeing must wait for drain/receive completion."""
        job = self._jobs.get(req_id)
        if job is None:
            return False
        if job.inflight_chunks:
            job.state = JobState.CANCELLING
            return True  # Caller MUST defer freeing blocks until all in-flight chunks drain.
        was_queued = job.state == JobState.QUEUED
        job.state = JobState.FAILED
        self._jobs.pop(req_id, None)
        self._finished_ready.discard(req_id)
        self._deferred_free_ready.discard(req_id)
        self._failed_ready.discard(req_id)
        if self._active_owner == req_id:
            self._active_owner = None
        if was_queued:
            # Queued receive was registered in WAITING_FOR_REMOTE_KVS with zero in-flight writes:
            # queue a cancelled-receive release so the next scheduler update frees blocks & clears
            # upstream _aborted_kv_loads (even if this was the last request).
            self._deferred_free_ready.add(req_id)
            return True
        return False

    def take_failed(self) -> set[str]:
        """Return failed req_ids (never reported as valid KV) and clear them."""
        failed = set(self._failed_ready)
        self._failed_ready.clear()
        for rid in failed:
            job = self._jobs.get(rid)
            if job is not None and job.state == JobState.FAILED:
                self._jobs.pop(rid, None)
        return failed

    def take_finished(self) -> tuple[set[str], set[str]]:
        """Return (finished_recving_req_ids, deferred_free_done_req_ids) and clear them."""
        recving = set(self._finished_ready)
        freed = set(self._deferred_free_ready)
        self._finished_ready.clear()
        self._deferred_free_ready.clear()
        for rid in recving | freed:
            job = self._jobs.get(rid)
            if job is not None and job.state in (JobState.DONE, JobState.FAILED):
                self._jobs.pop(rid, None)
        return recving, freed

    def consume_deferred_free(self, req_id: str) -> None:
        self._deferred_free_ready.discard(req_id)
