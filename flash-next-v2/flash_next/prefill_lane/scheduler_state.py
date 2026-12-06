"""Bounded prefill-lane scheduler state machine (zero GPU dependencies).

Owns work identity (req_id + generation), chunked admission, yield/handback fairness
(bulk shortest-first, append yield, fast handback), and generation-fenced cancellation
so blocks are never freed while an in-flight chunk is still executing (V2 §3, §8.G).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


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
    inflight_end: int | None = None
    state: JobState = JobState.QUEUED

    @property
    def remaining(self) -> int:
        return max(0, self.target_tokens - (self.start_computed + self.completed_tokens))

    @property
    def is_append_turn(self) -> bool:
        return self.start_computed > 0


class PrefillLaneScheduler:
    """Single-threaded scheduler-side state machine for the prefill lane."""

    def __init__(self, policy: PrefillLanePolicy) -> None:
        self.policy = policy
        self._gen_counter = 0
        self._jobs: dict[str, PrefillJob] = {}
        self._finished_ready: set[str] = set()
        self._failed_ready: set[str] = set()
        self._deferred_free_ready: set[str] = set()
        self._steps_since_handback = 0
        self._active_owner: str | None = None

    def eligible_tokens(self, prompt_len: int, num_computed_tokens: int) -> int:
        """Return how many tokens the prefill lane will compute (leaving final token for vLLM)."""
        # Keep the last prompt token on the regular vLLM path so logits, sampling,
        # structured-output grammar, and MTP drafting run untouched.
        target = prompt_len - 1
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

    def has_active_work(self) -> bool:
        return any(j.state in (JobState.QUEUED, JobState.RUNNING, JobState.CANCELLING) for j in self._jobs.values())

    def inflight_count(self) -> int:
        return sum(1 for j in self._jobs.values() if j.inflight_end is not None)

    def _pick_next_job(self) -> PrefillJob | None:
        queued = [j for j in self._jobs.values() if j.state == JobState.QUEUED and j.remaining > 0]
        if not queued:
            return None

        # Returning short append turns yield ahead of long fresh prompts (SB2 yield policy).
        short_appends = [
            j for j in queued if j.is_append_turn and j.remaining <= self.policy.yield_max_new_tokens
        ]
        if short_appends:
            short_appends.sort(key=lambda j: (j.remaining, j.generation))
            return short_appends[0]

        # Fast handback: keep serving current owner until done or yield cadence triggers.
        if (
            self._active_owner in self._jobs
            and self._jobs[self._active_owner].state == JobState.QUEUED
            and (self.policy.fast_handback or self._steps_since_handback < self.policy.yield_handback_steps)
        ):
            return self._jobs[self._active_owner]

        if self.policy.bulk_shortest_first:
            queued.sort(key=lambda j: (j.remaining, j.generation))
        else:
            queued.sort(key=lambda j: j.generation)
        return queued[0]

    def plan_dispatches(self) -> list[ChunkDispatch]:
        """Select up to max_inflight_chunks bounded chunk dispatches for this step."""
        dispatches: list[ChunkDispatch] = []
        while self.inflight_count() + len(dispatches) < self.policy.max_inflight_chunks:
            job = self._pick_next_job()
            if job is None:
                break
            start = job.start_computed + job.completed_tokens
            n = min(self.policy.chunk_tokens, job.remaining)
            job.state = JobState.RUNNING
            job.inflight_end = start + n
            self._active_owner = job.req_id
            self._steps_since_handback += 1
            tok_slice = job.prompt_token_ids[start : start + n] if job.prompt_token_ids else ()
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
                )
            )
        return dispatches

    def on_chunk_complete(self, req_id: str, generation: int, end_token: int, ok: bool = True) -> None:
        """Apply a worker completion receipt, fenced by generation."""
        job = self._jobs.get(req_id)
        if job is None or job.generation != generation:
            return  # Stale receipt from a retired/cancelled generation — ignore safely.
        job.inflight_end = None

        if job.state == JobState.CANCELLING:
            job.state = JobState.FAILED
            self._deferred_free_ready.add(req_id)
            if self._active_owner == req_id:
                self._active_owner = None
            return

        if not ok:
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
        """Cancel a request. Returns True if block freeing must wait for in-flight drain."""
        job = self._jobs.get(req_id)
        if job is None:
            return False
        if job.inflight_end is not None:
            job.state = JobState.CANCELLING
            return True  # Caller MUST defer freeing blocks until chunk drains.
        job.state = JobState.FAILED
        self._jobs.pop(req_id, None)
        if self._active_owner == req_id:
            self._active_owner = None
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
