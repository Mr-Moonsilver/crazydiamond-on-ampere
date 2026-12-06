"""CPU-only prefix residency witness for one W2 EngineCore. Installed at construction."""
import atexit
import json
import re
from pathlib import Path

SCHEMA = "d3-p11w/1"
LABEL = "mtp-leased"
ROW_CAP = 4096
MAX_LINE_BYTES = 32768
TAG = "flash-d3 p11w "
SAFE_ID = re.compile(r"[A-Za-z0-9_.:-]{1,192}").fullmatch


def members(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


class Ledger:
    """One bit per resident group and the last loss and true eviction of each removed key."""
    def __init__(self, pool, step):
        self.pool, self.step = pool, step
        self.live, self.lost = {}, {}
        self.reason = "replaced"
        self.bind_map()
        evict = pool._maybe_evict_cached_block
        reset = pool.reset_prefix_cache

        def evict_observed(block):
            before = self.reason
            self.reason = "evicted"
            try:
                return evict(block)
            finally:
                self.reason = before

        def reset_observed():
            result = reset()
            if result:
                now = self.step()
                for raw, mask in self.live.items():
                    for gid in members(mask):
                        self.removed(raw + gid.to_bytes(4, "big"), "reset", now)
                self.live.clear()
                self.bind_map()
            return result

        pool._maybe_evict_cached_block = evict_observed
        pool.reset_prefix_cache = reset_observed

    def bind_map(self):
        mapping = self.pool.cached_block_hash_to_block
        if len(mapping):
            raise ValueError("P11-W requires observation from the empty pool")
        insert, pop = mapping.insert, mapping.pop

        def insert_observed(key, block):
            result = insert(key, block)
            raw = key[:-4]
            bit = 1 << int.from_bytes(key[-4:], "big")
            self.live[raw] = self.live.get(raw, 0) | bit
            return result

        def pop_observed(key, block_id):
            block = pop(key, block_id)
            if block is not None and mapping.get_one_block(key) is None:
                raw = key[:-4]
                mask = self.live[raw] & ~(1 << int.from_bytes(key[-4:], "big"))
                if mask:
                    self.live[raw] = mask
                else:
                    del self.live[raw]
                self.removed(key, self.reason, self.step())
            return block

        mapping.insert = insert_observed
        mapping.pop = pop_observed

    def removed(self, key, reason, step):
        last_eviction = step if reason == "evicted" else self.lost.get(key, (None, None, None))[2]
        self.lost[key] = reason, step, last_eviction

    def status(self, raw, gid):
        key = raw + gid.to_bytes(4, "big")
        history = self.lost.get(key, ("never_cached", None, None))
        if self.live.get(raw, 0) & (1 << gid):
            return "resident", None, history[2]
        return history


def observe_finder(cls):
    """Tap real coordinator passes. The original class, arguments and result survive."""
    real = cls.find_longest_cache_hit.__func__
    if getattr(real, "_p11w_tap", False):
        return

    def find(concrete, *args, **kwargs):
        result = real(concrete, *args, **kwargs)
        witness = getattr(kwargs.get("block_pool"), "_p11w", None)
        if witness is not None and witness.passes is not None:
            witness.passes.append((kwargs["kv_cache_group_ids"], kwargs["max_length"], result[1]))
        return result

    find._p11w_tap = True
    cls.find_longest_cache_hit = classmethod(find)


class Turns:
    """The pinned c8 client sends one in-flight turn per agent and one salt per session."""
    def __init__(self):
        self.sessions = {}
        self.requests = {}

    def identify(self, req):
        uid = req.request_id
        if uid not in self.requests:
            # Salts never leave this process. An unsalted request has no provable parent.
            key = (True, req.cache_salt) if req.cache_salt else (False, uid)
            session, turn, parent = self.sessions.get(key, (len(self.sessions)+1, 0, None))
            self.requests[uid] = session, turn+1, parent
            self.sessions[key] = session, turn+1, req.num_prompt_tokens
        return self.requests[uid]


class Witness:
    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.manager = scheduler.kv_cache_manager
        self.pool = self.manager.block_pool
        self.coord = self.manager.coordinator
        self.unit = self.pool.hash_block_size
        self.groups = self.coord.kv_cache_config.kv_cache_groups
        self.kinds = {}
        self.sparse = 0
        self.passes = None
        self.serial = 0
        self.turns = Turns()
        self.emitted = self.dropped = 0
        if self.coord.eagle_group_ids or self.coord._cache_hit_alignment_tokens != self.unit:
            raise ValueError("P11-W requires W2 drop-off, fine-grained lookup")
        for group in self.coord.attention_groups:
            kind = group.manager_cls.__name__
            if (kind not in ("FullAttentionManager", "MambaManager")
                    or group.use_eagle or group.spec.block_size % self.unit):
                raise ValueError(f"unsupported P11-W lookup family {kind}")
            for gid in group.group_ids:
                if self.coord.single_type_managers[gid].block_pool is not self.pool:
                    raise ValueError("P11-W requires one shared CPU block map")
                self.kinds[gid] = kind
                if kind == "MambaManager":
                    self.sparse |= 1 << gid
        self.ledger = Ledger(self.pool, lambda: self.scheduler.current_step)
        self.pool._p11w = self
        for group in self.coord.attention_groups:
            observe_finder(group.manager_cls)
        self.compressed = None
        if __import__('os').environ.get('FLASH_D3_W2R_RELEASED') == '1' and getattr(scheduler.vllm_config, 'speculative_config', None) is not None:
            from .w2r_prefix import HeldLookups, writer
            self.compressed = HeldLookups(ROW_CAP, writer(TAG, MAX_LINE_BYTES))
        atexit.register(self.summary)
        lookup = self.manager.get_computed_blocks

        def observed(req):
            self.serial += 1
            if self.compressed is not None and not self.compressed.room():
                self.compressed.dropped += 1
                return lookup(req)
            if self.compressed is None and self.serial > ROW_CAP:
                self.dropped += 1
                if self.dropped & (self.dropped-1) == 0:
                    self.summary()
                return lookup(req)
            free = self.pool.get_num_free_blocks()
            self.passes = []
            try:
                result = lookup(req)
            except Exception as exc:
                self.emit(req, free, None, type(exc).__name__)
                raise
            else:
                self.emit(req, free, result[1], None)
                return result
            finally:
                self.passes = None

        self.manager.get_computed_blocks = observed

    def evidence(self, hashes, gid, i):
        if not i:
            return None
        return (i*self.unit, *self.ledger.status(hashes[i-1], gid))

    def dense(self, gid, hashes, n):
        # Same search order as FullAttentionManager: full blocks ascending, then
        # hash units in the first unfinished block descending. W2 has no drop.
        stride = self.coord.single_type_managers[gid].block_size // self.unit
        live = self.ledger.live
        bit = 1 << gid
        best = miss = 0
        for i in range(stride, n+1, stride):
            if not live.get(hashes[i-1], 0) & bit:
                miss = i
                break
            best = i
        for i in range(min(n, best+stride-1), best, -1):
            if live.get(hashes[i-1], 0) & bit:
                best = i
                break
            if not miss:
                miss = i
        return best, miss

    @staticmethod
    def block(value):
        if value is None:
            return None
        end, state, step, eviction_step = value
        return dict(end_tokens=end, state=state, ever_cached=state!="never_cached",
                    eviction_step=eviction_step, loss_step=step)

    def row(self, req, free, result, error):
        hashes = req.block_hashes
        n = max(0, min(len(hashes), (req.num_tokens-1)//self.unit))
        session, turn, parent = self.turns.identify(req)
        if not SAFE_ID(req.request_id):
            raise ValueError("unsupported request id")
        row = dict(schema=SCHEMA, label=LABEL, kind="lookup", lookup=self.serial, step=self.scheduler.current_step,
                   request_id=req.request_id, session=session, turn=turn,
                   prompt_tokens=req.num_prompt_tokens, hash_count=len(hashes), hash_unit=self.unit,
                   free_blocks=free, hit_tokens=result, error=error, cut_groups=[], passes=[], groups=[])
        row["enabled_lookup"] = self.manager.prefix_cache_lookup_enabled(req)
        if not row["enabled_lookup"] or error:
            row["groups"] = [dict(gids=list(range(len(self.groups))), status="not_looked_up",
                                  hit_tokens=None, first_missing=None, prior_checkpoint=None)]
            return row

        # Resolve all independent Mamba hits in one backwards walk, even when the
        # native grouped lookup short-circuited at the first absent peer.
        best_by_gid = {}
        remaining = self.sparse
        for i in range(n, 0, -1):
            found = self.ledger.live.get(hashes[i-1], 0) & remaining
            if found:
                best_by_gid.update(dict.fromkeys(members(found), i))
                remaining ^= found
                if not remaining:
                    break
        prior = (parent-1)//self.unit if parent else 0
        grouped = {}
        for gid in range(len(self.groups)):
            kind = self.kinds.get(gid)
            if kind is None:
                info = ("not_cacheable", None, None, None)
            else:
                if kind == "MambaManager":
                    hit = best_by_gid.get(gid, 0)
                    miss = n if hit<n else 0
                else:
                    hit, miss = self.dense(gid, hashes, n)
                info = (kind, hit*self.unit, self.evidence(hashes,gid,miss),
                        self.evidence(hashes,gid,prior) if 0 < prior <= n else None)
            grouped.setdefault(info, []).append(gid)
        for (kind, hit, missing, checkpoint), ids in grouped.items():
            row["groups"].append(dict(gids=ids, status=kind, hit_tokens=hit,
                                      first_missing=self.block(missing), prior_checkpoint=self.block(checkpoint)))

        cutters = set()
        for ids, limit, hit in self.passes:
            upper = min(n, limit//self.unit)
            cut = []
            endpoint = upper
            if hit < upper*self.unit:
                if self.kinds[ids[0]] == "MambaManager":
                    mask = self.ledger.live.get(hashes[upper-1],0)
                    cut = [gid for gid in ids if not mask & (1<<gid)]
                else:
                    # Several full groups can share a finder. Diagnose the first
                    # absent full block (or partial boundary) in its joint search.
                    mask = sum(1<<gid for gid in ids)
                    stride = self.coord.single_type_managers[ids[0]].block_size//self.unit
                    endpoint = next((i for i in range(stride,upper+1,stride)
                                     if self.ledger.live.get(hashes[i-1],0) & mask != mask), upper)
                    cut = [gid for gid in ids if not self.ledger.live.get(hashes[endpoint-1],0) & (1<<gid)]
                cutters.update(cut)
            reasons = {}
            for gid in cut:
                reasons.setdefault(self.evidence(hashes,gid,endpoint), []).append(gid)
            row["passes"].append(dict(gids=list(ids), limit=limit, hit=hit, cut=cut,
                                      missing=[dict(gids=v, block=self.block(k)) for k,v in reasons.items()]))
        row["cut_groups"] = sorted(cutters)
        if not self.passes or self.passes[-1][2] != result:
            raise ValueError("P11-W incomplete coordinator pass join")
        return row

    def summary(self):
        if self.compressed is not None:
            self.compressed.finish(self.serial)
            return
        row = dict(schema=SCHEMA, label=LABEL, kind="counts", lookups=self.serial,
                   emitted=self.emitted, dropped=self.dropped, row_cap=ROW_CAP)
        try:
            print(TAG + json.dumps(row,separators=(",",":")), flush=True)
        except OSError:
            pass  # An unavailable engine log cannot take down inference.

    def emit(self, req, free, result, error):
        try:
            row = self.row(req, free, result, error)
            if self.compressed is not None:
                state = self.scheduler._w2r.requests.get(req.request_id) or {}
                hold = state.get('hold_id') if state.get('since') is not None else None
                self.compressed.lookup(row, hold)
                return
            data = json.dumps(row,separators=(",",":"),allow_nan=False)
            if len(TAG)+len(data)+1 > MAX_LINE_BYTES:
                raise ValueError("P11-W line exceeds cap")
            print(TAG + data, flush=True)
            self.emitted += 1
        except Exception as exc:
            if self.compressed is not None:
                self.compressed.dropped += 1
            self.dropped += 1
            tb = exc.__traceback__
            while tb.tb_next:
                tb = tb.tb_next
            row = dict(schema=SCHEMA, label=LABEL, kind="error", lookup=self.serial,
                       dropped=self.dropped, error=type(exc).__name__, file=Path(tb.tb_frame.f_code.co_filename).name,
                       line=tb.tb_lineno)
            try:
                print(TAG + json.dumps(row,separators=(",",":")), flush=True)
            except OSError:
                pass


def install(scheduler):
    return Witness(scheduler)
