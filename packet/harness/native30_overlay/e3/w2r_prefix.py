"""Bound released P11-W detail by emitted observations, including trailing holds."""
import json


class HeldLookups:
    def __init__(self, cap, write):
        self.cap, self.write = cap, write
        self.emitted = self.suppressed = self.dropped = 0
        self.summaries = self.lost_summaries = 0
        self.pending = {}
        self.last_counts = None

    def room(self):
        return self.emitted + self.summaries < self.cap

    def close(self, uid):
        last = self.pending.pop(uid, None)
        if last is None:
            return
        row = {k:v for k,v in last.items() if k != 'signature'}
        row.update(schema='d3-p11w/2', label='mtp-released', kind='hold_summary', request_id=uid)
        if self.room():
            try:
                self.write(row)
            except (OSError, ValueError):
                self.lost_summaries += 1
            else:
                self.summaries += 1
        else:
            self.lost_summaries += 1

    def lookup(self, row, hold):
        uid = row['request_id']
        row.update(schema='d3-p11w/2', label='mtp-released', hold_id=hold)
        last = self.pending.get(uid)
        if last and last['hold_id'] != hold:
            self.close(uid)
            last = None
        if hold is not None:
            signature = tuple(row[k] for k in ('prompt_tokens','hash_count','hash_unit','hit_tokens',
                                                'enabled_lookup','groups','cut_groups','passes','error'))
            free, step = row['free_blocks'], row['step']
            if last is None:
                if not self.room():
                    self.dropped += 1
                    return
                last = self.pending[uid] = dict(hold_id=hold, first_step=step, last_step=step,
                                                free_blocks_min=free, free_blocks_max=free,
                                                signature=None, held_repeats=0)
            last['last_step'] = step
            last['free_blocks_min'] = min(free, last['free_blocks_min'])
            last['free_blocks_max'] = max(free, last['free_blocks_max'])
            if not row['error'] and last['signature'] == signature:
                last['held_repeats'] += 1
                self.suppressed += 1
                return
        if self.room():
            self.write(row)
            self.emitted += 1
            if last:
                last['signature'] = signature
        else:
            self.dropped += 1
            if last:
                last['signature'] = None

    def finish(self, serial):
        for uid in tuple(self.pending):
            self.close(uid)
        if self.last_counts == serial:
            return
        self.write(dict(schema='d3-p11w/2', label='mtp-released',kind='counts',lookups=serial,
                        emitted=self.emitted,dropped=self.dropped,suppressed_held=self.suppressed,
                        dropped_hold_summaries=self.lost_summaries,row_cap=self.cap))
        self.last_counts = serial


def writer(tag, limit):
    def write(row):
        line = tag + json.dumps(row, separators=(',', ':'), allow_nan=False)
        if len(line.encode()) + 1 > limit:
            raise ValueError('P11-W line exceeds cap')
        print(line, flush=True)
    return write
