"""Host-only observations of released c8. One process and one measured arm per serve."""
from hashlib import sha256
import time


class AdmissionTimes:
    def __init__(self, clock=time.monotonic_ns, close_hold=None):
        self.clock = clock
        self.close_hold = close_hold
        self.last = clock()
        self.idle = False
        self.idle_ns = 0
        self.native_busy = False
        self.native_idle_ns = 0
        self.requests = {}
        self.sessions = {}
        self.overflow = False

    def tick(self, scheduler):
        now = self.clock()
        if self.idle:
            self.idle_ns += now - self.last
            if self.native_busy:
                self.native_idle_ns += now - self.last
        running, waiting = scheduler.get_request_counts()
        self.last, self.idle = now, running == 0 and waiting > 0
        self.native_busy = bool(getattr(getattr(scheduler, '_flash_s5_driver', None), 'active', False))

    def arrive(self, request):
        uid = request.request_id
        if uid in self.requests:
            return
        if len(self.requests) >= 1024:
            self.overflow = True
            return
        salt = request.cache_salt
        index = self.sessions.get(salt, 0)+1 if salt else 1
        self.requests[uid] = dict(session=sha256(salt.encode()).hexdigest() if salt else None, turn=index,
                                  append=index>1, eligible=None,
                                  arrival_ns=self.clock(), first_hold_ns=None, held_ns=0, since=None, hold_id=0, route_at_first_hold=None, decision_ns=None, sites=[], path=None, stock={})
        if salt:
            self.sessions[salt] = index

    def classify(self, request, policy, hit=None):
        row = self.requests.get(request.request_id)
        if policy is None or row is None or not row['append'] or row['eligible'] is not None:
            return
        # Use the same released policy's state/row-floor screening, before
        # admission. A stock decision must never hide an eligible held UID.
        if request.status.name == 'WAITING':
            site = policy._plan_state_site(request)
            if site is not None:
                row['eligible'] = False
            elif policy._residue() or hit is not None:
                rows = request.num_tokens if policy._residue() else request.num_tokens-hit
                row['eligible'] = rows-1 >= policy._floor()

    def hold(self, request, policy, site):
        if request is None:
            return
        self.classify(request, policy)
        row = self.requests.get(request.request_id)
        if row is None or row['path'] is not None:
            return
        if row['since'] is None:
            row['since'] = self.clock()
            row['hold_id'] += 1
            if row['first_hold_ns'] is None:
                row['first_hold_ns'] = row['since']
                row['route_at_first_hold'] = 'split' if policy.driver._split_ready else 'full'
        if site not in row['sites']:
            row['sites'].append(site)

    def finish(self, request, path, site=None):
        row = self.requests.get(request.request_id)
        if row is None:
            return
        if site:
            row['stock'][site] = row['stock'].get(site, 0) + 1
        if row['path'] is None:
            if row['since'] is not None:
                row['held_ns'] += self.clock() - row['since']
                row['since'] = None
                if self.close_hold is not None:
                    self.close_hold(request.request_id)
            row['path'] = path
            row['decision_ns'] = self.clock()

    def snapshot(self, scheduler):
        self.tick(scheduler)
        compact = {}
        for uid, r in self.requests.items():
            compact[uid] = dict(session=r['session'], turn=r['turn'], append=r['append'], eligible=r['eligible'], hold_id=r['hold_id'],
                                route_at_first_hold=r['route_at_first_hold'],
                                arrival_to_disposition_ns=(r['decision_ns']-r['arrival_ns'] if r['decision_ns'] is not None else None),
                                held_ns=r['held_ns'] + (self.last-r['since'] if r['since'] is not None else 0),
                                queue_before_hold_ns=(r['first_hold_ns']-r['arrival_ns'] if r['first_hold_ns'] is not None else None),
                                open=r['since'] is not None, sites=list(r['sites']),
                                path=r['path'], stock=dict(r['stock']))
        return dict(now_ns=self.last, idle_ns=self.idle_ns, native_idle_ns=self.native_idle_ns, overflow=self.overflow, requests=compact)
