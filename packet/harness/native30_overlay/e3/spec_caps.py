"""D3 Phase B (P5): speculative-decoding capabilities, in place of the blanket gate-config refusal under spec.

Under a speculative config the native lane may take a prompt only when every feature it needs is installed on every
worker rank:

* A feature calls provide(name) on its worker when it installs.
* The workers report inventory() in their identity inventory (native_overlap_worker._native_inventory, key
  'spec_caps').
* The auto-arm's identity proof records the intersection over all ranks (record).
* The scheduler-side gates ask refuses(scheduler, probe=...).

Caps:
  PREFILL, needed whenever the lane takes a prompt under spec:
    rowcache-fence        every host-KV QSA layer, the draft layer included, carries the S3 stale-tag fence
    draft-prefill-native  the lane writes the draft layer's prompt KV (P8)
    lane-spec-aware       the lane leaves stock's accept state alone and builds its own attention metadata (P4-B)
  DECODE, needed as well when the lane runs beside live decoders:
    verify-dql2-full, verify-dql2-split, drafter-split-twin, pp-draft-cadence    (P3, P2, P6-B)

Before the first identity proof the verdict is unknown:
* With probe=True (the auto-arm's selection gate and hold), an unknown verdict lets the first selection through, so its
  identity proof reads the ranks. A refusal there rolls that selection back, and the verdict stays cached: caps are
  install-time (cache bind, graph capture), so they are fixed before the driver's bootstrap.
* With probe=False (the admission controller), an unknown verdict refuses.

Without a speculative config nothing here is consulted: every caller checks spec first, so K0 behaviour is unchanged.
Numbers and cap names only; no request data.
"""

SCHEMA = 'd3-spec-caps/1'
PREFILL = ('rowcache-fence', 'draft-prefill-native', 'lane-spec-aware')
DECODE = ('verify-dql2-full', 'verify-dql2-split', 'drafter-split-twin', 'pp-draft-cadence')
KNOWN = PREFILL + DECODE

_provided = {}       # worker side: cap -> small detail dict
_verdict = None      # scheduler side: frozenset of caps that every rank provides, or None before the first proof
counts = dict(proofs=0, unreadable_rows=0, probe_passes=0, refused_unknown=0, refused_prefill=0, refused_decode=0,
              admitted_prefill=0, admitted_decode=0)


def provide(name, **detail):
    """Worker side: the feature `name` is installed on this rank. Detail values are kept only when int/str/bool."""
    if name not in KNOWN:
        raise ValueError('unknown spec capability: %r' % (name,))
    _provided[name] = {k: v for k, v in detail.items() if type(v) in (int, str, bool)}


def provided():
    return tuple(sorted(_provided))


def inventory():
    """Worker side: this rank's row for the identity inventory."""
    return dict(schema=SCHEMA, caps=list(provided()),
                detail={k: dict(v) for k, v in sorted(_provided.items())})


def spec_on(vllm_config):
    return getattr(vllm_config, 'speculative_config', None) is not None


def spec_shape(vllm_config):
    """(method, k) of the speculative config, or (None, None)."""
    spec = getattr(vllm_config, 'speculative_config', None)
    if spec is None:
        return None, None
    k = getattr(spec, 'num_speculative_tokens', None)
    return getattr(spec, 'method', None), (k if type(k) is int else None)


def required(live_decoders):
    return PREFILL + DECODE if live_decoders else PREFILL


def rank_caps(row):
    """One identity row -> frozenset of its caps, or None when the row carries no readable spec_caps entry."""
    inv = ((row or {}).get('native_inventory') or {}).get('spec_caps') if isinstance(row, dict) else None
    if not isinstance(inv, dict) or inv.get('schema') != SCHEMA:
        return None
    caps = inv.get('caps')
    if type(caps) is not list or any(type(c) is not str for c in caps):
        return None
    return frozenset(c for c in caps if c in KNOWN)


def record(rows):
    """Scheduler side, from the identity proof's worker rows: the caps every rank provides (an unreadable row provides
    none). Returns the verdict and caches it."""
    global _verdict
    caps = None
    for row in rows:
        c = rank_caps(row)
        if c is None:
            counts['unreadable_rows'] += 1
            c = frozenset()
        caps = c if caps is None else caps & c
    _verdict = caps if caps is not None else frozenset()
    counts['proofs'] += 1
    return _verdict


def verdict():
    return _verdict


def missing(live_decoders):
    """The required caps the ranks lack, or None before the first identity proof."""
    if _verdict is None:
        return None
    return tuple(c for c in required(live_decoders) if c not in _verdict)


def refuses(scheduler, probe, live_decoders=None):
    """True: the native lane must not take work under this scheduler's speculative config now.

    False when there is no speculative config, when the proven caps cover the work (live decoders or not), or, with
    probe=True only, before the first identity proof."""
    if not spec_on(getattr(scheduler, 'vllm_config', None)):
        return False
    if live_decoders is None:
        live_decoders = bool(getattr(scheduler, 'running', ()))
    lack = missing(live_decoders)
    if lack is None:
        if probe:
            counts['probe_passes'] += 1
            return False
        counts['refused_unknown'] += 1
        return True
    key = ('refused_' if lack else 'admitted_') + ('decode' if live_decoders else 'prefill')
    counts[key] += 1
    return bool(lack)


def snapshot(vllm_config):
    """The auto-arm snapshot's config_gate field (under spec only)."""
    method, k = spec_shape(vllm_config)
    v = _verdict
    return dict(schema=SCHEMA, reason='speculative', method=method, k=k,
                caps=None if v is None else sorted(v),
                missing_prefill=None if v is None else list(missing(False)),
                missing_decode=None if v is None else list(missing(True)),
                counts=dict(counts))


def _reset_for_tests():
    global _verdict
    _provided.clear()
    _verdict = None
    for key in counts:
        counts[key] = 0
