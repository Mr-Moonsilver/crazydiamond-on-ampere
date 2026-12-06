"""Diagnostic packet only. Emit count/identity receipts for its synthetic requests (b3: only while one is live)."""
import json
import re
import time
from collections import deque

ID = re.compile(r'(?:cmpl-)?(fd1-[ab][sl]-(?:p|c[0-6]))(?:-0)?(?:-[0-9a-f]{8})?(?:-0)?\Z')
pending = deque()
pool = []
watching = False
def name(uid):
    m = ID.fullmatch(uid)
    return m[1] if m else None

def emit(kind, **data):
    from .engine_driver import _progress_logger
    _progress_logger().info('flash-d3 fresh-disc %s', json.dumps(dict(kind=kind, **data), separators=(',', ':')))

def stamp(engine, output):
    rows = output.num_scheduled_tokens
    global watching
    # b3: mark only while a fresh-disc request is live, so the c8 arm that follows on the same serve runs unobserved.
    watching = any(name(uid) for uid in engine.scheduler.requests)
    if rows and watching:
        n = time.monotonic_ns()
        before = {}
        for uid, tokens in rows.items():
            r = engine.scheduler.requests.get(uid)
            before[name(uid) or 'foreign'] = (r.num_computed_tokens-tokens-r.num_prompt_tokens if r else -1)
        output._fresh_disc = (n,before)

def gap(driver, event, fields):
    if event not in ('request_admitted','chunk_open','chunk_commit'):
        return
    tx = driver.tx
    uid = fields.get('request_uid') or fields.get('request') or getattr(tx,'request_uid','')
    key = name(uid) if isinstance(uid,str) else None
    if key and key.endswith('-p'):
        emit(event, req=key, t=time.monotonic_ns(), txn=fields.get('transaction',getattr(tx,'txn_seq',None)),
             start=fields.get('chunk_start',getattr(tx,'chunk_start',None)),
             end=fields.get('chunk_end',getattr(tx,'chunk_end',None)))

def flush():
    while pending and pending[0][1].query():
        start,end,producer,rec = pending.popleft()
        emit('store',ms=start.elapsed_time(end),producer_ready=producer.query(),observed=time.monotonic_ns(),**rec)
        pool.append((start,end))

def store(fn,lane):
    op=lane.attention_driver.operation
    tx=op.transaction
    key=name(tx.request_uid)
    if not key or not key.endswith('-p'):
        return fn(lane)
    import torch
    flush()
    if not pool and len(pending)>=8:
        emit('store-drop',txn=tx.txn_seq,rank=op.lane.worker_rank)
        return fn(lane)
    a,b=pool.pop() if pool else (torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True))
    stream=op.device._stream(op.device.compute)
    a.record(stream)
    t,c=time.monotonic_ns(),time.thread_time_ns()
    result=fn(lane)
    end=time.monotonic_ns()
    cpu=time.thread_time_ns()-c
    b.record(stream)
    producer=op._layers[fn.__self__.layer_name].producer.event
    pending.append((a,b,producer,dict(req=key,txn=tx.txn_seq,rank=op.lane.worker_rank,t=t,end=end,cpu=cpu)))
    return result

def meta(runner,sched,batch,desc,fn,*args,**kwargs):
    mark=getattr(sched,'_fresh_disc',None)
    if mark is None:
        return fn(*args,**kwargs)
    from . import attn_meta_batch, attn_meta_select, executor_hooks
    import torch
    flush()
    rank=torch.distributed.get_rank()
    count=attn_meta_batch.installed(runner)
    sel=attn_meta_select.installed(runner)
    off=sel.off_calls if sel is not None else 0
    spec=count.spec if count is not None else None
    outer=count.fallback.copy() if count else {}
    before=spec.batched if spec else 0
    falls=spec.fallback.copy() if spec else {}
    t,c=time.monotonic_ns(),time.thread_time_ns()
    result=fn(*args,**kwargs)
    end=time.monotonic_ns()
    cpu=time.thread_time_ns()-c
    row=getattr(executor_hooks._ANATOMY,'row',None)
    seq,frontiers=mark
    emit('execute',seq=seq,rpc=row[0] if row else None,rank=rank,t=t,end=end,cpu=cpu,
         route=runner._flash_e3_graph_router.current_mode,desc=desc.cg_mode.name,
         owners=[name(uid) or 'foreign' for uid in batch.req_ids[:batch.num_reqs]],
         rows=int(batch.num_reqs),tokens=int(batch.num_tokens),frontiers=frontiers,
         selected=bool(sel is not None and sel.selected),batched=(spec.batched-before if spec else 0),
         fallback=next((k for k,v in falls.items() if spec.fallback[k]>v),
                       next((k for k,v in outer.items() if count.fallback[k]>v),
                            'unselected' if sel is not None and sel.off_calls>off else None)),
         free=torch.cuda.mem_get_info()[0])
    return result
