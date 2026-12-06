"""Exactness diagnostic on the last PP stage, exclusively for four named probes."""
import hashlib
import json
import os
import re

ON = os.environ.get("FLASH_PP_LOGIT_WITNESS", "0") == "1"
CASES = ("text","prime","append","image")
IDS = re.compile(r"(cmpl|chatcmpl)-ppweights-(text|prime|append|image)(-0)?-[0-9a-f]{8}")


def capture(input_batch, logits, vocab_size, rank, sharded):
    if not ON:
        return
    for row,uid in enumerate(input_batch.req_ids):
        m = IDS.fullmatch(uid)
        if not m or (m[1] == 'cmpl') != (m[3] == '-0'):
            continue
        valid = (not sharded and logits is not None
                 and tuple(logits.shape) == (len(input_batch.req_ids), vocab_size)
                 and vocab_size == 248320 and rank in (2,3))
        data = {'case':m[2], 'rank':rank,'rows':0, 'width':vocab_size,
                'owner': 'gather-peer' if logits is None and not sharded else 'full',
                'position':int(input_batch.num_computed_tokens_np[row])+int(input_batch.num_scheduled_tokens[row])-1}
        if valid:
            import torch
            t = logits[row].detach().contiguous().cpu()
            from .pp_value_capture import row_file
            raw = t.view(torch.uint8).numpy().tobytes()
            try:
                data['uid_sha256'] = row_file(raw,uid,rank,data['position'])
            except OSError as exc:
                data['capture_error'] = type(exc).__name__
            data.update(rows=1,dtype=str(t.dtype),sha256=hashlib.sha256(raw).hexdigest())
        print("FLASH_PP_EXACT "+json.dumps(data,sort_keys=True),flush=True)


def startup(torch, device, rank):
    free,total=torch.cuda.mem_get_info(device)
    print("FLASH_PP_POST_LOAD "+json.dumps(dict(rank=rank,free=free,total=total,
          allocated=torch.cuda.memory_allocated(device),reserved=torch.cuda.memory_reserved(device))),flush=True)


def render_runner(source):
    expected="f1628ed7540dac07c09585d210dac9799583f526923b0a1611f82c78260556f0"
    if hashlib.sha256(source.encode()).hexdigest()!=expected:
        raise ValueError("unexpected build-6 runner")
    ins='import vllm.v1.flash_e3.graph_hooks as _flash_e3_graph\n'
    before='        if grammar_output is not None:\n            # Apply grammar bitmask to the logits in-place.'
    assert source.count(ins)==1 and source.count(before)==1
    phase="        # Initialize the components that require the model."
    assert source.count(phase)==1
    source=source.replace(phase, """        if _pp_exact.ON:
            from torch.distributed import get_rank
            _pp_exact.startup(torch, self.device, get_rank())

"""+phase)
    return source.replace(ins,ins+"import vllm.v1.flash_e3.pp_exact as _pp_exact\n").replace(before,
        '''        if _pp_exact.ON:
            from torch.distributed import get_rank
            _pp_exact.capture(input_batch, logits, self.vocab_size, get_rank(), self.batch_sharder is not None)

'''+before)
