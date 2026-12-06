"""Window-only worker receipts for the sealed four ppweights fixtures."""
import hashlib
import json
import os
from pathlib import Path


def row_file(raw, uid, rank, position):
    tag = hashlib.sha256(uid.encode()).hexdigest()
    name = f'/tmp/pp-witness-{tag}-r{rank}-p{position}.bin'
    with open(os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as f:
        f.write(raw)
    return tag


def image_receipt(request):
    try:
        _image_receipt(request)
    except (AttributeError, KeyError, ValueError, RuntimeError, TypeError) as exc:
        # The collector requires a complete matching receipt. Evidence failure must leave the request runnable.
        print('PP_ENCODER_CAPTURE_ERROR',type(exc).__name__,str(exc),flush=True)


def _image_receipt(request):
    import re
    if not re.fullmatch(r'chatcmpl-ppweights-image-[0-9a-f]{8}', request.request_id):
        return
    import torch
    features = request.mm_features
    if len(features) != 1 or features[0].modality != 'image':
        raise ValueError('expected one encoder feature')
    result = {}
    for field in ('image_embeds', 'image_grid_thw'):
        t = features[0].data[field].data
        if not isinstance(t, torch.Tensor) or t.device.type != 'cpu' or not t.numel():
            raise ValueError('missing CPU encoder tensor '+field)
        buf = t.detach().contiguous().view(torch.uint8).numpy().tobytes()
        result[field] = dict(dtype=str(t.dtype), shape=list(t.shape), bytes=len(buf),
                             sha256=hashlib.sha256(buf).hexdigest())
    print('PP_ENCODER_OUTPUT '+json.dumps(dict(uid_sha256=hashlib.sha256(request.request_id.encode()).hexdigest(),
                                                tensors=result)), flush=True)
