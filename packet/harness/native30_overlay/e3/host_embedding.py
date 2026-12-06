# SPDX-License-Identifier: Apache-2.0
"""Host-resident Qwen4Exp input embedding (Flash-Next). Opt-in, default off.

``FLASH_HOST_EMBED`` selects the pipeline stages whose ``embed_tokens`` TP shard
lives in page-aligned, CUDA-registered host memory instead of GPU memory:

* unset or ``0``: the stock ``VocabParallelEmbedding`` everywhere. The model
  seam returns before importing this module.
* ``first``: first PP stage only, the live consumer: prefill, decode and the
  image splice all read this table.
* ``last``: last PP stage only. The target never reads this table there; a
  drafter's input lookup would.
* ``all``: every stage.

Placement. ``HostEmbeddingMethod.create_weights`` allocates the shard with the
PLE/QSA registered-host allocator, so no GPU block is ever requested for it.
The stock ``weight_loader`` copies the checkpoint slice into that storage.
``requires_device_loading = False`` stops vLLM's post-load hook from moving the
parameter to the GPU and back.

Lookup. One Triton program per token copies the token's 2-byte row from the
host table through its UVA device view (zero-copy PCIe reads), or from an
optional static GPU hot-row cache. Tokens owned by the other TP rank get
all-zero bits, as in the fused ``vocab_parallel_embedding`` kernel. The rows
are moved as int16 words, so every bit pattern survives (NaN payloads, -0.0).
The partial then goes through the stock layer's all-reduce call, which makes
the result bit-identical to the GPU-resident lookup.

Lifetime. The kernel reads only the permanent table. There is no staging
buffer whose lifetime would need an event. The module owns the CPU parameter
and therefore the registration. ``finish_host_load`` and ``forward`` refuse to
run if the parameter was moved or replaced. The registration is released only
after a device synchronize (``host_memory._release``).
"""
import hashlib
import os

import torch
from torch.nn.parameter import Parameter

from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.triton_utils import tl, triton

MODE_ENV = 'FLASH_HOST_EMBED'
HOT_ROWS_ENV = 'FLASH_HOST_EMBED_HOT_ROWS'
HOT_IDS_ENV = 'FLASH_HOST_EMBED_HOT_IDS'
HOT_IDS_SHA_ENV = 'FLASH_HOST_EMBED_HOT_IDS_SHA256'
MODES = ('0', 'first', 'last', 'all')
# 16,384 BF16 rows of 2,560 = 80 MiB per rank: a typo cannot eat the headroom.
MAX_HOT_ROWS = 16384


def host_embed_mode(environ=None):
    environ = os.environ if environ is None else environ
    mode = environ.get(MODE_ENV, '0') or '0'
    if mode not in MODES:
        raise ValueError(f'{MODE_ENV} must be one of {MODES}, not {mode!r}')
    return mode


def stage_selected(mode, is_first, is_last):
    return (mode == 'all' or (mode == 'first' and is_first)
            or (mode == 'last' and is_last))


def hot_row_config(environ=None):
    """Return (max rows per rank, global token ids in priority order)."""
    environ = os.environ if environ is None else environ
    text = environ.get(HOT_ROWS_ENV, '0') or '0'
    if not text.isascii() or not text.isdigit() or len(text) > 6:
        raise ValueError(f'{HOT_ROWS_ENV} must be a non-negative integer')
    rows = int(text)
    if rows > MAX_HOT_ROWS:
        raise ValueError(f'{HOT_ROWS_ENV} above {MAX_HOT_ROWS}')
    path = environ.get(HOT_IDS_ENV, '')
    if not rows:
        if path:
            raise ValueError(f'{HOT_IDS_ENV} needs {HOT_ROWS_ENV} > 0')
        return 0, ()
    if not path:
        raise ValueError(f'{HOT_ROWS_ENV} > 0 needs {HOT_IDS_ENV}')
    with open(path, 'rb') as handle:
        data = handle.read()
    if hashlib.sha256(data).hexdigest() != environ.get(HOT_IDS_SHA_ENV, ''):
        raise ValueError(f'{HOT_IDS_ENV} does not match {HOT_IDS_SHA_ENV}')
    ids = tuple(int(line) for line in data.decode('ascii').split())
    if any(token < 0 for token in ids):
        raise ValueError('hot token ids must be non-negative')
    return rows, ids


def registered_host_tensor(shape, dtype):
    from vllm.models.qwen4_exp.nvidia.host_memory import allocate_registered_host_tensor
    return allocate_registered_host_tensor(tuple(shape), dtype)


def uva_view(cpu_tensor):
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
    return get_accelerator_view_from_cpu_tensor(cpu_tensor)


@triton.jit
def _host_embedding_rows_kernel(
    table_ptr,
    ids_ptr,
    out_ptr,
    slot_ptr,
    cache_ptr,
    row_width,
    vocab_start,
    vocab_end,
    HAS_CACHE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Copy one token's owned int16 row (host or cache) or zeros for unowned tokens."""
    row = tl.program_id(0).to(tl.int64)
    token = tl.load(ids_ptr + row).to(tl.int64)
    owned = (token >= vocab_start) & (token < vocab_end)
    local = tl.where(owned, token - vocab_start, 0)
    lanes = tl.arange(0, BLOCK)
    in_row = lanes < row_width
    if HAS_CACHE:
        slot = tl.load(slot_ptr + local, mask=owned, other=-1).to(tl.int64)
        hot = owned & (slot >= 0)
        cold = owned & (slot < 0)
        from_cache = tl.load(cache_ptr + tl.where(hot, slot, 0) * row_width + lanes,
                             mask=in_row & hot, other=0)
        from_host = tl.load(table_ptr + local * row_width + lanes,
                            mask=in_row & cold, other=0)
        values = tl.where(hot, from_cache, from_host)
    else:
        values = tl.load(table_ptr + local * row_width + lanes,
                         mask=in_row & owned, other=0)
    tl.store(out_ptr + row * row_width + lanes, values, mask=in_row)


def lookup_rows(table, ids, out, vocab_start, vocab_end, slots=None, cache=None):
    """Write the owned rows of ``ids`` (flat) into ``out`` ([n, width] int16)."""
    if table.dtype != torch.int16 or out.dtype != torch.int16:
        raise ValueError('host embedding rows move as int16 words')
    if ids.ndim != 1 or out.ndim != 2 or out.shape[0] != ids.numel():
        raise ValueError('host embedding lookup shape differs')
    if (slots is None) != (cache is None):
        raise ValueError('hot-row cache needs both slots and rows')
    if not ids.numel():
        return out
    has_cache = cache is not None
    _host_embedding_rows_kernel[(ids.numel(),)](
        table, ids, out,
        slots if has_cache else table,
        cache if has_cache else table,
        out.shape[1], vocab_start, vocab_end,
        HAS_CACHE=has_cache, BLOCK=triton.next_power_of_2(out.shape[1]),
    )
    return out


class HostEmbeddingMethod(UnquantizedEmbeddingMethod):
    """Allocate the embedding shard in registered host memory and keep it there."""

    requires_device_loading = False

    def __init__(self, host_allocator=None):
        super().__init__()
        self._host_allocator = host_allocator or registered_host_tensor

    def create_weights(self, layer, input_size_per_partition, output_partition_sizes,
                       input_size, output_size, params_dtype, **extra_weight_attrs):
        shape = (sum(output_partition_sizes), input_size_per_partition)
        weight = Parameter(self._host_allocator(shape, params_dtype), requires_grad=False)
        set_weight_attrs(weight, {'input_dim': 1, 'output_dim': 0})
        layer.register_parameter('weight', weight)
        set_weight_attrs(weight, extra_weight_attrs)

    def process_weights_after_loading(self, layer):
        layer.finish_host_load()

    def embedding(self, layer, input_):
        raise RuntimeError('host embedding rows are read by HostVocabParallelEmbedding.forward')


class HostVocabParallelEmbedding(VocabParallelEmbedding):
    """``VocabParallelEmbedding`` whose TP shard is host-resident (see module doc)."""

    def __init__(self, num_embeddings, embedding_dim, *, hot_rows=0, hot_ids=(),
                 parallel_group=None, host_allocator=None, device_view=None):
        super().__init__(num_embeddings, embedding_dim,
                         quant_method=HostEmbeddingMethod(host_allocator),
                         parallel_group=parallel_group)
        # The fused op needs a device weight. The host path replaces it.
        self.use_fused_embedding = False
        if self.num_added_embeddings:
            raise ValueError('host embedding has no added/LoRA vocabulary rows')
        if self.weight.element_size() != 2:
            raise ValueError('host embedding moves 2-byte rows (BF16/FP16 only)')
        if self.weight.device.type != 'cpu' or not self.weight.is_contiguous():
            raise RuntimeError('host embedding shard is not contiguous host storage')
        self._host_ptr = self.weight.data_ptr()
        self._device_view = device_view or uva_view
        self._hot_rows = int(hot_rows)
        self._hot_ids = tuple(int(t) for t in hot_ids)
        self._table = None
        self._slots = None
        self._cache = None
        self.hot_row_count = 0
        self.device_bytes = 0

    @property
    def host_bytes(self):
        return self.weight.numel() * self.weight.element_size()

    def _check_owner(self):
        weight = self.weight
        if weight.device.type != 'cpu' or weight.data_ptr() != self._host_ptr:
            raise RuntimeError('host embedding table was moved or replaced after allocation')

    def finish_host_load(self):
        """Bind the UVA view and the optional hot-row cache once weights are loaded."""
        self._check_owner()
        if self._table is not None:
            return
        rows = self.weight.data.view(torch.int16)
        table = self._device_view(rows)
        if tuple(table.shape) != tuple(rows.shape) or table.dtype != torch.int16:
            raise RuntimeError('host embedding view differs from the host table')
        start = self.shard_indices.org_vocab_start_index
        end = self.shard_indices.org_vocab_end_index
        local, seen = [], set()
        for token in self._hot_ids:
            if len(local) == self._hot_rows:
                break
            if start <= token < end and token not in seen:
                seen.add(token)
                local.append(token - start)
        if local:
            index = torch.tensor(local, dtype=torch.long)
            # Pageable source: .to() returns after the copy has consumed it,
            # so the temporary gather needs no event.
            self._cache = rows.index_select(0, index).to(table.device)
            slots = torch.full((self.num_embeddings_per_partition,), -1, dtype=torch.int32)
            slots[index] = torch.arange(len(local), dtype=torch.int32)
            self._slots = slots.to(table.device)
            self.hot_row_count = len(local)
            self.device_bytes = (self._cache.numel() * self._cache.element_size()
                                 + self._slots.numel() * self._slots.element_size())
        self._table = table
        if table.device.type == 'cuda':
            # Compile both id dtypes before any CUDA graph capture.
            for dtype in (torch.int32, torch.int64):
                ids = torch.tensor([start], dtype=dtype, device=table.device)
                out = torch.empty((1, self.embedding_dim), dtype=torch.int16, device=table.device)
                lookup_rows(table, ids, out, start, end, self._slots, self._cache)
            torch.cuda.synchronize(table.device)
        from vllm.logger import init_logger
        init_logger(__name__).info('flash-host-embed %s', self.census())

    def census(self):
        return {
            'tp_rank': self.tp_rank,
            'tp_size': self.tp_size,
            'vocab_start': self.shard_indices.org_vocab_start_index,
            'vocab_end': self.shard_indices.org_vocab_end_index,
            'rows': self.weight.shape[0],
            'host_bytes': self.host_bytes,
            'host_ptr': hex(self._host_ptr),
            'pinned': bool(self.weight.is_pinned()),
            'device_table_bytes': 0,
            'device_cache_bytes': self.device_bytes,
            'hot_rows': self.hot_row_count,
        }

    def forward(self, input_):
        if self._table is None:
            raise RuntimeError('host embedding used before process_weights_after_loading')
        self._check_owner()
        flat = input_.reshape(-1)
        out = torch.empty((flat.numel(), self.embedding_dim), dtype=self.weight.dtype,
                          device=input_.device)
        lookup_rows(self._table, flat, out.view(torch.int16),
                    self.shard_indices.org_vocab_start_index,
                    self.shard_indices.org_vocab_end_index, self._slots, self._cache)
        if input_.ndim != 1:
            out = out.view(*input_.shape, self.embedding_dim)
        if self.tp_size == 1:
            return out
        # The stock layer's reduction call, unchanged.
        if self.parallel_group is not None:
            return self.parallel_group.all_reduce(out)
        return tensor_model_parallel_all_reduce(out)

    def extra_repr(self):
        return super().extra_repr() + f', host=True, hot_rows={self.hot_row_count}'


def make_input_embedding(num_embeddings, embedding_dim, *, environ=None, pp_group=None):
    """The model seam's target: host layer on a selected stage, stock layer elsewhere."""
    environ = os.environ if environ is None else environ
    mode = host_embed_mode(environ)
    if mode != '0':
        if pp_group is None:
            from vllm.distributed import get_pp_group
            pp_group = get_pp_group()
        if stage_selected(mode, pp_group.is_first_rank, pp_group.is_last_rank):
            rows, ids = hot_row_config(environ)
            return HostVocabParallelEmbedding(num_embeddings, embedding_dim,
                                              hot_rows=rows, hot_ids=ids)
    return VocabParallelEmbedding(num_embeddings, embedding_dim)
