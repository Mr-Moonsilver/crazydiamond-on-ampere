"""M16: exact per-chunk transient release. No kernel, value or order of work changes; every lever is default off.

(a) FLASH_M16_LAYER_RELEASE  ``QsaPrefillOperation.end_layer`` drops the layer's activation owners (producer
    key/value, attention consumer q/rows/acc/max/norm/out); the QSA driver drops its ``attn_state`` before the
    layer's MoE step.  Sources, arenas, tables, holds, scratch and every event stay until ``release()``.
(b) FLASH_M16_RESIDUAL_DROP  the QSA driver drops the lane's previous HC state once the layer pre has read it.
(c) FLASH_M16_DRAFT_FREE     the MTP draft store frees its temporaries once read.
(d) FLASH_M16_MARLIN_WS      Marlin ``workspace1`` (M*topk, max(N, K)) -> (M*topk, N): the bytes
    ``fused_marlin_moe`` reads as intermediate_cache2; the fused output (M, K) still fits the shared buffer.

(a), (b) and (c) free tensors that only the lane's compute stream reads; the caching allocator hands a freed
block only to a later allocation on the same stream, so stream order covers every reuse.  Nothing here waits,
queries an event or reads back.
"""
import logging
import os

LAYER_RELEASE_ENV = 'FLASH_M16_LAYER_RELEASE'
RESIDUAL_DROP_ENV = 'FLASH_M16_RESIDUAL_DROP'
DRAFT_FREE_ENV = 'FLASH_M16_DRAFT_FREE'
MARLIN_WS_ENV = 'FLASH_M16_MARLIN_WS'
ENVS = (LAYER_RELEASE_ENV, RESIDUAL_DROP_ENV, DRAFT_FREE_ENV, MARLIN_WS_ENV)
LOG_LINE = 'flash-s5 m16-levers '


class M16Error(ValueError):
    pass


def switch(name, env=None):
    """'0' (default) or '1'; anything else refuses the start."""
    if name not in ENVS:
        raise M16Error('unknown M16 switch ' + str(name))
    env = os.environ if env is None else env
    value = env.get(name, '0')
    if value not in ('0', '1'):
        raise M16Error(name + ' must be 0 or 1')
    return value == '1'


def device_switches(env=None):
    """The QSA device's (a), (b), (c) switches, read once at worker start."""
    return switch(LAYER_RELEASE_ENV, env), switch(RESIDUAL_DROP_ENV, env), switch(DRAFT_FREE_ENV, env)


def settings(env=None):
    return {name: switch(name, env) for name in ENVS}


def _marlin_experts():
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExperts
    return MarlinExperts


def install_marlin_workspace(env=None, experts_cls=None, logger=None):
    """(d) at worker init, before load_model and the stock profile run sizes the shared workspace.

    Wraps ``workspace_shapes``: the original runs first and must return the pinned layout
    ((M*topk, max(N, K)), workspace2, (M, K)); only workspace1's width changes, to N.  ``fused_marlin_moe``
    resizes intermediate_cache2 to (M*topk, N) from offset 0 of that buffer, so it reads the same elements.
    The LoRA path keeps the original shapes.  Idempotent.  Off: nothing is imported.
    """
    values = os.environ if env is None else env
    if not switch(MARLIN_WS_ENV, values):
        return None
    cls = _marlin_experts() if experts_cls is None else experts_cls
    current = cls.workspace_shapes
    if getattr(current, '_flash_m16', False) is True:
        return current
    original = current

    def workspace_shapes(self, M, N, K, topk, *args, **kwargs):
        shapes = original(self, M, N, K, topk, *args, **kwargs)
        if getattr(self, '_lora_context', None) is not None:
            return shapes
        workspace1, workspace2, output = shapes
        if tuple(workspace1) != (M * topk, max(N, K)) or tuple(output) != (M, K):
            raise M16Error('Marlin workspace shapes differ from the pinned layout: %r' % (shapes,))
        return (M * topk, N), workspace2, output

    workspace_shapes._flash_m16 = True
    workspace_shapes._flash_m16_original = original
    cls.workspace_shapes = workspace_shapes
    (logger or logging.getLogger(__name__)).info(LOG_LINE + 'marlin-workspace=1 pid=%d', os.getpid())
    return workspace_shapes


def startup(env=None, experts_cls=None, logger=None):
    """Worker init: validate all four switches (a bad value refuses the start), log them once, install (d)."""
    values = os.environ if env is None else env
    state = settings(values)
    (logger or logging.getLogger(__name__)).info(
        LOG_LINE + 'a=%d b=%d c=%d d=%d pid=%d', *(int(state[name]) for name in ENVS), os.getpid())
    install_marlin_workspace(values, experts_cls=experts_cls, logger=logger)
    return state


__all__ = ['DRAFT_FREE_ENV', 'ENVS', 'LAYER_RELEASE_ENV', 'LOG_LINE', 'M16Error', 'MARLIN_WS_ENV',
           'RESIDUAL_DROP_ENV', 'device_switches', 'install_marlin_workspace', 'settings', 'startup', 'switch']
