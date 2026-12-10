"""vLLM general plugin (entry point: vllm.general_plugins).

Applies the verified runtime hooks for upstream vLLM b338d2085f+ (0 core files edited on disk):
1. PP > 1 + MTP (FLASH_PP_MTP_OWN_EMBED=1): sets Qwen4ExpMTP.has_own_embed_tokens = True so
   eagle/utils.py:105 does not raise when target embed_tokens is PPMissingLayer on PP1.
2. External vision gateway over Anthropic /v1/messages (FLASH_ANTHROPIC_EMBEDS=1):
   passes pre-computed image embeddings (`source.type == "flash_next_embeds"`).
3. HiSparse + PP > 1 (FLASH_HISPARSE_ALLOW_PP=1): lifts the pp==1 guard and aligns host-pool
   budgets across asymmetric PP stages (with/without MTP).
"""

from __future__ import annotations

import os
import sys
import threading
from typing import Any

_HISPARSE_PP_TLS = threading.local()


def _patch_qwen4_pp_mtp_embed() -> bool:
    """Allow Qwen4ExpMTP to keep its own embed_tokens when PP > 1."""
    try:
        from vllm.models.qwen4_exp.nvidia import mtp as qwen4_mtp
    except ImportError:
        return False
    cls = getattr(qwen4_mtp, "Qwen4ExpMTP", None)
    if cls is None or hasattr(cls, "has_own_embed_tokens"):
        return False
    cls.has_own_embed_tokens = True
    return True


def _patch_anthropic_external_embeds(serving_mod: Any | None = None) -> bool:
    """Pass pre-encoded `flash_next_embeds` blocks through Anthropic /v1/messages."""
    if serving_mod is None:
        try:
            from vllm.entrypoints.anthropic import serving as serving_mod
        except ImportError:
            return False

    cls = getattr(serving_mod, "AnthropicServingMessages", None)
    if cls is None or not hasattr(cls, "_convert_block"):
        return False
    if getattr(cls, "_flash_next_embeds_patched", False):
        return False

    orig_convert_block = cls._convert_block
    orig_convert_tool = cls._convert_user_tool_result

    def _convert_block(
        cls_or_self,
        block,
        role,
        content_parts,
        tool_calls,
        reasoning_parts,
        openai_messages,
    ):
        if (
            getattr(block, "type", None) == "image"
            and isinstance(getattr(block, "source", None), dict)
            and block.source.get("type") == "flash_next_embeds"
        ):
            content_parts.append(block.source["content"])
            return
        return orig_convert_block(block, role, content_parts, tool_calls, reasoning_parts, openai_messages)

    def _convert_user_tool_result(cls_or_self, block, openai_messages):
        content = getattr(block, "content", None)
        if isinstance(content, list):
            embed_parts: list[Any] = []
            filtered: list[Any] = []
            for item in content:
                src = item.get("source") if isinstance(item, dict) else getattr(item, "source", None)
                itype = item.get("type") if isinstance(item, dict) else getattr(item, "type", None)
                if itype == "image" and isinstance(src, dict) and src.get("type") == "flash_next_embeds":
                    embed_parts.append(src["content"])
                else:
                    filtered.append(item)
            if embed_parts:
                clone = type("_BlockProxy", (), {"content": filtered, "tool_use_id": getattr(block, "tool_use_id", "")})()
                orig_convert_tool(clone, openai_messages)
                openai_messages.append({"role": "user", "content": embed_parts})
                return
        return orig_convert_tool(block, openai_messages)

    cls._convert_block = classmethod(_convert_block)
    cls._convert_user_tool_result = classmethod(_convert_user_tool_result)
    cls._flash_next_embeds_patched = True
    return True


def _scale_hisparse_pp_host_budget(
    vllm_config: Any, groups: Any, host_budget: int, pp: int
) -> int:
    """Scale total host_budget per PP stage so every stage computes identical host_num_blocks."""
    source_groups = [g for g in groups if getattr(g, "host_resident", False)]
    if len(source_groups) != 1:
        return host_budget // pp
    stage_layers = len(getattr(source_groups[0], "kv_cache_specs", None) or ())
    total_layers = int(getattr(_HISPARSE_PP_TLS, "total_host_layers", 0) or 0)
    if total_layers <= 0:
        mc = getattr(vllm_config, "model_config", None)
        hf_text = getattr(mc, "hf_text_config", None) or getattr(mc, "hf_config", None)
        layer_types = getattr(hf_text, "layer_types", None)
        if layer_types:
            total_layers = sum(
                1
                for t in layer_types
                if t in ("full_attention", "qwen_sparse_attention", "sparse_attention")
            )
            if getattr(vllm_config, "speculative_config", None) is not None:
                total_layers += int(getattr(hf_text, "mtp_num_hidden_layers", 1) or 1)
    if stage_layers > 0 and total_layers >= stage_layers:
        # ((host_budget // total_layers) * stage_layers) // (stage_layers * B)
        # == (host_budget // total_layers) // B on every stage regardless of stage_layers.
        return (host_budget // total_layers) * stage_layers
    return host_budget // pp


def _patch_hisparse_allow_pp() -> bool:
    """Allow HiSparseConnector under PP > 1 and scale host_budget proportionally across stages."""
    try:
        from vllm.config import vllm as vllm_cfg_mod
        from vllm.config.attention import HiSparseConfig
        from vllm.config.compilation import CUDAGraphMode
        from vllm.config.kv_transfer import hisparse_host_pool_gib
        from vllm.platforms import current_platform
        from vllm.v1.core import kv_cache_planning as planning_mod
        from vllm.v1.hisparse import layout as hs_layout_mod
    except ImportError:
        return False

    cfg_cls = getattr(vllm_cfg_mod, "VllmConfig", None)
    if cfg_cls is None or getattr(cfg_cls, "_flash_hisparse_pp_patched", False):
        return False

    orig_post_init = cfg_cls.__post_init__

    def _post_init_with_hisparse_pp(self: Any) -> Any:
        pp = int(getattr(getattr(self, "parallel_config", None), "pipeline_parallel_size", 1) or 1)
        kt = getattr(self, "kv_transfer_config", None)
        ac = getattr(self, "attention_config", None)
        has_hs = (ac is not None and ac.hisparse_config is not None) or (
            kt is not None and hasattr(kt, "has_connector") and kt.has_connector("HiSparseConnector")
        )
        if pp <= 1 or not has_hs or ac is None:
            return orig_post_init(self)

        saved_hc = ac.hisparse_config
        ac.hisparse_config = None
        orig_has_conn = kt.has_connector if kt is not None else None
        if kt is not None and orig_has_conn is not None:
            kt.has_connector = lambda name: False if name == "HiSparseConnector" else orig_has_conn(name)
        try:
            res = orig_post_init(self)
        finally:
            if kt is not None and orig_has_conn is not None:
                kt.has_connector = orig_has_conn

        ac.hisparse_config = saved_hc if saved_hc is not None else HiSparseConfig()
        # Run every upstream HiSparse validation EXCEPT pipeline_parallel_size > 1.
        if current_platform.get_hisparse_backend_cls() is None:
            raise ValueError("The current platform does not support HiSparse.")
        if self.parallel_config.decode_context_parallel_size > 1:
            raise ValueError("HiSparse does not support decode context parallelism.")
        if self.compilation_config.cudagraph_mode == CUDAGraphMode.FULL:
            raise ValueError("HiSparse does not support cudagraph_mode=FULL.")
        if not self.scheduler_config.scheduler_reserve_full_isl:
            raise ValueError("HiSparse requires --scheduler-reserve-full-isl.")
        if hisparse_host_pool_gib(self.kv_transfer_config) is None:
            raise ValueError("HiSparse requires HiSparseConnector with host_pool_gib.")
        if self.scheduler_config.disable_hybrid_kv_cache_manager:
            raise ValueError("HiSparse requires the hybrid KV cache manager.")
        return res

    cfg_cls.__post_init__ = _post_init_with_hisparse_pp
    cfg_cls._flash_hisparse_pp_patched = True

    # Under PP (including asymmetric PP + MTP where PP1 holds the extra MTP QSA layer),
    # record the exact global host-resident layer count from get_kv_cache_configs() so
    # every stage scales host_budget proportionally and yields identical host_num_blocks.
    orig_get_configs = planning_mod.get_kv_cache_configs

    def _get_kv_cache_configs_pp(
        vllm_config: Any,
        layer_configs: Any,
        available_memory: Any,
        global_kv_cache_groups: Any,
    ) -> Any:
        host_groups = [
            g for g in global_kv_cache_groups if getattr(g, "host_resident", False)
        ]
        prev = getattr(_HISPARSE_PP_TLS, "total_host_layers", 0)
        _HISPARSE_PP_TLS.total_host_layers = (
            len(getattr(host_groups[0], "kv_cache_specs", None) or ())
            if len(host_groups) == 1
            else 0
        )
        try:
            return orig_get_configs(
                vllm_config, layer_configs, available_memory, global_kv_cache_groups
            )
        finally:
            _HISPARSE_PP_TLS.total_host_layers = prev

    planning_mod.get_kv_cache_configs = _get_kv_cache_configs_pp
    for mod in list(sys.modules.values()):
        d = getattr(mod, "__dict__", None)
        if isinstance(d, dict) and d.get("get_kv_cache_configs") is orig_get_configs:
            d["get_kv_cache_configs"] = _get_kv_cache_configs_pp

    orig_create = hs_layout_mod.create_hisparse_layout

    def _create_hisparse_layout_pp(vllm_config: Any, groups: Any, host_budget: int) -> Any:
        pp = int(getattr(getattr(vllm_config, "parallel_config", None), "pipeline_parallel_size", 1) or 1)
        if pp > 1:
            host_budget = _scale_hisparse_pp_host_budget(vllm_config, groups, host_budget, pp)
        return orig_create(vllm_config, groups, host_budget)

    hs_layout_mod.create_hisparse_layout = _create_hisparse_layout_pp
    return True


def register() -> dict[str, bool]:
    """Entry point invoked by vLLM load_general_plugins()."""
    import flash_next

    applied: dict[str, bool] = {}
    if os.environ.get("FLASH_PP_MTP_OWN_EMBED") == "1":
        applied["pp_mtp_own_embed"] = _patch_qwen4_pp_mtp_embed()
    if os.environ.get("FLASH_ANTHROPIC_EMBEDS") == "1":
        applied["anthropic_external_embeds"] = _patch_anthropic_external_embeds()
    if os.environ.get("FLASH_HISPARSE_ALLOW_PP") == "1":
        applied["hisparse_allow_pp"] = _patch_hisparse_allow_pp()
    print(
        f"[flash_next.plugin pid={os.getpid()}] pkg={getattr(flash_next, '__file__', None)} "
        f"plugin={__file__} applied={applied}",
        flush=True,
    )
    return applied
