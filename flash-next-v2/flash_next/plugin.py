"""Minimal vLLM general plugin (entry point: vllm.general_plugins).

Applies ONLY the two verified runtime gaps in upstream vLLM b338d2085f:
1. PP > 1 + MTP: sets Qwen4ExpMTP.has_own_embed_tokens = True so eagle/utils.py:105
   does not raise when target embed_tokens is PPMissingLayer on the last PP stage.
2. External vision gateway over Anthropic /v1/messages (FLASH_ANTHROPIC_EMBEDS=1):
   passes pre-computed image embeddings (`source.type == "flash_next_embeds"`).
"""

from __future__ import annotations

import os
from typing import Any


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


def register() -> dict[str, bool]:
    """Entry point invoked by vLLM load_general_plugins()."""
    applied: dict[str, bool] = {}
    if os.environ.get("FLASH_PP_MTP_OWN_EMBED") == "1":
        applied["pp_mtp_own_embed"] = _patch_qwen4_pp_mtp_embed()
    if os.environ.get("FLASH_ANTHROPIC_EMBEDS") == "1":
        applied["anthropic_external_embeds"] = _patch_anthropic_external_embeds()
    return applied
