"""Declarative serving profiles and tuning knobs for latest vLLM (b338d2085f+).

Maps one flat, validated ServeProfile JSON (+ optional --set key=val overrides) directly
to standard vLLM CLI arguments and environment variables, writing effective-config.json
so every speed, memory, topology, MTP, and prefill-lane knob is explicit and auditable.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

# Hardware SM split alignment granularity by CUDA compute capability major.minor.
# NVIDIA cuDevSmResourceSplitByCount aligns to 2 SMs on Ampere/Ada (sm_86/sm_89)
# and 8 SMs on Hopper/Blackwell (sm_90/sm_100+).
_SM_ALIGNMENT_BY_CAP: dict[tuple[int, int], int] = {
    (8, 0): 2,
    (8, 6): 2,
    (8, 9): 2,
    (9, 0): 8,
    (10, 0): 8,
    (12, 0): 8,
}


def sm_alignment_for_capability(major: int, minor: int) -> int:
    if (major, minor) in _SM_ALIGNMENT_BY_CAP:
        return _SM_ALIGNMENT_BY_CAP[(major, minor)]
    return 8 if major >= 9 else 2


def resolve_sm_split(
    total_sms: int,
    decode_fraction: float,
    compute_capability: tuple[int, int],
) -> tuple[int, int]:
    """Resolve an arch-aligned (decode_sms, prefill_sms) pair from a fraction."""
    if total_sms <= 0:
        raise ValueError(f"total_sms must be positive, got {total_sms}")
    if not (0.0 < decode_fraction < 1.0):
        raise ValueError(f"decode_fraction must be in (0, 1), got {decode_fraction}")
    align = sm_alignment_for_capability(*compute_capability)
    raw = max(align, int(round(total_sms * decode_fraction)))
    decode_sms = max(align, (raw // align) * align)
    if decode_sms >= total_sms:
        decode_sms = total_sms - align
    prefill_sms = total_sms - decode_sms
    if decode_sms < align or prefill_sms <= 0:
        raise ValueError(
            f"cannot partition {total_sms} SMs at alignment {align} for fraction {decode_fraction}"
        )
    return decode_sms, prefill_sms


@dataclass(frozen=True)
class ServeProfile:
    # Model & serving identity
    name: str
    model: str
    served_model_names: tuple[str, ...] = ()
    dtype: str = "bfloat16"
    host: str = "127.0.0.1"
    port: int = 8001

    # Topology (derived dynamically; never hardcoded to TP2xPP2)
    tp: int = 2
    pp: int = 1
    enable_expert_parallel: bool = True
    pp_layer_partition: tuple[int, ...] = ()
    gpu_order: tuple[int, ...] = ()

    # Context, batching & prefix caching
    max_model_len: int = 200000
    max_num_seqs: int = 8
    max_num_batched_tokens: int = 1024
    block_size: int | None = None
    enable_prefix_caching: bool = True
    prefix_match_unit: int | None = None
    enable_mamba_shared_prefix_checkpoint: bool = False
    enable_chunked_prefill: bool = True

    # Memory & KV tier ("gpu_resident" | "hisparse")
    kv_tier: str = "gpu_resident"
    kv_cache_dtype: str = "auto"
    mamba_ssm_cache_dtype: str | None = None
    gpu_memory_utilization: float | None = None
    kv_cache_memory_bytes: int | None = None
    hisparse_host_pool_gib: float | None = None
    hisparse_device_buffer_size: int | None = None
    hisparse_eager_host_mirror: bool = True
    sparse_indexer_max_logits_mb: int | None = None
    enable_prompt_tokens_details: bool = False
    engram_cpu_offload: bool = False

    # Speculative decoding (MTP) — cleanly toggleable on every topology
    mtp_enabled: bool = False
    mtp_num_tokens: int = 1
    mtp_draft_model: str | None = None
    mtp_draft_lm_head_quantization: str | None = None

    # Spatial green-context prefill/decode overlap (keeps decoders streaming during long prefills)
    prefill_lane_enabled: bool = True
    prefill_lane_min_tokens: int = 4096
    prefill_lane_chunk_tokens: int = 4096
    prefill_lane_decode_sm_fraction: float = 0.50
    prefill_lane_decode_overlap_sms: int = 0
    prefill_lane_fold_tail: bool = False
    prefill_lane_yield_max_new_tokens: int = 8192
    prefill_lane_yield_handback_steps: int = 16
    prefill_lane_fast_handback: bool = True
    prefill_lane_bulk_shortest_first: bool = True
    prefill_lane_green_lib: str | None = None

    # CUDA graphs, parsers & multimodal ("off" | "native" | "external_embeds")
    cudagraph_mode: str = "FULL_DECODE_ONLY"
    cudagraph_capture_sizes: tuple[int, ...] = (1, 2, 3, 4, 6, 8)
    vision_mode: str = "off"
    reasoning_parser: str | None = "qwen3"
    tool_call_parser: str | None = "qwen3_coder"
    max_logprobs: int = 20

    # Extra explicit escape hatches (kept small and visible)
    extra_args: tuple[str, ...] = ()
    extra_env: dict[str, str] = field(default_factory=dict)

    def validate(self, model_config: dict[str, Any] | None = None) -> None:
        if self.tp < 1 or self.pp < 1:
            raise ValueError(f"tp and pp must be >= 1, got tp={self.tp}, pp={self.pp}")
        world = self.tp * self.pp
        if self.gpu_order and len(self.gpu_order) != world:
            raise ValueError(
                f"gpu_order length ({len(self.gpu_order)}) must equal tp*pp ({world})"
            )
        if self.pp == 1 and self.pp_layer_partition:
            raise ValueError("pp_layer_partition must be empty when pp == 1")
        if self.pp > 1 and self.pp_layer_partition and len(self.pp_layer_partition) != self.pp:
            raise ValueError(
                f"pp_layer_partition length ({len(self.pp_layer_partition)}) must equal pp ({self.pp})"
            )
        if self.kv_tier not in ("gpu_resident", "hisparse"):
            raise ValueError(f"kv_tier must be 'gpu_resident' or 'hisparse', got {self.kv_tier!r}")
        if self.kv_tier == "hisparse":
            if self.hisparse_host_pool_gib is None or self.hisparse_host_pool_gib <= 0:
                raise ValueError("hisparse_host_pool_gib must be > 0 when kv_tier == 'hisparse'")
        elif self.hisparse_host_pool_gib is not None or self.hisparse_device_buffer_size is not None:
            raise ValueError("hisparse_* options require kv_tier == 'hisparse'")
        if self.block_size is not None and self.prefix_match_unit is not None:
            if self.block_size % self.prefix_match_unit != 0:
                raise ValueError(
                    f"block_size ({self.block_size}) must be divisible by prefix_match_unit ({self.prefix_match_unit})"
                )
        if self.mtp_enabled and self.mtp_num_tokens < 1:
            raise ValueError("mtp_num_tokens must be >= 1 when mtp_enabled is True")
        if self.prefill_lane_enabled:
            if self.prefill_lane_chunk_tokens < 256:
                raise ValueError("prefill_lane_chunk_tokens must be >= 256")
            if not (0.0 < self.prefill_lane_decode_sm_fraction < 1.0):
                raise ValueError(
                    f"prefill_lane_decode_sm_fraction must be in (0, 1), got {self.prefill_lane_decode_sm_fraction}"
                )
            if self.prefill_lane_decode_overlap_sms < 0:
                raise ValueError(
                    f"prefill_lane_decode_overlap_sms must be >= 0, got {self.prefill_lane_decode_overlap_sms}"
                )
        if self.vision_mode not in ("off", "native", "external_embeds"):
            raise ValueError(f"invalid vision_mode: {self.vision_mode!r}")

        if model_config is not None:
            tc = model_config.get("text_config", model_config)
            n_heads = tc.get("num_attention_heads")
            n_kv = tc.get("num_key_value_heads")
            n_layers = tc.get("num_hidden_layers")
            if n_heads and n_heads % self.tp != 0:
                raise ValueError(f"num_attention_heads ({n_heads}) not divisible by tp ({self.tp})")
            if n_kv and not (n_kv % self.tp == 0 or self.tp % n_kv == 0):
                raise ValueError(
                    f"num_key_value_heads ({n_kv}) incompatible with tp ({self.tp})"
                )
            if n_layers and self.pp_layer_partition and sum(self.pp_layer_partition) != n_layers:
                raise ValueError(
                    f"sum(pp_layer_partition)={sum(self.pp_layer_partition)} != num_hidden_layers ({n_layers})"
                )

    def _kv_transfer_config(self) -> dict[str, Any] | None:
        connectors: list[dict[str, Any]] = []
        if self.kv_tier == "hisparse":
            connectors.append(
                {
                    "kv_connector": "HiSparseConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {
                        "host_pool_gib": self.hisparse_host_pool_gib,
                    },
                }
            )
        if self.prefill_lane_enabled:
            pl_extra: dict[str, Any] = {
                "min_tokens": self.prefill_lane_min_tokens,
                "chunk_tokens": self.prefill_lane_chunk_tokens,
                "decode_sm_fraction": self.prefill_lane_decode_sm_fraction,
                "yield_max_new_tokens": self.prefill_lane_yield_max_new_tokens,
                "yield_handback_steps": self.prefill_lane_yield_handback_steps,
                "fast_handback": self.prefill_lane_fast_handback,
                "bulk_shortest_first": self.prefill_lane_bulk_shortest_first,
                "green_lib": self.prefill_lane_green_lib,
            }
            if self.prefill_lane_decode_overlap_sms > 0:
                pl_extra["decode_overlap_sms"] = self.prefill_lane_decode_overlap_sms
            if self.prefill_lane_fold_tail:
                pl_extra["fold_tail"] = True
            connectors.append(
                {
                    "kv_connector": "PrefillLaneConnector",
                    "kv_connector_module_path": "flash_next.prefill_lane.connector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": pl_extra,
                }
            )
        if not connectors:
            return None
        if len(connectors) == 1:
            return connectors[0]
        return {
            "kv_connector": "MultiConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"connectors": connectors},
        }

    def render(
        self,
        *,
        model_config: dict[str, Any] | None = None,
        device_sms: int | None = None,
        compute_capability: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        """Validate and render exact vllm CLI argv, env vars, and effective config."""
        self.validate(model_config=model_config)
        args: list[str] = ["vllm", "serve", self.model]
        if self.served_model_names:
            args.extend(["--served-model-name", *self.served_model_names])
        args.extend(
            [
                "--tensor-parallel-size",
                str(self.tp),
                "--pipeline-parallel-size",
                str(self.pp),
                "--dtype",
                self.dtype,
                "--kv-cache-dtype",
                self.kv_cache_dtype,
                "--max-model-len",
                str(self.max_model_len),
                "--max-num-seqs",
                str(self.max_num_seqs),
                "--max-num-batched-tokens",
                str(self.max_num_batched_tokens),
                "--max-logprobs",
                str(self.max_logprobs),
                "--host",
                self.host,
                "--port",
                str(self.port),
            ]
        )
        if self.mamba_ssm_cache_dtype is not None:
            args.extend(["--mamba-ssm-cache-dtype", self.mamba_ssm_cache_dtype])
        if self.enable_prompt_tokens_details:
            args.append("--enable-prompt-tokens-details")
        if self.enable_expert_parallel and (self.tp * self.pp) > 1:
            args.append("--enable-expert-parallel")
        if self.block_size is not None:
            args.extend(["--block-size", str(self.block_size)])
        if self.gpu_memory_utilization is not None:
            args.extend(["--gpu-memory-utilization", str(self.gpu_memory_utilization)])
        if self.kv_cache_memory_bytes is not None:
            args.extend(["--kv-cache-memory-bytes", str(self.kv_cache_memory_bytes)])
        args.append("--enable-prefix-caching" if self.enable_prefix_caching else "--no-enable-prefix-caching")
        if self.prefix_match_unit is not None:
            args.extend(["--prefix-match-unit", str(self.prefix_match_unit)])
        if self.enable_mamba_shared_prefix_checkpoint:
            args.append("--enable-mamba-shared-prefix-checkpoint")
        if self.enable_chunked_prefill:
            args.append("--enable-chunked-prefill")
        if self.engram_cpu_offload:
            args.extend(["--engram-config", json.dumps({"cpu_offload": True}, separators=(",", ":"))])
        if self.kv_tier == "hisparse":
            hs_cfg: dict[str, Any] = {"eager_host_mirror": self.hisparse_eager_host_mirror}
            if self.hisparse_device_buffer_size is not None:
                hs_cfg["device_buffer_size"] = self.hisparse_device_buffer_size
            args.extend(["--attention-config", json.dumps({"hisparse_config": hs_cfg}, separators=(",", ":"))])

        kv_cfg = self._kv_transfer_config()
        if kv_cfg is not None:
            args.extend(["--kv-transfer-config", json.dumps(kv_cfg, separators=(",", ":"))])
        if self.prefill_lane_enabled:
            args.extend(["--worker-extension-cls", "flash_next.prefill_lane.worker_ext.PrefillLaneWorkerExtension"])

        if self.mtp_enabled:
            spec_cfg: dict[str, Any] = {
                "method": "mtp",
                "num_speculative_tokens": self.mtp_num_tokens,
            }
            if self.mtp_draft_model:
                spec_cfg["model"] = self.mtp_draft_model
            if self.mtp_draft_lm_head_quantization:
                spec_cfg["draft_lm_head_quantization"] = self.mtp_draft_lm_head_quantization
            args.extend(["--speculative-config", json.dumps(spec_cfg, separators=(",", ":"))])

        comp_cfg = {
            "mode": 0,
            "cudagraph_mode": self.cudagraph_mode,
            "cudagraph_capture_sizes": list(self.cudagraph_capture_sizes),
        }
        args.extend(["--compilation-config", json.dumps(comp_cfg, separators=(",", ":"))])

        if self.vision_mode == "off":
            args.append("--language-model-only")
        elif self.vision_mode == "external_embeds":
            args.extend(
                [
                    "--enable-mm-embeds",
                    "--limit-mm-per-prompt",
                    json.dumps({"image": 0, "video": 0}, separators=(",", ":")),
                    "--mm-processor-cache-gb",
                    "0",
                    "--skip-mm-profiling",
                ]
            )

        if self.reasoning_parser:
            args.extend(["--reasoning-parser", self.reasoning_parser])
        if self.tool_call_parser:
            args.extend(["--enable-auto-tool-choice", "--tool-call-parser", self.tool_call_parser])
        args.extend(self.extra_args)

        env: dict[str, str] = {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "OMP_NUM_THREADS": "1",
        }
        if self.gpu_order:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in self.gpu_order)
        if self.pp > 1 and self.pp_layer_partition:
            env["VLLM_PP_LAYER_PARTITION"] = ",".join(str(x) for x in self.pp_layer_partition)
        if self.vision_mode == "external_embeds":
            env["FLASH_ANTHROPIC_EMBEDS"] = "1"
        if self.pp > 1 and self.mtp_enabled:
            env["FLASH_PP_MTP_OWN_EMBED"] = "1"
        if self.kv_tier == "hisparse" and self.pp > 1:
            env["FLASH_HISPARSE_ALLOW_PP"] = "1"
        if self.sparse_indexer_max_logits_mb is not None:
            env["VLLM_SPARSE_INDEXER_MAX_LOGITS_MB"] = str(self.sparse_indexer_max_logits_mb)
        env.update(self.extra_env)

        derived: dict[str, Any] = {
            "world_size": self.tp * self.pp,
            "pp_active": self.pp > 1,
            "plugin_hooks_active": {
                "pp_mtp_own_embed": self.pp > 1 and self.mtp_enabled,
                "hisparse_allow_pp": self.kv_tier == "hisparse" and self.pp > 1,
                "anthropic_external_embeds": self.vision_mode == "external_embeds",
            },
        }
        if self.prefill_lane_enabled and device_sms and compute_capability:
            derived["resolved_sm_splits"] = {
                "overlap": resolve_sm_split(device_sms, self.prefill_lane_decode_sm_fraction, compute_capability),
                "alignment": sm_alignment_for_capability(*compute_capability),
            }

        return {
            "profile": asdict(self),
            "derived": derived,
            "env": env,
            "argv": args,
        }


def _coerce_value(field_type: str, raw: str) -> Any:
    if raw.lower() in ("null", "none"):
        return None
    if "bool" in field_type:
        if raw.lower() in ("1", "true", "yes", "on"):
            return True
        if raw.lower() in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"invalid boolean value: {raw!r}")
    if "tuple[int" in field_type:
        return tuple(int(x.strip()) for x in raw.split(",") if x.strip())
    if "tuple[str" in field_type:
        return tuple(x.strip() for x in raw.split(",") if x.strip())
    if "dict[" in field_type:
        return json.loads(raw)
    if "int" in field_type:
        return int(raw)
    if "float" in field_type:
        return float(raw)
    return raw


def load_profile(path: Path | str, overrides: list[str] | None = None) -> ServeProfile:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    field_map = {f.name: f for f in fields(ServeProfile)}
    unknown = set(raw) - set(field_map)
    if unknown:
        raise ValueError(f"unknown profile fields: {sorted(unknown)}")
    for k, v in list(raw.items()):
        if isinstance(v, list) and "tuple[" in str(field_map[k].type):
            raw[k] = tuple(v)
    for item in overrides or ():
        if "=" not in item:
            raise ValueError(f"override must be key=value, got {item!r}")
        k, v = item.split("=", 1)
        if k not in field_map:
            raise ValueError(f"unknown override field: {k!r}")
        raw[k] = _coerce_value(str(field_map[k].type), v)
    return ServeProfile(**raw)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Validate and render a Flash-Next v2 ServeProfile.")
    p.add_argument("--profile", type=Path, required=True)
    p.add_argument("--set", dest="overrides", action="append", default=[], help="Override key=value")
    p.add_argument("--model-config", type=Path, help="Optional HF config.json for geometry checks")
    p.add_argument("--device-sms", type=int, help="Optional GPU SM count for green-ctx split preview")
    p.add_argument("--compute-cap", help="Optional SM capability, e.g. 8.6 or 9.0")
    p.add_argument("--effective-out", type=Path, help="Write effective-config.json to this path")
    ns = p.parse_args(argv)

    model_cfg = json.loads(ns.model_config.read_text(encoding="utf-8")) if ns.model_config else None
    cap = tuple(int(x) for x in ns.compute_cap.split(".")) if ns.compute_cap else None
    if cap is not None and len(cap) != 2:
        raise ValueError("--compute-cap must be major.minor, e.g. 8.6")

    prof = load_profile(ns.profile, ns.overrides)
    rendered = prof.render(model_config=model_cfg, device_sms=ns.device_sms, compute_capability=cap)
    text = json.dumps(rendered, indent=2) + "\n"
    if ns.effective_out:
        ns.effective_out.parent.mkdir(parents=True, exist_ok=True)
        ns.effective_out.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
