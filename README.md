# crazydiamond-on-ampere (`flash-next-v2`)

Zero-patch vLLM plugin and CUDA green-context prefill lane for a **custom 4 × RTX 3090 config (96 GB VRAM)** — serving **Qwen3.8-Flash-Next (W4A16 AutoRound)** at **8 × 200k context**, up to **~2,000 agent turns/h**, **~6,700 tok/s** background prefill, and **>800 tok/s** peak aggregate decode with **MTP-2** and **HiSparse host-RAM KV**.

---

## Performance Grid

Measured on **4 × RTX 3090** (`TP2 × PP2`, `EP2`, one card PCIe x8), **Intel/Qwen3.8-Flash-Next-W4A16-AutoRound**, FP8 KV + 40 GiB HiSparse host KV pool, **MTP-2**, and 42-SM green-context decode/prefill overlap (`v2` release `r2p2` / `r2o` / `r2l`).

| Streams | Workload & Context | Aggregate Decode | Per-Stream Decode | Prefill / TTFT | ITL (p50 / p99) | Notes |
|---:|---|---:|---:|---|---|---|
| **1** | Solo cold prompt (`64k` / `107k` / `180k`) | **115–154 tok/s** | **115–154 tok/s** | **6,650–6,790 tok/s** (`9.6` / `15.8` / `27.1 s`) | `15–17 ms` / `17 ms` | Background prefill lane |
| **1** | Warm prefix append on `41k` (`+256` / `+1k` / `+2k`) | **138–173 tok/s** | **138–173 tok/s** | **0.47 / 0.73 / 0.88 s** TTFT | `11–16 ms` / `17–23 ms` | Host + GPU prefix reuse |
| **1 + 1** | 1 decoder during `61k` background prefill | **126 tok/s** | **126 tok/s** | **6,988 tok/s** lane (`0.28 s` decoder TTFT) | `24 ms` / `28 ms` | 42-SM decode green context |
| **3 + 1** | 3 decoders + 1 concurrent `64k` prefill | **~304 tok/s** | **99–103 tok/s** | **6,750 tok/s** lane (`9.5 s` long TTFT) | `30 ms` / `37–42 ms` | Max decoder gap `87 ms` |
| **6** | Live production batch (avg `3.4k` in / `368` out) | **365 avg / 555 peak** | **~61–93 tok/s** | **3,364 tok/s** eff. (`0.93 s` TTFT p50) | `24 ms` p50 | `3,570 req/h`, MTP `2.36×` |
| **7–8** | Live mixed production (KV `63–69%`) | **469–513 tok/s** | **~62–73 tok/s** | Mixed text + vision | — | MTP `2.30–2.48×` |
| **8 agents** *(~4–5 active)* | Coding replay (`60k–195k` ctx, `0.5k–5k` appends, `1–5 s` tool think) | **316–336 tok/s** *(sustained; 534 peak)* | **71–73 tok/s** *(p50 active)* | Append **1.90 s** p50 / **3.08 s** p95 | `29 ms` / `349 ms` | **1,893–2,008 turns/h**, `99.4%` prefix hit |
| **8** | `8 × 200k` max-context hold (`168k` in + `32k` out) | **814 tok/s** *(synth)* / **584–699** *(ramp)* | **102 tok/s** *(73–87 ramp)* | **~6,200 tok/s** per `168k` stream (`~27 s`) | `0` preemptions | MTP `2.63×` synth; `41–46 tok/s/stream` while loading `168k` |

### Evolution on the Same 4 × RTX 3090 Box (8-Agent Coding Replay)

| Engine | Turns / hour | Append TTFT (p50) | Per-Stream Decode (p50) | Patched vLLM Core Files |
|---|---:|---:|---:|---:|
| **Flash-Next v2 (`v2/`, MTP-2)** | **1,893–2,008** | **1.90 s** | **71–73 tok/s** | **0** (upstream plugin) |
| Legacy SB2 (`packet/`, MTP off) | 965 | 2.3 s | ~56 tok/s | 21 |
| Legacy Build-6 (`packet/`, MTP off) | 830 | 2.3 s | ~56 tok/s | 21 |
| Strata 0.2.20 (MTP off) | 225–285 | — | 83–96 *(1 stream)* | — |

*Note: v2 runs upstream vLLM MTP-2 (`num_speculative_tokens=2`); legacy SB2, Build-6, and Strata ran without MTP.*

---

## How `v2` Works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/approach-dark.svg">
  <img alt="Three rows with the same model weights and the same KV cache. Offloading engines keep part of the weights, and in some engines the KV cache, in CPU RAM; this engine keeps all weights on the GPUs and the KV cache in host RAM; stock engines without host KV need GPUs big enough for both." src="docs/img/approach-light.svg">
</picture>

1. **Zero patched vLLM files** — ships as a standard `vllm.general_plugins` package (`v2/flash_next/`) on top of upstream vLLM (`v0.35+`), reusing upstream `Qwen4Moe`, `HiSparseConnector`, `overlap_ba_proj`, `PPMissingLayer`, and MTP-2.
2. **Green-context background prefill lane** — `PrefillLaneConnector` (`WAITING_FOR_REMOTE_KVS`) + `flash_green_ctx.so` splits GPU SMs (`42` decode / remainder prefill on RTX 3090) so long `60k–180k` prefills run in the background without stalling active decoders.
3. **Host-RAM KV tiering** — pairs `HiSparseConnector` (`40 GiB` pinned host pool, `6,656`-token device buffer) with lockstep rank-deduped worker acks so `8 × 200k` conversations stay resident with `99.4%` prefix hit rates and zero preemptions.
4. **Topology-agnostic profiles** — 1-field-editable JSON profiles (`v2/profiles/`) covering `TP2×PP2` (4×3090), `TP2`, and `TP4` across `SM_86`–`SM_100`.
5. **Multimodal & reliability guards** — clean foreground bypass for multimodal prompts over the lane threshold (preventing MRoPE/image splice corruption), serialized `persistent_topk` launch guard on SM86, and failure/cancel ack isolation with `HiSparse`.

---

## Quick Start

**Prerequisites:** 4 × RTX 3090 (96 GB VRAM), NVIDIA driver `>= 550` (CUDA `12.4+` for green contexts), `>= 128 GB` host RAM (40 GiB pinned HiSparse KV + Engram CPU offload), and `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` downloaded locally.

```bash
# 1. Build the v2 image (compiles flash_green_ctx.so + runs offline test suite)
cd v2
docker build -f docker/Dockerfile -t flash-next-v2 .
# (If the pinned vLLM nightly tag rotates, pass --build-arg VLLM_BASE_IMAGE=<vllm-image>.)

# 2. Launch the 4x RTX 3090 profile (TP2xPP2, MTP-2, 8x200k) on :8000
docker run --rm --gpus all --ipc=host --ulimit memlock=-1 \
  -v /path/to/Qwen3.8-Flash-Next-W4A16-AutoRound:/model:ro \
  -p 8000:8000 \
  flash-next-v2 \
  /opt/flash-next-v2/run.sh --set host=0.0.0.0 --set port=8000

# Preview the exact env + vllm serve command without launching (or tune any field)
./run.sh --dry-run --set mtp_enabled=false --set prefill_lane_decode_overlap_sms=48
```

*Text works out of the box; for images, pair with [`gateway/`](gateway/) (default `vision_mode=external_embeds`) or override `--set vision_mode=native` (or `off`). On boxes with a slower PCIe slot, reorder GPUs with `--set gpu_order=0,2,1,3`.*

---

## Repository Layout

- [`v2/`](v2/) — **Current Flash-Next v2 engine**: `flash_next/` plugin & green-context prefill lane, `profiles/`, `docker/Dockerfile`, `ops/fit200k_clean.py`, and offline `tests/`.
- [`gateway/`](gateway/) — External multimodal vision encoder gateway (offloads vision encoding to a separate GPU).
- [`packet/`](packet/) — Archived v1 (`SB2` / `build-6`) overlay and manifests (see [`PROVENANCE.md`](PROVENANCE.md)).
- [`docs/`](docs/) — V2 refactor architecture notes.

## License

Apache License 2.0 ([`LICENSE`](LICENSE)). See [`NOTICE`](NOTICE) for upstream vLLM attributions and prior-art credits (vLLM QSA/HiSparse, Strata, Nexus, MuxWise).
