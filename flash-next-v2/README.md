# flash-next-v2

Minimal, topology-agnostic execution layer and tuning profiles on top of latest upstream vLLM (`b338d2085f+`, `v0.35+`).

- **Zero bind-mounted vLLM core files** — reuses upstream `Qwen4Exp`/`Qwen4Moe`, `HiSparseConnector`, `overlap_ba_proj` (K1), `PPMissingLayer`, `DraftTokensHandler` (PR `#63219`), and `load_eagle_model`.
- **Clear, 1-field-editable tuning profiles** (`profiles/*.json`) validated at startup and recorded to `effective-config.json`.
- **MTP cleanly toggleable** on every topology (`--set mtp_enabled=true`).
- **Topology-agnostic green-context prefill lane** (`PrefillLaneConnector` via `WAITING_FOR_REMOTE_KVS` + `--worker-extension-cls` + multi-arch `flash_green_ctx.so`) so active decoders never stall when long prompts arrive—working across `TP1`, `TP2×PP1`, `TP4×PP1`, `TP2×PP2`, and `SM_86`/`SM_89`/`SM_90`/`SM_100`.

## Quick usage (offline render / tuning)

```bash
# Render TP2 Qwen4 35B-A3B profile (default MTP off, prefill lane on)
python3 -m flash_next.profile --profile profiles/tp2-qwen4-35b.json

# Toggle MTP on and tune green-context SM split in one command
python3 -m flash_next.profile \
  --profile profiles/tp2-qwen4-35b.json \
  --set mtp_enabled=true \
  --set prefill_lane_decode_sm_fraction=0.40 \
  --device-sms 132 --compute-cap 9.0 \
  --effective-out /tmp/effective-config.json

# Build multi-arch CUDA green-context helper inside your CUDA container
bash flash_next/native/build_green_helper.sh

# Run full offline CPU verification suite
python3 -m unittest discover -s tests -v
```
