#!/usr/bin/env bash
# Offline multi-arch build for flash_green_ctx.so (works on CPU inside any CUDA 12.8+/13.x container).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SRC="$HERE/flash_green_ctx.cu"
OUT="${1:-$HERE/flash_green_ctx.so}"
NVCC="${NVCC:-nvcc}"

# Default fatbin covers Ampere (sm_86), Ada (sm_89), Hopper (sm_90) + PTX fallback for Blackwell (sm_100/120).
GENCODES="${GENCODES:-arch=compute_86,code=sm_86 arch=compute_89,code=sm_89 arch=compute_90,code=sm_90 arch=compute_90,code=compute_90}"
gen_flags=()
for g in $GENCODES; do
  gen_flags+=(--generate-code="$g")
done

# Support linking against libcuda stub in CPU-only container builds.
STUB_DIR=""
for d in /usr/local/cuda/lib64/stubs /usr/lib/x86_64-linux-gnu; do
  if [[ -f "$d/libcuda.so" ]]; then STUB_DIR="$d"; break; fi
done
lib_flags=(-lcuda)
[[ -n "$STUB_DIR" ]] && lib_flags=(-L"$STUB_DIR" -lcuda)

"$NVCC" -O2 -std=c++17 -shared -Xcompiler=-fPIC \
  "${gen_flags[@]}" \
  --cudart=shared \
  "$SRC" -o "$OUT" "${lib_flags[@]}"
sha256sum "$OUT"
