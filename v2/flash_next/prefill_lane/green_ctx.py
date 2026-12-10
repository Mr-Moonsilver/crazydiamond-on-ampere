"""Arch-aware ctypes wrapper for flash_green_ctx.so (CUDA green contexts).

Accepts hardware-aligned SM counts from cuDevSmResourceSplitByCount (2 SMs on sm_86/89,
8 SMs on sm_90/100+) rather than asserting exact sm_86-only equality.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flash_next.profile import resolve_sm_split, sm_alignment_for_capability

EXPECTED_ABI = 1


class GreenContextError(RuntimeError):
    pass


@dataclass(frozen=True)
class GreenContextSplit:
    device: int
    total_sms: int
    compute_capability: tuple[int, int]
    requested_decode_sms: int
    decode_sms: int
    prefill_sms: int
    decode_stream_ptr: int
    prefill_stream_ptr: int
    decode_ctx_ptr: int
    prefill_ctx_ptr: int
    decode_overlap_sms: int = 0
    overlap_superset: bool | None = None
    overlap_with_prefill_sms: int = 0


_MAX_OVERLAP_PAIR_BYTES = 256 * 1024 * 1024


class GreenContextPair:
    """Owns one decode/prefill green-context pair (plus optional wider overlapping decode context)."""

    def __init__(self, lib: Any, handle: Any, split: GreenContextSplit, wide_handle: Any = None) -> None:
        self._lib = lib
        self._handle = handle
        self._wide_handle = wide_handle
        self.split = split
        self._decode_aux: list[int] = []
        self._prefill_aux: list[int] = []
        self._closed = False

    @staticmethod
    def _bind_abi(lib: Any) -> None:
        """Declare exact C ABI argtypes/restype to prevent 64-bit pointer truncation."""
        c_int_p = ctypes.POINTER(ctypes.c_int)
        c_u64_p = ctypes.POINTER(ctypes.c_uint64)
        sigs: dict[str, list[Any]] = {
            "s5_abi": [],
            "s5_device_info": [ctypes.c_int, c_int_p, c_int_p, c_int_p],
            "s5_create": [
                ctypes.c_int,
                ctypes.c_uint,
                ctypes.POINTER(ctypes.c_void_p),
                c_u64_p,
                c_u64_p,
                c_int_p,
                c_int_p,
                c_u64_p,
                c_u64_p,
            ],
            "s5_decode_aux_create": [ctypes.c_void_p, c_u64_p],
            "s5_decode_aux_destroy": [ctypes.c_void_p, ctypes.c_uint64],
            "s5_prefill_aux_create": [ctypes.c_void_p, c_u64_p],
            "s5_prefill_aux_destroy": [ctypes.c_void_p, ctypes.c_uint64],
            "s5_probe": [ctypes.c_uint64, ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64],
            "s5_close": [ctypes.c_void_p],
        }
        for name, argtypes in sigs.items():
            fn = getattr(lib, name, None)
            if fn is not None:
                fn.argtypes = argtypes
                fn.restype = ctypes.c_int

    @classmethod
    def create(
        cls,
        lib_path: Path | str,
        device: int,
        decode_fraction: float,
        decode_overlap_sms: int = 0,
    ) -> "GreenContextPair":
        lib = ctypes.CDLL(str(lib_path))
        cls._bind_abi(lib)
        abi = lib.s5_abi()
        if abi != EXPECTED_ABI:
            raise GreenContextError(f"flash_green_ctx ABI mismatch: got {abi}, expected {EXPECTED_ABI}")

        total_sms = ctypes.c_int()
        cc_maj = ctypes.c_int()
        cc_min = ctypes.c_int()
        rc = lib.s5_device_info(device, ctypes.byref(total_sms), ctypes.byref(cc_maj), ctypes.byref(cc_min))
        if rc != 0:
            raise GreenContextError(f"s5_device_info(dev={device}) failed: CUresult={rc}")

        cap = (cc_maj.value, cc_min.value)
        req_decode, _ = resolve_sm_split(total_sms.value, decode_fraction, cap)

        handle = ctypes.c_void_p()
        ds = ctypes.c_uint64()
        ps = ctypes.c_uint64()
        dc = ctypes.c_int()
        pc = ctypes.c_int()
        dctx = ctypes.c_uint64()
        pctx = ctypes.c_uint64()
        rc = lib.s5_create(
            device,
            ctypes.c_uint(req_decode),
            ctypes.byref(handle),
            ctypes.byref(ds),
            ctypes.byref(ps),
            ctypes.byref(dc),
            ctypes.byref(pc),
            ctypes.byref(dctx),
            ctypes.byref(pctx),
        )
        if rc != 0:
            raise GreenContextError(f"s5_create(dev={device}, req={req_decode}) failed: CUresult={rc}")

        align = sm_alignment_for_capability(*cap)
        if dc.value < req_decode or dc.value + pc.value != total_sms.value or dc.value % align != 0:
            lib.s5_close(handle)
            raise GreenContextError(
                f"invalid SM partition ({dc.value}+{pc.value} of {total_sms.value}, align={align}, req={req_decode})"
            )

        wide_handle: Any = None
        eff_dc = dc.value
        eff_ds = ds.value
        eff_dctx = dctx.value
        overlap_superset: bool | None = None
        overlap_with_p = 0
        if decode_overlap_sms:
            if (
                decode_overlap_sms <= dc.value
                or decode_overlap_sms >= total_sms.value
                or decode_overlap_sms % align != 0
            ):
                lib.s5_close(handle)
                raise GreenContextError(
                    f"invalid decode_overlap_sms={decode_overlap_sms} for base decode={dc.value}, "
                    f"total={total_sms.value}, align={align}"
                )
            import sys
            import torch

            torch.cuda.synchronize(device)
            free_before, _ = torch.cuda.mem_get_info(device)
            wh = ctypes.c_void_p()
            wds = ctypes.c_uint64()
            wps = ctypes.c_uint64()
            wdc = ctypes.c_int()
            wpc = ctypes.c_int()
            wdctx = ctypes.c_uint64()
            wpctx = ctypes.c_uint64()
            rc = lib.s5_create(
                device,
                ctypes.c_uint(decode_overlap_sms),
                ctypes.byref(wh),
                ctypes.byref(wds),
                ctypes.byref(wps),
                ctypes.byref(wdc),
                ctypes.byref(wpc),
                ctypes.byref(wdctx),
                ctypes.byref(wpctx),
            )
            if rc != 0:
                lib.s5_close(handle)
                raise GreenContextError(f"s5_create overlap(dev={device}, req={decode_overlap_sms}) failed: {rc}")
            torch.cuda.synchronize(device)
            free_after, _ = torch.cuda.mem_get_info(device)
            vram_drop = max(0, free_before - free_after)
            if vram_drop > _MAX_OVERLAP_PAIR_BYTES:
                lib.s5_close(wh)
                lib.s5_close(handle)
                raise GreenContextError(
                    f"overlap green-ctx pair VRAM drop {vram_drop / 1048576:.1f} MiB exceeds 256 MiB limit"
                )
            probe_fn = getattr(lib, "s5_probe", None)
            if probe_fn is None:
                lib.s5_close(wh)
                lib.s5_close(handle)
                raise GreenContextError("decode_overlap_sms requires s5_probe in flash_green_ctx.so")
            buf = torch.full((512,), -1, dtype=torch.int32, device=f"cuda:{device}")

            def _probe_sms(stream_ptr: int) -> set[int]:
                buf.fill_(-1)
                prc = probe_fn(
                    ctypes.c_uint64(int(buf.data_ptr())),
                    ctypes.c_int(512),
                    ctypes.c_uint64(stream_ptr),
                    ctypes.c_uint64(200000),
                )
                if prc != 0:
                    raise GreenContextError(f"s5_probe failed: cudaError={prc}")
                torch.cuda.synchronize(device)
                return {int(x) for x in buf.cpu().tolist() if x >= 0}

            try:
                base_d_sms = _probe_sms(ds.value)
                base_p_sms = _probe_sms(ps.value)
                wide_d_sms = _probe_sms(wds.value)
            except Exception:
                lib.s5_close(wh)
                lib.s5_close(handle)
                raise
            overlap_with_p = len(wide_d_sms & base_p_sms)
            overlap_superset = base_d_sms.issubset(wide_d_sms)
            if not (wide_d_sms & base_d_sms) or overlap_with_p == 0:
                lib.s5_close(wh)
                lib.s5_close(handle)
                raise GreenContextError(
                    f"overlap probe failed: base_d={len(base_d_sms)} base_p={len(base_p_sms)} "
                    f"wide_d={len(wide_d_sms)} overlap_p={overlap_with_p}"
                )
            print(
                f"[FLASH_GREEN_OVERLAP] dev={device} base={dc.value}/{pc.value} wide_d={wdc.value} "
                f"probed_d={len(wide_d_sms)} superset={overlap_superset} overlap_with_p={overlap_with_p} "
                f"vram_delta={vram_drop / 1048576:.1f}MiB",
                file=sys.stderr,
                flush=True,
            )
            wide_handle = wh
            eff_dc = wdc.value
            eff_ds = wds.value
            eff_dctx = wdctx.value

        split = GreenContextSplit(
            device=device,
            total_sms=total_sms.value,
            compute_capability=cap,
            requested_decode_sms=req_decode,
            decode_sms=eff_dc,
            prefill_sms=pc.value,
            decode_stream_ptr=eff_ds,
            prefill_stream_ptr=ps.value,
            decode_ctx_ptr=eff_dctx,
            prefill_ctx_ptr=pctx.value,
            decode_overlap_sms=int(decode_overlap_sms),
            overlap_superset=overlap_superset,
            overlap_with_prefill_sms=overlap_with_p,
        )
        return cls(lib, handle, split, wide_handle=wide_handle)

    def create_decode_aux_stream(self) -> int:
        out = ctypes.c_uint64()
        rc = self._lib.s5_decode_aux_create(self._wide_handle or self._handle, ctypes.byref(out))
        if rc != 0:
            raise GreenContextError(f"s5_decode_aux_create failed: CUresult={rc}")
        self._decode_aux.append(out.value)
        return out.value

    def create_prefill_aux_stream(self) -> int:
        out = ctypes.c_uint64()
        rc = self._lib.s5_prefill_aux_create(self._handle, ctypes.byref(out))
        if rc != 0:
            raise GreenContextError(f"s5_prefill_aux_create failed: CUresult={rc}")
        self._prefill_aux.append(out.value)
        return out.value

    def close(self) -> None:
        """Destroy all auxiliary streams first, then close the pair (V2 §4 lifetime contract)."""
        if self._closed:
            return
        errors: list[str] = []
        dec_handle = self._wide_handle or self._handle
        for tok in list(self._decode_aux):
            rc = self._lib.s5_decode_aux_destroy(dec_handle, ctypes.c_uint64(tok))
            if rc != 0:
                errors.append(f"decode_aux({tok})={rc}")
            else:
                self._decode_aux.remove(tok)
        for tok in list(self._prefill_aux):
            rc = self._lib.s5_prefill_aux_destroy(self._handle, ctypes.c_uint64(tok))
            if rc != 0:
                errors.append(f"prefill_aux({tok})={rc}")
            else:
                self._prefill_aux.remove(tok)
        if self._wide_handle is not None:
            rc = self._lib.s5_close(self._wide_handle)
            if rc != 0:
                errors.append(f"s5_close_wide={rc}")
        rc = self._lib.s5_close(self._handle)
        if rc != 0:
            errors.append(f"s5_close={rc}")
        self._closed = True
        if errors:
            raise GreenContextError("green-context teardown errors: " + ", ".join(errors))
