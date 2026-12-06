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


class GreenContextPair:
    """Owns one decode/prefill green-context pair and any auxiliary streams."""

    def __init__(self, lib: Any, handle: Any, split: GreenContextSplit) -> None:
        self._lib = lib
        self._handle = handle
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

        split = GreenContextSplit(
            device=device,
            total_sms=total_sms.value,
            compute_capability=cap,
            requested_decode_sms=req_decode,
            decode_sms=dc.value,
            prefill_sms=pc.value,
            decode_stream_ptr=ds.value,
            prefill_stream_ptr=ps.value,
            decode_ctx_ptr=dctx.value,
            prefill_ctx_ptr=pctx.value,
        )
        return cls(lib, handle, split)

    def create_decode_aux_stream(self) -> int:
        out = ctypes.c_uint64()
        rc = self._lib.s5_decode_aux_create(self._handle, ctypes.byref(out))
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
        for tok in list(self._decode_aux):
            rc = self._lib.s5_decode_aux_destroy(self._handle, ctypes.c_uint64(tok))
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
        rc = self._lib.s5_close(self._handle)
        if rc != 0:
            errors.append(f"s5_close={rc}")
        self._closed = True
        if errors:
            raise GreenContextError("green-context teardown errors: " + ", ".join(errors))
