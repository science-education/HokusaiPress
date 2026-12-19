"""Optional zero-copy, GIL-free Rust core (`hokusai_core`) bindings via ctypes.

All functions validate contiguous 2D ``uint8`` NumPy arrays before handing raw
pointers to the cdylib. If the shared library is not built or fails to load,
:func:`is_available` returns ``False`` and callers fall back to Python/OpenCV.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import sys
import threading
import numpy as np

_LOCK = threading.Lock()
_LIB: ctypes.CDLL | None = None
_TRIED_LOAD = False


def _lib_filenames() -> tuple[str, ...]:
    if sys.platform == "darwin":
        return ("libhokusai_core.dylib", "libhokusai_core.so")
    if sys.platform.startswith("win"):
        return ("hokusai_core.dll", "libhokusai_core.dll")
    return ("libhokusai_core.so", "libhokusai_core.dylib")


def _candidate_paths() -> list[Path]:
    here = Path(__file__).resolve().parent
    # Editable / source checkout: <repo>/src/hokusai_press/_rust_core.py
    repo_root = here.parents[1]
    dirs = [
        here,
        repo_root / "rust" / "hokusai_core" / "target" / "release",
    ]
    paths: list[Path] = []
    for d in dirs:
        for name in _lib_filenames():
            paths.append(d / name)
    return paths


def _configure_signatures(lib: ctypes.CDLL) -> None:
    lib.hp_despeckle_bilevel_8conn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.hp_despeckle_bilevel_8conn.restype = ctypes.c_int32

    lib.hp_pack_bilevel_bits.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.hp_pack_bilevel_bits.restype = ctypes.c_int32

    lib.hp_binarize_and_despeckle.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint8,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.hp_binarize_and_despeckle.restype = ctypes.c_int32


def _load_lib() -> ctypes.CDLL | None:
    global _LIB, _TRIED_LOAD
    if _TRIED_LOAD:
        return _LIB
    with _LOCK:
        if _TRIED_LOAD:
            return _LIB
        for path in _candidate_paths():
            if not path.is_file():
                continue
            try:
                lib = ctypes.CDLL(str(path))
                _configure_signatures(lib)
                _LIB = lib
                break
            except OSError:
                continue
        _TRIED_LOAD = True
        return _LIB


def is_available() -> bool:
    """Return True if the compiled ``hokusai_core`` shared library is loaded."""
    return _load_lib() is not None


def _require_lib() -> ctypes.CDLL:
    lib = _load_lib()
    if lib is None:
        raise RuntimeError("hokusai_core Rust shared library is not available")
    return lib


def _validate_2d_u8(arr: np.ndarray, name: str) -> None:
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray")
    if arr.ndim != 2 or arr.dtype != np.uint8:
        raise ValueError(f"{name} must be a 2D uint8 array")


def despeckle_bilevel(
    binary: np.ndarray,
    max_area: int,
    max_dim: int,
    *,
    inplace: bool = False,
) -> np.ndarray:
    """Remove small 8-connected ink components (``binary == 0``) by whitening to 255.

    A component is removed iff
    ``area <= max_area and bbox_w <= max_dim and bbox_h <= max_dim``.
    """
    lib = _require_lib()
    _validate_2d_u8(binary, "binary")
    if max_area < 0 or max_dim < 0:
        raise ValueError("max_area and max_dim must be non-negative")
    max_area_u32 = min(int(max_area), 0xFFFF_FFFF)
    max_dim_u32 = min(int(max_dim), 0xFFFF_FFFF)

    if inplace:
        if not binary.flags.c_contiguous:
            raise ValueError("binary must be C-contiguous when inplace=True")
        if not binary.flags.writeable:
            raise ValueError("binary must be writeable when inplace=True")
        work = binary
    else:
        work = np.array(binary, dtype=np.uint8, order="C", copy=True)

    h, w = work.shape
    if h == 0 or w == 0 or max_area_u32 == 0 or max_dim_u32 == 0:
        return work

    rc = lib.hp_despeckle_bilevel_8conn(
        work.ctypes.data,
        h,
        w,
        max_area_u32,
        max_dim_u32,
    )
    if rc != 0:
        raise RuntimeError(f"hp_despeckle_bilevel_8conn failed with code {rc}")
    return work


def pack_bilevel_bits(binary: np.ndarray) -> bytes:
    """Pack an ``H x W`` uint8 image MSB-first matching ``np.packbits(binary > 0, axis=1)``."""
    lib = _require_lib()
    _validate_2d_u8(binary, "binary")

    h, w = binary.shape
    if h == 0 or w == 0:
        return b""

    src = np.ascontiguousarray(binary)
    row_bytes = (w + 7) // 8
    out_buf = ctypes.create_string_buffer(h * row_bytes)
    rc = lib.hp_pack_bilevel_bits(
        src.ctypes.data,
        h,
        w,
        ctypes.cast(out_buf, ctypes.c_void_p),
    )
    if rc != 0:
        raise RuntimeError(f"hp_pack_bilevel_bits failed with code {rc}")
    return out_buf.raw


def binarize_and_despeckle(
    gray: np.ndarray,
    thr: int,
    max_area: int,
    max_dim: int,
    *,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Fused threshold (``gray > thr ? 255 : 0``) + in-place 8-connected despeckle."""
    lib = _require_lib()
    _validate_2d_u8(gray, "gray")
    if max_area < 0 or max_dim < 0:
        raise ValueError("max_area and max_dim must be non-negative")
    thr_u8 = max(0, min(255, int(thr)))
    max_area_u32 = min(int(max_area), 0xFFFF_FFFF)
    max_dim_u32 = min(int(max_dim), 0xFFFF_FFFF)

    src = np.ascontiguousarray(gray)
    h, w = src.shape
    if out is None:
        dst = np.empty((h, w), dtype=np.uint8, order="C")
    else:
        _validate_2d_u8(out, "out")
        if out.shape != (h, w):
            raise ValueError(f"out shape {out.shape} must match gray shape {(h, w)}")
        if not out.flags.c_contiguous or not out.flags.writeable:
            raise ValueError("out must be C-contiguous and writeable")
        dst = out

    if h == 0 or w == 0:
        return dst

    rc = lib.hp_binarize_and_despeckle(
        src.ctypes.data,
        dst.ctypes.data,
        h,
        w,
        thr_u8,
        max_area_u32,
        max_dim_u32,
    )
    if rc != 0:
        raise RuntimeError(f"hp_binarize_and_despeckle failed with code {rc}")
    return dst
