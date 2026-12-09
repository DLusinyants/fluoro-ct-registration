"""ctypes binding to the C++ ray caster in ``cpp/``.

Build it once with CMake (see README). If the shared library isn't found,
``available()`` returns False and drrreg falls back to the NumPy/SciPy path.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_NAMES = {"win32": ["drr_native.dll", "libdrr_native.dll"],
          "darwin": ["libdrr_native.dylib"]}.get(sys.platform, ["libdrr_native.so"])

_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    candidates = [os.environ.get("DRR_NATIVE_LIB", "")] + [str(_HERE / n) for n in _NAMES]
    for path in candidates:
        if path and Path(path).is_file():
            lib = ctypes.CDLL(path)
            dp = ctypes.POINTER(ctypes.c_double)
            lib.drr_render.restype = ctypes.c_int
            lib.drr_render.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
                                       ctypes.c_int, ctypes.c_double, dp, dp, dp, dp, ctypes.c_int,
                                       ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int, dp]
            lib.drr_version.restype = ctypes.c_char_p
            _lib = lib
            return lib
    return None


def available() -> bool:
    return _load() is not None


def version() -> str | None:
    lib = _load()
    return lib.drr_version().decode() if lib else None


def _dptr(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def render(volume: np.ndarray, spacing: float, R: np.ndarray, t: np.ndarray, src: np.ndarray,
           det: np.ndarray, s0: float, s1: float, n_samples: int, n_threads: int = 0) -> np.ndarray:
    lib = _load()
    if lib is None:
        raise RuntimeError("native library not built; see README 'C++ acceleration'")
    vol = np.ascontiguousarray(volume, dtype=np.float32)
    R = np.ascontiguousarray(R, dtype=np.float64)
    t = np.ascontiguousarray(t, dtype=np.float64)
    src = np.ascontiguousarray(src, dtype=np.float64)
    det_flat = np.ascontiguousarray(det.reshape(-1, 3), dtype=np.float64)
    out = np.empty(det_flat.shape[0], dtype=np.float64)
    rc = lib.drr_render(vol.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), *vol.shape,
                        float(spacing), _dptr(R), _dptr(t), _dptr(src), _dptr(det_flat),
                        det_flat.shape[0], float(s0), float(s1), int(n_samples), int(n_threads),
                        _dptr(out))
    if rc != 0:
        raise ValueError(f"drr_render failed with code {rc}")
    return out.reshape(det.shape[:-1])
