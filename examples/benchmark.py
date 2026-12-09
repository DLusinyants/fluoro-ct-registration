"""Compare the NumPy/SciPy and C++ DRR renderers.

    python examples/benchmark.py
"""

from __future__ import annotations

import time

import numpy as np

from drrreg import CArmGeometry, make_spine_phantom, render_drr
from drrreg import _native


def timed(fn, repeats=5):
    fn()                                   # warm up
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - t0) / repeats


def main() -> None:
    if not _native.available():
        raise SystemExit("C++ library not built: cmake -S cpp -B build && cmake --build build --config Release")
    vol = make_spine_phantom(96, 1.0)
    pose = [3, -2, 5, 4, -3, 2]
    print(f"{_native.version()}, volume {vol.shape}")
    print(f"{'detector':>10} {'numpy ms':>10} {'C++ ms':>9} {'speed-up':>9} {'max rel diff':>13}")
    for px in (64, 128, 256):
        g = CArmGeometry(det_pixels=px, det_spacing=160.0 / px)
        a = render_drr(vol, 1.0, pose, g, 160, backend="numpy")
        b = render_drr(vol, 1.0, pose, g, 160, backend="native")
        tn = timed(lambda: render_drr(vol, 1.0, pose, g, 160, backend="numpy"), 3)
        tc = timed(lambda: render_drr(vol, 1.0, pose, g, 160, backend="native"), 5)
        diff = np.abs(a - b).max() / a.max()
        print(f"{px:>7}^2 {tn * 1e3:>10.1f} {tc * 1e3:>9.1f} {tn / tc:>8.1f}x {diff:>13.2e}")


if __name__ == "__main__":
    main()
