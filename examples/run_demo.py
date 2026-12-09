"""Register a synthetic spine CT to simulated biplane (AP + lateral) fluoroscopy.

    python examples/run_demo.py --out results
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from drrreg import (CArmGeometry, fiducial_targets, make_spine_phantom, register,
                    render_drr, target_registration_error, to_fluoro)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    size, spacing = 64, 1.5
    vol = make_spine_phantom(size, spacing)
    views = [CArmGeometry(gantry_deg=0.0), CArmGeometry(gantry_deg=90.0)]

    rng = np.random.default_rng(args.seed)
    true_pose = np.zeros(6)
    # Start from a realistic initial misalignment: a few degrees and millimetres.
    init_pose = np.concatenate([rng.uniform(-4, 4, 3), rng.uniform(-6, 6, 3)])

    fixed = [render_drr(vol, spacing, true_pose, g) for g in views]
    # Add quantum-like noise to the fixed "fluoroscopy" images.
    fixed = [f + rng.normal(0, 0.01 * f.max(), f.shape) for f in fixed]

    t0 = time.perf_counter()
    res = register(fixed, views, vol, spacing, init_pose)
    elapsed = time.perf_counter() - t0

    targets = fiducial_targets(size, spacing)
    tre_before = target_registration_error(targets, true_pose, init_pose)
    tre_after = target_registration_error(targets, true_pose, res.params)

    print(f"initial pose      : {np.round(init_pose, 2)}")
    print(f"recovered pose    : {np.round(res.params, 2)}")
    print(f"mean TRE before   : {tre_before.mean():.2f} mm")
    print(f"mean TRE after    : {tre_after.mean():.2f} mm  (max {tre_after.max():.2f} mm)")
    print(f"similarity (GC)   : {res.similarity:.4f}")
    print(f"DRR evaluations   : {res.n_evaluations} in {elapsed:.1f} s")

    fig, axes = plt.subplots(2, 3, figsize=(10, 7))
    for row, (g, f) in enumerate(zip(views, fixed)):
        before = render_drr(vol, spacing, init_pose, g)
        after = render_drr(vol, spacing, res.params, g)
        name = "AP" if g.gantry_deg == 0 else "Lateral"
        for col, (img, title) in enumerate([(f, "fluoroscopy (fixed)"),
                                            (before, "DRR, initial pose"),
                                            (after, "DRR, registered")]):
            axes[row, col].imshow(to_fluoro(img).T, cmap="gray", origin="lower")
            axes[row, col].set_title(f"{name}: {title}", fontsize=9)
            axes[row, col].axis("off")
    fig.suptitle(f"Biplane 2D/3D registration — mean TRE "
                 f"{tre_before.mean():.1f} mm -> {tre_after.mean():.2f} mm")
    fig.tight_layout()
    fig.savefig(out / "registration.png", dpi=120)
    print(f"figure written to {out / 'registration.png'}")


if __name__ == "__main__":
    main()
