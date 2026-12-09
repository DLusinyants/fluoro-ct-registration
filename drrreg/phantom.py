"""Synthetic lumbar spine CT phantom.

The volume is indexed as ``volume[x, y, z]`` with isotropic voxel spacing in
millimetres. x is left-right, y is posterior-anterior and z is cranial-caudal.
Values are linear attenuation in arbitrary units (soft tissue ~0.2, bone ~1.0).
"""

from __future__ import annotations

import numpy as np


def make_spine_phantom(size: int = 64, spacing: float = 1.5, n_levels: int = 3,
                       seed: int | None = 0) -> np.ndarray:
    """Build a small CT-like volume of stacked vertebrae inside a soft-tissue body.

    Each level has a vertebral body (cancellous core with a cortical shell),
    two pedicles, a lamina arc and a spinous process. The geometry is crude but
    has enough asymmetric structure for 2D/3D registration to be well posed.
    """
    rng = np.random.default_rng(seed)
    half = (size - 1) / 2.0
    ax = (np.arange(size) - half) * spacing
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")

    vol = np.zeros((size, size, size), dtype=np.float32)

    # Soft-tissue torso (elliptical cylinder along z).
    torso = (x / 42.0) ** 2 + (y / 34.0) ** 2 <= 1.0
    vol[torso] = 0.2

    level_height = (size * spacing) / n_levels
    for i in range(n_levels):
        zc = -size * spacing / 2 + level_height * (i + 0.5)
        dz = z - zc
        body_h = level_height * 0.36

        # Vertebral body: elliptical cylinder, cortical shell + cancellous core.
        r_body = (x / 18.0) ** 2 + ((y - 10.0) / 13.0) ** 2
        in_body = (r_body <= 1.0) & (np.abs(dz) <= body_h)
        core = (r_body <= 0.72) & (np.abs(dz) <= body_h - 2.0)
        vol[in_body] = 1.0
        vol[core] = 0.55

        # Pedicles: short cylinders lateral to the canal, angled slightly medially.
        for side in (-1, 1):
            px = side * (9.0 + 0.15 * (-y))  # moves laterally going posterior
            ped = ((x - px) ** 2 + (dz / 1.4) ** 2 <= 4.0 ** 2) & (y <= 0.0) & (y >= -14.0)
            vol[ped] = 0.9

        # Lamina: arc behind the canal.
        r_lam = np.sqrt(x ** 2 + (y + 6.0) ** 2)
        lamina = (r_lam >= 11.0) & (r_lam <= 15.0) & (y <= -10.0) & (np.abs(dz) <= body_h * 0.7)
        vol[lamina] = 0.9

        # Spinous process, tilted caudally so each level differs in z.
        spin = (np.abs(x) <= 2.5) & (y <= -14.0) & (y >= -30.0) & \
               (np.abs(dz + 0.25 * (y + 14.0)) <= 4.0)
        vol[spin] = 0.9

    # Mild texture so the similarity metric is not perfectly flat.
    vol += rng.normal(0.0, 0.01, vol.shape).astype(np.float32) * (vol > 0)
    return np.clip(vol, 0.0, None)


def fiducial_targets(size: int = 64, spacing: float = 1.5) -> np.ndarray:
    """Landmark points (mm, volume frame) used to report target registration error.

    Roughly the centres of each pedicle and vertebral body, which is where
    screws would actually go.
    """
    extent = size * spacing
    pts = []
    for zc in np.linspace(-extent / 3, extent / 3, 3):
        pts += [[-10.0, -7.0, zc], [10.0, -7.0, zc], [0.0, 10.0, zc]]
    return np.asarray(pts, dtype=float)
