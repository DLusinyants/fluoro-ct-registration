"""Digitally reconstructed radiographs (DRRs) by perspective ray casting.

Geometry (C-arm frame, millimetres):

* isocentre at the origin
* X-ray source at ``(0, -sad, 0)``
* flat detector perpendicular to the y axis at ``y = sdd - sad``
* detector u axis along x, v axis along z

A gantry angle rotates the whole C-arm about the patient's long (z) axis, so
0 degrees is an AP view and 90 degrees is a lateral view.

The CT volume is placed in the world by a rigid pose
``p_world = R @ p_volume + t``; registration searches over that pose.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation

from . import _native


@dataclass(frozen=True)
class CArmGeometry:
    sad: float = 600.0          # source-to-axis (isocentre) distance, mm
    sdd: float = 1000.0         # source-to-detector distance, mm
    det_pixels: int = 64        # detector is det_pixels x det_pixels
    det_spacing: float = 2.5    # detector pixel pitch, mm
    gantry_deg: float = 0.0     # 0 = AP, 90 = lateral

    def downsampled(self, factor: int) -> "CArmGeometry":
        return CArmGeometry(self.sad, self.sdd, self.det_pixels // factor,
                            self.det_spacing * factor, self.gantry_deg)


def pose_matrix(params) -> tuple[np.ndarray, np.ndarray]:
    """Return (R, t) from ``[rx, ry, rz, tx, ty, tz]`` (degrees, mm)."""
    params = np.asarray(params, dtype=float)
    R = Rotation.from_euler("xyz", params[:3], degrees=True).as_matrix()
    return R, params[3:6]


def _ray_endpoints(geom: CArmGeometry) -> tuple[np.ndarray, np.ndarray]:
    """Source position and detector pixel centres in world coordinates."""
    n = geom.det_pixels
    c = (np.arange(n) - (n - 1) / 2.0) * geom.det_spacing
    u, v = np.meshgrid(c, c, indexing="ij")           # u -> x, v -> z
    det = np.stack([u, np.full_like(u, geom.sdd - geom.sad), v], axis=-1)
    src = np.array([0.0, -geom.sad, 0.0])

    g = np.deg2rad(geom.gantry_deg)
    Rz = np.array([[np.cos(g), -np.sin(g), 0.0],
                   [np.sin(g), np.cos(g), 0.0],
                   [0.0, 0.0, 1.0]])
    return Rz @ src, det @ Rz.T


def render_drr(volume: np.ndarray, spacing: float, params, geom: CArmGeometry,
               n_samples: int = 128, backend: str = "auto") -> np.ndarray:
    """Render a DRR of ``volume`` at pose ``params`` for C-arm ``geom``.

    Returns line integrals of attenuation, shape ``(det_pixels, det_pixels)``,
    indexed ``[u, v]``.

    ``backend``: ``"native"`` (multithreaded C++ in ``cpp/``), ``"numpy"``, or
    ``"auto"`` (native if the library has been built, else NumPy).
    """
    R, t = pose_matrix(params)
    src, det = _ray_endpoints(geom)

    size = np.asarray(volume.shape, dtype=float)
    half_extent = 0.5 * np.linalg.norm(size * spacing)

    if backend == "native" or (backend == "auto" and _native.available()):
        return _native.render(volume, spacing, R, t, src, det,
                              geom.sad - half_extent, geom.sad + half_extent, n_samples)
    if backend not in ("auto", "numpy"):
        raise ValueError(f"unknown backend {backend!r}")

    dirs = det - src
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    # Sample only where the volume can be: a slab around the isocentre.
    s = np.linspace(geom.sad - half_extent, geom.sad + half_extent, n_samples)
    step = s[1] - s[0]
    pts = src + dirs[..., None, :] * s[None, None, :, None]     # (n, n, S, 3)

    # World -> volume frame -> voxel index.
    p_vol = (pts - t) @ R                                      # R^T (p - t)
    idx = p_vol / spacing + (size - 1) / 2.0
    samples = map_coordinates(volume, idx.reshape(-1, 3).T, order=1,
                              mode="constant", cval=0.0)
    return samples.reshape(pts.shape[:3]).sum(axis=-1) * step


def to_fluoro(drr: np.ndarray, i0: float = 1.0, mu_scale: float = 0.02) -> np.ndarray:
    """Convert line integrals to a fluoroscopy-like intensity image (Beer-Lambert)."""
    return i0 * np.exp(-mu_scale * drr)
