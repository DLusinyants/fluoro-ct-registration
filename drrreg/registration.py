"""Intensity-based 2D/3D rigid registration of CT to one or more fluoroscopy views."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import sobel
from scipy.optimize import minimize

from .drr import CArmGeometry, pose_matrix, render_drr


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    """Normalised cross-correlation in [-1, 1]."""
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denom) if denom > 0 else 0.0


def gradient_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Mean NCC of the x and y image gradients; robust to intensity offsets."""
    return 0.5 * (ncc(sobel(a, 0), sobel(b, 0)) + ncc(sobel(a, 1), sobel(b, 1)))


METRICS = {"ncc": ncc, "gc": gradient_correlation}


def _downsample(img: np.ndarray, factor: int) -> np.ndarray:
    if factor == 1:
        return img
    n = img.shape[0] // factor
    return img[: n * factor, : n * factor].reshape(n, factor, n, factor).mean(axis=(1, 3))


@dataclass
class RegistrationResult:
    params: np.ndarray
    similarity: float
    n_evaluations: int
    history: list = field(default_factory=list)


def register(fixed_images, geometries, volume: np.ndarray, spacing: float,
             init_params, metric: str = "gc", levels=(2, 1),
             n_samples: int = 96, backend: str = "auto") -> RegistrationResult:
    """Find the CT pose whose DRRs best match the fixed fluoroscopy images.

    Parameters
    ----------
    fixed_images : list of 2D arrays, one per view (line-integral images).
    geometries : list of :class:`CArmGeometry`, same order as ``fixed_images``.
    init_params : starting pose ``[rx, ry, rz, tx, ty, tz]`` (deg, mm).
    metric : ``"gc"`` (gradient correlation) or ``"ncc"``.
    levels : coarse-to-fine detector downsampling factors.
    backend : DRR backend, ``"auto"``, ``"native"`` or ``"numpy"``.
    """
    sim = METRICS[metric]
    params = np.asarray(init_params, dtype=float)
    history: list = []
    n_eval = 0

    for factor in levels:
        fixed = [_downsample(f, factor) for f in fixed_images]
        geoms = [g.downsampled(factor) for g in geometries]

        def cost(p):
            nonlocal n_eval
            n_eval += 1
            score = np.mean([sim(render_drr(volume, spacing, p, g, n_samples, backend), f)
                             for f, g in zip(fixed, geoms)])
            history.append(score)
            return 1.0 - score

        # Powell is derivative-free and copes with the noisy DRR cost surface.
        res = minimize(cost, params, method="Powell",
                       options={"xtol": 0.05, "ftol": 1e-5, "maxiter": 20})
        params = res.x

    final = np.mean([sim(render_drr(volume, spacing, params, g, n_samples, backend), f)
                     for f, g in zip(fixed_images, geometries)])
    return RegistrationResult(params=params, similarity=float(final),
                              n_evaluations=n_eval, history=history)


def target_registration_error(targets_mm: np.ndarray, true_params, est_params) -> np.ndarray:
    """Distance (mm) between each target mapped by the true and estimated poses."""
    R1, t1 = pose_matrix(true_params)
    R2, t2 = pose_matrix(est_params)
    p1 = targets_mm @ R1.T + t1
    p2 = targets_mm @ R2.T + t2
    return np.linalg.norm(p1 - p2, axis=1)
