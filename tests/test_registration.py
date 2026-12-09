import numpy as np
import pytest

from drrreg import (CArmGeometry, fiducial_targets, gradient_correlation,
                    make_spine_phantom, ncc, register, render_drr,
                    target_registration_error)

SIZE, SPACING = 48, 2.0


@pytest.fixture(scope="module")
def volume():
    return make_spine_phantom(SIZE, SPACING)


def test_ncc_bounds():
    rng = np.random.default_rng(0)
    a = rng.random((20, 20))
    assert ncc(a, a) == pytest.approx(1.0)
    assert ncc(a, -a) == pytest.approx(-1.0)
    assert gradient_correlation(a, 3 * a + 7) == pytest.approx(1.0)


def test_drr_shape_and_positivity(volume):
    g = CArmGeometry(det_pixels=32, det_spacing=5.0)
    img = render_drr(volume, SPACING, np.zeros(6), g)
    assert img.shape == (32, 32)
    assert img.min() >= 0 and img.max() > 0


def test_translation_moves_projection(volume):
    g = CArmGeometry(det_pixels=32, det_spacing=5.0)
    a = render_drr(volume, SPACING, np.zeros(6), g)
    b = render_drr(volume, SPACING, [0, 0, 0, 10, 0, 0], g)
    # A 10 mm shift along x should move the image's centre of mass along u.
    u = np.arange(32)
    com = lambda im: (im.sum(axis=1) * u).sum() / im.sum()
    assert com(b) > com(a)


def test_tre_zero_for_identical_pose():
    t = fiducial_targets(SIZE, SPACING)
    p = [1, 2, 3, 4, 5, 6]
    assert np.allclose(target_registration_error(t, p, p), 0)


def test_biplane_registration_recovers_pose(volume):
    views = [CArmGeometry(det_pixels=32, det_spacing=5.0, gantry_deg=0),
             CArmGeometry(det_pixels=32, det_spacing=5.0, gantry_deg=90)]
    true = np.zeros(6)
    init = np.array([2.0, -2.0, 2.0, 3.0, -3.0, 3.0])
    fixed = [render_drr(volume, SPACING, true, g, n_samples=64) for g in views]
    res = register(fixed, views, volume, SPACING, init, levels=(1,), n_samples=64)
    tre = target_registration_error(fiducial_targets(SIZE, SPACING), true, res.params)
    assert tre.mean() < 1.5


from drrreg import _native


@pytest.mark.skipif(not _native.available(), reason="C++ library not built (see README)")
@pytest.mark.parametrize("pose", [np.zeros(6), [5, -3, 8, 4, -6, 2], [-10, 4, 0, 0, 12, -5]])
@pytest.mark.parametrize("gantry", [0, 90])
def test_native_matches_numpy(volume, pose, gantry):
    g = CArmGeometry(det_pixels=32, det_spacing=5.0, gantry_deg=gantry)
    a = render_drr(volume, SPACING, pose, g, backend="numpy")
    b = render_drr(volume, SPACING, pose, g, backend="native")
    assert np.allclose(a, b, rtol=1e-5, atol=1e-4 * a.max())


def test_unknown_backend_rejected(volume):
    with pytest.raises(ValueError):
        render_drr(volume, SPACING, np.zeros(6), CArmGeometry(det_pixels=8), backend="cuda")
