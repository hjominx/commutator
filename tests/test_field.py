"""Physics checks for the SVF machinery. Each test states the identity it verifies."""

import numpy as np
import pytest
from scipy import ndimage as ndi

from commutator.atrophy import field as F


def _blob(shape, center, sigma):
    idx = np.indices(shape, dtype=float)
    r2 = sum((idx[a] - center[a]) ** 2 for a in range(3))
    return np.exp(-r2 / (2 * sigma ** 2))


def _dipole_source(shape=(48, 48, 48)):
    neg = _blob(shape, (24, 20, 24), 3.0)
    pos = _blob(shape, (24, 28, 24), 3.0)
    return -neg + pos * neg.sum() / pos.sum()


def test_poisson_divergence_equals_source_on_periodic_domain():
    # div(grad psi) = laplace psi = s, exactly (up to the zeroed Nyquist bin), when pad = 0
    s = _dipole_source()
    sp = (1.0, 1.0, 1.0)
    v = F.poisson_gradient_field(s, sp, pad=0)
    div = F.spectral_divergence(v, sp)
    assert np.max(np.abs(div - s)) < 1e-6 * np.abs(s).max()


def test_poisson_divergence_with_padding_matches_in_interior():
    # With zero padding the cropped field still has div v = s. Checked with central
    # differences, whose truncation error (h^2/6 * d^3) on sigma=3 voxel blobs is a
    # few percent of the peak; anisotropic spacing exercises the k-scaling.
    s = _dipole_source()
    sp = np.array([1.0, 1.0, 1.5])
    v = F.poisson_gradient_field(s, sp, pad=24)
    div = sum(np.gradient(v[a], sp[a], axis=a) for a in range(3))
    inner = (slice(6, -6),) * 3
    err = np.abs(div - s)[inner].max()
    assert err < 0.05 * np.abs(s).max()


def test_poisson_rejects_nonzero_mean_source():
    with pytest.raises(ValueError, match="zero-mean"):
        F.poisson_gradient_field(_blob((32, 32, 32), (16, 16, 16), 3), (1, 1, 1))


def test_far_field_decays_faster_than_monopole():
    # zero net source -> dipole far field ~ r^-3 (a monopole would give r^-2)
    s = _dipole_source((96, 96, 96))
    s = np.roll(s, (24, 24, 24), axis=(0, 1, 2))   # centre the dipole at (48, 48, 48)
    v = F.poisson_gradient_field(s, (1, 1, 1), pad=48)
    mag = np.sqrt((v ** 2).sum(0))
    r1, r2 = 16, 32
    a1 = mag[48 + r1, 48, 48]
    a2 = mag[48 + r2, 48, 48]
    assert 5.0 < a1 / a2 < 11.0   # 2^3 = 8 for a pure dipole


def test_exp_of_zero_is_identity():
    u, n = F.exp_velocity(np.zeros((3, 8, 8, 8)), (1, 1, 1))
    assert n == 0 and not u.any()


def test_exp_of_linear_field():
    # v(x) = lam (x - c). Scaling and squaring composes the linear start map
    # m = 1 + lam d + (lam d)^2 / 2 (d = 2^-N) exactly 2^N times (linear
    # interpolation is exact on linear fields), so in the interior
    # J = m^(3 * 2^N) to machine precision, close to the true flow J = e^{3 lam}.
    shape = (40, 40, 40)
    c = np.array([19.5, 19.5, 19.5])
    idx = np.indices(shape, dtype=float)
    lam = 0.05
    v = lam * (idx - c.reshape(3, 1, 1, 1))
    u, n = F.exp_velocity(v, (1, 1, 1))
    inner = (slice(14, 26),) * 3   # 'nearest' extrapolation at the array edge breaks linearity
    J = F.jacobian_determinant(u)[inner]
    d = 2.0 ** -n
    m = 1 + lam * d + (lam * d) ** 2 / 2
    assert np.allclose(J, m ** (3 * 2 ** n), rtol=1e-10)
    assert np.allclose(J, np.exp(3 * lam), rtol=1e-6)


def _random_field(scale_vox, smooth=6, shape=(48, 48, 48), seed=1):
    rng = np.random.default_rng(seed)
    v = np.stack([ndi.gaussian_filter(rng.standard_normal(shape), smooth) for _ in range(3)])
    win = np.zeros(shape)
    win[10:-10, 10:-10, 10:-10] = 1
    v *= ndi.gaussian_filter(win, 3)
    return v * scale_vox / np.sqrt((v ** 2).sum(0)).max()


@pytest.mark.parametrize("scale, order, tol", [
    (2.0, 1, 0.03),     # stress test: 2-voxel displacement, trilinear compositions
    (2.0, 3, 2e-3),     # cubic compositions + 2nd-order start: ~40x more accurate
    (0.2, 1, 2e-3),     # atrophy-injection scale (real maps move < 0.1 voxel)
    (0.2, 3, 1e-4),     # the setting used by inject_atrophy
])
def test_inverse_consistency(scale, order, tol):
    # exp(v) o exp(-v) = id
    v = _random_field(scale)
    u_f, _ = F.exp_velocity(v, (1, 1, 1), order=order)
    u_b, _ = F.exp_velocity(-v, (1, 1, 1), order=order)
    resid = F.compose(u_f, u_b, order=order)
    assert np.sqrt((resid ** 2).sum(0)).max() < tol
    assert F.jacobian_determinant(u_f).min() > 0


def test_jacobian_of_linear_map_is_exact():
    shape = (20, 20, 20)
    A = np.array([[0.02, 0.01, 0.0], [0.0, -0.03, 0.005], [0.01, 0.0, 0.04]])
    idx = np.indices(shape, dtype=float)
    u = np.einsum("ij,j...->i...", A, idx)
    J = F.jacobian_determinant(u)
    assert np.allclose(J, np.linalg.det(np.eye(3) + A), atol=1e-12)


def test_anisotropic_spacing_converts_mm_to_voxels():
    # 1 mm of velocity along an axis with 2 mm voxels is half a voxel
    v = np.zeros((3, 16, 16, 16))
    v[2] = 1.0
    u, _ = F.exp_velocity(v, (1.0, 1.0, 2.0))
    assert np.allclose(u[2][4:12, 4:12, 4:12], 0.5, atol=1e-9)


def test_warp_with_zero_displacement_is_identity():
    rng = np.random.default_rng(0)
    img = ndi.gaussian_filter(rng.standard_normal((24, 24, 24)), 1.5)
    out = F.warp(img, np.zeros((3,) + img.shape), order=3)
    assert np.allclose(out, img, atol=1e-6)
