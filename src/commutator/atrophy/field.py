"""Stationary-velocity-field (SVF) machinery for controlled atrophy simulation.

Conventions (used everywhere in this package)
---------------------------------------------
* Arrays are indexed (i, j, k) in voxel space. ``spacing`` is the physical
  voxel size in mm along each array axis.
* Velocity fields ``v`` are in **millimetres**, shape (3, X, Y, Z).
* Displacement fields ``u`` are in **voxels**, shape (3, X, Y, Z), and define
  the map phi(x) = x + u(x) with x in voxel coordinates.
* ``exp(v)`` is the time-1 flow of the stationary velocity field v. Its inverse
  is ``exp(-v)``, which is why an SVF gives a diffeomorphism *and* its inverse
  at the same cost.

Why a Poisson-derived gradient field
------------------------------------
For a flow phi_t = exp(t v), the Jacobian obeys d/dt log J = (div v)(phi_t).
For small deformations log J ~= div v. So if we want a prescribed local volume
change s(x) (negative inside the structure that atrophies, positive in the CSF
that fills the space), we solve

    laplace(psi) = s,    v = grad(psi)   =>   div v = s.

Outside the support of s, div v = 0: the surrounding tissue is moved but not
compressed. Because s integrates to zero (monopole cancelled), the far field
decays like a dipole, ~1/r^3, so the deformation stays local.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import fft as sfft
from scipy import ndimage as ndi


# ---------------------------------------------------------------------------
# Poisson solve
# ---------------------------------------------------------------------------

def poisson_gradient_field(source: np.ndarray, spacing, pad: int | tuple[int, int, int] = 16,
                           zero_mean_rtol: float = 1e-9) -> np.ndarray:
    """Return v = grad(psi) with laplace(psi) = source, in mm units.

    Solved spectrally on a zero-padded periodic domain. ``source`` must sum to
    zero (up to ``zero_mean_rtol`` relative to its L1 norm), otherwise the
    periodic problem has no solution and the result would silently contain a
    uniform-compression artefact.

    Derivative Nyquist bins are zeroed (standard practice for odd-order spectral
    derivatives on even-length grids), so ``source`` should be smooth.
    """
    s = np.asarray(source, dtype=np.float64)
    if s.ndim != 3:
        raise ValueError("source must be 3D")
    l1 = np.abs(s).sum()
    if l1 == 0:
        return np.zeros((3,) + s.shape)
    if abs(s.sum()) > zero_mean_rtol * l1:
        raise ValueError(f"source must be zero-mean (sum={s.sum():.3e}, L1={l1:.3e})")
    spacing = np.asarray(spacing, dtype=np.float64)
    pads = (pad,) * 3 if np.isscalar(pad) else tuple(pad)
    sp = np.pad(s, [(p, p) for p in pads])
    n = sp.shape

    k_lap, k_der = [], []
    for ax in range(3):
        k = 2.0 * np.pi * sfft.fftfreq(n[ax], d=spacing[ax])
        kd = k.copy()
        if n[ax] % 2 == 0:
            kd[n[ax] // 2] = 0.0
        shape = [1, 1, 1]
        shape[ax] = n[ax]
        k_lap.append(k.reshape(shape))
        k_der.append(kd.reshape(shape))
    k2 = k_lap[0] ** 2 + k_lap[1] ** 2 + k_lap[2] ** 2
    k2[0, 0, 0] = 1.0

    S = sfft.fftn(sp, workers=-1)
    PSI = -S / k2
    PSI[0, 0, 0] = 0.0
    v = np.empty((3,) + n)
    for ax in range(3):
        v[ax] = np.real(sfft.ifftn(1j * k_der[ax] * PSI, workers=-1))
    crop = tuple(slice(p, p + m) for p, m in zip(pads, s.shape))
    return np.ascontiguousarray(v[(slice(None),) + crop])


def spectral_divergence(v: np.ndarray, spacing) -> np.ndarray:
    """Divergence with the same spectral derivative used in the solver (for tests)."""
    spacing = np.asarray(spacing, dtype=np.float64)
    n = v.shape[1:]
    out = np.zeros(n, dtype=np.complex128)
    for ax in range(3):
        k = 2.0 * np.pi * sfft.fftfreq(n[ax], d=spacing[ax])
        if n[ax] % 2 == 0:
            k[n[ax] // 2] = 0.0
        shape = [1, 1, 1]
        shape[ax] = n[ax]
        out += 1j * k.reshape(shape) * sfft.fftn(v[ax], workers=-1)
    return np.real(sfft.ifftn(out, workers=-1))


# ---------------------------------------------------------------------------
# Flow of a stationary velocity field
# ---------------------------------------------------------------------------

def _identity_grid(shape) -> np.ndarray:
    return np.indices(shape, dtype=np.float64)


def compose(u_outer: np.ndarray, u_inner: np.ndarray, grid: np.ndarray | None = None,
            order: int = 1) -> np.ndarray:
    """Displacement of (phi_outer o phi_inner): x -> x + u_in(x) + u_out(x + u_in(x)).

    Outside the array the outer displacement is extrapolated by edge values
    (``mode='nearest'``); callers keep displacements ~0 near the border.
    """
    if grid is None:
        grid = _identity_grid(u_inner.shape[1:])
    coords = grid + u_inner
    out = np.empty_like(u_inner)
    for c in range(3):
        out[c] = u_inner[c] + ndi.map_coordinates(u_outer[c], coords, order=order, mode="nearest")
    return out


def exp_velocity(v_mm: np.ndarray, spacing, max_step_vox: float = 0.125,
                 min_squarings: int = 2, order: int = 1) -> tuple[np.ndarray, int]:
    """Scaling and squaring. Returns (u in voxels, number of squarings N).

    v is scaled by 2^-N so that the largest initial step is <= ``max_step_vox``
    voxels, then the map is composed with itself N times. The default 1/8 voxel
    is stricter than the usual 1/2 voxel: it costs two extra compositions and
    keeps inverse-consistency error small. ``order`` is the interpolation order
    used inside each composition (1 = trilinear; 3 = cubic, ~4x more accurate on
    rough fields, ~3x slower). For the sub-voxel fields of atrophy injection the
    difference is negligible (see tests/test_field.py).

    The initial step is the second-order Taylor expansion of the flow,
    id + d v + d^2/2 (Dv) v with d = 2^-N, instead of the usual first-order
    id + d v. For a linear field v = lam x this gives
    (1 + lam d + (lam d)^2 / 2)^(2^N), error ~ lam^3 d^2 / 6, versus
    ~ lam^2 d / 2 for the first-order start. Either way the ground truth of an
    injection is measured on the map actually produced.
    """
    spacing = np.asarray(spacing, dtype=np.float64)
    v_vox = v_mm / spacing.reshape(3, 1, 1, 1)
    vmax = float(np.sqrt((v_vox ** 2).sum(axis=0)).max())
    if vmax == 0.0:
        return np.zeros_like(v_vox), 0
    n = max(min_squarings, math.ceil(math.log2(vmax / max_step_vox)))
    d = 1.0 / (2.0 ** n)
    # second-order start: flow of v over time d is x + d v + d^2/2 (Dv) v + O(d^3)
    grad = [np.gradient(v_vox[c]) for c in range(3)]
    dvv = np.stack([sum(grad[c][a] * v_vox[a] for a in range(3)) for c in range(3)])
    u = d * v_vox + 0.5 * d * d * dvv
    grid = _identity_grid(u.shape[1:])
    for _ in range(n):
        u = compose(u, u, grid, order=order)
    return u, n


# ---------------------------------------------------------------------------
# Jacobian determinant
# ---------------------------------------------------------------------------

def jacobian_determinant(u_vox: np.ndarray) -> np.ndarray:
    """det(I + grad u) with central differences (one-sided at the border).

    u is in voxel units and x in voxel coordinates, so the result is the local
    physical volume ratio regardless of (possibly anisotropic) spacing:
    the spacing matrix S cancels in det(S (I + grad u) S^-1).
    """
    g = [np.gradient(u_vox[c]) for c in range(3)]  # g[c][a] = d u_c / d x_a
    a11, a12, a13 = 1.0 + g[0][0], g[0][1], g[0][2]
    a21, a22, a23 = g[1][0], 1.0 + g[1][1], g[1][2]
    a31, a32, a33 = g[2][0], g[2][1], 1.0 + g[2][2]
    return (a11 * (a22 * a33 - a23 * a32)
            - a12 * (a21 * a33 - a23 * a31)
            + a13 * (a21 * a32 - a22 * a31))


# ---------------------------------------------------------------------------
# Warping
# ---------------------------------------------------------------------------

def warp(image: np.ndarray, u_vox: np.ndarray, order: int = 3, grid: np.ndarray | None = None,
         cval_mode: str = "nearest") -> np.ndarray:
    """Pull-back: out(y) = image(y + u(y)).

    To move anatomy forward by phi, pass the displacement of phi^-1.
    """
    if grid is None:
        grid = _identity_grid(image.shape)
    return ndi.map_coordinates(image, grid + u_vox, order=order, mode=cval_mode, prefilter=order > 1)


def gaussian_mm(mask: np.ndarray, sigma_mm: float, spacing) -> np.ndarray:
    """Gaussian smoothing with sigma given in mm (zero padding: mass outside is lost,
    so keep the support away from the array border)."""
    arr = np.asarray(mask, dtype=np.float64)
    if sigma_mm <= 0:
        return arr
    sigma_vox = sigma_mm / np.asarray(spacing, dtype=np.float64)
    return ndi.gaussian_filter(arr, sigma=sigma_vox, mode="constant", cval=0.0, truncate=4.0)
