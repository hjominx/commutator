"""Physics-consistent 3D acquisition degradation for magnitude images.

Model
-----
A magnitude image m(x) is given a smooth synthetic phase phi(x) (see below) and
taken to k-space with an orthonormal FFT. A protocol decides which k-space
samples are *acquired*:

* readout axis: always fully sampled,
* phase resolution / slice resolution: central fraction of the two phase
  encoding (PE) axes (k_max truncation; the image matrix is kept, i.e. the
  scanner zero-fills, as Siemens does for "phase resolution < 100 %"),
* partial Fourier along PE1, reconstructed by POCS (vendor-like) or zero-filling,
* elliptical scanning (PE1 x PE2 corners skipped),
* parallel imaging factor R: aliasing is assumed perfectly unfolded; its cost
  is image noise x sqrt(R) x g(x),
* NEX.

Noise is complex Gaussian **per acquired k-space sample** with one standard
deviation sigma_k for every protocol (same receiver bandwidth). Relative SNR
between protocols therefore follows from physics, not from a tuning knob:
image noise std = sigma_k * sqrt(fraction acquired) * sqrt(R) * g / sqrt(NEX)
(orthonormal FFT). sigma_k is calibrated once per subject so that the
reference protocol reaches a target white-matter SNR.

Why the synthetic phase matters
-------------------------------
k-space of a real-valued image is Hermitian. With zero phase, partial Fourier
can be filled exactly by conjugate symmetry, so any partial-Fourier experiment
on magnitude-derived k-space is an inverse crime (it looks loss-free). Real MR
images carry smooth phase (B0 inhomogeneity, coil phase), which is what makes
partial Fourier lossy. ``tests/test_degrade.py`` demonstrates both cases.

Limitations (stated in README)
------------------------------
Single coil; parallel imaging is modelled through its noise penalty only (no
residual aliasing); the input magnitude image is treated as noise-free truth
(its own noise is a floor shared by every condition).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import fft as sfft
from scipy import ndimage as ndi

from .seeds import rngs

# Approximate peak g-factor of a 32-channel head array for 1D acceleration along
# one PE direction. ASSUMPTION for the noise model, not a measured property of
# any scanner; override with Protocol.pi_gmax.
DEFAULT_GMAX = {1.0: 1.0, 2.0: 1.08, 3.0: 1.25, 4.0: 1.5}


@dataclass(frozen=True)
class Protocol:
    name: str
    phase_resolution: float = 1.0      # PE1 central fraction acquired
    slice_resolution: float = 1.0      # PE2 central fraction acquired
    partial_fourier: float = 1.0       # PE1 asymmetric fraction in [0.5, 1]
    pf_recon: str = "pocs"             # "pocs" | "zerofill"
    elliptical: bool = False
    pi_factor: float = 1.0             # R along PE1
    pi_gmax: float | None = None
    nex: float = 1.0
    random_keep: float | None = None   # CS-like random PE-line sampling (zero-filled recon)
    random_center: float = 0.08        # fully sampled centre for random sampling

    def __post_init__(self):
        for f in ("phase_resolution", "slice_resolution"):
            if not 0.0 < getattr(self, f) <= 1.0:
                raise ValueError(f"{self.name}: {f} must be in (0, 1]")
        if not 0.5 <= self.partial_fourier <= 1.0:
            raise ValueError(f"{self.name}: partial_fourier must be in [0.5, 1]")
        if self.pf_recon not in ("pocs", "zerofill"):
            raise ValueError(f"{self.name}: pf_recon must be 'pocs' or 'zerofill'")
        if self.pi_factor < 1.0 or self.nex <= 0:
            raise ValueError(f"{self.name}: pi_factor >= 1 and nex > 0 required")
        if self.random_keep is not None and not 0.0 < self.random_keep <= 1.0:
            raise ValueError(f"{self.name}: random_keep must be in (0, 1]")

    @property
    def gmax(self) -> float:
        if self.pi_gmax is not None:
            return self.pi_gmax
        if self.pi_factor in DEFAULT_GMAX:
            return DEFAULT_GMAX[self.pi_factor]
        return 1.0 + 0.25 * (self.pi_factor - 1.0) ** 1.3   # smooth fallback, same assumption class


@dataclass(frozen=True)
class Axes:
    readout: int
    pe1: int
    pe2: int

    def __post_init__(self):
        if sorted((self.readout, self.pe1, self.pe2)) != [0, 1, 2]:
            raise ValueError("readout, pe1, pe2 must be a permutation of 0, 1, 2")


_OPPOSITE = {"L": "R", "R": "L", "A": "P", "P": "A", "S": "I", "I": "S"}


def axes_from_anatomy(affine, readout: str = "S", pe1: str = "A", pe2: str = "R") -> Axes:
    """Array axes of anatomical directions, from the image affine.

    Defaults describe a sagittal 3D MP-RAGE: readout head-foot, PE1 (the
    "phase resolution" direction) anterior-posterior, PE2 (partitions) left-right.
    """
    import nibabel as nib

    codes = nib.aff2axcodes(np.asarray(affine))
    out = []
    for d in (readout, pe1, pe2):
        d = d.upper()
        hits = [i for i, c in enumerate(codes) if c in (d, _OPPOSITE[d])]
        if len(hits) != 1:
            raise ValueError(f"cannot map direction {d!r} onto axes {codes}")
        out.append(hits[0])
    return Axes(*out)


# ---------------------------------------------------------------------------
# masks (unshifted FFT layout: integer frequency = fftfreq(n) * n)
# ---------------------------------------------------------------------------

def _kint(n: int) -> np.ndarray:
    return np.rint(sfft.fftfreq(n) * n).astype(int)


def _bshape(axis: int, n: int) -> list[int]:
    s = [1, 1, 1]
    s[axis] = n
    return s


def acquisition_window(shape, axes: Axes, p: Protocol) -> np.ndarray:
    """k-space region the protocol *could* acquire (k_max box/ellipse), before
    partial Fourier, PI and random sampling. Boolean, broadcastable."""
    n1, n2 = shape[axes.pe1], shape[axes.pe2]
    k1 = _kint(n1).astype(float).reshape(_bshape(axes.pe1, n1))
    k2 = _kint(n2).astype(float).reshape(_bshape(axes.pe2, n2))
    K1 = p.phase_resolution * n1 / 2.0
    K2 = p.slice_resolution * n2 / 2.0
    if p.elliptical:
        return (k1 / K1) ** 2 + (k2 / K2) ** 2 <= 1.0 + 1e-9
    return (np.abs(k1) <= K1 + 1e-9) & (np.abs(k2) <= K2 + 1e-9)


def sampling_mask(shape, axes: Axes, p: Protocol, rng: np.random.Generator | None = None) -> np.ndarray:
    """Boolean mask of acquired samples, shape broadcastable to ``shape`` (readout axis size 1)."""
    n1, n2 = shape[axes.pe1], shape[axes.pe2]
    win = acquisition_window(shape, axes, p)
    k1 = _kint(n1).astype(float).reshape(_bshape(axes.pe1, n1))
    K1 = p.phase_resolution * n1 / 2.0
    mask = win & (k1 >= -(2.0 * p.partial_fourier - 1.0) * K1 - 1e-9)
    if p.random_keep is not None and p.random_keep < 1.0:
        if rng is None:
            raise ValueError("random sampling needs an rng")
        k2 = _kint(n2).astype(float).reshape(_bshape(axes.pe2, n2))
        centre = (np.abs(k1) <= p.random_center * n1 / 2) & (np.abs(k2) <= p.random_center * n2 / 2)
        draw = rng.random(np.broadcast_shapes(k1.shape, k2.shape)) < p.random_keep
        mask = mask & (centre | draw)
    return mask


def sampled_fraction(mask: np.ndarray, shape) -> float:
    return float(np.broadcast_to(mask, shape).mean())


def relative_scan_time(shape, axes: Axes, p: Protocol, ref: Protocol, rng=None) -> float:
    """Acquired PE lines x NEX / R, relative to ``ref`` (readout length and TR held fixed)."""
    def lines(q, r):
        m = sampling_mask(shape, axes, q, r)
        m2 = np.broadcast_to(m, shape).take(0, axis=axes.readout)
        return m2.sum() * q.nex / q.pi_factor
    return float(lines(p, rng) / lines(ref, None))


# ---------------------------------------------------------------------------
# phase and g-factor models
# ---------------------------------------------------------------------------

def synthetic_phase(shape, spacing, rng: np.random.Generator, ramp_rad: float = np.pi / 4,
                    smooth_rad: float = 0.5, smooth_mm: float = 20.0) -> np.ndarray:
    """Smooth phase: random linear ramps (|slope| up to ramp_rad across the FOV per
    axis, like off-centre shim terms) + a smooth random B0-like component."""
    spacing = np.asarray(spacing, float)
    idx = np.indices(shape, dtype=np.float32)
    phi = np.zeros(shape, np.float32)
    for a in range(3):
        u = (idx[a] / max(shape[a] - 1, 1)) * 2.0 - 1.0
        phi += rng.uniform(-ramp_rad, ramp_rad) * u
    if smooth_rad > 0:
        f = ndi.gaussian_filter(rng.standard_normal(shape).astype(np.float32), smooth_mm / spacing)
        phi += smooth_rad * f / (f.std() + 1e-12)
    phi += rng.uniform(-np.pi, np.pi)
    return phi


def gfactor_map(image: np.ndarray, spacing, gmax: float) -> np.ndarray:
    """Smooth g-factor map peaking at the intensity centroid (deep brain is far
    from all coil elements). Mean over the head is between 1 and gmax."""
    if gmax <= 1.0:
        return np.ones(image.shape, np.float32)
    spacing = np.asarray(spacing, float)
    w = np.clip(image, 0, None).astype(np.float64)
    idx = np.indices(image.shape, dtype=np.float64)
    if w.sum() > 0:
        c = [(idx[a] * w).sum() / w.sum() for a in range(3)]
    else:   # empty image (noise-only tests): geometric centre
        c = [(n - 1) / 2.0 for n in image.shape]
    fov = np.asarray(image.shape) * spacing
    r2 = sum(((idx[a] - c[a]) * spacing[a] / (0.35 * fov[a])) ** 2 for a in range(3))
    return (1.0 + (gmax - 1.0) * np.exp(-0.5 * r2)).astype(np.float32)


# ---------------------------------------------------------------------------
# reconstruction
# ---------------------------------------------------------------------------

def _fft(x):
    return sfft.fftn(x, norm="ortho", workers=-1)


def _ifft(x):
    return sfft.ifftn(x, norm="ortho", workers=-1)


def pocs_partial_fourier(data: np.ndarray, mask: np.ndarray, window: np.ndarray, axes: Axes,
                         p: Protocol, n_iter: int = 8) -> np.ndarray:
    """Projection-onto-convex-sets partial Fourier reconstruction (Haacke et al. 1991).

    Phase is estimated from the symmetric centre of PE1 (Hamming-weighted); the
    missing asymmetric part is filled iteratively. Filling is confined to the
    acquisition window, so POCS never invents data beyond k_max.
    """
    n1 = data.shape[axes.pe1]
    k1 = _kint(n1).astype(float).reshape(_bshape(axes.pe1, n1))
    K1 = p.phase_resolution * n1 / 2.0
    ks = (2.0 * p.partial_fourier - 1.0) * K1
    if ks < 1.0:
        raise ValueError("partial Fourier leaves no symmetric centre for phase estimation")
    ham = np.where(np.abs(k1) <= ks, 0.54 + 0.46 * np.cos(np.pi * k1 / ks), 0.0)
    phase = np.angle(_ifft(data * ham))
    eph = np.exp(1j * phase).astype(data.dtype)
    x = _ifft(data)
    for _ in range(n_iter):
        # Exact projection onto the convex half-line {r e^{i phase}: r >= 0} per voxel
        # (phase prior + non-negative magnitude). See AI_BUG_LOG #8 for the measured
        # comparison with the line projection and the common |x| e^{i phase} shortcut.
        x = np.maximum(np.real(x * np.conj(eph)), 0.0) * eph
        X = _fft(x) * window
        X = np.where(mask, data, X)
        x = _ifft(X)
    return x


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

def calibrate_sigma_k(image: np.ndarray, wm_mask: np.ndarray, spacing, axes: Axes, ref: Protocol,
                      snr_wm: float) -> float:
    """Per-sample k-space noise std that gives the *reference* protocol a white-matter
    SNR of ``snr_wm`` (mean WM magnitude / per-channel image noise std)."""
    if wm_mask.sum() < 10:
        raise ValueError("white-matter mask too small for SNR calibration")
    f = sampled_fraction(sampling_mask(image.shape, axes, ref), image.shape)
    g = gfactor_map(image, spacing, ref.gmax if ref.pi_factor > 1 else 1.0)
    g_wm = float(np.sqrt((g[wm_mask] ** 2).mean()))
    sigma_img = float(np.mean(image[wm_mask])) / snr_wm
    return sigma_img * np.sqrt(ref.nex) / (np.sqrt(f) * np.sqrt(ref.pi_factor) * g_wm)


def degrade(image: np.ndarray, spacing, axes: Axes, p: Protocol, sigma_k: float, seed: int,
            phase: str | np.ndarray = "synthetic", phase_kwargs: dict | None = None,
            dtype=np.complex64) -> tuple[np.ndarray, dict]:
    """Simulate acquiring ``image`` with protocol ``p``. Returns (magnitude float32, info).

    ``phase``: "synthetic" (default), "zero" (inverse-crime demonstration) or an array.
    ``sigma_k = 0`` gives the noise-free degradation (resolution/PF effects only).
    """
    spacing = np.asarray(spacing, float)
    r_noise, r_phase, r_mask = rngs(seed, 3)
    if isinstance(phase, str):
        if phase == "synthetic":
            phi = synthetic_phase(image.shape, spacing, r_phase, **(phase_kwargs or {}))
        elif phase == "zero":
            phi = np.zeros(image.shape, np.float32)
        else:
            raise ValueError(f"unknown phase mode {phase!r}")
    else:
        phi = np.asarray(phase, np.float32)

    c = (image.astype(np.float32) * np.exp(1j * phi)).astype(dtype)
    K = _fft(c)
    mask = sampling_mask(image.shape, axes, p, r_mask)
    window = acquisition_window(image.shape, axes, p)

    gmax = p.gmax if p.pi_factor > 1 else 1.0
    if sigma_k > 0:
        s = sigma_k / np.sqrt(p.nex)          # std of each real component per sample
        n = (r_noise.standard_normal(image.shape, dtype=np.float32)
             + 1j * r_noise.standard_normal(image.shape, dtype=np.float32)).astype(dtype) * s
        if p.pi_factor > 1:
            g = gfactor_map(image, spacing, gmax)
            n = _fft(_ifft(n) * (np.sqrt(p.pi_factor) * g))
        K = K + n
    data = np.where(mask, K, 0).astype(dtype)

    if p.partial_fourier < 1.0 and p.pf_recon == "pocs":
        x = pocs_partial_fourier(data, mask, window, axes, p)
    else:
        x = _ifft(data)
    out = np.abs(x).astype(np.float32)

    f = sampled_fraction(mask, image.shape)
    info = {
        "protocol": asdict(p),
        "axes": asdict(axes),
        "seed": int(seed),
        "sigma_k": float(sigma_k),
        "sampled_fraction": f,
        "pi_gmax": gmax,
        # per-channel image noise std where g = 1 (periphery); x g(x) elsewhere
        "image_noise_std_g1": float(sigma_k * np.sqrt(f) * np.sqrt(p.pi_factor) / np.sqrt(p.nex)),
        "phase_mode": phase if isinstance(phase, str) else "array",
    }
    return out, info
