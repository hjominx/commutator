"""Physics checks for the k-space degradation model. Each test names the identity it verifies."""

import math

import numpy as np
import pytest
from scipy import ndimage as ndi

from commutator.degrade import (JUNG2024, Axes, Protocol, acquisition_window, axes_from_anatomy,
                               calibrate_sigma_k, degrade, relative_scan_time, sampled_fraction,
                               sampling_mask, seed_for)
from commutator.metrics.spectral import unmeasured_energy_fraction
from commutator.phantom import make_phantom

AX = Axes(readout=2, pe1=1, pe2=0)
SHAPE = (48, 64, 40)


def _noise_rms(p, sigma=1.0, seed=1):
    """Per-channel image noise std from a zero image: magnitude is Rayleigh, E[m^2] = 2 sigma^2."""
    out, info = degrade(np.zeros(SHAPE, np.float32), (1, 1, 1), AX, p, sigma, seed, phase="zero")
    return math.sqrt(float((out.astype(np.float64) ** 2).mean()) / 2.0), out, info


# ---------------------------------------------------------------- seeds

def test_seed_is_stable_and_order_sensitive():
    assert seed_for("IXI002", 2.0, "baseline", "L3_pr40") == 6646066346128240604
    assert seed_for("a", "b") != seed_for("b", "a")
    assert seed_for("IXI002", 2.0, "baseline", "L3_pr40") != seed_for("IXI002", 2.0, "followup", "L3_pr40")


def test_same_seed_same_noise_different_seed_independent():
    p = JUNG2024["conv"]
    _, a, _ = _noise_rms(p, seed=10)
    _, b, _ = _noise_rms(p, seed=10)
    _, c, _ = _noise_rms(p, seed=11)
    assert np.array_equal(a, b)
    r = np.corrcoef(a.ravel() - a.mean(), c.ravel() - c.mean())[0, 1]
    assert abs(r) < 0.03


# ---------------------------------------------------------------- noise physics

@pytest.mark.parametrize("pr", [1.0, 0.6, 0.4])
def test_image_noise_scales_with_sqrt_of_sampled_fraction(pr):
    # orthonormal FFT: zero-filled image noise std = sigma_k * sqrt(fraction acquired)
    p = Protocol("t", phase_resolution=pr)
    rms, _, info = _noise_rms(p)
    assert math.isclose(rms, math.sqrt(info["sampled_fraction"]), rel_tol=0.02)


def test_noise_floor_is_rayleigh():
    # zero signal: E|m| = sigma sqrt(pi/2) -- the floor that magnitude-domain denoisers must handle
    rms, out, _ = _noise_rms(Protocol("t"))
    assert math.isclose(float(out.mean()) / rms, math.sqrt(math.pi / 2), rel_tol=0.02)


def test_nex_and_parallel_imaging_noise():
    base, _, _ = _noise_rms(Protocol("t"))
    nex4, _, _ = _noise_rms(Protocol("t", nex=4.0))
    r2, _, _ = _noise_rms(Protocol("t", pi_factor=2.0, pi_gmax=1.0))
    r2g, _, _ = _noise_rms(Protocol("t", pi_factor=2.0, pi_gmax=1.5))
    assert math.isclose(nex4 / base, 0.5, rel_tol=0.02)
    assert math.isclose(r2 / base, math.sqrt(2), rel_tol=0.02)
    assert r2 * 1.02 < r2g < r2 * 1.5     # spatial g-map: mean between 1 and gmax


def test_snr_calibration_hits_target():
    img, seg, sp = make_phantom()
    ax = Axes(readout=2, pe1=1, pe2=0)
    wm = seg == 2
    ref = JUNG2024["conv"]
    sk = calibrate_sigma_k(img, wm, sp, ax, ref, snr_wm=25.0)
    noisy, _ = degrade(img, sp, ax, ref, sk, seed=3)
    clean, _ = degrade(img, sp, ax, ref, 0.0, seed=3)     # same seed -> same synthetic phase
    snr = clean[wm].mean() / (noisy - clean)[wm].std()
    assert math.isclose(snr, 25.0, rel_tol=0.03)


# ---------------------------------------------------------------- sampling geometry

def test_kmax_truncation_is_an_exact_low_pass():
    n = SHAPE[1]
    x = np.arange(n).reshape(1, n, 1)
    p = Protocol("t", phase_resolution=0.5)            # keeps |k| <= 16
    for k0, kept in ((10, True), (24, False)):
        img = np.broadcast_to(2.0 + np.cos(2 * np.pi * k0 * x / n), SHAPE).astype(np.float32)
        out, _ = degrade(img, (1, 1, 1), AX, p, 0.0, seed=0, phase="zero")
        target = img if kept else np.full(SHAPE, 2.0, np.float32)
        assert np.allclose(out, target, atol=1e-4)


def test_elliptical_scanning_removes_corners():
    p = Protocol("t", elliptical=True)
    f = sampled_fraction(sampling_mask((8, 64, 64), Axes(0, 1, 2), p), (8, 64, 64))
    assert math.isclose(f, math.pi / 4, rel_tol=0.02)


def test_jung2024_l3_and_validation_scan_are_time_matched():
    shape = (176, 256, 256)
    ax = Axes(readout=2, pe1=1, pe2=0)
    t = {k: relative_scan_time(shape, ax, p, JUNG2024["conv"]) for k, p in JUNG2024.items()}
    assert math.isclose(t["L3_pr40"], 0.40, abs_tol=0.01)
    assert math.isclose(t["VAL_pr60_R3"], 0.40, abs_tol=0.01)
    assert math.isclose(t["L1_pr60"], 0.60, abs_tol=0.01)


def test_l3_trades_resolution_for_snr_while_val_trades_snr():
    # same scan time, different information loss (see degrade/protocols.py)
    img, seg, sp = make_phantom()
    ax = Axes(readout=2, pe1=1, pe2=0)
    wm = seg == 2
    sk = calibrate_sigma_k(img, wm, sp, ax, JUNG2024["conv"], 25.0)
    snr = {}
    for k in ("conv", "L3_pr40", "VAL_pr60_R3"):
        noisy, _ = degrade(img, sp, ax, JUNG2024[k], sk, seed=5)
        clean, _ = degrade(img, sp, ax, JUNG2024[k], 0.0, seed=5)
        snr[k] = clean[wm].mean() / (noisy - clean)[wm].std()
    assert snr["L3_pr40"] > 1.4 * snr["conv"]          # ~ 1/sqrt(0.4) = 1.58: blur buys SNR
    assert snr["VAL_pr60_R3"] < snr["conv"]             # g-factor and fewer samples cost SNR


def test_noise_free_degradation_preserves_mean_intensity():
    img, seg, sp = make_phantom()
    out, _ = degrade(img, sp, Axes(2, 1, 0), JUNG2024["L3_pr40"], 0.0, seed=0)
    wm = ndi.binary_erosion(seg == 2, iterations=3)
    assert math.isclose(out[wm].mean(), img[wm].mean(), rel_tol=0.01)


# ---------------------------------------------------------------- partial Fourier and the inverse crime

def _head_image(seed=0):
    """Textured ellipsoid in zero background. The zero background matters: an image that
    fills the FOV has a wrap-around discontinuity under the FFT, which puts energy in the
    self-conjugate Nyquist plane where no symmetry argument can recover it (AI_BUG_LOG #10)."""
    rng = np.random.default_rng(seed)
    g = ndi.gaussian_filter(rng.standard_normal(SHAPE), 2.0)
    g /= g.std()
    idx = np.indices(SHAPE, dtype=float)
    head = sum(((idx[a] - (SHAPE[a] - 1) / 2) / (0.38 * SHAPE[a])) ** 2 for a in range(3)) <= 1
    return (ndi.gaussian_filter(head.astype(float), 1.0) * (1 + 0.3 * g)).astype(np.float32)


def test_partial_fourier_is_an_inverse_crime_without_phase():
    # Magnitude-derived k-space is Hermitian: with zero phase POCS recovers the missing half
    # almost exactly. Realistic smooth phase makes partial Fourier lossy, and POCS still
    # beats zero-filling. Simulating PF without phase would make it look free.
    img = _head_image()
    full = Protocol("full")
    pocs = Protocol("pf", partial_fourier=5 / 8, pf_recon="pocs")
    zf = Protocol("pf_zf", partial_fourier=5 / 8, pf_recon="zerofill")

    def err(p, phase):
        ref, _ = degrade(img, (1, 1, 1), AX, full, 0.0, seed=7, phase=phase)
        out, _ = degrade(img, (1, 1, 1), AX, p, 0.0, seed=7, phase=phase)
        return float(np.sqrt(((out - ref) ** 2).mean()) / np.sqrt((ref ** 2).mean()))

    e_zero_pocs = err(pocs, "zero")
    e_phase_pocs = err(pocs, "synthetic")
    e_phase_zf = err(zf, "synthetic")
    assert e_zero_pocs < 5e-4                # near-exact: the inverse crime
    assert e_phase_pocs > 10 * e_zero_pocs   # realistic phase: partial Fourier is lossy
    assert e_phase_pocs < 0.5 * e_phase_zf   # and POCS still beats zero-filling


def test_pocs_never_fills_beyond_kmax():
    img = _head_image(1)
    p = Protocol("t", phase_resolution=0.5, partial_fourier=6 / 8)
    out, _ = degrade(img, (1, 1, 1), AX, p, 0.0, seed=2)
    win = np.broadcast_to(acquisition_window(SHAPE, AX, p), SHAPE)
    assert unmeasured_energy_fraction(out - out.mean(), win) < 0.02   # magnitude op leaks a little


# ---------------------------------------------------------------- unmeasured change energy

def test_unmeasured_energy_fraction_exact_on_two_tones():
    n = SHAPE[1]
    x = np.arange(n).reshape(1, n, 1)
    s = np.broadcast_to(np.cos(2 * np.pi * 4 * x / n) + 2 * np.cos(2 * np.pi * 28 * x / n), SHAPE)
    win = acquisition_window(SHAPE, AX, Protocol("t", phase_resolution=0.5))   # |k| <= 16
    assert math.isclose(unmeasured_energy_fraction(s, win), 4 / 5, rel_tol=1e-9)


# ---------------------------------------------------------------- geometry from the header

def test_axes_from_anatomy_handles_orientation():
    ras = np.diag([1.0, 1.0, 1.0, 1.0])
    assert axes_from_anatomy(ras) == Axes(readout=2, pe1=1, pe2=0)
    # sagittal acquisition stored as (A->P, S->I, L->R)
    sag = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]])
    assert axes_from_anatomy(sag) == Axes(readout=1, pe1=0, pe2=2)


def test_protocol_validation():
    with pytest.raises(ValueError):
        Protocol("bad", phase_resolution=0.0)
    with pytest.raises(ValueError):
        Protocol("bad", partial_fourier=0.4)
    with pytest.raises(ValueError):
        Axes(0, 0, 1)
