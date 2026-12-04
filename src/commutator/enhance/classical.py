"""Classical control for E3: non-local means tuned to the same noise reduction as the DL enhancer.

Question E3 asks: does change attenuation come from *learned priors* or from smoothing in
general? The control must remove as much noise as the DL enhancer does on the same scan,
without a learned anatomical prior.

One operator per subject x protocol: h is tuned once (on the first scan, the sham
baseline) and the *same* h is applied to every level and both time points. Tuning per
scan would give baseline and follow-up different operators, and that difference alone
can create apparent change.

Matching criterion: the high-frequency residual,
    hf(v) = MAD of the 6-neighbour Laplacian inside the eroded head mask,
a robust measure of the fine-scale fluctuation left in an image. The target is the ratio
hf(dl output) / hf(input) on the same scan. NLM's filtering parameter h is found by
bisection on a central crop, so it stays cheap, then applied once to the whole volume.
Tolerance is 2 %, inside the pre-registered ±5 %. The pre-registered NEMA difference
method (two noise realisations) is used to *verify* the match in the E3 analysis; it
needs the simulator, so it is not used for tuning here.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.restoration import denoise_nl_means

from .noise import estimate_noise_sigma, head_mask


def hf_residual(vol: np.ndarray, mask: np.ndarray) -> float:
    r = ndi.laplace(np.asarray(vol, dtype=np.float64))[mask]
    return float(np.median(np.abs(r - np.median(r))) / 0.6745)


def _crop_box(mask, size):
    c = np.array(ndi.center_of_mass(mask)).round().astype(int)
    return tuple(slice(max(ci - size // 2, 0), max(ci - size // 2, 0) + size) for ci in c)


def nlm(vol: np.ndarray, h: float) -> np.ndarray:
    """Plain NLM (no ``sigma`` argument: skimage's sigma treats every patch distance below
    the noise level as zero, which smooths strongly even at h -> 0 and breaks the
    monotone h <-> smoothing relation the matching needs, AI_BUG_LOG #13)."""
    if h <= 0:
        return np.asarray(vol, dtype=np.float32).copy()
    return denoise_nl_means(np.asarray(vol, dtype=np.float32), h=h, patch_size=3,
                            patch_distance=4, fast_mode=True, channel_axis=None).astype(np.float32)


def tune_h(vol: np.ndarray, reference_output: np.ndarray, match_mask: np.ndarray | None = None,
           tol: float = 0.02, max_iter: int = 24, crop: int = 72) -> dict:
    """Find h (in units of the estimated noise sigma) so that NLM leaves the same
    high-frequency residual as ``reference_output`` on a crop of ``match_mask``."""
    vol = np.asarray(vol, dtype=np.float32)
    if match_mask is None:
        match_mask = ndi.binary_erosion(head_mask(vol, dilate_vox=0), iterations=3)
    match_mask = np.asarray(match_mask, bool)
    box = _crop_box(match_mask, crop)
    cv, cm, cr = vol[box], match_mask[box], np.asarray(reference_output, np.float32)[box]
    if cm.sum() < 100:
        raise ValueError("matching region too small in the crop")
    base = hf_residual(cv, cm)
    target = hf_residual(cr, cm) / base
    sigma = estimate_noise_sigma(vol)["sigma"]

    def ratio(hf):
        return hf_residual(nlm(cv, hf * sigma), cm) / base

    lo, hi = 0.0, 2.0
    r_hi = ratio(hi)
    while r_hi > target and hi < 64:
        lo, hi = hi, hi * 2
        r_hi = ratio(hi)
    h, r = hi, r_hi
    for _ in range(max_iter):
        if abs(r / target - 1) <= tol:
            break
        mid = 0.5 * (lo + hi)
        r = ratio(mid)
        h = mid
        if r > target:
            lo = mid
        else:
            hi = mid
    return {"h_factor": h, "sigma": sigma, "h": h * sigma, "hf_ratio_target_crop": target, "hf_ratio_crop": r,
            "converged": abs(r / target - 1) <= tol}


def nlm_apply(vol: np.ndarray, tuned: dict, reference_output=None, match_mask=None) -> tuple[np.ndarray, dict]:
    out = nlm(vol, tuned["h"])
    info = {"method": "nlm", **tuned}
    if reference_output is not None and match_mask is not None:
        info["hf_ratio_target_full"] = hf_residual(reference_output, match_mask) / hf_residual(vol, match_mask)
        info["hf_ratio_full"] = hf_residual(out, match_mask) / hf_residual(vol, match_mask)
    return out, info


def nlm_matched(vol, reference_output, match_mask=None, **kw) -> tuple[np.ndarray, dict]:
    """Tune on this scan and apply (single-scan convenience; E1 uses one h per subject x
    protocol so that both time points get the identical operator, see infer.enhance_pairs)."""
    return nlm_apply(vol, tune_h(vol, reference_output, match_mask, **kw), reference_output, match_mask)
