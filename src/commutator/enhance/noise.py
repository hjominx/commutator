"""Image-domain noise level and intensity scale, estimated from a single magnitude volume.

Noise
-----
Away from the head the signal is zero, so a magnitude voxel is Rayleigh distributed with
E[m^2] = 2 sigma^2, where sigma is the per-channel noise std. The estimator therefore
returns sqrt(mean(m^2) / 2) over a background region (outside a dilated head mask).

* This is the quantity ``degrade()`` reports as ``image_noise_std_g1``: in the periphery
  the parallel-imaging g-factor is ~1, so training (which knows sigma exactly) and
  inference (which estimates it) agree.
* It is exact for zero-filled reconstructions (k_max, R, NEX). Partial-Fourier POCS forces
  the background onto a phase half-line, which is no longer Rayleigh; the published
  protocols used in E1 have no partial Fourier. ``tests/test_enhance.py`` checks the
  accuracy for those protocols.
* Fallback when the background is masked out (zeros) or too small: a robust
  high-frequency residual estimate inside the head (MAD of a discrete Laplacian),
  flagged in the returned dict.

Intensity scale
---------------
99th percentile of voxels above 10 % of the maximum (head tissue). Inputs are divided
by it before the network and outputs multiplied back, so the network sees a fixed
intensity range regardless of scanner scaling.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def intensity_scale(vol: np.ndarray) -> float:
    v = np.asarray(vol, dtype=np.float32)
    mx = float(v.max())
    if mx <= 0:
        raise ValueError("empty image")
    sel = v[v > 0.1 * mx]
    return float(np.percentile(sel, 99.0))


def head_mask(vol: np.ndarray, dilate_vox: int = 6) -> np.ndarray:
    v = np.asarray(vol, dtype=np.float32)
    thr = 0.1 * intensity_scale(v)
    m = ndi.binary_closing(v > thr, iterations=2)
    m = ndi.binary_fill_holes(m)
    lab, n = ndi.label(m)
    if n > 1:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        m = lab == (1 + int(np.argmax(sizes)))
    # scipy reads iterations=0 as "repeat until nothing changes", i.e. fill the whole
    # array (AI_BUG_LOG #14); no dilation must mean no call
    return ndi.binary_dilation(m, iterations=dilate_vox) if dilate_vox > 0 else m


def estimate_noise_sigma(vol: np.ndarray, min_background: int = 2000) -> dict:
    v = np.asarray(vol, dtype=np.float64)
    bg = ~head_mask(v)
    # stay away from the array faces: zero-padded borders would bias the estimate low
    border = np.zeros(v.shape, bool)
    border[2:-2, 2:-2, 2:-2] = True
    bg &= border
    vals = v[bg]
    nonzero_frac = float((vals > 0).mean()) if vals.size else 0.0
    if vals.size >= min_background and nonzero_frac > 0.9:
        return {"sigma": float(np.sqrt((vals ** 2).mean() / 2.0)), "method": "rayleigh_background",
                "n_voxels": int(vals.size)}
    # fallback: Laplacian residual inside the head; for white noise of std s (magnitude at
    # high SNR ~ Gaussian), the 6-neighbour Laplacian has std s * sqrt(42) (1D: sqrt(6)).
    inside = head_mask(v, dilate_vox=0)
    inside = ndi.binary_erosion(inside, iterations=3)
    lap = ndi.laplace(v)
    r = lap[inside]
    mad = np.median(np.abs(r - np.median(r))) / 0.6745
    return {"sigma": float(mad / np.sqrt(42.0)), "method": "laplacian_mad_fallback",
            "n_voxels": int(r.size)}
