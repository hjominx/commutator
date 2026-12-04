"""Unmeasured change energy (UCE).

For a protocol that acquires only a window W of k-space, the part of a signal
whose spectrum lies outside W is never measured. An image-domain enhancer that
"restores resolution" must put something there; whatever it puts there comes
from its prior, not from the patient.

UCE(s, W) = sum_{k not in W} |S(k)|^2 / sum_k |S(k)|^2,  S = FFT(s)

Applied to s = follow-up - baseline (noise-free, from the atrophy injector), it
is the fraction of the *disease change* that the accelerated protocol cannot
see. Applied to s = image, it is what global fidelity metrics (PSNR, SSIM) are
sensitive to. The ratio of the two is the point: on the phantom, a 40 % phase
resolution leaves 0.05 % of the image energy but 20 % of the change energy
unmeasured when phase encoding crosses the hippocampal short axis.

It is a lower bound on prior dependence: a DICOM-domain enhancer is not data
consistent, so it can also alter measured (noisy) frequencies.
"""

from __future__ import annotations

import numpy as np
from scipy import fft as sfft


def unmeasured_energy_fraction(signal: np.ndarray, window: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Fraction of the energy of ``signal`` outside the boolean k-space ``window``
    (unshifted FFT layout, broadcastable). ``mask`` optionally restricts the
    signal spatially first (e.g. a region around the structure)."""
    s = np.asarray(signal, dtype=np.float64)
    if mask is not None:
        s = s * mask
    P = np.abs(sfft.fftn(s, norm="ortho", workers=-1)) ** 2
    total = P.sum()
    if total == 0:
        return 0.0
    w = np.broadcast_to(window, s.shape)
    return float(P[~w].sum() / total)
