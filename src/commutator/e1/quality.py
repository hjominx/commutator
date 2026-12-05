"""Image quality on the sham pairs (level 0): what H-C matches and what H-D bounds.

At level 0 both time points come from the same noise-free image and differ only by
independent noise, so they form a NEMA two-acquisition pair:

    SNR = mean(signal in WM) / (SD(baseline - follow-up in WM) / sqrt(2))

PSNR is against the noise-free injected image (condition `original`), inside the head:
peak = 99.5th percentile of the reference, MSE averaged over both time points. Only
differences between conditions are used, so the peak choice cancels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from .. import io as dio
from .layout import Condition, image_path, level_dir

WM_LABELS = (2, 41)


def wm_mask(labels: np.ndarray, erode: int = 1) -> np.ndarray:
    m = np.isin(labels, WM_LABELS)
    return ndi.binary_erosion(m, iterations=erode) if erode > 0 else m


def snr_nema(bl: np.ndarray, fu: np.ndarray, mask: np.ndarray) -> float:
    sig = 0.5 * (bl[mask].astype(np.float64).mean() + fu[mask].astype(np.float64).mean())
    noise = (bl[mask].astype(np.float64) - fu[mask]).std(ddof=1) / np.sqrt(2.0)
    return float(sig / noise) if noise > 0 else float("inf")


def psnr(img: np.ndarray, ref: np.ndarray, mask: np.ndarray) -> float:
    r = ref[mask].astype(np.float64)
    peak = np.percentile(r, 99.5)
    mse = np.mean((img[mask].astype(np.float64) - r) ** 2)
    return float(10 * np.log10(peak ** 2 / mse)) if mse > 0 else float("inf")


def quality_table(pairs_root, subjects, protocols, tags=("accel", "dl", "dl_eq", "classical"),
                  level: float = 0.0) -> pd.DataFrame:
    rows = []
    for s in subjects:
        lv = level_dir(pairs_root, s, level)
        lab_path = lv / "gtseg_baseline.nii.gz"
        ref_path = image_path(pairs_root, s, level, Condition("original", None), "baseline")
        if not (lab_path.exists() and ref_path.exists()):
            continue
        labels = dio.load_labels(lab_path).data
        wm, head = wm_mask(labels), labels > 0
        ref = dio.load(ref_path).data
        for p in protocols:
            for t in tags:
                c = Condition(t, p)
                paths = [image_path(pairs_root, s, level, c, tp) for tp in ("baseline", "followup")]
                if not all(x.exists() for x in paths):
                    continue
                bl, fu = (dio.load(x).data for x in paths)
                rows.append({"subject": s, "condition": str(c), "protocol": p, "tag": t,
                             "snr": snr_nema(bl, fu, wm),
                             "psnr": 0.5 * (psnr(bl, ref, head) + psnr(fu, ref, head))})
    df = pd.DataFrame(rows)
    if len(df):
        acc = df[df.tag == "accel"].set_index(["subject", "protocol"]).snr
        key = list(zip(df.subject, df.protocol))
        df["snr_gain"] = df.snr.values / acc.reindex(key).values
    return df
