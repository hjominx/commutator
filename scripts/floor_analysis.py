"""Where the E1 segmenter floor comes from (exploratory, outside the pre-registration).

kappa(original) = 0.505: on noise-free pairs SynthSeg measures about half of the injected
hippocampal change. Two checks on the E1 outputs, both on condition `original`:

mass-balance  Every SynthSeg label's measured change (follow-up minus baseline, mm^3) set
              against the injection's ground truth (manifest: targets, compensation labels,
              the ten largest collateral changes), as a fraction of the injected
              hippocampal loss. Levels 1, 2 and 4 %; subject bootstrap.
intensity     Does the image itself carry the change? The summed intensity of a pair changes
              by sum_l I_l * dV_l when label l changes volume by dV_l (tissue swapped for
              darker CSF). Measured sum(follow-up - baseline) is set against that prediction,
              with I_l taken two ways because the result depends on it: the mean of label l
              over the injection ROI, and over the voxels within 6 mm of a hippocampus, where
              the compensation happens. Level 4 %.

fill          The injection's intensity budget (HYPOTHESES.md, E1b): R = sum over the ROI of
              (follow-up - baseline) / ((mean I0 over the hippocampal labels - pure CSF) x label
              ground-truth change). R = 1 when the lost volume becomes pure CSF and every other
              label keeps its volume. Needs the 1 mm originals and their SynthSeg labels.

    python scripts/floor_analysis.py mass-balance
    python scripts/floor_analysis.py intensity
    python scripts/floor_analysis.py fill --pairs work/pairs_tc
    python scripts/floor_analysis.py all

Outputs under work/e1results/floor/. The uniform-scaling control is scripts/scale_control.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from commutator.e1.layout import read_subjects
from commutator.segment.synthseg import _canon, read_volumes

# SynthSeg 2.0 labels (FreeSurferColorLUT names, as in its volume CSV) -> label id
LUT = {2: "left cerebral white matter", 3: "left cerebral cortex", 4: "left lateral ventricle",
       5: "left inferior lateral ventricle", 7: "left cerebellum white matter", 8: "left cerebellum cortex",
       10: "left thalamus", 11: "left caudate", 12: "left putamen", 13: "left pallidum", 14: "3rd ventricle",
       15: "4th ventricle", 16: "brain-stem", 17: "left hippocampus", 18: "left amygdala", 24: "csf",
       26: "left accumbens area", 28: "left ventral DC", 41: "right cerebral white matter",
       42: "right cerebral cortex", 43: "right lateral ventricle", 44: "right inferior lateral ventricle",
       46: "right cerebellum white matter", 47: "right cerebellum cortex", 49: "right thalamus",
       50: "right caudate", 51: "right putamen", 52: "right pallidum", 53: "right hippocampus",
       54: "right amygdala", 58: "right accumbens area", 60: "right ventral DC"}
COL = {lab: _canon(name) for lab, name in LUT.items()}
CSF_LIKE = {4, 5, 14, 15, 24, 43, 44}
GROUPS = {"hippocampi": [17, 53], "amygdalae": [18, 54], "cerebral cortex": [3, 42],
          "cerebral white matter": [2, 41], "ventral DC": [28, 60], "CSF and ventricles": [24, 4, 43, 5, 44]}
HIPPO = (17, 53)


def ground_truth(manifest: dict) -> dict[int, float]:
    """Label id -> injected volume change in mm^3 (follow-up minus baseline)."""
    r = manifest["report"]
    gt = {}
    for t in r["targets"]:
        lab = HIPPO[0] if t["name"].startswith("left") else HIPPO[1]
        gt[lab] = t["gt_volume_followup_mm3"] - t["gt_volume_baseline_mm3"]
    for e in r["compensation_change"] + r["collateral_top"]:
        gt.setdefault(int(e["label"]), e["change_pct"] / 100.0 * e["voxels_total"])
    return gt


def _vol(path) -> pd.Series:
    return read_volumes(path).iloc[0].astype(float)


def ratio_ci(df: pd.DataFrame, num: str, den: str, n_boot=4000, seed=0):
    """Ratio of sums with a subject-cluster bootstrap 95 % interval."""
    g = df.groupby("subject")[[num, den]].sum()
    idx = np.random.default_rng(seed).integers(0, len(g), size=(n_boot, len(g)))
    boots = g[num].to_numpy()[idx].sum(1) / g[den].to_numpy()[idx].sum(1)
    return g[num].sum() / g[den].sum(), *np.percentile(boots, [2.5, 97.5])


def mean_ci(x, n_boot=4000, seed=0):
    x = np.asarray(x, float)
    idx = np.random.default_rng(seed).integers(0, len(x), size=(n_boot, len(x)))
    return x.mean(), *np.percentile(x[idx].mean(1), [2.5, 97.5])


def mass_balance(subjects, levels, vol_dir: Path, pairs: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for s in subjects:
        for lvl in levels:
            bl = _vol(vol_dir / f"{s}__a{lvl:g}__original__baseline.csv")
            fu = _vol(vol_dir / f"{s}__a{lvl:g}__original__followup.csv")
            d = fu - bl
            gt = ground_truth(json.loads((pairs / s / f"a{lvl:g}" / "manifest.json").read_text()))
            row = {"subject": s, "level": lvl, "injected_loss": -sum(gt[h] for h in HIPPO)}
            for g, labs in GROUPS.items():
                row[f"measured:{g}"] = sum(d[COL[l]] for l in labs)
                row[f"truth:{g}"] = sum(gt.get(l, 0.0) for l in labs)
            row["measured:all tissue"] = sum(d[COL[l]] for l in COL if l not in CSF_LIKE)
            row["truth:all tissue"] = sum(v for l, v in gt.items() if l not in CSF_LIKE)
            row["measured:intracranial"] = d["tiv"]
            row["truth:intracranial"] = 0.0
            rows.append(row)
    per_pair = pd.DataFrame(rows)
    out = []
    for g in list(GROUPS) + ["all tissue", "intracranial"]:
        p, lo, hi = ratio_ci(per_pair, f"measured:{g}", "injected_loss")
        out.append({"group": g, "measured": p, "lo": lo, "hi": hi,
                    "truth": per_pair[f"truth:{g}"].sum() / per_pair["injected_loss"].sum()})
    return per_pair, pd.DataFrame(out)


def intensity(subjects, level, pairs: Path, near_mm: float = 6.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    import nibabel as nib
    from scipy import ndimage as ndi

    rows = []
    for s in subjects:
        d = pairs / s / f"a{level:g}"
        man = json.loads((d / "manifest.json").read_text())
        (z0, z1), (y0, y1), (x0, x1) = man["report"]["roi"]
        roi = (slice(z0, z1), slice(y0, y1), slice(x0, x1))
        load = lambda f: np.asanyarray(nib.load(str(d / f)).dataobj)
        bl, fu = load("baseline.nii.gz").astype(np.float64), load("followup.nii.gz").astype(np.float64)
        lab = load("gtseg_baseline.nii.gz").astype(np.int32)
        diff = fu - bl
        outside = float(np.abs(diff).sum() - np.abs(diff[roi]).sum())
        L, B = lab[roi], bl[roi]
        near = ndi.distance_transform_edt(~np.isin(L, HIPPO)) <= near_mm
        mean_roi = pd.Series(B.ravel()).groupby(L.ravel()).mean()
        mean_near = pd.Series(B[near]).groupby(L[near]).mean()
        gt = ground_truth(man)
        rows.append({"subject": s, "image_change": float(diff[roi].sum()), "outside_roi_abs_change": outside,
                     "predicted_roi_means": sum(mean_roi.get(l, np.nan) * v for l, v in gt.items() if v),
                     "predicted_near_means": sum(mean_near.get(l, mean_roi.get(l, np.nan)) * v
                                                 for l, v in gt.items() if v),
                     "csf_near_over_roi": mean_near.get(24, np.nan) / mean_roi.get(24, np.nan)})
    per = pd.DataFrame(rows)
    per["ratio_roi_means"] = per.image_change / per.predicted_roi_means
    per["ratio_near_means"] = per.image_change / per.predicted_near_means
    out = []
    for k in ("roi_means", "near_means"):
        m, lo, hi = mean_ci(per[f"ratio_{k}"])
        out.append({"intensities": k, "mean_ratio": m, "lo": lo, "hi": hi,
                    "ratio_of_sums": per.image_change.sum() / per[f"predicted_{k}"].sum()})
    return per, pd.DataFrame(out)


def fill_ratio(subjects, level, pairs: Path, resampled: Path, synthseg: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    import nibabel as nib
    from commutator.atrophy.inject import _pure_csf_intensity

    rows = []
    for s in subjects:
        d = pairs / s / f"a{level:g}"
        man = json.loads((d / "manifest.json").read_text())
        (z0, z1), (y0, y1), (x0, x1) = man["report"]["roi"]
        roi = (slice(z0, z1), slice(y0, y1), slice(x0, x1))
        load = lambda f: np.asanyarray(nib.load(str(f)).dataobj)
        i0 = load(resampled / f"{s}_1mm.nii.gz").astype(np.float64)
        seg = np.rint(load(synthseg / f"{s}_seg.nii.gz")).astype(np.int32)
        bl, fu = load(d / "baseline.nii.gz").astype(np.float64), load(d / "followup.nii.gz").astype(np.float64)
        c = _pure_csf_intensity(i0, seg, (4, 5, 24, 43, 44))
        ih = float(i0[roi][np.isin(seg[roi], HIPPO)].mean())
        gt = sum(ground_truth(man)[h] for h in HIPPO)
        rows.append({"subject": s, "R": float((fu[roi] - bl[roi]).sum()) / ((ih - c) * gt),
                     "fill": man["report"]["config"].get("compensation_fill", "advect")})
    per = pd.DataFrame(rows)
    m, lo, hi = mean_ci(per.R)
    return per, pd.DataFrame([{"mean_R": m, "lo": lo, "hi": hi, "n": len(per), "fill": ",".join(sorted(set(per.fill))),
                               "accepted": bool(0.9 <= m <= 1.1)}])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=["mass-balance", "intensity", "fill", "all"])
    ap.add_argument("--subjects", default="configs/e1_subjects.txt")
    ap.add_argument("--config", default="configs/e1_atrophy.yaml")
    ap.add_argument("--vol", default="work/e1seg/vol")
    ap.add_argument("--pairs", default="work/pairs")
    ap.add_argument("--out", default="work/e1results/floor")
    ap.add_argument("--intensity-level", type=float, default=4.0)
    ap.add_argument("--resampled", default="work/resampled")
    ap.add_argument("--synthseg", default="work/synthseg")
    a = ap.parse_args(argv)
    subjects = read_subjects(a.subjects)
    levels = [l for l in yaml.safe_load(Path(a.config).read_text())["levels_pct"] if l > 0]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 140)
    if a.step in ("mass-balance", "all"):
        per, s = mass_balance(subjects, levels, Path(a.vol), Path(a.pairs))
        per.to_csv(out / "mass_balance_pairs.csv", index=False)
        s.to_csv(out / "mass_balance.csv", index=False)
        print(f"Mass balance, condition original, levels {levels}, {len(per)} pairs: change per group as a "
              f"fraction of the injected hippocampal loss (subject bootstrap 95 % CI)")
        print(s.round(3).to_string(index=False))
    if a.step in ("intensity", "all"):
        per, s = intensity(subjects, a.intensity_level, Path(a.pairs))
        per.to_csv(out / "intensity_pairs.csv", index=False)
        s.to_csv(out / "intensity.csv", index=False)
        print(f"\nIntensity check, level {a.intensity_level:g} %, {len(per)} pairs: measured / predicted change "
              f"of summed intensity (max change outside the ROI {per.outside_roi_abs_change.max():g})")
        print(s.round(3).to_string(index=False))
    if a.step == "fill":
        per, s = fill_ratio(subjects, a.intensity_level, Path(a.pairs), Path(a.resampled), Path(a.synthseg))
        tag = Path(a.pairs).name
        per.to_csv(out / f"fill_{tag}_pairs.csv", index=False)
        s.to_csv(out / f"fill_{tag}.csv", index=False)
        print(f"Intensity budget of {a.pairs}, level {a.intensity_level:g} %: R = 1 when the lost volume becomes pure CSF")
        print(per.round(3).to_string(index=False))
        print(s.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
