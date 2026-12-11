"""Boundary shift integral (exploratory, outside the pre-registration).

SynthSeg per time point (κ 0.505) and SynthMorph registration (κ 0.537) both read about half of
a local hippocampal change. The image itself carries close to all of it (docs/E1_RESULTS.md,
2.2). The boundary shift integral (Freeborough & Fox, IEEE TMI 1997) measures a change
directly from the intensity difference of two aligned scans. It needs no segmentation of the
follow-up and no deformation model. E1 pairs share one grid with no motion, so no
registration is needed.

Per pair and side:

1. Normalise each image by two points from its own SynthSeg segmentation:
   pure CSF -> 0 (median over the lateral ventricles, eroded by 1 voxel) and
   grey matter -> 1 (median over hippocampus and amygdala, eroded by 1 voxel).
2. E = voxels within R mm of the baseline hippocampus (SynthSeg), less the voxels more than
   2 mm inside it.
3. BSI = voxel volume * sum over E of [clip(baseline, 0, 1) - clip(follow-up, 0, 1)].
   This is the volume of tissue exchanged for CSF.
4. measured change = 100 ln(1 - BSI / V), with V the baseline hippocampal volume (SynthSeg).

R = 6 mm is primary: the injection takes up the lost volume in CSF found within 6 mm. R = 3 mm
is secondary. Every condition is measured, and the mixed ones use the accel:conv baseline and
the dl follow-up. κ, MDC95 and paired contrasts reuse cmt-analyze's code.

    python scripts/bsi.py run        # measure every pair (parallel, resumable per condition), then analyse
    python scripts/bsi.py analyse
"""
from __future__ import annotations

import argparse
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import yaml
from nibabel.processing import resample_from_to
from scipy import ndimage as ndi

from commutator.e1.analyze import _pair_test, ground_truth, kappa_table
from commutator.e1.layout import Condition, image_name, image_path, read_subjects
from commutator.segment.synthseg import read_volumes

SIDES = {"left_hippocampus": 17, "right_hippocampus": 53}
CSF_REF = (4, 43)                 # lateral ventricles
GM_REF = (17, 53, 18, 54)         # hippocampi and amygdalae
RADII = (6.0, 3.0)                # primary first
INNER_MM = 2.0


def _seg_on(img: nib.Nifti1Image, seg_path) -> np.ndarray:
    s = nib.load(str(seg_path))
    s = nib.Nifti1Image(np.rint(np.asanyarray(s.dataobj)).astype(np.int16), s.affine)
    if s.shape != img.shape or not np.allclose(s.affine, img.affine, atol=1e-4):
        s = resample_from_to(s, img, order=0)
    return np.asanyarray(s.dataobj).astype(np.int16)


def normalise(data: np.ndarray, seg: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Map pure CSF to 0 and grey matter to 1 with medians over eroded label masks."""
    csf = ndi.binary_erosion(np.isin(seg, CSF_REF))
    gm = np.zeros_like(csf)
    for lab in GM_REF:
        gm |= ndi.binary_erosion(seg == lab)
    if csf.sum() < 20 or gm.sum() < 20:
        raise ValueError("too few pure CSF or grey-matter voxels to normalise")
    c, g = float(np.median(data[csf])), float(np.median(data[gm]))
    return (data - c) / (g - c), c, g


def bsi_pair(bl_path, fu_path, seg_bl_path, seg_fu_path, radii=RADII) -> dict:
    bi, fi = nib.load(str(bl_path)), nib.load(str(fu_path))
    if bi.shape != fi.shape or not np.allclose(bi.affine, fi.affine, atol=1e-4):
        raise ValueError(f"{bl_path} and {fu_path} are not on one grid")
    b = np.asanyarray(bi.dataobj).astype(np.float64)
    f = np.asanyarray(fi.dataobj).astype(np.float64)
    sb, sf = _seg_on(bi, seg_bl_path), _seg_on(fi, seg_fu_path)
    nb, cb, gb = normalise(b, sb)
    nf, cf, gf = normalise(f, sf)
    zooms = np.array(bi.header.get_zooms()[:3], float)
    vox = float(np.prod(zooms))
    diff = np.clip(nb, 0, 1) - np.clip(nf, 0, 1)
    out = {"csf_bl": cb, "gm_bl": gb, "csf_fu": cf, "gm_fu": gf}
    rmax = max(radii) + 2
    for side, lab in SIDES.items():
        h = sb == lab
        idx = np.argwhere(h)
        pad = np.ceil(rmax / zooms).astype(int)
        lo, hi = np.maximum(idx.min(0) - pad, 0), np.minimum(idx.max(0) + pad + 1, h.shape)
        box = tuple(slice(a, c) for a, c in zip(lo, hi))
        hb = h[box]
        outside = ndi.distance_transform_edt(~hb, sampling=zooms)
        inside = ndi.distance_transform_edt(hb, sampling=zooms)
        for r in radii:
            e = (outside <= r) & ~(inside > INNER_MM)
            out[f"bsi_{side}_r{r:g}"] = vox * float(diff[box][e].sum())
        out[f"nvox_{side}"] = int(hb.sum())
    return out


def _job(args):
    cond, subj, lvl, a = args
    c = Condition.parse(cond)
    src_bl = Condition("accel", "conv") if c.is_derived else c
    src_fu = Condition("dl", c.protocol) if c.is_derived else c
    bl = image_path(a["pairs"], subj, lvl, c, "baseline")
    fu = image_path(a["pairs"], subj, lvl, c, "followup")
    n_bl, n_fu = image_name(subj, lvl, src_bl, "baseline"), image_name(subj, lvl, src_fu, "followup")
    seg = Path(a["seg"])
    r = bsi_pair(bl, fu, seg / "seg" / f"{n_bl}.nii.gz", seg / "seg" / f"{n_fu}.nii.gz")
    v = read_volumes(seg / "vol" / f"{n_bl}.csv").iloc[0]
    rows = []
    for side in SIDES:
        row = {"condition": cond, "subject": subj, "level": lvl, "structure": side, "v_baseline": float(v[side])}
        for rad in RADII:
            bsi = r[f"bsi_{side}_r{rad:g}"]
            row[f"bsi_r{rad:g}"] = bsi
            row[f"measured_r{rad:g}"] = 100 * math.log(1 - bsi / float(v[side]))
        row.update({k: r[k] for k in ("csf_bl", "gm_bl", "csf_fu", "gm_fu")})
        rows.append(row)
    return rows


def run(a) -> int:
    cfg = yaml.safe_load(Path(a.config).read_text())
    ev = cfg["evaluation"]
    subjects = read_subjects(a.subjects)
    levels = [float(l) for l in cfg["levels_pct"]]
    conds = a.conditions or (ev["conditions"] + [f"mixed:{p}" for p in ev["mixed"]["protocols"]])
    out = Path(a.out)
    (out / "rows").mkdir(parents=True, exist_ok=True)
    shared = {"pairs": a.pairs, "seg": a.seg}
    for cond in conds:
        dest = out / "rows" / f"{Condition.parse(cond).token}.csv"
        if dest.exists():
            print(f"{cond}: done earlier", flush=True)
            continue
        jobs = [(cond, s, l, shared) for s in subjects for l in levels]
        rows = []
        if a.workers <= 1:
            results = map(_job, jobs)
        else:
            ex = ProcessPoolExecutor(max_workers=a.workers)
            results = ex.map(_job, jobs)
        for r in results:
            rows += r
        if a.workers > 1:
            ex.shutdown()
        pd.DataFrame(rows).to_csv(dest, index=False)
        d = pd.DataFrame(rows)
        four = d[d.level == 4.0]
        print(f"{cond}: {len(jobs)} pairs; mean change at 4 % (R 6 mm) {four.measured_r6.mean():+.3f} log%", flush=True)
    return analyse(a)


def analyse(a) -> int:
    cfg = yaml.safe_load(Path(a.config).read_text())
    ev = cfg["evaluation"]
    subjects = read_subjects(a.subjects)
    out = Path(a.out)
    d = pd.concat([pd.read_csv(p) for p in sorted((out / "rows").glob("*.csv"))], ignore_index=True)
    gt = ground_truth(a.pairs, subjects)
    d = d.merge(gt, on=["subject", "level", "structure"], how="left")
    d.loc[d.level == 0, "injected"] = 0.0
    d.to_csv(out / "changes.csv", index=False)
    nb, seed = int(ev["bootstrap"]["n"]), int(ev["bootstrap"]["seed"])
    margin = float(ev["equivalence_margin"])
    p = ev["primary_protocol"]
    order = list(dict.fromkeys(d.condition))
    lines = ["Boundary shift integral, two-point tissue normalisation, SynthSeg baseline hippocampus", ""]
    for rad in RADII:
        x = d.assign(measured=d[f"measured_r{rad:g}"])
        k = kappa_table(x, ev["annual_atrophy_pct"], nb, seed).set_index("condition").loc[order].reset_index()
        k.to_csv(out / f"kappa_r{rad:g}.csv", index=False)
        lines.append(f"region: {rad:g} mm around the hippocampus{' (primary)' if rad == RADII[0] else ''}")
        for r in k.itertuples():
            m = f"  MDC95 {r.mdc95:.3f} log%" if r.mdc95 == r.mdc95 else ""
            lines.append(f"  {r.condition:20s} kappa {r.kappa:.3f} [{r.kappa_lo:.3f}, {r.kappa_hi:.3f}]{m}")
        for name, (u, v) in {"H-A": ("original", f"dl:{p}"), "H-C": (f"classical:{p}", f"dl:{p}"),
                             "H-D": (f"dl_eq:{p}", f"dl:{p}"), "accel-dl": (f"accel:{p}", f"dl:{p}")}.items():
            if {u, v} <= set(x.condition):
                t = _pair_test(x, u, v, margin, nb, seed, name)
                lines.append(f"  {name}: kappa({u}) - kappa({v}) = {t['value']:+.3f} "
                             f"[{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}] -> {t['decision']}")
        lines.append("")
    lines.append("For comparison: kappa(original) SynthSeg 0.505 [0.478, 0.532], registration 0.537 [0.515, 0.560]")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n")
    print(text)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=["run", "analyse"])
    ap.add_argument("--conditions", nargs="*", default=None, help="default: E1 conditions and the mixed ones")
    ap.add_argument("--subjects", default="configs/e1_subjects.txt")
    ap.add_argument("--config", default="configs/e1_atrophy.yaml")
    ap.add_argument("--pairs", default="work/pairs")
    ap.add_argument("--seg", default="work/e1seg")
    ap.add_argument("--out", default="work/bsi")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    return run(a) if a.step == "run" else analyse(a)


if __name__ == "__main__":
    sys.exit(main())
