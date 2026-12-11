"""Registration-based kappa (exploratory, outside the pre-registration).

E1 measured each time point by segmenting it alone, and SynthSeg passed through about half of
a local change (docs/E1_RESULTS.md). This script measures the same pairs by comparing the two
time points directly. It registers the follow-up (moving) to the baseline (fixed) with
SynthMorph's deformable model and integrates the Jacobian determinant of the warp over the
baseline hippocampus:

    change (log %) = 100 * ln( mean_{x in mask} det(I + du/dx) )

for each side. The primary mask is SynthSeg's segmentation of that condition's baseline, as a
pipeline would use it. The secondary mask is the injection's own label map (gtseg_baseline),
which isolates the registration step. kappa, MDC95 and the paired contrasts reuse cmt-analyze's
code.

    python scripts/reg_kappa.py run --conditions original dl:L3_pr40 accel:L3_pr40
    python scripts/reg_kappa.py analyse

`run` saves `mri_synthmorph -h` and `mri_synthmorph register -h` to work/reg/help.txt. It then
registers pair by pair, appending one row per pair to work/reg/jacobian.csv, and is resumable.
Warps are deleted once measured, except the IXI063 level 0 and 4 % `original` warps, which are
kept for inspection. SynthMorph's warp stores shifts in physical RAS space (mm). This script
assumes it maps a fixed-image point x to the moving image at x + u(x), so atrophy gives a mean
Jacobian below 1. `run` prints the first 4 % pair's value so that assumption can be checked.
`analyse --direction push` reverses it.
"""
from __future__ import annotations

import argparse
import csv
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import yaml
from nibabel.processing import resample_from_to

from commutator.e1.analyze import _pair_test, ground_truth, kappa_table
from commutator.e1.layout import Condition, image_name, image_path, read_subjects

HIPPO = {"left_hippocampus": 17, "right_hippocampus": 53}
KEEP = {("IXI063", 0.0, "original"), ("IXI063", 4.0, "original")}
FIELDS = ["condition", "subject", "level", "seconds", "syntax"] + [
    f"{k}_{side}" for side in HIPPO for k in ("meanj_seg", "nvox_seg", "meanj_gt", "nvox_gt")] + ["minj"]
SYNTAXES = {"register": lambda exe, warp, mov, fix: [exe, "register", "-m", "deform", "-t", str(warp), str(mov), str(fix)],
            "flat": lambda exe, warp, mov, fix: [exe, "-m", "deform", "-t", str(warp), str(mov), str(fix)]}


def jacobian_stats(warp_path, masks: dict[str, nib.Nifti1Image], margin: int = 4) -> dict:
    """Mean det(I + du/dx) of a RAS-mm displacement field over each mask (resampled to the warp's grid)."""
    w = nib.load(str(warp_path))
    u = np.asanyarray(w.dataobj).astype(np.float32)
    u = u.reshape(u.shape[:3] + (3,))
    grid = nib.Nifti1Image(np.zeros(u.shape[:3], np.uint8), w.affine)
    on_grid = {k: np.asanyarray(resample_from_to(m, grid, order=0).dataobj) > 0 for k, m in masks.items()}
    union = np.logical_or.reduce(list(on_grid.values()))
    if not union.any():
        raise ValueError(f"{warp_path}: no mask voxel falls on the warp grid")
    lo = np.maximum(np.argwhere(union).min(0) - margin, 0)
    hi = np.minimum(np.argwhere(union).max(0) + margin + 1, u.shape[:3])
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    ub = u[box]
    d = np.stack([np.stack(np.gradient(ub[..., c], axis=(0, 1, 2)), -1) for c in range(3)], -2)   # du_c / dijk_a
    jac = np.eye(3, dtype=np.float32) + d @ np.linalg.inv(w.affine[:3, :3]).astype(np.float32)
    det = np.linalg.det(jac)
    out = {"minj": float(det.min())}
    for k, m in on_grid.items():
        mb = m[box]
        out[k] = (float(det[mb].mean()), int(mb.sum()))
    return out


def _mask(seg_path, label) -> nib.Nifti1Image:
    s = nib.load(str(seg_path))
    return nib.Nifti1Image((np.rint(np.asanyarray(s.dataobj)) == label).astype(np.uint8), s.affine)


def register(exe, warp, moving, fixed, syntax, log, reg: float | None = None) -> tuple[int, str]:
    cmd = SYNTAXES[syntax](exe, warp, moving, fixed)
    if reg is not None:                          # SynthMorph's -r lambda (default 0.5)
        cmd[-4:-4] = ["-r", f"{reg:g}"]          # before "-t warp moving fixed"
    with open(log, "w") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    return r.returncode, " ".join(cmd)


def done(table: Path) -> set[tuple]:
    if not table.exists():
        return set()
    d = pd.read_csv(table)
    return {(r.condition, r.subject, float(r.level)) for r in d.itertuples()}


def run(a) -> int:
    cfg = yaml.safe_load(Path(a.config).read_text())
    subjects = [s for s in read_subjects(a.subjects) if not a.only or s in a.only]
    levels = [float(l) for l in cfg["levels_pct"] if a.levels is None or float(l) in a.levels]
    out = Path(a.out)
    (out / "warps").mkdir(parents=True, exist_ok=True)
    if shutil.which(a.exe) is None:
        raise SystemExit(f"{a.exe} not found; source FreeSurfer first")
    help_txt = out / "help.txt"
    if not help_txt.exists():
        with open(help_txt, "w") as f:
            for args in ([a.exe, "-h"], [a.exe, "register", "-h"]):
                f.write(f"$ {' '.join(args)}\n")
                f.flush()
                subprocess.run(args, stdout=f, stderr=subprocess.STDOUT)
                f.write("\n")
    table = out / "jacobian.csv"
    have = done(table)
    jobs = [(Condition.parse(c), s, l) for c in a.conditions for s in subjects for l in levels]
    first = [j for j in jobs if (j[1], j[2], str(j[0])) in KEEP]          # IXI063 sham and 4 % first
    jobs = first + [j for j in jobs if j not in first]
    todo = [j for j in jobs if (str(j[0]), j[1], j[2]) not in have]
    print(f"{len(jobs)} pairs, {len(todo)} to register", flush=True)
    syntax = a.syntax
    t_start, n = time.perf_counter(), 0
    for cond, subj, lvl in todo:
        fixed = image_path(a.pairs, subj, lvl, cond, "baseline")
        moving = image_path(a.pairs, subj, lvl, cond, "followup")
        if not (fixed.exists() and moving.exists()):
            print(f"skip {cond} {subj} a{lvl:g}: images missing", flush=True)
            continue
        name = image_name(subj, lvl, cond, "baseline")
        warp = out / "warps" / f"{subj}__a{lvl:g}__{cond.token}.nii.gz"
        log = out / "warps" / f"{subj}__a{lvl:g}__{cond.token}.log"
        t0 = time.perf_counter()
        tried = [syntax] if syntax else list(SYNTAXES)
        for syn in tried:
            rc, cmd = register(a.exe, warp, moving, fixed, syn, log, a.reg)
            if rc == 0 and warp.exists():
                syntax = syn
                break
        else:
            print(f"registration failed for {name} ({', '.join(tried)}); see {log} and {help_txt}", flush=True)
            return 1
        secs = time.perf_counter() - t0
        masks = {}
        for side, lab in HIPPO.items():
            masks[f"seg_{side}"] = _mask(Path(a.seg) / f"{name}.nii.gz", lab)
            masks[f"gt_{side}"] = _mask(Path(a.pairs) / subj / f"a{lvl:g}" / "gtseg_baseline.nii.gz", lab)
        st = jacobian_stats(warp, masks)
        row = {"condition": str(cond), "subject": subj, "level": lvl, "seconds": round(secs, 1), "syntax": syntax,
               "minj": st["minj"]}
        for side in HIPPO:
            row[f"meanj_seg_{side}"], row[f"nvox_seg_{side}"] = st[f"seg_{side}"]
            row[f"meanj_gt_{side}"], row[f"nvox_gt_{side}"] = st[f"gt_{side}"]
        new = not table.exists()
        with open(table, "a", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                wr.writeheader()
            wr.writerow(row)
        if (subj, lvl, str(cond)) not in KEEP:
            warp.unlink()
        n += 1
        rate = (time.perf_counter() - t_start) / n
        gt = 100 * math.log(np.mean([row["meanj_gt_left_hippocampus"], row["meanj_gt_right_hippocampus"]]))
        print(f"{cond} {subj} a{lvl:g}: {secs:.0f} s; GT-mask change {gt:+.3f} log%, min J {st['minj']:.3f}; "
              f"{n}/{len(todo)}, ~{(len(todo) - n) * rate / 3600:.1f} h left", flush=True)
    return analyse(a)


def changes(table: Path, pairs, subjects, direction: str) -> pd.DataFrame:
    d = pd.read_csv(table)
    sign = 1.0 if direction == "pull" else -1.0
    rows = []
    for r in d.itertuples():
        for side in HIPPO:
            rows.append({"condition": r.condition, "subject": r.subject, "level": float(r.level), "structure": side,
                         "measured": sign * 100 * math.log(getattr(r, f"meanj_seg_{side}")),
                         "measured_gt_mask": sign * 100 * math.log(getattr(r, f"meanj_gt_{side}"))})
    df = pd.DataFrame(rows)
    gt = ground_truth(pairs, subjects)
    df = df.merge(gt, on=["subject", "level", "structure"], how="left")
    df.loc[df.level == 0, "injected"] = 0.0
    return df


def analyse(a) -> int:
    cfg = yaml.safe_load(Path(a.config).read_text())
    ev = cfg["evaluation"]
    subjects = read_subjects(a.subjects)
    out = Path(a.out)
    df = changes(out / "jacobian.csv", a.pairs, subjects, a.direction)
    df.to_csv(out / "changes.csv", index=False)
    annual = {k: v for k, v in ev["annual_atrophy_pct"].items()}
    nb, seed = int(ev["bootstrap"]["n"]), int(ev["bootstrap"]["seed"])
    tabs = {"SynthSeg baseline mask": kappa_table(df, annual, nb, seed),
            "injection label mask": kappa_table(df.assign(measured=df.measured_gt_mask), annual, nb, seed)}
    lines = [f"Registration-based kappa (SynthMorph deform{'' if a.reg is None else f', -r {a.reg:g}'}, "
             f"follow-up -> baseline), direction '{a.direction}'",
             f"{df.subject.nunique()} subjects, {len(df)} observations", ""]
    for title, t in tabs.items():
        t.to_csv(out / f"kappa_{'seg' if 'SynthSeg' in title else 'gt'}.csv", index=False)
        lines.append(f"mask: {title}")
        for r in t.itertuples():
            k = f"kappa {r.kappa:.3f} [{r.kappa_lo:.3f}, {r.kappa_hi:.3f}]" if hasattr(r, "kappa") and r.kappa == r.kappa else "kappa n/a"
            m = f"MDC95 {r.mdc95:.3f} log%" if hasattr(r, "mdc95") and r.mdc95 == r.mdc95 else ""
            lines.append(f"  {r.condition:20s} n {r.n_obs:4d}  {k}  {m}")
        lines.append("")
    conds = set(df.condition)
    p = ev["primary_protocol"]
    for x, y in (("original", f"dl:{p}"), (f"accel:{p}", f"dl:{p}")):
        if {x, y} <= conds:
            r = _pair_test(df, x, y, float(ev["equivalence_margin"]), nb, seed, f"{x} - {y}")
            lines.append(f"kappa({x}) - kappa({y}), SynthSeg mask: {r['value']:+.3f} "
                         f"[{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] -> {r['decision']}")
    lines.append("")
    lines.append("E1 for comparison (SynthSeg volumes per time point): original 0.505 [0.478, 0.532], "
                 "dl:L3_pr40 0.500 [0.447, 0.555], accel:L3_pr40 0.510 [0.447, 0.575]")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n")
    print(text)
    return 0


def compare(a) -> int:
    """kappa per run directory on the pairs they all share, and paired differences from the first."""
    from commutator.metrics.kappa import compare_kappa, fit_kappa

    ev = yaml.safe_load(Path(a.config).read_text())["evaluation"]
    nb, seed = int(ev["bootstrap"]["n"]), int(ev["bootstrap"]["seed"])
    subjects = read_subjects(a.subjects)
    frames = {}
    for d in a.dirs:
        f = changes(Path(d) / "jacobian.csv", a.pairs, subjects, a.direction)
        frames[d] = f[f.condition.isin(a.conditions)]
    key = ["condition", "subject", "level", "structure"]
    common = set.intersection(*[set(map(tuple, f[key].itertuples(index=False))) for f in frames.values()])
    lines = [f"{len(common)} observations shared by {len(frames)} runs "
             f"({len({k[1] for k in common})} subjects, levels {sorted({k[2] for k in common})})"]
    tagged = []
    for d, f in frames.items():
        f = f[[tuple(r) in common for r in f[key].itertuples(index=False)]]
        k = fit_kappa(f.injected, f.measured, f.subject, n_boot=nb, seed=seed)
        lines.append(f"  {d:28s} kappa {k.kappa:.3f} [{k.kappa_ci[0]:.3f}, {k.kappa_ci[1]:.3f}]")
        tagged.append(f.assign(condition=d))
    both = pd.concat(tagged, ignore_index=True)
    for d in a.dirs[1:]:
        r = compare_kappa(both, d, a.dirs[0], n_boot=nb, seed=seed)
        lines.append(f"  kappa({d}) - kappa({a.dirs[0]}): {r['delta_kappa']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]")
    text = "\n".join(lines)
    print(text)
    Path(a.dirs[-1], "compare.txt").write_text(text + "\n")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=["run", "analyse", "compare"])
    ap.add_argument("dirs", nargs="*", help="compare: run directories, the first is the reference")
    ap.add_argument("--conditions", nargs="+", default=["original"])
    ap.add_argument("--subjects", default="configs/e1_subjects.txt")
    ap.add_argument("--config", default="configs/e1_atrophy.yaml")
    ap.add_argument("--pairs", default="work/pairs")
    ap.add_argument("--seg", default="work/e1seg/seg")
    ap.add_argument("--out", default="work/reg")
    ap.add_argument("--exe", default="mri_synthmorph")
    ap.add_argument("--syntax", choices=list(SYNTAXES), default=None, help="default: try each, keep the first that works")
    ap.add_argument("--direction", choices=["pull", "push"], default="pull")
    ap.add_argument("--reg", type=float, default=None, help="SynthMorph -r lambda (its default: 0.5)")
    ap.add_argument("--only", nargs="*", default=None, help="subjects to register (default: all)")
    ap.add_argument("--levels", nargs="*", type=float, default=None, help="levels to register (default: all)")
    a = ap.parse_args(argv)
    return {"run": run, "analyse": analyse, "compare": compare}[a.step](a)


if __name__ == "__main__":
    sys.exit(main())
