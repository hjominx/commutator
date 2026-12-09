"""Positive control for the E1 segmenter floor (exploratory, outside the pre-registration).

On the noise-free E1 pairs SynthSeg measures about half of every injected change, at the
hippocampus and at the CSF that takes up the lost volume alike (kappa(original) = 0.505).
This control asks whether SynthSeg also halves a change that keeps every shape: the whole
head scaled uniformly by a known volume ratio.

Each subject's 1 mm image I0 (work/resampled/<subj>_1mm.nii.gz, the image E1 injected into)
is scaled about the centre of its brain, half-way in opposite directions as in E1:

    baseline(y) = I0(c + (y - c) / s_b),  followup(y) = I0(c + (y - c) / s_f),
    s_b = r^(-1/6),  s_f = r^(+1/6),  r = 1 - pct / 100,

on I0's own grid, cubic spline, negatives clipped (as the injection does). Every structure,
and the intracranial volume, then has follow-up / baseline = r exactly. SynthSeg runs on
both with the E1 settings.

    python scripts/scale_control.py run        # make, segment (resumable), analyse
    python scripts/scale_control.py analyse    # results again from what is segmented

Outputs under work/scale/: images/, seg/, vol/, qc/, chunks.csv, results.csv, summary.txt.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import yaml
from scipy import ndimage as ndi

from commutator.e1.layout import read_subjects
from commutator.e1.segment import _valid, done_names, run_chunk, _next_chunk_id
from commutator.segment.synthseg import read_volumes

STRUCTURES = {
    "hippocampi": ["left_hippocampus", "right_hippocampus"],
    "amygdalae": ["left_amygdala", "right_amygdala"],
    "cerebral cortex": ["left_cerebral_cortex", "right_cerebral_cortex"],
    "cerebral white matter": ["left_cerebral_white_matter", "right_cerebral_white_matter"],
    "thalami": ["left_thalamus", "right_thalamus"],
    "lateral ventricles": ["left_lat_vent", "right_lat_vent"],
    "csf": ["csf"],
    "intracranial": ["tiv"],
}


def scale_image(img: np.ndarray, centre, s: float, order: int = 3) -> np.ndarray:
    """img(c + (y - c) / s) on img's own grid: the content enlarged by s about c."""
    c = np.asarray(centre, float)
    out = ndi.affine_transform(img.astype(np.float64), np.eye(3) / s, offset=c - c / s,
                               order=order, mode="constant", cval=0.0)
    if float(img.min()) >= 0.0:
        np.maximum(out, 0.0, out=out)
    return out.astype(np.float32)


def scales(pct: float) -> tuple[float, float]:
    r = 1.0 - pct / 100.0
    return r ** (-1 / 6), r ** (1 / 6)


def name(subject: str, pct: float, tp: str) -> str:
    return f"{subject}__s{pct:g}__{tp}"


def make(subjects, pct, resampled: Path, synthseg: Path, out: Path) -> list[tuple[str, Path]]:
    jobs = []
    s_b, s_f = scales(pct)
    for subj in subjects:
        paths = {tp: out / "images" / f"{name(subj, pct, tp)}.nii.gz" for tp in ("baseline", "followup")}
        if all(p.exists() for p in paths.values()):
            jobs += [(name(subj, pct, tp), p) for tp, p in paths.items()]
            continue
        im = nib.load(str(resampled / f"{subj}_1mm.nii.gz"))
        seg = np.asanyarray(nib.load(str(synthseg / f"{subj}_seg.nii.gz")).dataobj)
        if seg.shape != im.shape:
            raise SystemExit(f"{subj}: segmentation grid {seg.shape} differs from image {im.shape}")
        zooms = np.array(im.header.get_zooms()[:3])
        if not np.allclose(zooms, 1.0, atol=1e-3):
            raise SystemExit(f"{subj}: voxel size {zooms}, expected 1 mm isotropic")
        centre = ndi.center_of_mass(seg > 0)
        data = np.asanyarray(im.dataobj).astype(np.float64)
        for tp, s in (("baseline", s_b), ("followup", s_f)):
            hdr = im.header.copy()
            hdr.set_data_dtype(np.float32)
            hdr["scl_slope"] = np.nan
            hdr["scl_inter"] = np.nan
            paths[tp].parent.mkdir(parents=True, exist_ok=True)
            nib.save(nib.Nifti1Image(scale_image(data, centre, s), im.affine, hdr), str(paths[tp]))
            jobs.append((name(subj, pct, tp), paths[tp]))
        print(f"{subj}: scaled about brain centre {np.round(centre, 1)}", flush=True)
    return jobs


def segment(jobs, out: Path, chunk: int, threads: int, stall_minutes: float, max_restarts: int = 20,
            exe: str = "mri_synthseg", poll_s: float = 30.0) -> int:
    restarts = 0
    todo = [(n, p) for n, p in jobs if n not in done_names(out)]
    print(f"{len(jobs)} images, {len(todo)} to segment", flush=True)
    while todo:
        rec = run_chunk(todo[:chunk], out, _next_chunk_id(out), exe, True, threads,
                        stall_minutes * 60 if stall_minutes > 0 else None, poll_s)
        if rec["stalled"]:
            restarts += 1
            print(f"chunk {rec['chunk']} stalled after {rec['done']}/{rec['images']}; restarting "
                  f"({restarts}/{max_restarts})", flush=True)
            if restarts > max_restarts:
                return 1
        elif not rec["ok"]:
            print(f"chunk {rec['chunk']} failed (returncode {rec['returncode']}); see "
                  f"{out}/stage/chunk_{rec['chunk']:04d}/synthseg.log", flush=True)
            return 1
        else:
            print(f"chunk {rec['chunk']}: {rec['images']} images in {rec['seconds']:.0f} s", flush=True)
        done = done_names(out)
        todo = [(n, p) for n, p in todo if n not in done]
    return 0


def analyse(out: Path, subjects, pct, n_boot: int = 4000, seed: int = 0) -> pd.DataFrame:
    injected = 100.0 * math.log(1.0 - pct / 100.0)
    rows = []
    for subj in subjects:
        v = {}
        for tp in ("baseline", "followup"):
            p = out / "vol" / f"{name(subj, pct, tp)}.csv"
            if not _valid(p):
                break
            v[tp] = read_volumes(p).iloc[0]
        if len(v) < 2:
            continue
        q = [out / "qc" / f"{name(subj, pct, tp)}.csv" for tp in ("baseline", "followup")]
        min_qc = min(read_volumes(x).iloc[0].apply(pd.to_numeric, errors="coerce").min() for x in q)
        row = {"subject": subj, "min_qc": float(min_qc)}
        for g, cols in STRUCTURES.items():
            for col in cols:                     # each side is one observation, as in E1
                row[f"{col}"] = 100.0 * math.log(float(v["followup"][col]) / float(v["baseline"][col]))
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(df), size=(n_boot, len(df)))
    summary = []
    for g, cols in STRUCTURES.items():
        per_subject = df[cols].mean(axis=1).to_numpy()
        point = per_subject.mean() / injected
        lo, hi = np.percentile(per_subject[idx].mean(axis=1) / injected, [2.5, 97.5])
        summary.append({"structure": g, "measured_logpct": per_subject.mean(), "injected_logpct": injected,
                        "ratio": point, "ratio_lo": lo, "ratio_hi": hi, "n_subjects": len(df)})
    df.to_csv(out / "results.csv", index=False)
    s = pd.DataFrame(summary)
    s.to_csv(out / "summary.csv", index=False)
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=["run", "make", "segment", "analyse"])
    ap.add_argument("--pct", type=float, default=4.0, help="volume loss, percent (E1 top level: 4)")
    ap.add_argument("--subjects", default="configs/e1_subjects.txt")
    ap.add_argument("--config", default="configs/e1_atrophy.yaml")
    ap.add_argument("--resampled", default="work/resampled")
    ap.add_argument("--synthseg", default="work/synthseg")
    ap.add_argument("--out", default="work/scale")
    ap.add_argument("--chunk", type=int, default=10)
    ap.add_argument("--stall-minutes", type=float, default=15.0)
    ap.add_argument("--exe", default="mri_synthseg")
    ap.add_argument("--poll-seconds", type=float, default=30.0)
    a = ap.parse_args(argv)

    subjects = read_subjects(a.subjects)
    out = Path(a.out)
    sc = yaml.safe_load(Path(a.config).read_text())["evaluation"]["synthseg"]
    t0 = time.perf_counter()
    if a.step in ("run", "make", "segment"):
        jobs = make(subjects, a.pct, Path(a.resampled), Path(a.synthseg), out)
        if a.step == "make":
            return 0
        if __import__("shutil").which(a.exe) is None:
            raise SystemExit(f"{a.exe} not found; source FreeSurfer first")
        rc = segment(jobs, out, a.chunk, int(sc["threads"]), a.stall_minutes, exe=a.exe, poll_s=a.poll_seconds)
        if rc or a.step == "segment":
            return rc
    s = analyse(out, subjects, a.pct)
    if s.empty:
        print("nothing segmented yet")
        return 1
    df = pd.read_csv(out / "results.csv")
    lines = [f"Uniform scaling, follow-up / baseline volume = {1 - a.pct / 100:g} "
             f"({100 * math.log(1 - a.pct / 100):+.3f} log%) for every structure; "
             f"{len(df)} subjects, lowest QC {df.min_qc.min():.3f}",
             "ratio = measured / injected log change (1 = SynthSeg sees all of it); subject bootstrap 95% CI", ""]
    for r in s.itertuples():
        lines.append(f"{r.structure:22s} measured {r.measured_logpct:+.3f} log%  ratio {r.ratio:.3f} "
                     f"[{r.ratio_lo:.3f}, {r.ratio_hi:.3f}]")
    lines.append("")
    lines.append("E1 for comparison (local injection, noise-free 'original'): hippocampi kappa 0.505 [0.478, 0.532]")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n")
    print(text)
    print(f"({(time.perf_counter() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
