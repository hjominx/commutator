"""cmt-segment: SynthSeg on every E1 image, in resumable chunks.

One mri_synthseg call per chunk keeps the model load out of the per-image time. With a
text file as --i, SynthSeg takes text files for --o, --vol and --qc too, one path per
line (FreeSurfer wiki, SynthSeg), so every image gets its own volume CSV, named after the
image (layout.image_name). An image counts as segmented once its CSV holds a row; a rerun
skips those, so a chunk killed halfway loses only its unfinished images.

    <out>/seg/<name>.nii.gz      segmentation (for QC)
    <out>/vol/<name>.csv         SynthSeg volumes (soft segmentation, mm^3)
    <out>/qc/<name>.csv          SynthSeg QC scores
    <out>/chunks.csv             images, seconds and command per chunk
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

from ..segment.synthseg import read_volumes
from .layout import Condition, enumerate_images, read_subjects

DEFAULT_SECONDS_PER_IMAGE = 62.0   # SynthSeg-robust 2.0, CPU, 8 threads, Apple Silicon (IXI002)


def _strip(name: str) -> str:
    for ext in (".nii.gz", ".nii", ".mgz"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return name


def _valid(csv: Path) -> bool:
    try:
        return len(read_volumes(csv)) >= 1
    except Exception:                           # killed mid-write: segment again
        return False


def done_names(out_dir) -> set[str]:
    return {p.name[:-4] for p in Path(out_dir, "vol").glob("*.csv") if _valid(p)}


LOG_KEYS = ["chunk", "images", "seconds", "ok", "returncode", "missing", "stalled", "done", "command"]
_OLD_KEYS = ["chunk", "images", "seconds", "ok", "returncode", "missing", "command"]   # before 2026-12-08


def read_log(out_dir) -> pd.DataFrame:
    """chunks.csv as a table, whichever of the two row layouts each line was written in."""
    log = Path(out_dir) / "chunks.csv"
    if not log.exists():
        return pd.DataFrame(columns=LOG_KEYS)
    rows = []
    with open(log, newline="") as f:
        for i, row in enumerate(csv.reader(f)):
            if i == 0 or not row:
                continue
            keys = LOG_KEYS if len(row) == len(LOG_KEYS) else _OLD_KEYS if len(row) == len(_OLD_KEYS) else None
            if keys:
                rows.append(dict(zip(keys, row)))
    df = pd.DataFrame(rows, columns=LOG_KEYS)
    for c in ("chunk", "images", "returncode", "missing"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["seconds"] = pd.to_numeric(df.seconds, errors="coerce")
    for c in ("ok", "stalled"):
        df[c] = df[c].astype(str).str.lower().eq("true")
    df["done"] = pd.to_numeric(df["done"], errors="coerce").fillna(df.images.where(df.ok, df.images - df.missing))
    return df


def _append_log(out_dir, rec: dict) -> None:
    log = Path(out_dir) / "chunks.csv"
    if log.exists():
        with open(log, newline="") as f:
            header = next(csv.reader(f), [])
        if header != LOG_KEYS:                  # rewrite an older log in the current layout
            read_log(out_dir).to_csv(log, index=False)
    pd.DataFrame([rec])[LOG_KEYS].to_csv(log, mode="a", header=not log.exists(), index=False)


def _next_chunk_id(out_dir) -> int:
    ids = read_log(out_dir).chunk.dropna()
    return int(ids.max()) + 1 if len(ids) else 0


def synthseg_command(exe, in_txt, out_txt, vol_txt, qc_txt, robust=True, threads=8) -> list[str]:
    cmd = [exe, "--i", str(in_txt), "--o", str(out_txt), "--vol", str(vol_txt), "--qc", str(qc_txt),
           "--threads", str(threads), "--cpu"]
    if robust:
        cmd.append("--robust")
    return cmd


def run_chunk(jobs, out_dir, chunk_id, exe="mri_synthseg", robust=True, threads=8,
              stall_s: float | None = None, poll_s: float = 30.0) -> dict:
    """Segment ``jobs`` in one SynthSeg call. With ``stall_s``, a call that finishes no image
    for that long (awake time; a sleeping Mac does not count) is killed with its whole process
    group: on 2026-12-07/08 SynthSeg twice stopped mid-chunk and sat idle for hours."""
    out_dir = Path(out_dir)
    stage = out_dir / "stage" / f"chunk_{chunk_id:04d}"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    for sub in ("seg", "vol", "qc"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    lists = {"in": [], "out": [], "vol": [], "qc": []}
    for name, path in jobs:
        link = stage / f"{name}.nii.gz"
        link.symlink_to(Path(path).resolve())
        lists["in"].append(str(link))
        lists["out"].append(str((out_dir / "seg" / f"{name}.nii.gz").resolve()))
        lists["vol"].append(str((out_dir / "vol" / f"{name}.csv").resolve()))
        lists["qc"].append(str((out_dir / "qc" / f"{name}.csv").resolve()))
    for k, v in lists.items():
        (stage / f"{k}.txt").write_text("\n".join(v) + "\n")
    cmd = synthseg_command(exe, stage / "in.txt", stage / "out.txt", stage / "vol.txt", stage / "qc.txt",
                           robust, threads)
    want = {n for n, _ in jobs}
    n_ready = lambda: sum(_valid(out_dir / "vol" / f"{n}.csv") for n in want)
    t0 = time.perf_counter()
    stalled = False
    with open(stage / "synthseg.log", "w") as log_f:
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
        last_n, last_t = 0, t0
        while proc.poll() is None:
            time.sleep(poll_s)
            n, now = n_ready(), time.perf_counter()
            if n > last_n:
                last_n, last_t = n, now
            elif stall_s and now - last_t > stall_s:
                stalled = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                break
    seconds = time.perf_counter() - t0
    got = {n for n in want if _valid(out_dir / "vol" / f"{n}.csv")}
    ok = proc.returncode == 0 and want == got and not stalled
    if ok:
        shutil.rmtree(stage)                    # on failure the stage and its log stay for inspection
    rec = {"chunk": chunk_id, "images": len(jobs), "seconds": round(seconds, 1), "ok": ok,
           "returncode": proc.returncode, "missing": len(want - got), "stalled": stalled,
           "done": len(got), "command": " ".join(cmd)}
    _append_log(out_dir, rec)
    return rec


def qc_report(out_dir, subjects, threshold: float, level: float = 0.0) -> pd.DataFrame:
    """Pre-registered exclusion check: SynthSeg's QC scores (predicted Dice per region) on the
    level-0 baseline of `original`, the injected sham baseline, which has the anatomy of the
    original T1. A subject fails if any region scores below the threshold (0.65 in Billot et
    al., PNAS 2023)."""
    rows = []
    for s in subjects:
        p = Path(out_dir) / "qc" / f"{s}__a{level:g}__original__baseline.csv"
        if not p.exists():
            rows.append({"subject": s, "min_qc": float("nan"), "worst_region": "", "status": "not segmented"})
            continue
        r = read_volumes(p).iloc[0].apply(pd.to_numeric, errors="coerce").dropna()
        rows.append({"subject": s, "min_qc": float(r.min()), "worst_region": str(r.idxmin()),
                     "status": "FAIL" if r.min() < threshold else "ok"})
    return pd.DataFrame(rows)


HIPPOCAMPI = ("left_hippocampus", "right_hippocampus")


def technical_screen(out_dir, min_qc: float = 0.5, tiv_band=(0.9, 1.1)) -> pd.DataFrame:
    """Processing-failure screen over every segmented image (not a pre-registered exclusion).

    An image is flagged when SynthSeg's run broke rather than measured: any QC score below
    `min_qc`, a total intracranial volume outside `tiv_band` times that of the `original`
    image of the same subject, level and time point, or a hippocampus of zero volume. Atrophy
    and enhancement change the hippocampus by a few percent and leave the intracranial volume
    within a fraction of a percent, so none of these can be a real effect. A flagged image is
    segmented again once (HYPOTHESES.md, Deviations, 2026-12-09)."""
    from .layout import parse_name

    rows = []
    for p in sorted(Path(out_dir, "vol").glob("*.csv")):
        if not _valid(p):
            continue
        v = read_volumes(p).iloc[0]
        q = Path(out_dir, "qc", p.name)
        qs = read_volumes(q).iloc[0].apply(pd.to_numeric, errors="coerce").dropna() if q.exists() else pd.Series(dtype=float)
        rows.append({**parse_name(p.name[:-4]),
                     "min_qc": float(qs.min()) if len(qs) else float("nan"),
                     "worst_region": str(qs.idxmin()) if len(qs) else "",
                     "tiv": float(v["tiv"]),
                     "hippocampus_min": float(min(v[h] for h in HIPPOCAMPI))})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    ref = df[df.condition == "original"].set_index(["subject", "level", "tp"]).tiv.rename("tiv_original")
    df = df.join(ref, on=["subject", "level", "tp"])
    df["tiv_ratio"] = df.tiv / df.tiv_original
    reasons = []
    for r in df.itertuples():
        why = []
        if not r.min_qc >= min_qc:
            why.append(f"QC {r.min_qc:.3f} ({r.worst_region})")
        if not tiv_band[0] <= r.tiv_ratio <= tiv_band[1]:
            why.append(f"TIV ratio {r.tiv_ratio:.3f}")
        if not r.hippocampus_min > 0:
            why.append("hippocampus 0")
        reasons.append("; ".join(why))
    df["flag"] = reasons
    return df


def seconds_per_image(out_dir) -> float:
    df = read_log(out_dir)
    df = df[df.ok & (df.images > 0)]
    if len(df):
        return float(df.seconds.sum() / df.images.sum())
    return DEFAULT_SECONDS_PER_IMAGE


def main(argv=None):
    ap = argparse.ArgumentParser(description="SynthSeg every E1 image (resumable, chunked).")
    ap.add_argument("--pairs", default="work/pairs")
    ap.add_argument("--subjects", default="configs/e1_subjects.txt")
    ap.add_argument("--config", default="configs/e1_atrophy.yaml")
    ap.add_argument("--out", default="work/e1seg")
    ap.add_argument("--only", nargs="*", default=None, help="conditions to segment (default: config list)")
    ap.add_argument("--exploratory", action="store_true", help="also segment exploratory conditions")
    ap.add_argument("--max-images", type=int, default=None, help="stop after this many images")
    ap.add_argument("--dry-run", action="store_true", help="count what is pending and estimate the time")
    ap.add_argument("--qc-report", action="store_true",
                    help="print the pre-registered QC check on original level-0 baselines and stop")
    ap.add_argument("--screen", action="store_true",
                    help="flag segmentations that failed as a process (QC, intracranial volume) and stop")
    ap.add_argument("--exe", default="mri_synthseg")
    ap.add_argument("--chunk", type=int, default=None, help="images per SynthSeg call (default: config)")
    ap.add_argument("--stall-minutes", type=float, default=15.0,
                    help="kill and restart a SynthSeg call that finishes no image for this long (0: never)")
    ap.add_argument("--max-restarts", type=int, default=50)
    ap.add_argument("--poll-seconds", type=float, default=30.0)
    a = ap.parse_args(argv)

    cfg = yaml.safe_load(Path(a.config).read_text())
    ev = cfg["evaluation"]
    conds = a.only or (ev["conditions"] + (ev.get("exploratory_conditions", []) if a.exploratory else []))
    conds = [Condition.parse(c) for c in conds]
    subjects = read_subjects(a.subjects)
    if a.qc_report:
        rep = qc_report(a.out, subjects, float(ev["synthseg"]["qc_threshold"]))
        rep.to_csv(Path(a.out) / "qc_original.csv", index=False)
        print(rep.to_string(index=False))
        return int((rep.status == "FAIL").any())
    if a.screen:
        scr = technical_screen(a.out)
        scr.to_csv(Path(a.out) / "screen.csv", index=False)
        bad = scr[scr.flag != ""]
        print(f"{len(scr)} segmentations screened (QC >= 0.5, TIV within 0.9-1.1 of original, "
              f"hippocampi > 0): {len(bad)} flagged")
        if len(bad):
            print(bad[["name", "flag"]].to_string(index=False))
        else:
            print(f"lowest QC {scr.min_qc.min():.3f}; TIV ratio {scr.tiv_ratio.min():.4f}-{scr.tiv_ratio.max():.4f}")
        return int(len(bad) > 0)
    found, missing = enumerate_images(a.pairs, subjects, cfg["levels_pct"], conds)
    done = done_names(a.out)
    todo = [(n, p) for n, p in found if n not in done]
    if a.max_images is not None:
        todo = todo[: a.max_images]
    spi = seconds_per_image(a.out)
    by_cond = pd.Series([n.split("__")[2] for n, _ in todo], dtype=object).value_counts(sort=False)
    print(f"{len(subjects)} subjects, {len(conds)} conditions: {len(found)} images exist, "
          f"{len(done)} segmented, {len(todo)} to do, {len(missing)} not made yet")
    if len(by_cond):
        print(by_cond.to_string())
    print(f"estimate {len(todo) * spi / 3600:.1f} h at {spi:.0f} s/image")
    if a.dry_run or not todo:
        return 0
    if shutil.which(a.exe) is None:
        raise SystemExit(f"{a.exe} not found; source FreeSurfer first")
    sc = ev["synthseg"]
    step = int(a.chunk or sc["chunk"])
    stall_s = a.stall_minutes * 60 if a.stall_minutes > 0 else None
    total, n_done, restarts = len(todo), 0, 0
    t_start = time.perf_counter()
    while todo:
        jobs = todo[:step]
        rec = run_chunk(jobs, a.out, _next_chunk_id(a.out), a.exe, bool(sc["robust"]), int(sc["threads"]),
                        stall_s, a.poll_seconds)
        n_done += rec["done"]
        log = Path(a.out) / "stage" / ("chunk_%04d" % rec["chunk"]) / "synthseg.log"
        if rec["stalled"]:
            restarts += 1
            print(f"chunk {rec['chunk']} STALLED after {rec['done']}/{rec['images']} images; killed, "
                  f"restarting ({restarts}/{a.max_restarts}); log {log}", flush=True)
            if restarts > a.max_restarts:
                return 1
        elif not rec["ok"]:
            print(f"chunk {rec['chunk']} FAILED (returncode {rec['returncode']}, {rec['missing']} missing); "
                  f"see {log}", flush=True)
            return 1
        else:
            rate = (time.perf_counter() - t_start) / max(n_done, 1)
            print(f"chunk {rec['chunk']}: {rec['images']} images in {rec['seconds']:.0f} s; "
                  f"{n_done}/{total} done, ~{(total - n_done) * rate / 3600:.1f} h left", flush=True)
        done = done_names(a.out)
        todo = [(n, p) for n, p in todo if n not in done]
    return 0


if __name__ == "__main__":
    sys.exit(main())
