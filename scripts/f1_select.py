"""Apply the pre-registered F1 weight rule to finished training runs.

Rule (HYPOTHESES.md, configs/surrogate.yaml): among the candidate weights, take the largest
whose best validation PSNR (mean over the accelerated published protocols, the `best` that
cmt-train tracks) is at most 0.5 dB below that of dl. Runs are read from their own
config.yaml (loss.eq_weight) and val.csv; a run without final.pt is not finished and is
ignored. Exit status 0 if a weight is chosen, 3 if none of the finished runs passes.

    python scripts/f1_select.py --dl runs/dl --runs runs/dl_eq_w* --out runs/f1_selection.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ACCEL = ("L1_pr60", "L3_pr40", "VAL_pr60_R3")


def best_psnr(run: Path) -> tuple[float, int]:
    v = pd.read_csv(run / "val.csv")
    m = v[v.protocol.isin(ACCEL)].groupby("iter").psnr_out.mean()
    return float(m.max()), int(m.idxmax())


def select(dl: Path, runs: list[Path], bound_db: float = 0.5) -> dict:
    ref, ref_it = best_psnr(dl)
    cands = []
    for r in runs:
        if not (r / "final.pt").exists():
            continue
        w = float(yaml.safe_load((r / "config.yaml").read_text())["loss"]["eq_weight"])
        b, it = best_psnr(r)
        cands.append({"run": str(r), "eq_weight": w, "best_psnr": b, "best_iter": it,
                      "drop_db": ref - b, "passes": ref - b <= bound_db})
    passing = [c for c in cands if c["passes"]]
    chosen = max(passing, key=lambda c: c["eq_weight"]) if passing else None
    return {"dl_run": str(dl), "dl_best_psnr": ref, "dl_best_iter": ref_it, "bound_db": bound_db,
            "threshold_psnr": ref - bound_db, "candidates": sorted(cands, key=lambda c: -c["eq_weight"]),
            "chosen": chosen}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dl", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--bound-db", type=float, default=0.5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = select(Path(a.dl), [Path(r) for r in a.runs], a.bound_db)
    text = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)
    return 0 if res["chosen"] else 3


if __name__ == "__main__":
    sys.exit(main())
