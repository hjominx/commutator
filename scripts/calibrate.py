"""Subject-specific calibration of a measured change (exploratory, outside the pre-registration).

The measurement chain reads about half of a local hippocampal change (docs/E1_RESULTS.md). A
clinic cannot know a patient's true change, but it can inject a known change into the patient's
own images and run the whole chain on them. The slope of measured on injected change gives the
patient's own kappa, and the measured change divided by it estimates the true change.

This script simulates that on the E1 measurements. For each condition, subject, side and target
level L in {1, 2, 4}:

    kappa_subject     slope through the origin of measured on injected change, that subject and
                      side, at the two non-zero levels other than L
    kappa_population  the same over the other subjects (both sides), same condition and levels
    corrected         measured / kappa;  error = corrected - injected  (log %)

It compares the RMSE of the raw, the population-corrected and the subject-corrected change,
with a subject-bootstrap interval for RMSE(subject) - RMSE(population). It also turns each
condition's MDC95 into true-change units (MDC95 / kappa): the smallest true change the chain
can tell from no change.

    python scripts/calibrate.py work/e1results/changes.csv --kappa work/e1results/kappa.csv
    python scripts/calibrate.py work/reg/changes.csv
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SIDES = ("left_hippocampus", "right_hippocampus")
LEVELS = (1.0, 2.0, 4.0)
AD_LOGPCT = 100 * abs(math.log(1 - 0.0466))      # one year of AD hippocampal atrophy


def _slope0(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float((x * y).sum() / (x * x).sum())


def calibrate(df: pd.DataFrame) -> pd.DataFrame:
    """One row per condition x subject x side x target level, with both corrections."""
    d = df[df.structure.isin(SIDES) & df.level.isin(LEVELS)].dropna(subset=["injected", "measured"])
    rows = []
    for cond, c in d.groupby("condition", sort=False):
        for target in LEVELS:
            cal = c[c.level != target]
            tgt = c[c.level == target]
            per_subject = cal.groupby(["subject", "structure"]).apply(
                lambda g: _slope0(g.injected, g.measured), include_groups=False)
            for r in tgt.itertuples():
                k_s = per_subject.get((r.subject, r.structure), np.nan)
                others = cal[cal.subject != r.subject]
                k_p = _slope0(others.injected, others.measured)
                rows.append({"condition": cond, "subject": r.subject, "structure": r.structure, "level": target,
                             "injected": r.injected, "measured": r.measured,
                             "kappa_subject": k_s, "kappa_population": k_p,
                             "err_raw": r.measured - r.injected,
                             "err_population": r.measured / k_p - r.injected,
                             "err_subject": r.measured / k_s - r.injected})
    return pd.DataFrame(rows)


def _rmse(x) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def summarise(cal: pd.DataFrame, n_boot: int = 4000, seed: int = 0) -> pd.DataFrame:
    out = []
    rng = np.random.default_rng(seed)
    for cond, c in cal.groupby("condition", sort=False):
        subs = c.subject.unique()
        by = {s: c[c.subject == s] for s in subs}
        diffs = []
        for _ in range(n_boot):
            b = pd.concat([by[s] for s in rng.choice(subs, len(subs))])
            diffs.append(_rmse(b.err_subject) - _rmse(b.err_population))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        d = _rmse(c.err_subject) - _rmse(c.err_population)
        verdict = ("subject calibration better" if hi < 0 else
                   "subject calibration worse" if lo > 0 else "no better than population")
        out.append({"condition": cond, "n": len(c), "rmse_raw": _rmse(c.err_raw),
                    "rmse_population": _rmse(c.err_population), "rmse_subject": _rmse(c.err_subject),
                    "diff_subject_minus_population": d, "diff_lo": lo, "diff_hi": hi, "verdict": verdict,
                    "kappa_subject_sd": float(c.groupby(["subject", "structure"]).kappa_subject.first().std())})
    return pd.DataFrame(out)


def detectability(kappa_csv) -> pd.DataFrame:
    k = pd.read_csv(kappa_csv)
    k = k[k.mdc95 > 0].copy()
    k["mdc95_true_logpct"] = k.mdc95 / k.kappa
    k["mdc95_true_years_ad"] = k.mdc95_true_logpct / AD_LOGPCT
    return k[["condition", "kappa", "mdc95", "mdc95_true_logpct", "mdc95_true_years_ad"]]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("changes", help="changes.csv from cmt-analyze or reg_kappa.py")
    ap.add_argument("--kappa", default=None, help="kappa.csv with mdc95, for detectability in true-change units")
    ap.add_argument("--out", default=None, help="output folder (default: next to changes.csv)")
    a = ap.parse_args(argv)
    out = Path(a.out or Path(a.changes).parent / "calibration")
    out.mkdir(parents=True, exist_ok=True)
    cal = calibrate(pd.read_csv(a.changes))
    cal.to_csv(out / "calibration_rows.csv", index=False)
    s = summarise(cal)
    s.to_csv(out / "calibration.csv", index=False)
    pd.set_option("display.width", 160)
    print("RMSE of the estimated true change (log %); target level predicted from the other two")
    print(s.round(3).to_string(index=False))
    if a.kappa:
        det = detectability(a.kappa)
        det.to_csv(out / "detectability.csv", index=False)
        print("\nSmallest detectable true change: MDC95 / kappa")
        print(det.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
