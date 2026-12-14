"""C1, the pre-registered confirmatory analysis (PREREGISTRATION_C1.md). Frozen before any C1 data.

    python scripts/confirm.py                       # after scripts/c1_prepare.sh and the segmentation
    python scripts/confirm.py --exclusions          # list the subjects the QC rule excludes, and stop

C1  kappa(original) with SynthSeg on the E1b (tissue-conserving) pairs, all subjects:
    confirmed if its 95 % upper bound is below decision.c1_upper.
C2  kappa(E1b) - kappa(E1) for `original`, the advect subset, paired by subject:
    confirmed if its 95 % lower bound is above decision.c2_lower.
C3  kappa(original) - kappa(dl:L3_pr40) on the E1b pairs, all subjects, read with E1's rule
    (`decide`, margin decision.c3_margin): equivalence if the 95 % interval lies within +/- margin.
Intervals: subject-cluster bootstrap, decision.bootstrap.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

from commutator.e1.analyze import decide, ground_truth, load_volumes, measured_changes
from commutator.e1.layout import read_subjects
from commutator.e1.segment import qc_report
from commutator.metrics.kappa import compare_kappa, fit_kappa


def changes(pairs, seg, subjects, conditions, structures) -> pd.DataFrame:
    v = load_volumes(seg)
    v = v[v.subject.isin(subjects) & v.condition.isin(conditions)]
    ch = measured_changes(v, structures)
    return ch.merge(ground_truth(pairs, subjects), on=["subject", "level", "structure"], how="left").dropna(
        subset=["injected"])


def excluded(seg, subjects, threshold) -> list[str]:
    rep = qc_report(seg, subjects, threshold)
    return sorted(rep[rep.status == "FAIL"].subject.unique()) if len(rep) else []


def analyse(cfg: dict, base: dict, work: Path, out: Path) -> dict:
    d = cfg["decision"]
    nb, seed = int(d["bootstrap"]["n"]), int(d["bootstrap"]["seed"])
    structs = base["evaluation"]["structures"]
    p = cfg["protocol"]
    subjects = read_subjects("configs/c1_subjects.txt")
    adv = read_subjects("configs/c1_advect_subjects.txt")
    thr = float(cfg["subjects"]["qc_threshold"])
    drop = excluded(work / "cseg", subjects, thr)
    subjects = [s for s in subjects if s not in drop]
    adv = [s for s in adv if s not in drop]
    c = changes(work / "pairs_c", work / "cseg", subjects, ["original", f"dl:{p}"], structs)
    a = changes(work / "pairs_ca", work / "caseg", adv, ["original"], structs)
    out.mkdir(parents=True, exist_ok=True)
    c.to_csv(out / "changes_e1b.csv", index=False)
    a.to_csv(out / "changes_e1_advect.csv", index=False)

    orig = c[c.condition == "original"]
    k1 = fit_kappa(orig.injected, orig.measured, orig.subject, n_boot=nb, seed=seed)
    c1 = {"kappa": k1.kappa, "ci": list(k1.kappa_ci), "n_subjects": int(orig.subject.nunique()),
          "confirmed": bool(k1.kappa_ci[1] < float(d["c1_upper"]))}

    both = pd.concat([orig[orig.subject.isin(adv)].assign(condition="E1b"), a.assign(condition="E1")])
    r2 = compare_kappa(both, "E1b", "E1", n_boot=nb, seed=seed)
    c2 = {"delta": r2["delta_kappa"], "ci": list(r2["ci"]), "n_subjects": len(set(adv) & set(a.subject)),
          "confirmed": bool(r2["ci"][0] > float(d["c2_lower"]))}

    r3 = compare_kappa(c, "original", f"dl:{p}", n_boot=nb, seed=seed)
    m = float(d["c3_margin"])
    c3 = {"delta": r3["delta_kappa"], "ci": list(r3["ci"]), "n_subjects": int(c.subject.nunique()),
          "decision": decide(r3["delta_kappa"], r3["ci"], m),
          "equivalent": bool(-m < r3["ci"][0] and r3["ci"][1] < m)}
    res = {"excluded_by_qc": drop, "C1": c1, "C2": c2, "C3": c3}
    (out / "confirm.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default="configs/c1_confirm.yaml")
    ap.add_argument("--work", default="work")
    ap.add_argument("--out", default="work/c1results")
    ap.add_argument("--exclusions", action="store_true")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text())
    base = yaml.safe_load(Path(cfg["base_config"]).read_text())
    if a.exclusions:
        drop = excluded(Path(a.work) / "cseg", read_subjects("configs/c1_subjects.txt"),
                        float(cfg["subjects"]["qc_threshold"]))
        print("excluded by the QC rule:", ", ".join(drop) or "none")
        return 0
    r = analyse(cfg, base, Path(a.work), Path(a.out))
    print(f"QC exclusions: {', '.join(r['excluded_by_qc']) or 'none'}")
    c1, c2, c3 = r["C1"], r["C2"], r["C3"]
    print(f"C1 kappa(original, E1b) = {c1['kappa']:.3f} [{c1['ci'][0]:.3f}, {c1['ci'][1]:.3f}], "
          f"n {c1['n_subjects']} -> {'confirmed' if c1['confirmed'] else 'not confirmed'}")
    print(f"C2 kappa(E1b) - kappa(E1) = {c2['delta']:+.3f} [{c2['ci'][0]:+.3f}, {c2['ci'][1]:+.3f}], "
          f"n {c2['n_subjects']} -> {'confirmed' if c2['confirmed'] else 'not confirmed'}")
    print(f"C3 kappa(original) - kappa(dl) = {c3['delta']:+.3f} [{c3['ci'][0]:+.3f}, {c3['ci'][1]:+.3f}], "
          f"n {c3['n_subjects']} -> {c3['decision']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
