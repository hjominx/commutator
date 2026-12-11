"""κ of one condition under two injections, paired by subject (exploratory; HYPOTHESES.md, E1b).

    python scripts/compare_injections.py --a work/pairs work/e1seg --b work/pairs_tc work/e1bseg

Each side is a pairs folder (for the ground truth) and a cmt-segment output folder (for the
volumes). The script prints κ for each side and κ(b) − κ(a) with a subject-bootstrap interval,
read by the rule in HYPOTHESES.md.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

from commutator.e1.analyze import ground_truth, load_volumes, measured_changes
from commutator.e1.layout import read_subjects
from commutator.metrics.kappa import compare_kappa, fit_kappa


def changes(pairs, seg, structures, subjects, condition) -> pd.DataFrame:
    v = load_volumes(seg)
    v = v[v.subject.isin(subjects) & (v.condition == condition)]
    ch = measured_changes(v, structures)
    ch = ch.merge(ground_truth(pairs, subjects), on=["subject", "level", "structure"], how="left")
    return ch.dropna(subset=["injected"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--a", nargs=2, metavar=("PAIRS", "SEG"), default=["work/pairs", "work/e1seg"])
    ap.add_argument("--b", nargs=2, metavar=("PAIRS", "SEG"), default=["work/pairs_tc", "work/e1bseg"])
    ap.add_argument("--labels", nargs=2, default=["E1", "E1b"])
    ap.add_argument("--condition", default="original")
    ap.add_argument("--subjects", default="configs/e1_subjects.txt")
    ap.add_argument("--config", default="configs/e1_atrophy.yaml")
    ap.add_argument("--out", default="work/e1bresults")
    a = ap.parse_args(argv)
    ev = yaml.safe_load(Path(a.config).read_text())["evaluation"]
    nb, seed = int(ev["bootstrap"]["n"]), int(ev["bootstrap"]["seed"])
    subjects = read_subjects(a.subjects)
    parts = []
    for lab, (pairs, seg) in zip(a.labels, (a.a, a.b)):
        parts.append(changes(pairs, seg, ev["structures"], subjects, a.condition).assign(condition=lab))
    df = pd.concat(parts, ignore_index=True)
    common = set(parts[0].subject) & set(parts[1].subject)
    df = df[df.subject.isin(common)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"changes_{a.condition.replace(':', '.')}.csv", index=False)
    lines = [f"condition {a.condition}, {len(common)} subjects in both"]
    for lab in a.labels:
        g = df[df.condition == lab]
        k = fit_kappa(g.injected, g.measured, g.subject, n_boot=nb, seed=seed)
        lines.append(f"  {lab:6s} kappa {k.kappa:.3f} [{k.kappa_ci[0]:.3f}, {k.kappa_ci[1]:.3f}]  (n {k.n_obs})")
    r = compare_kappa(df, a.labels[1], a.labels[0], n_boot=nb, seed=seed)
    lines.append(f"  kappa({a.labels[1]}) - kappa({a.labels[0]}): {r['delta_kappa']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]")
    text = "\n".join(lines)
    (out / "compare.txt").write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
