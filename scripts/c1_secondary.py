"""C1 secondary analyses, registered as reported but not confirmatory (PREREGISTRATION_C1.md, 7).

MDC95 of each condition from its sham (0 %) pairs, and the C1-C3 contrasts within each age
stratum. Reads the change tables that scripts/confirm.py wrote; run after it.

    python scripts/c1_secondary.py          # work/c1results/secondary_mdc95.csv, secondary_strata.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from commutator.e1.analyze import decide
from commutator.metrics.kappa import compare_kappa, fit_kappa, mdc95, years_of_atrophy

AD, CONTROL = 4.66, 1.41   # hippocampal atrophy, %/yr (Barnes et al. 2009)


def ci(a, b, sign=False):
    f = "{:+.3f}" if sign else "{:.3f}"
    return f"[{f.format(a)}, {f.format(b)}]"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", default="work/c1results")
    ap.add_argument("--selection", default="configs/c1_selection.json")
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    r = Path(a.results)
    e1b = pd.read_csv(r / "changes_e1b.csv")
    adv = pd.read_csv(r / "changes_e1_advect.csv")
    stratum = {s["stem"].split("-")[0]: s["stratum"] for s in json.loads(Path(a.selection).read_text())["selected"]}
    nb, seed = a.n_boot, a.seed
    orig = e1b[e1b.condition == "original"]
    dl = e1b[e1b.condition == "dl:L3_pr40"]
    subset = sorted(adv.subject.unique())
    both = pd.concat([orig[orig.subject.isin(subset)].assign(condition="E1b"), adv.assign(condition="E1")])

    rows = []
    for name, df in [("original (E1b)", orig), ("dl:L3_pr40 (E1b)", dl), ("original (E1)", adv)]:
        z = df[df.level == 0]
        m = mdc95(z.measured, z.subject, n_boot=nb, seed=seed)
        lo, hi = m.get("mdc95_ci", (float("nan"), float("nan")))
        rows.append({"condition": name, "n_sham": m["n"], "bias_logpct": round(m["bias"], 3),
                     "mdc95_logpct": round(m["mdc95"], 3), "mdc95_lo": round(lo, 3), "mdc95_hi": round(hi, 3),
                     "years_ad": round(years_of_atrophy(m["mdc95"], AD), 2),
                     "years_control": round(years_of_atrophy(m["mdc95"], CONTROL), 2)})
    mdc = pd.DataFrame(rows)

    rows = []
    for st in ["lt40", "40to59", "ge60"]:
        subs = [s for s, v in stratum.items() if v == st and s in set(e1b.subject)]
        c = e1b[e1b.subject.isin(subs)]
        o = c[c.condition == "original"]
        f = fit_kappa(o.injected, o.measured, o.subject, n_boot=nb, seed=seed)
        sub2 = [s for s in subset if s in subs]
        q2 = compare_kappa(both[both.subject.isin(sub2)], "E1b", "E1", n_boot=nb, seed=seed)
        q3 = compare_kappa(c, "original", "dl:L3_pr40", n_boot=nb, seed=seed)
        rows.append({"stratum": st, "n": len(subs),
                     "c1_kappa": round(f.kappa, 3), "c1_ci": ci(*f.kappa_ci),
                     "n_c2": len(sub2), "c2_delta": round(q2["delta_kappa"], 3), "c2_ci": ci(*q2["ci"], True),
                     "c3_delta": round(q3["delta_kappa"], 3), "c3_ci": ci(*q3["ci"], True),
                     "c3_rule": decide(q3["delta_kappa"], q3["ci"], 0.05)})
    strata = pd.DataFrame(rows)

    kd = fit_kappa(dl.injected, dl.measured, dl.subject, n_boot=nb, seed=seed)
    mdc.to_csv(r / "secondary_mdc95.csv", index=False)
    strata.to_csv(r / "secondary_strata.csv", index=False)
    print(f"kappa(dl:L3_pr40, E1b) alone = {kd.kappa:.3f} {ci(*kd.kappa_ci)}")
    print(mdc.to_string(index=False))
    print(strata.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
