"""E1 subject selection: age-stratified, site-balanced, in a fixed hash order.

Within each age stratum the eligible subjects of each site are queued in sha256 order of
"e1|<id>|<seed>", and picked site by site (Guys, HH, IOP, Guys, ...) until the stratum's
quota is filled. A subject excluded before E1 segmentation (SynthSeg QC, injection
warning) is dropped from its queue, so the next subject of the same stratum and site
takes its place and no other pick moves.

Eligible: an IXI T1 file whose subject has exactly one recorded age (duplicate rows in
the demographics must agree within 0.01 years), and not a pilot subject.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd
import yaml

_STEM = re.compile(r"^IXI(\d{3})-([A-Za-z]+)-\d+-T1$")


def parse_stem(stem: str) -> tuple[int, str]:
    m = _STEM.match(stem)
    if not m:
        raise ValueError(f"not an IXI T1 stem: {stem}")
    return int(m.group(1)), m.group(2)


def load_demographics(path) -> pd.DataFrame:
    """IXI.xls ('Table' sheet) or a CSV with IXI_ID and AGE columns -> one row per IXI_ID."""
    path = Path(path)
    if path.suffix.lower() in {".xls", ".xlsx"}:
        book = pd.read_excel(path, sheet_name=None)
        df = book["Table"] if "Table" in book else next(iter(book.values()))
    else:
        df = pd.read_csv(path)
    df = df.rename(columns=str.strip)
    return pd.DataFrame({"id": pd.to_numeric(df["IXI_ID"], errors="coerce"),
                         "age": pd.to_numeric(df["AGE"], errors="coerce")}).dropna(subset=["id"])


def resolve_ages(demo: pd.DataFrame, tol_years: float = 0.01) -> tuple[dict, list, list]:
    """-> ({id: age}, ids with no age, ids whose duplicate rows disagree)."""
    ages, missing, conflicting = {}, [], []
    for i, grp in demo.groupby("id"):
        a = grp["age"].dropna()
        if a.empty:
            missing.append(int(i))
        elif a.max() - a.min() > tol_years:
            conflicting.append(int(i))
        else:
            ages[int(i)] = float(a.iloc[0])
    return ages, missing, conflicting


def select_e1(stems, demo: pd.DataFrame, strata, sites=("Guys", "HH", "IOP"), seed: int = 0,
              pilot=(), exclusions=None) -> dict:
    """strata: [(label, min_age, max_age_exclusive, n), ...]; exclusions: {stem or id: reason}."""
    exclusions = exclusions or {}
    excl_ids = {_as_id(k) for k in exclusions}
    pilot_ids = {_as_id(p) for p in pilot}
    ages, missing, conflicting = resolve_ages(demo)
    parsed = {s: parse_stem(s) for s in stems}
    ineligible = {"pilot": [], "no_age": [], "conflicting_age": [], "unknown_site": []}
    pool = []
    for stem, (i, site) in parsed.items():
        if i in pilot_ids:
            ineligible["pilot"].append(stem)
        elif i in conflicting:
            ineligible["conflicting_age"].append(stem)
        elif i not in ages:
            ineligible["no_age"].append(stem)
        elif site not in sites:
            ineligible["unknown_site"].append(stem)
        else:
            pool.append((stem, i, site, ages[i]))
    key = lambda r: hashlib.sha256(f"e1|{r[1]:03d}|{seed}".encode()).hexdigest()

    selected, order = [], {}
    for label, lo, hi, n in strata:
        members = [r for r in pool if lo <= r[3] < hi]
        queues = {s: [r[0] for r in sorted((r for r in members if r[2] == s), key=key)] for s in sites}
        order[label] = queues
        live = {s: [st for st in q if parsed[st][0] not in excl_ids] for s, q in queues.items()}
        picked, k = [], 0
        while len(picked) < n:
            if not any(live.values()):
                raise ValueError(f"stratum {label}: only {len(picked)} eligible subjects for {n}")
            s = sites[k % len(sites)]
            k += 1
            if live[s]:
                picked.append(live[s].pop(0))
        selected += [{"stem": st, "stratum": label, "site": parsed[st][1]} for st in picked]
    return {"seed": seed, "strata": [list(s) for s in strata], "sites": list(sites),
            "selected": selected, "order": order,
            "excluded": {str(k): v for k, v in exclusions.items()},
            "ineligible": {k: sorted(v) for k, v in ineligible.items()}}


def _as_id(x) -> int:
    if isinstance(x, int):
        return x
    m = re.match(r"^IXI(\d{3})", str(x))
    if not m:
        raise ValueError(f"not an IXI subject: {x}")
    return int(m.group(1))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Select the E1 subjects by the rule in the E1 config.")
    ap.add_argument("--ixi-dir", required=True)
    ap.add_argument("--demographics", required=True, help="IXI.xls (or a CSV with IXI_ID, AGE)")
    ap.add_argument("--config", default="configs/e1_atrophy.yaml")
    ap.add_argument("--out", default="configs/e1_subjects.txt")
    ap.add_argument("--record", default="configs/e1_selection.json")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text())["subjects"]
    stems = sorted(p.name[:-7] for p in Path(a.ixi_dir).glob("IXI*-T1.nii.gz"))
    res = select_e1(stems, load_demographics(a.demographics), [tuple(s) for s in cfg["strata"]],
                    tuple(cfg["sites"]), int(cfg["seed"]), cfg.get("pilot", []),
                    cfg.get("exclusions") or {})
    if len(res["selected"]) != int(cfg["n"]):
        raise SystemExit(f"selected {len(res['selected'])}, config says n = {cfg['n']}")
    lines = ["# E1 subjects, written by cmt-select from configs/e1_atrophy.yaml; do not edit by hand"]
    lines += [r["stem"] for r in res["selected"]]
    Path(a.out).write_text("\n".join(lines) + "\n")
    Path(a.record).write_text(json.dumps(res, indent=1) + "\n")
    counts = pd.DataFrame(res["selected"]).groupby(["stratum", "site"], sort=False).size()
    print(f"{len(stems)} T1 files, ineligible " +
          ", ".join(f"{k} {len(v)}" for k, v in res["ineligible"].items()) +
          f"; selected {len(res['selected'])} -> {a.out}")
    print(counts.unstack(fill_value=0).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
