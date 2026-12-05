"""cmt-analyze: the pre-registered E1 analysis (HYPOTHESES.md, "Outcomes" and H-A to H-F).

Inputs: SynthSeg volumes of every image (cmt-segment), ground truth per pair
(injection_summary.csv), UCE per protocol (degrade_summary.csv), the original
segmentation of each subject (H-E) and the sham pairs' images (quality, for H-C and H-D).

Outputs in --out: volumes.csv, changes.csv, kappa.csv, quality.csv, exploratory.csv,
hypotheses.json and summary.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

from ..metrics.kappa import _ols, compare_kappa, fit_kappa, mdc95, years_of_atrophy
from ..segment.synthseg import read_volumes
from .layout import parse_name, read_subjects
from .quality import quality_table


# ---------------------------------------------------------------- data
def load_volumes(seg_out) -> pd.DataFrame:
    """One row per image; the image is named by its CSV file (cmt-segment writes one per image).
    A CSV with several rows (a hand-made table) is read by its 'subject' column instead."""
    frames = []
    for p in sorted(Path(seg_out, "vol").glob("*.csv")):
        v = read_volumes(p)
        if len(v) == 1:
            v.index = [p.name[:-4]]
        frames.append(v)
    if not frames:
        raise FileNotFoundError(f"no volume CSVs under {seg_out}/vol")
    vol = pd.concat(frames)
    meta = pd.DataFrame([parse_name(str(n)) for n in vol.index])
    vol = vol.reset_index(drop=True)
    out = pd.concat([meta, vol], axis=1)
    return out.drop_duplicates("name", keep="last").reset_index(drop=True)


def measured_changes(vols: pd.DataFrame, structures, mixed_protocols=()) -> pd.DataFrame:
    keys = ["subject", "level", "condition"]
    long = vols.melt(id_vars=keys + ["tp"], value_vars=list(structures), var_name="structure",
                     value_name="volume")
    wide = long.pivot_table(index=keys + ["structure"], columns="tp", values="volume").reset_index()
    wide.columns.name = None
    parts = [wide]
    for p in mixed_protocols:
        bl = wide[wide.condition == "accel:conv"][["subject", "level", "structure", "baseline"]]
        fu = wide[wide.condition == f"dl:{p}"][["subject", "level", "structure", "followup"]]
        mx = bl.merge(fu, on=["subject", "level", "structure"])
        mx.insert(2, "condition", f"mixed:{p}")
        parts.append(mx)
    df = pd.concat(parts, ignore_index=True).dropna(subset=["baseline", "followup"])
    df = df[(df.baseline > 0) & (df.followup > 0)].copy()
    df["measured"] = 100.0 * np.log(df.followup / df.baseline)
    return df.rename(columns={"baseline": "v_baseline", "followup": "v_followup"})


def ground_truth(pairs_root, subjects) -> pd.DataFrame:
    rows = []
    for s in subjects:
        p = Path(pairs_root) / s / "injection_summary.csv"
        if p.exists():
            d = pd.read_csv(p)
            rows.append(pd.DataFrame({"subject": s, "level": d.requested_atrophy_pct.astype(float),
                                      "structure": d.structure, "injected": d.gt_change_logpct.astype(float)}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["subject", "level", "structure", "injected"])


def uce_table(pairs_root, subjects) -> pd.DataFrame:
    rows = [pd.read_csv(p) for s in subjects if (p := Path(pairs_root) / s / "degrade_summary.csv").exists()]
    if not rows:
        return pd.DataFrame(columns=["subject", "level_pct", "protocol", "uce_change"])
    d = pd.concat(rows, ignore_index=True)
    return d[d.level_pct > 0][["subject", "level_pct", "protocol", "uce_change"]]


def hippocampal_fraction(volumes_dir, subjects) -> pd.Series:
    """TIV-normalised baseline hippocampal volume per subject (mean of both sides), from the
    SynthSeg run on the original T1 (scripts/e1_prepare.sh)."""
    out = {}
    for s in subjects:
        p = Path(volumes_dir) / f"{s}_orig.csv"
        if p.exists():
            r = read_volumes(p).iloc[0]
            out[s] = 0.5 * (r["left_hippocampus"] + r["right_hippocampus"]) / r["tiv"]
    return pd.Series(out, name="hipp_frac", dtype=float)


# ---------------------------------------------------------------- statistics
def decide(delta: float, ci, margin: float) -> str:
    lo, hi = ci
    if lo > 0 and delta >= margin:
        return "supported"
    if hi < 0:
        verdict = "opposite direction"
    elif lo > 0:
        verdict = "detectable but negligible"
    else:
        verdict = "no detectable difference"
    if -margin < lo and hi < margin:
        verdict += f"; equivalent within ±{margin:g}"
    return verdict


def kappa_table(df: pd.DataFrame, annual: dict, n_boot: int, seed: int) -> pd.DataFrame:
    rows = []
    for cond, g in df.groupby("condition", sort=False):
        rec = {"condition": cond, "n_obs": len(g), "n_subjects": g.subject.nunique()}
        if g.injected.nunique() >= 2:
            f = fit_kappa(g.injected, g.measured, g.subject, n_boot=n_boot, seed=seed)
            rec.update(kappa=f.kappa, kappa_lo=f.kappa_ci[0], kappa_hi=f.kappa_ci[1],
                       intercept=f.intercept, intercept_lo=f.intercept_ci[0], intercept_hi=f.intercept_ci[1])
        z = g[g.level == 0]
        if len(z) >= 3:
            m = mdc95(z.measured, z.subject, n_boot=n_boot, seed=seed)
            rec.update(sham_bias=m["bias"], mdc95=m["mdc95"], mdc95_lo=m["mdc95_ci"][0], mdc95_hi=m["mdc95_ci"][1])
            for k, rate in annual.items():
                rec[f"mdc95_years_{k}"] = years_of_atrophy(m["mdc95"], rate)
                rec[f"sham_bias_years_{k}"] = years_of_atrophy(m["bias"], rate)
        rows.append(rec)
    return pd.DataFrame(rows)


def _pair_test(df, a, b, margin, n_boot, seed, hypothesis):
    sub = df[df.condition.isin([a, b])]
    if set(sub.condition) != {a, b}:
        return {"hypothesis": hypothesis, "status": f"missing data for {a} or {b}"}
    r = compare_kappa(sub, a, b, n_boot=n_boot, seed=seed)
    return {"hypothesis": hypothesis, "delta": f"kappa({a}) - kappa({b})", "value": r["delta_kappa"],
            "ci": list(r["ci"]), "decision": decide(r["delta_kappa"], r["ci"], margin), "n_boot": r["n_boot"]}


def h_b(df, protocols, annual, n_boot, seed) -> list[dict]:
    out = []
    ad_year = 100.0 * abs(np.log1p(-annual["ad"] / 100.0))
    rng = np.random.default_rng(seed)
    for p in protocols:
        z = df[(df.condition == f"mixed:{p}") & (df.level == 0)]
        if len(z) < 3:
            out.append({"hypothesis": "H-B", "condition": f"mixed:{p}", "status": "missing data"})
            continue
        stat = lambda d: abs(d.mean()) + 1.96 * d.std(ddof=1)
        subs = z.subject.unique()
        idx = {s: z.measured.values[z.subject.values == s] for s in subs}
        boots = [stat(np.concatenate([idx[s] for s in rng.choice(subs, len(subs))])) for _ in range(n_boot)]
        val = stat(z.measured.values)
        out.append({"hypothesis": "H-B", "condition": f"mixed:{p}", "value": float(val),
                    "ci": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
                    "bias": float(z.measured.mean()), "mdc95": float(1.96 * z.measured.std(ddof=1)),
                    "one_year_ad_logpct": ad_year, "exceeds_one_year_ad": bool(val > ad_year),
                    "years_ad": years_of_atrophy(val, annual["ad"])})
    return out


def _kappa_rows(df, subjects_draw):
    parts = [df[df.subject == s] for s in subjects_draw]
    d = pd.concat(parts) if parts else df.iloc[:0]
    return _ols(d.injected.values, d.measured.values)[0]


def h_e(df, frac, protocol, n_group, margin, n_boot, seed) -> dict:
    a, b = "original", f"dl:{protocol}"
    frac = frac[frac.index.isin(df.subject.unique())].sort_values()
    if len(frac) < 2 * n_group:
        return {"hypothesis": "H-E", "status": f"need {2 * n_group} subjects with an original segmentation"}
    low, high = list(frac.index[:n_group]), list(frac.index[-n_group:])
    da, db = df[df.condition == a], df[df.condition == b]
    att = lambda subs: _kappa_rows(da, subs) - _kappa_rows(db, subs)
    val = att(low) - att(high)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        l_, h_ = list(rng.choice(low, len(low))), list(rng.choice(high, len(high)))
        try:
            boots.append(att(l_) - att(h_))
        except ValueError:
            continue
    ci = [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))]
    return {"hypothesis": "H-E", "delta": f"[kappa({a}) - kappa({b})] lowest minus highest hippocampal tertile",
            "value": float(val), "ci": ci, "decision": decide(val, ci, margin),
            "attenuation_low": float(att(low)), "attenuation_high": float(att(high)),
            "low": low, "high": high, "n_boot": len(boots)}


def h_f(df, uce, protocols, n_boot, seed) -> dict:
    have = [p for p in protocols if (df.condition == f"dl:{p}").any() and (uce.protocol == p).any()]
    if len(have) < 3:
        return {"hypothesis": "H-F", "status": f"need dl and UCE for at least 3 protocols, have {have}"}
    subs = np.array(sorted(set(df.subject) & set(uce.subject)))
    dfp = {p: df[df.condition == f"dl:{p}"] for p in have}
    ucp = {p: uce[uce.protocol == p] for p in have}

    def stat(draw):
        k = [_kappa_rows(dfp[p], draw) for p in have]
        u = [np.median(np.concatenate([ucp[p].uce_change.values[ucp[p].subject.values == s] for s in draw]))
             for p in have]
        return spearmanr(u, 1.0 - np.asarray(k)).statistic, k, u

    rho, k, u = stat(list(subs))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        try:
            r = stat(list(rng.choice(subs, len(subs))))[0]
        except ValueError:
            continue
        if np.isfinite(r):
            boots.append(r)
    ci = [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))] if boots else [np.nan, np.nan]
    return {"hypothesis": "H-F", "value": float(rho), "ci": ci,
            "decision": "supported" if ci[0] > 0 else "not supported",
            "protocols": have, "kappa_dl": [float(x) for x in k], "median_uce": [float(x) for x in u],
            "n_boot": len(boots)}


def h_d_bound(q: pd.DataFrame, protocol, psnr_max, tol) -> dict:
    sel = q[q.protocol == protocol].groupby("tag")[["psnr", "snr_gain"]].mean()
    if not {"dl", "dl_eq"} <= set(sel.index):
        return {"status": "missing quality data"}
    drop = float(sel.loc["dl", "psnr"] - sel.loc["dl_eq", "psnr"])
    rel = float(sel.loc["dl_eq", "snr_gain"] / sel.loc["dl", "snr_gain"] - 1.0)
    return {"psnr_drop_db": drop, "snr_gain_rel": rel, "ok": bool(drop <= psnr_max and abs(rel) <= tol)}


def h_c_match(q: pd.DataFrame, protocol, tol) -> dict:
    sel = q[q.protocol == protocol].groupby("tag").snr_gain.mean()
    if not {"dl", "classical"} <= set(sel.index):
        return {"status": "missing quality data"}
    rel = float(sel["classical"] / sel["dl"] - 1.0)
    return {"snr_gain_rel": rel, "ok": bool(abs(rel) <= tol)}


# ---------------------------------------------------------------- report
def _fmt_ci(r):
    return f"{r['value']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]" if "value" in r else r.get("status", "")


def summary_md(kap: pd.DataFrame, hyp: dict, completeness: pd.DataFrame) -> str:
    cols = [c for c in ["condition", "n_subjects", "n_obs", "kappa", "kappa_lo", "kappa_hi", "intercept",
                        "sham_bias", "mdc95", "mdc95_years_ad"] if c in kap.columns]
    t = kap[cols].copy()
    lines = ["# E1 results", "", "## kappa and MDC95 (hippocampi, both sides, levels 0/1/2/4)", "",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in t.iterrows():
        lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r.values) + " |")
    lines += ["", "## Hypotheses", ""]
    for key in ("H-A", "H-C", "H-D", "H-E", "H-F"):
        r = hyp.get(key, {})
        extra = ""
        if key == "H-C" and "matching" in r:
            extra = f"; SNR-gain matching {r['matching']}"
        if key == "H-D" and "bound" in r:
            extra = f"; quality bound {r['bound']}"
        lines.append(f"- **{key}** {r.get('delta', '')}: {_fmt_ci(r)} -> {r.get('decision', '')}{extra}")
    for r in hyp.get("H-B", []):
        lines.append(f"- **H-B** {r.get('condition')}: |b| + MDC95 = {_fmt_ci(r)} log% "
                     f"(one year of AD = {r.get('one_year_ad_logpct', float('nan')):.2f})")
    inc = completeness[completeness.n_obs < completeness.n_obs.max()] if len(completeness) else completeness
    if len(inc):
        lines += ["", "## Incomplete conditions", "", inc.to_string(index=False)]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Pre-registered E1 analysis.")
    ap.add_argument("--pairs", default="work/pairs")
    ap.add_argument("--seg", default="work/e1seg")
    ap.add_argument("--volumes", default="work/volumes", help="SynthSeg volumes of the original T1s")
    ap.add_argument("--subjects", default="configs/e1_subjects.txt")
    ap.add_argument("--config", default="configs/e1_atrophy.yaml")
    ap.add_argument("--out", default="work/e1results")
    ap.add_argument("--no-quality", action="store_true", help="skip the image-quality pass over sham pairs")
    ap.add_argument("--n-boot", type=int, default=None)
    a = ap.parse_args(argv)

    cfg = yaml.safe_load(Path(a.config).read_text())["evaluation"]
    n_boot = a.n_boot or int(cfg["bootstrap"]["n"])
    seed = int(cfg["bootstrap"]["seed"])
    margin = float(cfg["equivalence_margin"])
    P = cfg["primary_protocol"]
    annual = {k: float(v) for k, v in cfg["annual_atrophy_pct"].items()}
    subjects = read_subjects(a.subjects)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    vols = load_volumes(a.seg)
    vols = vols[vols.subject.isin(subjects)]
    vols.to_csv(out / "volumes.csv", index=False)
    structs = cfg["structures"] + [s for s in cfg.get("exploratory_structures", []) if s in vols.columns]
    ch = measured_changes(vols, structs, cfg["mixed"]["protocols"])
    gt = ground_truth(a.pairs, subjects)
    ch = ch.merge(gt, on=["subject", "level", "structure"], how="left")
    ch.to_csv(out / "changes.csv", index=False)

    df = ch[ch.structure.isin(cfg["structures"])].dropna(subset=["injected"])
    completeness = df.groupby("condition", sort=False).agg(n_obs=("measured", "size"),
                                                           n_subjects=("subject", "nunique")).reset_index()
    kap = kappa_table(df, annual, n_boot, seed)
    kap.to_csv(out / "kappa.csv", index=False)

    exp = ch[~ch.structure.isin(cfg["structures"])]
    if len(exp):
        exp.groupby(["condition", "structure", "level"]).measured.agg(["mean", "std", "size"]).reset_index() \
           .to_csv(out / "exploratory.csv", index=False)

    q = pd.DataFrame()
    if not a.no_quality:
        q = quality_table(a.pairs, subjects, sorted({c.split(":")[1] for c in cfg["conditions"] if ":" in c}))
        q.to_csv(out / "quality.csv", index=False)

    hyp = {"H-A": _pair_test(df, "original", f"dl:{P}", margin, n_boot, seed, "H-A"),
           "H-C": _pair_test(df, f"classical:{P}", f"dl:{P}", margin, n_boot, seed, "H-C"),
           "H-D": _pair_test(df, f"dl_eq:{P}", f"dl:{P}", margin, n_boot, seed, "H-D"),
           "H-B": h_b(df, cfg["mixed"]["protocols"], annual, n_boot, seed),
           "H-E": h_e(df, hippocampal_fraction(a.volumes, subjects), P, int(cfg["e1_tertile_n"]), margin,
                      n_boot, seed),
           "H-F": h_f(df, uce_table(a.pairs, subjects), cfg["hf_protocols"], n_boot, seed)}
    if len(q):
        tol = float(cfg["snr_match_tolerance"])
        m = h_c_match(q, P, tol)
        hyp["H-C"]["matching"] = "ok" if m.get("ok") else f"failed ({m})"
        b = h_d_bound(q, P, float(cfg["psnr_drop_max_db"]), tol)
        hyp["H-D"]["bound"] = "ok" if b.get("ok") else f"violated ({b})"
        if hyp["H-D"].get("decision") == "supported" and not b.get("ok"):
            hyp["H-D"]["decision"] = "kappa gain without the quality bound: not supported"
    (out / "hypotheses.json").write_text(json.dumps(hyp, indent=1, default=float) + "\n")
    (out / "summary.md").write_text(summary_md(kap, hyp, completeness))
    print((out / "summary.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
