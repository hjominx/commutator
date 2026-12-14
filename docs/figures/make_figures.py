"""Draw the five report figures from the result files under work/ (plain matplotlib).

    python docs/figures/make_figures.py            # from the repository root

Run `python scripts/calibrate.py work/e1results/changes.csv --kappa work/e1results/kappa.csv` first, for
work/e1results/calibration/detectability.csv.

Inputs: work/e1results/{kappa.csv, hypotheses.json, calibration/detectability.csv,
floor/fill_pairs_pairs.csv, floor/fill_pairs_tc_pairs.csv}, work/reg/kappa_seg.csv,
work/reg_r0.1/compare.txt, work/bsi/kappa_r6.csv, work/bsi_tc/kappa_r6.csv,
work/e1bresults/compare.txt, work/scale/summary.csv.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "work"
OUT = Path(__file__).resolve().parent
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                     "savefig.dpi": 400, "savefig.bbox": "tight"})
BLUE, GREY, DARK = "#1F5FA8", "#8C8C8C", "#4D4D4D"


def kap(path, cond="original"):
    r = pd.read_csv(path).set_index("condition").loc[cond]
    return r.kappa, r.kappa_lo, r.kappa_hi


def from_txt(path, key):
    line = [l for l in open(path) if key in l][0]
    return tuple(float(v) for v in re.findall(r"[-+]?\d*\.\d+", line.split("kappa", 1)[1])[:3])


def design():
    steps = [("Scan", "1 mm T1\n20 IXI subjects"), ("Inject", "known loss\n0, 1, 2, 4 %\nhalf-way pair"),
             ("Degrade", "k-space\nconventional,\nL1–L3, VAL"), ("Enhance", "DL, NLM,\nor DL + F1"),
             ("Measure", "SynthSeg,\nregistration,\nBSI"), ("κ", "slope of\nmeasured on\ninjected")]
    fig, ax = plt.subplots(figsize=(7.2, 2.0))
    ax.set_xlim(0, 6); ax.set_ylim(0, 1.75); ax.axis("off")
    for i, (head, body) in enumerate(steps):
        x0, focal = i + 0.08, head in ("Enhance", "Measure")
        ax.add_patch(FancyBboxPatch((x0, 0.1), 0.8, 1.2, boxstyle="round,pad=0.02,rounding_size=0.06",
                                    fc="#EAF1FA" if focal else "#F2F2F2", ec=BLUE if focal else GREY, lw=1))
        ax.text(x0 + 0.4, 1.1, head, ha="center", va="center", fontsize=9, fontweight="bold")
        ax.text(x0 + 0.4, 0.55, body, ha="center", va="center", fontsize=7, linespacing=1.3)
        if i < len(steps) - 1:
            ax.annotate("", xy=(i + 1.08, 0.7), xytext=(x0 + 0.82, 0.7),
                        arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1, shrinkA=0, shrinkB=0))
    ax.text(0.08, 1.58, "κ = 1: the chain passes the whole injected change.  κ < 1: part of it is lost on the way.",
            fontsize=8, va="center")
    fig.savefig(OUT / "design.png"); plt.close(fig)


NAMES = {"original": "No degradation", "accel:conv": "Conventional scan", "dl:conv": "Conventional + DL",
         "accel:L3_pr40": "Accelerated L3", "dl:L3_pr40": "Accelerated L3 + DL", "classical:L3_pr40": "L3 + NLM denoising",
         "dl_eq:L3_pr40": "L3 + DL with F1", "dl:L1_pr60": "Accelerated L1 + DL", "dl:L2_pr50": "Accelerated L2 + DL",
         "dl:VAL_pr60_R3": "Accelerated VAL + DL", "mixed:L3_pr40": "Conventional → L3 + DL",
         "mixed:L1_pr60": "Conventional → L1 + DL", "mixed:L2_pr50": "Conventional → L2 + DL",
         "mixed:VAL_pr60_R3": "Conventional → VAL + DL"}


def preregistered():
    k = pd.read_csv(W / "e1results/kappa.csv").set_index("condition")
    h = json.loads((W / "e1results/hypotheses.json").read_text())
    order = ["original", "accel:conv", "dl:conv", "accel:L3_pr40", "dl:L3_pr40", "classical:L3_pr40", "dl_eq:L3_pr40",
             "dl:L1_pr60", "dl:L2_pr50", "dl:VAL_pr60_R3"]
    hs = [("H-A", "no degradation − L3 + DL"), ("H-C", "NLM − DL, both on L3"), ("H-D", "DL with F1 − DL"),
          ("H-E", "H-A, smallest − largest\nhippocampal third")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.95))
    for i, c in enumerate(order):
        r, dl = k.loc[c], c.startswith("dl")
        col = BLUE if dl else "#6B6B6B"
        a.plot([r.kappa_lo, r.kappa_hi], [i, i], color=col, lw=1.5)
        a.plot(r.kappa, i, "D" if dl else "o", color=col, mfc=col if dl else "white", mew=1.3, ms=5.5)
    a.set_yticks(range(len(order))); a.set_yticklabels([NAMES[c] for c in order]); a.invert_yaxis()
    a.set_xlim(0.38, 0.75); a.tick_params(axis="y", length=0)
    a.set_xlabel("κ (measured / injected change)"); a.set_title("All conditions read about half")
    a.legend(handles=[Line2D([], [], marker="D", color=BLUE, ls="none", ms=5, label="DL enhanced"),
                      Line2D([], [], marker="o", color="#6B6B6B", mfc="white", ls="none", ms=5, label="not enhanced")],
             loc="upper right", handletextpad=0.3, borderaxespad=0.1)
    b.axvspan(-0.05, 0.05, color="#E6E6E6", lw=0); b.axvline(0, color="#6B6B6B", lw=0.8)
    for i, (key, _) in enumerate(hs):
        v, (lo, hi) = h[key]["value"], h[key]["ci"]
        b.plot([lo, hi], [i, i], color="#222222", lw=1.5); b.plot(v, i, "o", color="#222222", ms=5)
    b.set_yticks(range(len(hs))); b.set_yticklabels([f"{x}: {l}" for x, l in hs]); b.tick_params(axis="y", length=0)
    b.set_xlim(-0.2, 0.15); b.set_ylim(len(hs) + 0.4, -0.6); b.set_xlabel("Difference in κ")
    b.text(0, len(hs) - 0.35, "±0.05\nequivalence", ha="center", va="top", fontsize=7, color="#6B6B6B")
    b.set_title("No contrast differs from 0")
    for ax, l, dx in ((a, "a", -0.6), (b, "b", -1.0)):
        ax.text(dx, 1.02, l, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    fig.savefig(OUT / "preregistered_results.png"); plt.close(fig)


def floor():
    sc = pd.read_csv(W / "scale/summary.csv").set_index("structure").loc["hippocampi"]
    rows = [("SynthSeg, each visit", "E1", kap(W / "e1results/kappa.csv")),
            ("Registration (SynthMorph, λ 0.5)", "E1", kap(W / "reg/kappa_seg.csv")),
            ("Registration (SynthMorph, λ 0.1)*", "E1", from_txt(W / "reg_r0.1/compare.txt", "work/reg_r0.1 ")),
            ("Boundary shift integral, 6 mm", "E1", kap(W / "bsi/kappa_r6.csv")),
            ("SynthSeg, each visit", "E1b", from_txt(W / "e1bresults/compare.txt", "E1b ")),
            ("Boundary shift integral, 6 mm", "E1b", kap(W / "bsi_tc/kappa_r6.csv")),
            ("SynthSeg, each visit", "Uniform", (sc.ratio, sc.ratio_lo, sc.ratio_hi))]
    heads = {"E1": "Local loss, E1 injection (warped intensities)", "E1b": "Local loss, E1b injection (tissue conserved)",
             "Uniform": "Whole head shrinks by 4 %"}
    col, mk = {"E1": GREY, "E1b": BLUE, "Uniform": DARK}, {"E1": "o", "E1b": "D", "Uniform": "s"}
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    y, ys, labels = 0, [], []
    for g in ("E1", "E1b", "Uniform"):
        ax.text(0.255, y, heads[g], va="center", fontsize=8, color=col[g] if g != "E1" else "#555555", fontweight="bold")
        y += 1
        for lab, gg, (k, lo, hi) in rows:
            if gg != g:
                continue
            ax.plot([lo, hi], [y, y], color=col[g], lw=1.6, solid_capstyle="butt")
            ax.plot(k, y, mk[g], color=col[g], ms=6, mfc="white" if g == "E1" else col[g], mew=1.4)
            ax.text(lo - 0.012, y, f"{k:.2f}", va="center", ha="right", fontsize=7, color="#333333")
            ys.append(y); labels.append(lab); y += 1
        y += 0.3
    ax.axvline(1.0, color="#6B6B6B", lw=0.8, ls=(0, (3, 2)))
    ax.text(0.993, 0, "whole change\nmeasured", ha="right", va="center", fontsize=7, color="#6B6B6B")
    ax.set_yticks(ys); ax.set_yticklabels(labels); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0.25, 1.04); ax.set_ylim(y - 0.4, -0.7)
    ax.set_xlabel("Share of the injected hippocampal change that is measured (κ)")
    ax.set_title("Fixing the injection lifts κ, but no method reads a local change in full")
    fig.savefig(OUT / "floor_decomposition.png"); plt.close(fig)


def injection_budget():
    e1 = pd.read_csv(W / "e1results/floor/fill_pairs_pairs.csv").set_index("subject").R.rename("E1")
    e1b = pd.read_csv(W / "e1results/floor/fill_pairs_tc_pairs.csv").set_index("subject").R.rename("E1b")
    both = pd.concat([e1, e1b], axis=1).dropna()
    x = np.linspace(0, 12, 1201)
    c = 0.30
    before = ndi.gaussian_filter1d(np.where(x < 5.0, 0.90, np.where(x < 6.6, c, 1.00)), 70)
    sm = lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1))
    phi = x + 0.4 * np.where(x < 5.0, sm((x - 3.0) / 2.0), 1 - sm((x - 5.0) / 1.6))
    e1_after = np.interp(phi, x, before)
    J = np.gradient(phi, x)
    e1b_after = np.where(J < 1, c + (e1_after - c) * J, e1_after)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.45, 1], wspace=0.35))
    a.plot(x, before, color="#222222", lw=1.4, label="before")
    a.plot(x, e1_after, color=GREY, lw=1.4, ls=(0, (4, 2)), label="after, E1 (intensities warped)")
    a.plot(x, e1b_after, color=BLUE, lw=1.4, label="after, E1b (tissue conserved)")
    a.fill_between(x, e1b_after, e1_after, where=e1_after > e1b_after + 1e-4, color=GREY, alpha=0.3, lw=0)
    a.annotate("tissue signal E1 keeps\nthat atrophy removes", xy=(5.6, 0.40), xytext=(7.4, 0.62), fontsize=7,
               arrowprops=dict(arrowstyle="-", color="#6B6B6B", lw=0.7))
    a.text(2.0, 0.93, "hippocampus", fontsize=7, ha="center"); a.text(5.7, 0.33, "CSF", fontsize=7, ha="center")
    a.text(10, 1.03, "tissue", fontsize=7, ha="center")
    a.set_xlim(0, 12); a.set_ylim(0.15, 1.1); a.set_xlabel("Position (mm)"); a.set_ylabel("Intensity (a.u.)")
    a.set_title("Warping stretches partial-volume CSF"); a.legend(loc="lower left", handlelength=2.2)
    for _, r in both.iterrows():
        b.plot([0, 1], [r.E1, r.E1b], color="#BBBBBB", lw=0.7, zorder=1)
    b.scatter(np.zeros(len(both)), both.E1, s=18, facecolor="white", edgecolor=GREY, lw=1.1, zorder=2)
    b.scatter(np.ones(len(both)), both.E1b, s=18, marker="D", color=BLUE, zorder=2)
    for i, col in enumerate(("E1", "E1b")):
        m = both[col].mean()
        b.plot([i - 0.18, i + 0.18], [m, m], color="#222222", lw=2, zorder=3)
        b.text(i - 0.24 if i == 0 else i + 0.24, m, f"{m:.2f}", va="center", ha="right" if i == 0 else "left", fontsize=7)
    b.axhline(1.0, color="#6B6B6B", lw=0.8, ls=(0, (3, 2)))
    b.set_xticks([0, 1]); b.set_xticklabels(["E1\n(warped)", "E1b\n(conserved)"]); b.set_xlim(-0.6, 1.6)
    b.set_ylabel("Tissue loss delivered /\nlabelled loss (R)")
    b.set_title(f"E1 delivers {both.E1.mean():.0%}; E1b {both.E1b.mean():.0%}")
    for ax, l in ((a, "a"), (b, "b")):
        ax.text(-0.18, 1.02, l, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
    fig.savefig(OUT / "injection_budget.png"); plt.close(fig)


def detectability():
    det = pd.read_csv(W / "e1results/calibration/detectability.csv")
    det["chain"] = det.condition.map(NAMES)
    det = det.sort_values("mdc95_true_years_ad")
    mixed = det.condition.str.startswith("mixed").to_numpy()
    yy = np.arange(len(det))
    fig, ax = plt.subplots(figsize=(7.0, 3.3))
    ax.barh(yy, det.mdc95_true_years_ad, color=np.where(mixed, "#B9772E", BLUE), height=0.62)
    for i, v in enumerate(det.mdc95_true_years_ad):
        ax.text(v + 0.015, i, f"{v:.2f}", va="center", fontsize=7)
    ax.set_yticks(yy); ax.set_yticklabels(det.chain); ax.invert_yaxis(); ax.tick_params(axis="y", length=0)
    for t, m in zip(ax.get_yticklabels(), mixed):
        if m:
            t.set_style("italic")
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Smallest detectable true hippocampal change (years of AD atrophy)")
    lo, hi = det.mdc95_true_years_ad.min(), det.mdc95_true_years_ad.max()
    ax.set_title(f"Between {lo:.1f} and {hi:.1f} years of AD atrophy must accrue before a change can be seen")
    ax.text(0.98, 0.5, "italic, orange: protocol changes\nbetween visits", ha="right", va="center", fontsize=7, color="#8A5320")
    fig.savefig(OUT / "detectability.png"); plt.close(fig)


if __name__ == "__main__":
    for f in (design, preregistered, floor, injection_budget, detectability):
        f()
        print("drew", f.__name__)
