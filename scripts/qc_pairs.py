"""Visual QC of one subject's E1 pairs: is the injected change where it should be, of the
right size, and what does each protocol / enhancer do to it?

    python scripts/qc_pairs.py --pairs work/pairs/IXI002 [--level a4] [--side right] [--tags dl dl_eq]

Writes <pairs>/qc_<level>_<side>.png:
  row 1  sagittal: baseline | follow-up | follow-up - baseline, with ground-truth
         partial-volume contours (0.5) of both time points
  row 2  the same, coronal
  row 3  follow-up after each protocol (and after each enhancer tag, if present)
  text   manifest summary (requested vs ground-truth change, gt uncertainty, compensation,
         warnings) and the unmeasured change energy (UCE) of each protocol
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from commutator import io as dio
from commutator.enhance.canonical import SliceView

HALF = 28


def ras(vol, view):
    return view.forward(vol)            # (R, A, S) with axes S, A, R


def crops(stack, c, half=HALF):
    i, j, k = c
    sag = stack[i, j - half:j + half, k - half:k + half]
    cor = stack[i - half:i + half, j, k - half:k + half]
    return sag, cor


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--level", default=None, help="e.g. a4 (default: largest)")
    ap.add_argument("--side", default="right", choices=["left", "right"])
    ap.add_argument("--tags", nargs="*", default=[], help="enhancer tags to show (dl, dl_eq, classical)")
    a = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pairs = Path(a.pairs)
    levels = sorted((d for d in pairs.iterdir() if d.is_dir() and d.name.startswith("a")),
                    key=lambda d: float(d.name[1:]))
    lvl = pairs / a.level if a.level else levels[-1]
    name = f"{a.side}_hippocampus"
    man = json.loads((lvl / "manifest.json").read_text())
    rep = man["report"]
    bl = dio.load(lvl / "baseline.nii.gz")
    fu = dio.load(lvl / "followup.nii.gz")
    view = SliceView.create(bl.affine, "S", "A", "R")
    B, Fu = ras(bl.data, view), ras(fu.data, view)
    pv_b = lvl / f"gtpv_{name}_baseline.nii.gz"
    pv_f = lvl / f"gtpv_{name}_followup.nii.gz"
    if pv_f.exists():
        PB, PF = ras(dio.load(pv_b).data, view), ras(dio.load(pv_f).data, view)
    else:                                   # sham level: no partial-volume maps
        PB = PF = None
    ref_pv = PF if PF is not None else ras(dio.load(levels[-1] / f"gtpv_{name}_followup.nii.gz").data, view)
    c = np.round(np.array(np.nonzero(ref_pv > 0.5)).mean(1)).astype(int)

    prot_dirs = [d for d in lvl.iterdir() if d.is_dir() and (d / "degrade.json").exists()]
    # most fully sampled first (conv), then increasingly accelerated
    prot_dirs.sort(key=lambda d: (-json.loads((d / "degrade.json").read_text())["summary"]["relative_scan_time"],
                                  d.name))
    row3 = [(d.name, d / "followup.nii.gz") for d in prot_dirs]
    for d in prot_dirs:
        for t in a.tags:
            if (d / t / "followup.nii.gz").exists():
                row3.append((f"{d.name}/{t}", d / t / "followup.nii.gz"))
    ncol = max(3, len(row3))
    fig, axs = plt.subplots(3, ncol, figsize=(3.0 * ncol, 9.2))
    for ax in axs.ravel():
        ax.set_xticks([]), ax.set_yticks([])
        ax.axis("off")
    # grey window from brain voxels only: a whole-volume percentile is set by background and
    # neck, which left 3T (HH) crops saturated and GE (IOP) crops nearly black
    seg = lvl / "gtseg_baseline.nii.gz"
    brain = ras(dio.load_labels(seg).data, view) > 0 if seg.exists() else B > 0
    vmax = float(np.percentile(B[brain], 99.5))
    diff = Fu - B
    lim = max(float(np.abs(crops(diff, c)[k]).max()) for k in (0, 1)) or 1.0   # scale to what is shown
    for r, sel in enumerate((0, 1)):
        imgs = [crops(B, c)[sel], crops(Fu, c)[sel], crops(diff, c)[sel]]
        titles = ["baseline", "follow-up", "follow-up − baseline"]
        for col, (im, t) in enumerate(zip(imgs, titles)):
            ax = axs[r, col]
            ax.axis("on")
            ax.set_xticks([]), ax.set_yticks([])
            if col < 2:
                ax.imshow(im.T, cmap="gray", origin="lower", vmin=0, vmax=vmax)
            else:
                ax.imshow(im.T, cmap="RdBu_r", origin="lower", vmin=-lim, vmax=lim)
            if PB is not None:
                ax.contour(crops(PB, c)[sel].T, [0.5], colors="deepskyblue", linewidths=0.8, origin="lower")
                ax.contour(crops(PF, c)[sel].T, [0.5], colors="orange", linewidths=0.8, origin="lower")
            ax.set_title(t, fontsize=9)
            if col == 0:
                ax.set_ylabel("sagittal (A→ / S↑)" if sel == 0 else "coronal (R→ / S↑)", fontsize=8)
    for col, (title, path) in enumerate(row3[:ncol]):
        ax = axs[2, col]
        ax.axis("on")
        ax.set_xticks([]), ax.set_yticks([])
        ax.imshow(crops(ras(dio.load(path).data, view), c)[0].T, cmap="gray", origin="lower", vmin=0, vmax=vmax)
        ax.set_title(title, fontsize=8)

    lines = [f"{pairs.name} {lvl.name}  {name}"]
    if "targets" in rep:
        tr = next(t for t in rep["targets"] if t["name"] == name)
        lines += [f"requested {tr['requested_atrophy_pct']} % | gt log-change {tr['gt_change_logpct']:.3f} % | "
                  f"gt uncertainty {100 * tr['gt_uncertainty_frac_of_change']:.2f} % of change",
                  f"mean boundary shift {tr['mean_boundary_shift_mm']:.3f} mm | compensation "
                  f"{tr['compensation']['source']} r={tr['compensation']['search_radius_mm']} mm "
                  f"x{tr['compensation']['volume_ratio']:.3f} | J {rep['jacobian_min']:.3f}–{rep['jacobian_max']:.3f}"]
        lines += [f"warning: {w}" for w in rep["warnings"]] or ["no warnings"]
    else:
        lines.append(rep.get("note", "sham pair"))
    summ = pairs / "degrade_summary.csv"
    if summ.exists():
        import pandas as pd
        df = pd.read_csv(summ)
        df = df[df.level_pct == float(lvl.name[1:])]
        lines.append("UCE change / image: " + "  ".join(
            f"{r.protocol} {100 * r.uce_change:.2f}%/{100 * r.uce_image:.3f}%" for r in df.itertuples()))
    fig.text(0.01, 0.005, "\n".join(lines), fontsize=7.5, family="monospace", va="bottom")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    out = pairs / f"qc_{lvl.name}_{a.side}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
