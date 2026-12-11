"""Command-line entry points."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import subprocess
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import yaml

from . import __version__
from . import io as dio
from . import labels as L
from .atrophy import InjectionConfig, TargetSpec, inject_atrophy, sham_pair

HEMIS = {
    "left": ("left_hippocampus", (L.LEFT_HIPPOCAMPUS,), L.LEFT_COMPENSATION),
    "right": ("right_hippocampus", (L.RIGHT_HIPPOCAMPUS,), L.RIGHT_COMPENSATION),
}


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parent, check=True).stdout.strip()
    except Exception:
        return None


def _provenance(args, image_path, seg_path) -> dict:
    return {
        "commutator_version": __version__,
        "git_commit": _git_commit(),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "argv": sys.argv,
        "image": {"path": str(image_path), "sha256": dio.sha256(image_path)},
        "seg": {"path": str(seg_path), "sha256": dio.sha256(seg_path)},
    }


def load_config(path: str | None) -> InjectionConfig:
    if not path:
        return InjectionConfig()
    raw = yaml.safe_load(Path(path).read_text()) or {}
    raw = raw.get("injection", raw)
    known = {f.name for f in fields(InjectionConfig)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"unknown injection config keys: {sorted(unknown)}")
    if "protected_labels" in raw:
        raw["protected_labels"] = tuple(raw["protected_labels"])
    return InjectionConfig(**raw)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))


def make_pairs(image_path, seg_path, subject, levels, hemis, out_dir, cfg: InjectionConfig,
               sham_zero=True, save_nn_seg=True, provenance=None):
    img = dio.load(image_path)
    seg = dio.load_labels(seg_path)
    dio.check_same_grid(img, seg)
    spacing = img.spacing
    out_dir = Path(out_dir) / subject
    rows = []
    levels = sorted(set(float(x) for x in levels), reverse=True)  # largest first: reference for sham
    ref = None
    for a in levels:
        lvl_dir = out_dir / f"a{a:g}"
        targets = [TargetSpec(HEMIS[h][0], HEMIS[h][1], a, HEMIS[h][2]) for h in hemis]
        if a == 0.0 and sham_zero and ref is not None:
            bl, fu, s = sham_pair(img.data, seg.data, ref, order=cfg.image_order,
                                  clip_negative=cfg.clip_negative)
            report = {"sham": True, "reference_level": levels[0], "note":
                      "both time points resampled with the reference follow-up map; true change = 0"}
            dio.save(bl, img, lvl_dir / "baseline.nii.gz", np.float32)
            dio.save(fu, img, lvl_dir / "followup.nii.gz", np.float32)
            if save_nn_seg:
                dio.save(s, seg, lvl_dir / "gtseg_baseline.nii.gz", np.int32)
                dio.save(s, seg, lvl_dir / "gtseg_followup.nii.gz", np.int32)
            for h in hemis:
                rows.append({"subject": subject, "structure": HEMIS[h][0], "requested_atrophy_pct": 0.0,
                             "gt_change_logpct": 0.0, "ratio_error_rel": 0.0, "sham": True,
                             "mode": cfg.mode})
        else:
            res = inject_atrophy(img.data, seg.data, spacing, targets, cfg)
            if ref is None and a != 0.0:
                ref = res
            report = res.report
            dio.save(res.baseline, img, lvl_dir / "baseline.nii.gz", np.float32)
            dio.save(res.followup, img, lvl_dir / "followup.nii.gz", np.float32)
            for name in res.pv_baseline:
                dio.save(res.pv_baseline[name], img, lvl_dir / f"gtpv_{name}_baseline.nii.gz", np.float32)
                dio.save(res.pv_followup[name], img, lvl_dir / f"gtpv_{name}_followup.nii.gz", np.float32)
            if save_nn_seg:
                dio.save(res.seg_baseline, seg, lvl_dir / "gtseg_baseline.nii.gz", np.int32)
                dio.save(res.seg_followup, seg, lvl_dir / "gtseg_followup.nii.gz", np.int32)
            for tr in report["targets"]:
                rows.append({"subject": subject, "structure": tr["name"],
                             "requested_atrophy_pct": tr["requested_atrophy_pct"],
                             "gt_change_logpct": tr["gt_change_logpct"],
                             "gt_volume_baseline_mm3": tr["gt_volume_baseline_mm3"],
                             "gt_volume_followup_mm3": tr["gt_volume_followup_mm3"],
                             "ratio_error_rel": tr["ratio_error_rel"],
                             "softlabel_vs_jacobian_rel": tr["softlabel_vs_jacobian_rel"],
                             "mean_boundary_shift_mm": tr["mean_boundary_shift_mm"],
                             "compensation_source": tr["compensation"]["source"],
                             "jacobian_min": report["jacobian_min"],
                             "collateral_max_abs_pct": report["collateral_max_abs_pct"],
                             "compensation_max_pct": report["compensation_max_pct"],
                             "n_warnings": len(report["warnings"]),
                             "sham": False, "mode": cfg.mode})
        manifest = {"subject": subject, "level_pct": a, "hemis": list(hemis),
                    "provenance": provenance, "report": report}
        lvl_dir.mkdir(parents=True, exist_ok=True)
        (lvl_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=_json_default))
    summary = pd.DataFrame(rows).sort_values(["structure", "requested_atrophy_pct"])
    summary.to_csv(out_dir / "injection_summary.csv", index=False)
    return summary


def make_pairs_main(argv=None):
    p = argparse.ArgumentParser(
        description="Create (baseline, follow-up) pairs with exactly known hippocampal atrophy.")
    p.add_argument("--image", required=True, help="T1 on the SynthSeg grid (mri_synthseg --resample output)")
    p.add_argument("--seg", required=True, help="SynthSeg label map")
    p.add_argument("--subject", required=True)
    p.add_argument("--levels", type=float, nargs="+", default=[0, 1, 2, 4], help="atrophy in percent")
    p.add_argument("--hemi", choices=["left", "right", "both"], default="both")
    p.add_argument("--mode", choices=["halfway", "forward"], default=None, help="overrides config")
    p.add_argument("--compensation-fill", choices=["advect", "conserve"], default=None, help="overrides config")
    p.add_argument("--config", default=None, help="YAML with an 'injection:' section")
    p.add_argument("--out", required=True)
    p.add_argument("--no-sham-zero", action="store_true", help="0%% level = untouched image")
    p.add_argument("--no-nn-seg", action="store_true", help="skip nearest-neighbour label maps")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    if args.mode:
        cfg.mode = args.mode
    if args.compensation_fill:
        cfg.compensation_fill = args.compensation_fill
    cfg.__post_init__()
    hemis = ["left", "right"] if args.hemi == "both" else [args.hemi]
    prov = _provenance(args, args.image, args.seg)
    summary = make_pairs(args.image, args.seg, args.subject, args.levels, hemis, args.out, cfg,
                         sham_zero=not args.no_sham_zero, save_nn_seg=not args.no_nn_seg,
                         provenance=prov)
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(summary.to_string(index=False))
    bad = summary[(summary.ratio_error_rel.abs() > cfg.rtol)]
    if len(bad):
        print(f"WARNING: {len(bad)} rows missed the target ratio by more than rtol={cfg.rtol}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(make_pairs_main())
