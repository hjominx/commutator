"""Degrade every (baseline, follow-up) pair of a subject with every protocol.

    cmt-degrade --pairs work/pairs/IXI002 --image work/resampled/IXI002_1mm.nii.gz \\
                 --seg work/synthseg/IXI002_seg.nii.gz --config configs/e1_atrophy.yaml

Layout written (per level directory created by cmt-make-pairs):

    a2/<protocol>/baseline.nii.gz, followup.nii.gz, degrade.json

and <pairs>/degrade_summary.csv with, per level x protocol, the noise level and the
unmeasured change energy (UCE) of the noise-free injected change.

Calibration: sigma_k is fixed once per subject from the *original* image (I0) so
that the reference protocol reaches ``snr_wm`` in white matter. Every protocol,
level and time point then uses the same per-sample noise, so relative SNR between
protocols is physical. Seeds: seed_for(subject, level, time point, protocol).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import io as dio
from .degrade import (JUNG2024, Axes, Protocol, acquisition_window, axes_from_anatomy, calibrate_sigma_k,
                      degrade, relative_scan_time, seed_for)
from .metrics.spectral import unmeasured_energy_fraction

WM_LABELS = (2, 41)    # SynthSeg / FreeSurfer cerebral white matter, left and right


def load_degradation_config(path: str | None) -> dict:
    cfg = {"snr_wm": 25.0, "reference": "conv", "axes": {"readout": "S", "pe1": "A", "pe2": "R"},
           "phase": {}, "protocols": None}
    if path:
        raw = (yaml.safe_load(Path(path).read_text()) or {}).get("degradation", {})
        unknown = set(raw) - set(cfg)
        if unknown:
            raise ValueError(f"unknown degradation config keys: {sorted(unknown)}")
        cfg.update(raw)
    protos = ({p["name"]: Protocol(**p) for p in cfg["protocols"]} if cfg["protocols"]
              else dict(JUNG2024))
    if cfg["reference"] not in protos:
        raise ValueError(f"reference protocol {cfg['reference']!r} not among {list(protos)}")
    cfg["protocols"] = protos
    return cfg


def degrade_pairs(pairs_dir, image_path, seg_path, cfg: dict, only: list[str] | None = None,
                  axes: Axes | None = None) -> pd.DataFrame:
    pairs_dir = Path(pairs_dir)
    subject = pairs_dir.name
    i0 = dio.load(image_path)
    seg = dio.load_labels(seg_path)
    dio.check_same_grid(i0, seg)
    spacing = i0.spacing
    if axes is None:
        a = cfg["axes"]
        axes = axes_from_anatomy(i0.affine, a["readout"], a["pe1"], a["pe2"])
    wm = np.isin(seg.data, WM_LABELS)
    protos = cfg["protocols"]
    ref = protos[cfg["reference"]]
    sigma_k = calibrate_sigma_k(i0.data, wm, spacing, axes, ref, float(cfg["snr_wm"]))
    names = only or list(protos)

    rows = []
    for lvl_dir in sorted(d for d in pairs_dir.iterdir() if d.is_dir() and d.name.startswith("a")):
        level = float(lvl_dir.name[1:])
        bl = dio.load(lvl_dir / "baseline.nii.gz")
        fu = dio.load(lvl_dir / "followup.nii.gz")
        change = fu.data.astype(np.float64) - bl.data
        for name in names:
            p = protos[name]
            win = acquisition_window(i0.data.shape, axes, p)
            out_dir = lvl_dir / name
            infos = {}
            for tp, vol in (("baseline", bl), ("followup", fu)):
                seed = seed_for(subject, level, tp, name)
                img, info = degrade(vol.data, spacing, axes, p, sigma_k, seed, phase_kwargs=cfg["phase"])
                dio.save(img, vol, out_dir / f"{tp}.nii.gz", np.float32)
                infos[tp] = info
            uce_change = unmeasured_energy_fraction(change, win) if np.any(change) else float("nan")
            row = {
                "subject": subject, "level_pct": level, "protocol": name,
                "relative_scan_time": relative_scan_time(i0.data.shape, axes, p, ref),
                "sampled_fraction": infos["baseline"]["sampled_fraction"],
                "image_noise_std_g1": infos["baseline"]["image_noise_std_g1"],
                "uce_change": uce_change,
                "uce_image": unmeasured_energy_fraction(i0.data - float(i0.data.mean()), win),
            }
            rows.append(row)
            (out_dir / "degrade.json").write_text(json.dumps(
                {"subject": subject, "level_pct": level, "snr_wm_reference": cfg["snr_wm"],
                 "reference_protocol": cfg["reference"], "sigma_k": sigma_k, "axes": axes.__dict__,
                 "summary": row, "baseline": infos["baseline"], "followup": infos["followup"]},
                indent=2, default=float))
    df = pd.DataFrame(rows)
    df.to_csv(pairs_dir / "degrade_summary.csv", index=False)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description="Degrade atrophy pairs with acquisition protocols.")
    ap.add_argument("--pairs", required=True, help="subject directory written by cmt-make-pairs")
    ap.add_argument("--image", required=True, help="original image I0 (SynthSeg grid)")
    ap.add_argument("--seg", required=True, help="SynthSeg labels of I0 (for the WM SNR reference)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--protocols", nargs="*", default=None, help="subset of protocol names")
    args = ap.parse_args(argv)
    cfg = load_degradation_config(args.config)
    df = degrade_pairs(args.pairs, args.image, args.seg, cfg, args.protocols)
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
