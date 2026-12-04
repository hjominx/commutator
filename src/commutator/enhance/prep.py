"""Training data: subject split and volume preparation.

Split (``cmt-split``)
---------------------
E1 subjects must never be seen in training: a surrogate that has memorised a subject's
anatomy would trivially preserve that subject's changes, or distort them. The split is
deterministic. IXI ids are ordered by sha256(id + seed), E1 ids are removed, then the
validation and training sets are taken in that order. The same folder, E1 list and seed
always give the same split. Changing the E1 list can move subjects across the train/val
boundary, so the split is written to configs/split.json and frozen with the
pre-registration.

Preparation (``cmt-prep``)
--------------------------
Each training volume is resampled to 1 mm isotropic (cubic), turned into a
protocol-aligned slice stack (see canonical.py), normalised by its intensity scale,
cropped to the slices that contain head, and stored as float16 .npy with a head mask and
a JSON sidecar. E1 images are on SynthSeg's 1 mm grid instead. The interpolation kernels
differ slightly, which is a stated limitation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_to_output

from .. import io as dio
from .canonical import SliceView
from .noise import head_mask, intensity_scale

_ID = re.compile(r"(IXI\d{3})")


def ixi_id(name: str) -> str:
    m = _ID.search(Path(name).name)
    if not m:
        raise ValueError(f"not an IXI file name: {name}")
    return m.group(1)


def make_split(stems: list[str], e1_stems: list[str], n_train: int, n_val: int, seed: int = 0) -> dict:
    e1_ids = {ixi_id(s) for s in e1_stems}
    pool = sorted({ixi_id(s): s for s in stems if ixi_id(s) not in e1_ids}.items(),
                  key=lambda kv: hashlib.sha256(f"{kv[0]}|{seed}".encode()).hexdigest())
    if n_train + n_val > len(pool):
        raise ValueError(f"requested {n_train}+{n_val} subjects but only {len(pool)} non-E1 subjects available")
    val = [s for _, s in pool[:n_val]]
    train = [s for _, s in pool[n_val:n_val + n_train]]
    return {"seed": seed, "train": train, "val": val, "excluded_e1": sorted(e1_stems),
            "n_available": len(pool)}


def prepare_volume(path, out_dir, readout="S", pe1="A", pe2="R", margin: int = 2) -> dict:
    img = nib.load(str(path))
    if img.ndim == 4:
        img = img.slicer[..., 0]
    img = resample_to_output(img, voxel_sizes=(1.0, 1.0, 1.0), order=3)
    vol = np.clip(np.asanyarray(img.dataobj, dtype=np.float32), 0, None)
    view = SliceView.create(img.affine, readout, pe1, pe2)
    stack = view.forward(vol)
    scale = intensity_scale(stack)
    stack = stack / scale
    mask = head_mask(stack, dilate_vox=0)
    keep = np.flatnonzero(mask.any(axis=(1, 2)))
    lo, hi = max(int(keep.min()) - margin, 0), min(int(keep.max()) + 1 + margin, stack.shape[0])
    stack, mask = stack[lo:hi], mask[lo:hi]
    head_vals = stack[mask]
    meta = {
        "source": str(path), "sha256": dio.sha256(path), "id": ixi_id(str(path)),
        "shape": list(stack.shape), "scale": scale, "axes": {"readout": readout, "pe1": pe1, "pe2": pe2},
        # WM is the brightest large tissue in T1: the 90th head percentile approximates its level
        "wm_level": float(np.percentile(head_vals, 90)),
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = meta["id"]
    np.save(out_dir / f"{stem}.npy", stack.astype(np.float16))
    np.save(out_dir / f"{stem}_mask.npy", mask.astype(np.uint8))
    (out_dir / f"{stem}.json").write_text(json.dumps(meta, indent=2))
    return meta


def split_main(argv=None):
    ap = argparse.ArgumentParser(description="Deterministic IXI train/val split excluding E1 subjects.")
    ap.add_argument("--ixi-dir", required=True)
    ap.add_argument("--e1", required=True, help="subjects.txt used for E1 (one stem per line)")
    ap.add_argument("--n-train", type=int, default=150)
    ap.add_argument("--n-val", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="configs/split.json")
    a = ap.parse_args(argv)
    stems = sorted(p.name.replace(".nii.gz", "") for p in Path(a.ixi_dir).glob("IXI*-T1.nii.gz"))
    e1 = [l.strip() for l in Path(a.e1).read_text().splitlines() if l.strip() and not l.startswith("#")]
    split = make_split(stems, e1, a.n_train, a.n_val, a.seed)
    Path(a.out).write_text(json.dumps(split, indent=2))
    print(f"train {len(split['train'])}, val {len(split['val'])}, E1 excluded {len(e1)}, "
          f"available {split['n_available']} -> {a.out}")
    return 0


def prep_main(argv=None):
    ap = argparse.ArgumentParser(description="Prepare IXI training volumes for the surrogate enhancer.")
    ap.add_argument("--ixi-dir", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--axes", nargs=3, default=["S", "A", "R"], metavar=("READOUT", "PE1", "PE2"))
    a = ap.parse_args(argv)
    split = json.loads(Path(a.split).read_text())
    todo = split["train"] + split["val"]
    for i, stem in enumerate(todo, 1):
        out = Path(a.out) / f"{ixi_id(stem)}.npy"
        if out.exists():
            continue
        meta = prepare_volume(Path(a.ixi_dir) / f"{stem}.nii.gz", a.out, *a.axes)
        print(f"[{i}/{len(todo)}] {stem} shape={meta['shape']} wm={meta['wm_level']:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(prep_main())
