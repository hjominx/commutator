"""Apply an enhancer to 3D volumes and to degraded E1 pairs (``cmt-enhance``).

    cmt-enhance --pairs work/pairs/IXI002 --model runs/dl/best.pt --tag dl
    cmt-enhance --pairs work/pairs/IXI002 --model runs/dl_eq/best.pt --tag dl_eq
    cmt-enhance --pairs work/pairs/IXI002 --tag classical --classical-match dl

Layout: a<level>/<protocol>/<tag>/{baseline,followup}.nii.gz + enhance.json.

What the enhancer is allowed to know is what a DICOM-domain product knows:
* acquisition parameters (phase resolution, partial Fourier, R) from the header,
  i.e. from degrade.json here;
* noise level, estimated from the image itself (background Rayleigh estimator), never the
  simulator's true sigma;
* nothing about the other time point. Each scan is enhanced independently.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from .. import io as dio
from .canonical import SliceView
from .noise import estimate_noise_sigma, intensity_scale
from .torch_degrade import DegradeParams, context_vector, gmax_for

WM_LABELS = (2, 41)


@torch.no_grad()
def enhance_volume(model, vol: np.ndarray, affine, protocol: dict, strength: float = 1.0, axes=("S", "A", "R"),
                   device="cpu", batch: int = 16) -> tuple[np.ndarray, dict]:
    """Enhance one 3D magnitude volume. ``protocol``: dict with phase_resolution,
    partial_fourier, pi_factor (as in degrade.json). Returns (volume, info)."""
    view = SliceView.create(affine, *axes)
    stack = view.forward(np.asarray(vol, dtype=np.float32))
    scale = intensity_scale(stack)
    est = estimate_noise_sigma(stack)
    sigma_rel = est["sigma"] / scale
    x = stack / scale
    k = model.in_slices // 2
    padded = np.concatenate([np.repeat(x[:1], k, 0), x, np.repeat(x[-1:], k, 0)], axis=0) if k else x
    R = torch.tensor([float(protocol.get("pi_factor", 1.0))])
    p = DegradeParams(pr=torch.tensor([float(protocol.get("phase_resolution", 1.0))]),
                      pf=torch.tensor([float(protocol.get("partial_fourier", 1.0))]), R=R, gmax=gmax_for(R),
                      sigma_k=torch.zeros(1), nex=torch.ones(1))
    ctx1 = context_vector(p, torch.tensor([sigma_rel]), torch.tensor([float(strength)])).to(device)
    out = np.empty_like(x)
    n = x.shape[0]
    model = model.to(device).eval()
    for s in range(0, n, batch):
        idx = range(s, min(s + batch, n))
        inp = torch.from_numpy(np.stack([padded[i:i + 2 * k + 1] for i in idx])).to(device)
        pred = model(inp, ctx1.expand(len(idx), -1))
        out[s:s + len(idx)] = pred[:, 0].float().cpu().numpy()
    result = view.inverse(np.clip(out, 0, None) * scale)
    return result.astype(np.float32), {"scale": scale, "sigma_est": est["sigma"], "sigma_method": est["method"],
                                        "sigma_rel": sigma_rel, "strength": strength, "axes": list(axes)}


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _finished(out_dir: Path, model_sha, classical_match) -> bool:
    """A pair counts as done when its enhance.json (written after both images) names the
    same model or the same matched tag."""
    j = out_dir / "enhance.json"
    if not (j.exists() and (out_dir / "baseline.nii.gz").exists() and (out_dir / "followup.nii.gz").exists()):
        return False
    try:
        rec = json.loads(j.read_text())
    except ValueError:
        return False
    return rec.get("model_sha256") == model_sha and rec.get("classical_match") == classical_match


def _classical_operator(pairs_dir: Path, protocol: str, tag: str, classical_match: str) -> dict:
    """One NLM operator per subject and protocol, tuned on the baseline of the lowest level
    (the sham pair) and kept in <pairs>/<tag>_<protocol>_operator.json, so a rerun after an
    interruption applies the same operator instead of tuning on whichever pair comes first."""
    f = pairs_dir / f"{tag}_{protocol}_operator.json"
    if f.exists():
        return json.loads(f.read_text())
    from .classical import tune_h
    lvl = min((d for d in pairs_dir.iterdir() if d.is_dir() and d.name.startswith("a")
               and (d / protocol / "degrade.json").exists()), key=lambda d: float(d.name[1:]))
    v = dio.load(lvl / protocol / "baseline.nii.gz")
    ref = dio.load(lvl / protocol / classical_match / "baseline.nii.gz").data
    seg_p = lvl / "gtseg_baseline.nii.gz"
    wm = np.isin(dio.load_labels(seg_p).data, WM_LABELS) if seg_p.exists() else None
    op = {**tune_h(v.data, ref, wm), "tuned_on": f"{lvl.name}/baseline"}
    f.write_text(json.dumps(op, indent=2, default=float))
    return op


def enhance_pairs(pairs_dir, tag: str, model=None, model_path=None, protocols=None, strength: float = 1.0,
                  device="cpu", classical_match: str | None = None, redo: bool = False) -> list[dict]:
    """Enhance every degraded pair under ``pairs_dir``. With ``model=None`` and
    ``classical_match`` set, uses NLM tuned to the noise reduction that the ``classical_match``
    tag achieved on the same scan (E3). Pairs already enhanced with the same model (or the
    same matched tag) are skipped unless ``redo``."""
    pairs_dir = Path(pairs_dir)
    rows = []
    tuned_h: dict[str, dict] = {}       # classical: one operator per protocol for this subject
    model_sha = file_sha256(model_path) if model_path else None
    for lvl in sorted((d for d in pairs_dir.iterdir() if d.is_dir() and d.name.startswith("a")),
                      key=lambda d: float(d.name[1:])):
        for pdir in sorted(d for d in lvl.iterdir() if d.is_dir() and (d / "degrade.json").exists()):
            if protocols and pdir.name not in protocols:
                continue
            out_dir = pdir / tag
            if not redo and _finished(out_dir, model_sha, classical_match):
                print(f"{lvl.name}/{pdir.name}/{tag} already done, skipped", flush=True)
                continue
            meta = json.loads((pdir / "degrade.json").read_text())
            prot = meta["baseline"]["protocol"]
            axes_idx = meta["axes"]
            infos = {}
            for tp in ("baseline", "followup"):
                v = dio.load(pdir / f"{tp}.nii.gz")
                axes = _anatomical_axes(v.affine, axes_idx)
                if model is not None:
                    img, info = enhance_volume(model, v.data, v.affine, prot, strength, axes, device)
                else:
                    from .classical import nlm_apply
                    ref = dio.load(pdir / classical_match / f"{tp}.nii.gz").data
                    seg_p = lvl / f"gtseg_{tp}.nii.gz"      # labels of this time point (QC map)
                    wm = np.isin(dio.load_labels(seg_p).data, WM_LABELS) if seg_p.exists() else None
                    if pdir.name not in tuned_h:
                        tuned_h[pdir.name] = _classical_operator(pairs_dir, pdir.name, tag, classical_match)
                    img, info = nlm_apply(v.data, tuned_h[pdir.name], ref, wm)
                dio.save(img, v, out_dir / f"{tp}.nii.gz", np.float32)
                infos[tp] = info
            rec = {"level": lvl.name, "protocol": pdir.name, "tag": tag, "strength": strength,
                   "model": str(model_path) if model_path else None,
                   "model_sha256": model_sha,
                   "classical_match": classical_match, **{f"{tp}_{k}": v for tp, inf in infos.items() for k, v in inf.items()
                                                          if not isinstance(v, (list, dict))}}
            (out_dir / "enhance.json").write_text(json.dumps(rec, indent=2, default=float))
            rows.append(rec)
            print(f"{lvl.name}/{pdir.name}/{tag} done", flush=True)
    return rows


def _anatomical_axes(affine, axes_idx: dict) -> tuple[str, str, str]:
    """degrade.json stores array axes; recover anatomical letters (readout, pe1, pe2)."""
    import nibabel as nib
    codes = nib.aff2axcodes(affine)
    return tuple(codes[axes_idx[k]] for k in ("readout", "pe1", "pe2"))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Enhance degraded E1 pairs.")
    ap.add_argument("--pairs", required=True, help="subject directory (work/pairs/IXI002)")
    ap.add_argument("--tag", required=True, help="condition name, e.g. dl, dl_eq, classical")
    ap.add_argument("--model", default=None, help="checkpoint (.pt); omit for --classical-match")
    ap.add_argument("--classical-match", default=None, help="tag whose noise reduction NLM should match")
    ap.add_argument("--protocols", nargs="*", default=None)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--redo", action="store_true", help="enhance again pairs that are already done")
    a = ap.parse_args(argv)
    if (a.model is None) == (a.classical_match is None):
        ap.error("give exactly one of --model or --classical-match")
    model, dev = None, "cpu"
    if a.model:
        from .train import load_model, pick_device
        dev = pick_device(a.device)
        model, _ = load_model(a.model, dev)
    enhance_pairs(a.pairs, a.tag, model, a.model, a.protocols, a.strength, dev, a.classical_match, a.redo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
