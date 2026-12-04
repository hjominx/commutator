"""Train the surrogate enhancer (``cmt-train``).

    cmt-train --config configs/surrogate.yaml --out runs/dl            # baseline (eq_weight 0)
    cmt-train --config configs/surrogate.yaml --out runs/dl_eq --eq-weight 1.0

Determinism: data sample i is a function of (seed, i) and degradation draws use a CPU
generator seeded with (seed, iteration). The same config gives the same batches on any
device, and ``--resume`` continues the identical sequence. MPS and CUDA kernels are not
bit-deterministic, so reruns agree statistically, not bitwise.

Outputs in --out: config.yaml, log.csv (every ``log_every`` iterations), val.csv
(every ``eval.every``), last.pt, best.pt (best mean PSNR over the accelerated
protocols), final.pt.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml

from .data import SliceStacks, collate
from .losses import commutator_loss, fidelity_loss, random_volume_change_field, ssim
from .torch_degrade import (CONTEXT_DIM, DegradeParams, DegradeSampling, context_vector, degrade_batch,
                            estimate_sigma_2d, gmax_for, sample_params)
from .unet import ContextUNet, count_parameters

DEFAULTS = {
    "data": {"prepared_dir": "work/prepared", "split": "configs/split.json", "k": 1, "size": [256, 256],
             "scale_jitter": 0.1},
    "model": {"base": 32, "depth": 4, "emb": 64},
    "optim": {"lr": 2.0e-4, "weight_decay": 1.0e-4, "warmup": 500, "iters": 30000, "batch": 8, "grad_clip": 1.0},
    "loss": {"ssim_weight": 0.1, "eq_weight": 0.0, "eq_amp_px": [0.1, 0.5], "eq_blobs": 4, "eq_sigma_px": [6.0, 16.0]},
    "degradation": asdict(DegradeSampling()),
    "eval": {"every": 1000, "n_subjects": 5, "slices_per_subject": 4, "snr_ref": 25.0},
    "ckpt_every": 1000,
    "log_every": 50,
    "seed": 0,
    "device": "auto",
}

# validation protocols: the published ones (degrade/protocols.py), at the reference SNR
VAL_PROTOCOLS = {"conv": (1.0, 2.0), "L1_pr60": (0.6, 2.0), "L3_pr40": (0.4, 2.0), "VAL_pr60_R3": (0.6, 3.0)}


def deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            if k not in out:
                raise ValueError(f"unknown config key: {k}")
            out[k] = v
    return out


def load_config(path: str | None, overrides: dict | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        cfg = deep_update(cfg, yaml.safe_load(Path(path).read_text()) or {})
    return deep_update(cfg, overrides or {})


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def degrade_device(device: torch.device) -> torch.device:
    """Complex FFT support differs between backends; fall back to CPU if a probe fails."""
    if device.type == "cpu":
        return device
    try:
        p = DegradeParams(pr=torch.tensor([0.5]), pf=torch.tensor([0.75]), R=torch.tensor([2.0]),
                          gmax=torch.tensor([1.1]), sigma_k=torch.tensor([0.01]), nex=torch.tensor([1.0]))
        degrade_batch(torch.rand(1, 32, 32, device=device), p, torch.Generator().manual_seed(0), return_clean=True)
        return device
    except Exception as e:  # pragma: no cover - backend specific
        print(f"[warn] degradation on {device} failed ({type(e).__name__}: {e}); using CPU for degradation")
        return torch.device("cpu")


def _gen(seed: int, it: int) -> torch.Generator:
    return torch.Generator().manual_seed(int(seed) * 1_000_003 + int(it))


def make_batch(ds: SliceStacks, it: int, cfg: dict, deg_dev: torch.device, model_dev: torch.device):
    """One training batch: clean stacks -> degraded input, target, context."""
    B, k = cfg["optim"]["batch"], cfg["data"]["k"]
    S = 2 * k + 1
    b = collate([ds[it * B + i] for i in range(B)])
    gen = _gen(cfg["seed"], it)
    p, t = sample_params(B, DegradeSampling(**{kk: tuple(v) if isinstance(v, list) else v
                                                  for kk, v in cfg["degradation"].items()}), b["wm_level"], gen)
    x = b["stack"]                                      # (B,S,H,W)
    H, W = x.shape[-2:]
    out = degrade_batch(x.reshape(B * S, H, W).to(deg_dev), p.repeat_interleave(S), gen, return_clean=True)
    noisy = out["noisy"].reshape(B, S, H, W)
    clean_deg = out["clean"].reshape(B, S, H, W)[:, k:k + 1]
    # condition on the background *estimate* (what inference sees), not the true sigma
    true_sigma = out["sigma_img_g1"].reshape(B, S)[:, 0].cpu()
    sigma = estimate_sigma_2d(noisy, x.to(deg_dev)).cpu()
    sigma = torch.where(torch.isnan(sigma), true_sigma, sigma)
    centre = x[:, k:k + 1].to(deg_dev)
    tt = t.view(B, 1, 1, 1).to(deg_dev)
    # tunable denoising: strength t removes the fraction t of the acquired noise;
    # resolution is always restored (target built on the clean, fully sampled image)
    target = centre + (1.0 - tt) * (noisy[:, k:k + 1] - clean_deg)
    ctx = context_vector(p, sigma, t)
    return noisy.to(model_dev), target.to(model_dev), ctx.to(model_dev), gen


def lr_at(it: int, cfg: dict) -> float:
    o = cfg["optim"]
    if it < o["warmup"]:
        return o["lr"] * (it + 1) / o["warmup"]
    prog = (it - o["warmup"]) / max(1, o["iters"] - o["warmup"])
    return o["lr"] * 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))


@torch.no_grad()
def evaluate(model, val_ds: SliceStacks, cfg: dict, deg_dev, model_dev) -> dict:
    """Fixed slices x published protocols, reference SNR, full denoising (t = 1)."""
    model.eval()
    k = cfg["data"]["k"]
    rows = {name: {"psnr_in": [], "psnr_out": [], "ssim_in": [], "ssim_out": [], "comm": []} for name in VAL_PROTOCOLS}
    n_sub = min(cfg["eval"]["n_subjects"], len(val_ds.ids))
    for s in range(n_sub):
        sl = val_ds.slices[s]
        picks = [int(sl[int(q * (len(sl) - 1))]) for q in np.linspace(0.3, 0.7, cfg["eval"]["slices_per_subject"])]
        for j in picks:
            smp = val_ds.sample(0, subject=s, slice_index=j, jitter=False)
            x = smp["stack"][None]
            S, H, W = x.shape[1:]
            wm = smp["wm_level"].view(1)
            for pi, (name, (pr, R)) in enumerate(VAL_PROTOCOLS.items()):
                gen = torch.Generator().manual_seed(10_000 * s + 10 * j + pi)
                Rt = torch.tensor([R])
                p = DegradeParams(pr=torch.tensor([pr]), pf=torch.ones(1), R=Rt, gmax=gmax_for(Rt),
                                  sigma_k=wm / cfg["eval"]["snr_ref"], nex=torch.ones(1))
                out = degrade_batch(x.reshape(S, H, W).to(deg_dev), p.repeat_interleave(S), gen)
                noisy = out["noisy"].reshape(1, S, H, W)
                sig = estimate_sigma_2d(noisy, x.to(deg_dev)).cpu()
                sig = torch.where(torch.isnan(sig), out["sigma_img_g1"][:1].cpu(), sig)
                noisy = noisy.to(model_dev)
                ctx = context_vector(p, sig, torch.ones(1)).to(model_dev)
                pred = model(noisy, ctx)
                tgt = x[:, k:k + 1].to(model_dev)
                m = tgt > 0.05
                for key, img in (("in", noisy[:, k:k + 1]), ("out", pred)):
                    mse = ((img - tgt)[m] ** 2).mean().clamp(min=1e-12)
                    rows[name][f"psnr_{key}"].append(float(10 * torch.log10(1.0 / mse)))
                    rows[name][f"ssim_{key}"].append(float(ssim(img, tgt)))
                d = random_volume_change_field(1, H, W, torch.Generator().manual_seed(j), amp_px=(0.3, 0.3)).to(model_dev)
                rows[name]["comm"].append(float(commutator_loss(model, noisy, ctx, d, f_y=pred)))
    model.train()
    return {name: {k2: float(np.mean(v)) for k2, v in r.items()} for name, r in rows.items()}


def save_ckpt(path: Path, model, opt, it: int, cfg: dict, extra: dict | None = None):
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "iter": it, "config": cfg,
                "model_kwargs": {"in_slices": 2 * cfg["data"]["k"] + 1, "ctx_dim": CONTEXT_DIM, **cfg["model"]},
                **(extra or {})}, tmp)
    tmp.replace(path)


def load_model(path, device="cpu") -> tuple[ContextUNet, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = ContextUNet(**ck["model_kwargs"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


def train(cfg: dict, out_dir, resume: bool = False, max_iters: int | None = None) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    dev = pick_device(cfg["device"])
    deg_dev = degrade_device(dev)
    split = json.loads(Path(cfg["data"]["split"]).read_text())
    from .prep import ixi_id
    tr_ids = [ixi_id(s) for s in split["train"]]
    va_ids = [ixi_id(s) for s in split["val"]]
    d = cfg["data"]
    ds = SliceStacks(d["prepared_dir"], tr_ids, d["k"], d["size"], cfg["seed"], d["scale_jitter"])
    val_ds = SliceStacks(d["prepared_dir"], va_ids, d["k"], d["size"], cfg["seed"] + 1, 0.0)
    model = ContextUNet(in_slices=2 * d["k"] + 1, ctx_dim=CONTEXT_DIM, **cfg["model"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["optim"]["lr"], weight_decay=cfg["optim"]["weight_decay"])
    start, best = 0, -float("inf")
    if resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start, best = ck["iter"], ck.get("best", best)
        print(f"resumed at iteration {start}")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"device {dev} (degradation on {deg_dev}); {count_parameters(model):,} parameters; "
          f"{len(tr_ids)} train / {len(va_ids)} val subjects", flush=True)

    iters = cfg["optim"]["iters"] if max_iters is None else min(cfg["optim"]["iters"], max_iters)
    L = cfg["loss"]
    log_f = open(out / "log.csv", "a", newline="")
    log_w = csv.writer(log_f)
    if start == 0:
        log_w.writerow(["iter", "loss", "l1", "ssim", "comm", "lr", "sec_per_iter"])
    t0, last = time.time(), None
    for it in range(start, iters):
        for g in opt.param_groups:
            g["lr"] = lr_at(it, cfg)
        noisy, target, ctx, gen = make_batch(ds, it, cfg, deg_dev, dev)
        pred = model(noisy, ctx)
        loss, logs = fidelity_loss(pred, target, L["ssim_weight"])
        comm = 0.0
        if L["eq_weight"] > 0:
            B, _, H, W = noisy.shape
            disp = random_volume_change_field(B, H, W, gen, tuple(L["eq_amp_px"]), L["eq_blobs"],
                                              tuple(L["eq_sigma_px"])).to(dev)
            c = commutator_loss(model, noisy, ctx, disp, f_y=pred)
            loss = loss + L["eq_weight"] * c
            comm = float(c.detach())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["optim"]["grad_clip"])
        opt.step()
        if not math.isfinite(float(loss.detach())):
            raise FloatingPointError(f"non-finite loss at iteration {it}")
        last = it + 1
        if last % cfg["log_every"] == 0 or last == iters:
            dt = (time.time() - t0) / cfg["log_every"]
            t0 = time.time()
            log_w.writerow([last, f"{float(loss.detach()):.6f}", f"{logs['l1']:.6f}", f"{logs['ssim']:.5f}", f"{comm:.6f}",
                            f"{lr_at(it, cfg):.3e}", f"{dt:.3f}"])
            log_f.flush()
            print(f"it {last:6d} loss {float(loss.detach()):.5f} l1 {logs['l1']:.5f} ssim {logs['ssim']:.4f} "
                  f"comm {comm:.5f} {dt:.2f}s/it", flush=True)
        if last % cfg["eval"]["every"] == 0 or last == iters:
            res = evaluate(model, val_ds, cfg, deg_dev, dev)
            score = float(np.mean([res[n]["psnr_out"] for n in ("L1_pr60", "L3_pr40", "VAL_pr60_R3")]))
            new = not (out / "val.csv").exists()
            with open(out / "val.csv", "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["iter", "protocol", "psnr_in", "psnr_out", "ssim_in", "ssim_out", "comm"])
                for n, r in res.items():
                    w.writerow([last, n] + [f"{r[c]:.5f}" for c in ("psnr_in", "psnr_out", "ssim_in", "ssim_out", "comm")])
            print("   val " + " | ".join(f"{n} {r['psnr_in']:.2f}->{r['psnr_out']:.2f} dB" for n, r in res.items()),
                  flush=True)
            if score > best:
                best = score
                save_ckpt(out / "best.pt", model, opt, last, cfg, {"best": best, "val": res})
        if last % cfg["ckpt_every"] == 0:
            save_ckpt(out / "last.pt", model, opt, last, cfg, {"best": best})
    log_f.close()
    if last is not None:
        save_ckpt(out / "last.pt", model, opt, last, cfg, {"best": best})
        if last == cfg["optim"]["iters"]:
            save_ckpt(out / "final.pt", model, opt, last, cfg, {"best": best})
    return {"iters_done": last, "best_val_psnr": best}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train the surrogate DICOM-domain enhancer.")
    ap.add_argument("--config", default="configs/surrogate.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--iters", type=int, default=None, help="override optim.iters")
    ap.add_argument("--eq-weight", type=float, default=None, help="override loss.eq_weight (F1)")
    a = ap.parse_args(argv)
    ov = {}
    if a.device:
        ov["device"] = a.device
    if a.iters:
        ov["optim"] = {"iters": a.iters}
    if a.eq_weight is not None:
        ov["loss"] = {"eq_weight": a.eq_weight}
    cfg = load_config(a.config, ov)
    print(json.dumps(train(cfg, a.out, resume=a.resume)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
