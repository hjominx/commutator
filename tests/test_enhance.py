"""Surrogate enhancer: physics equivalence, plumbing, determinism, and a training smoke run."""

import json
import math
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch
from scipy import ndimage as ndi

from commutator.degrade import JUNG2024, Axes, Protocol, calibrate_sigma_k, degrade, synthetic_phase
from commutator.degrade.seeds import rngs
from commutator.enhance.canonical import SliceView
from commutator.enhance.classical import hf_residual, nlm_apply, tune_h
from commutator.enhance.data import SliceStacks, center_fit
from commutator.enhance.infer import enhance_volume
from commutator.enhance.losses import commutator_loss, random_volume_change_field, warp2d
from commutator.enhance.noise import estimate_noise_sigma
from commutator.enhance.prep import make_split, prepare_volume
from commutator.enhance.torch_degrade import DegradeParams, degrade_batch, estimate_sigma_2d
from commutator.enhance.train import load_config, save_ckpt, train
from commutator.enhance.unet import ContextUNet
from commutator.phantom import make_phantom

AX = Axes(readout=2, pe1=1, pe2=0)   # RAS phantom: R=0, A=1, S=2


@pytest.fixture(scope="module")
def phantom():
    return make_phantom()


def _params(B, pr=1.0, pf=1.0, R=1.0, gmax=1.0, sigma_k=0.0):
    f = lambda v: torch.full((B,), float(v))
    return DegradeParams(pr=f(pr), pf=f(pf), R=f(R), gmax=f(gmax), sigma_k=f(sigma_k), nex=f(1))


# ---------------------------------------------------------------- orientation

@pytest.mark.parametrize("perm, flips", [((0, 1, 2), (1, 1, 1)), ((2, 0, 1), (1, -1, 1)), ((1, 2, 0), (-1, 1, -1))])
def test_sliceview_roundtrip_is_exact(perm, flips):
    rng = np.random.default_rng(0)
    vol = rng.random((7, 9, 11)).astype(np.float32)
    aff = np.zeros((4, 4))
    for i, (p, f) in enumerate(zip(perm, flips)):
        aff[p, i] = f
    aff[3, 3] = 1
    v = SliceView.create(aff)
    assert np.array_equal(v.inverse(v.forward(vol)), vol)


def test_sliceview_ras_default_is_sagittal_stack():
    vol = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    v = SliceView.create(np.eye(4))                 # RAS; pe2=R, pe1=A, readout=S
    assert np.array_equal(v.forward(vol), vol)


# ---------------------------------------------------------------- torch degradation == numpy degradation

def test_torch_kmax_matches_numpy_exactly(phantom):
    img, seg, sp = phantom
    ref, _ = degrade(img, sp, AX, Protocol("t", phase_resolution=0.4), 0.0, seed=1, phase="zero")
    out = degrade_batch(torch.from_numpy(img), _params(img.shape[0], pr=0.4), torch.Generator().manual_seed(0),
                        phase=torch.zeros(img.shape), noise=False)["noisy"].numpy()
    assert np.abs(out - ref).max() < 1e-5


def test_torch_pocs_matches_numpy_given_the_same_phase(phantom):
    img, seg, sp = phantom
    phi = synthetic_phase(img.shape, sp, rngs(5, 1)[0])
    prot = Protocol("t", phase_resolution=0.6, partial_fourier=0.75)
    ref, _ = degrade(img, sp, AX, prot, 0.0, seed=1, phase=phi)
    out = degrade_batch(torch.from_numpy(img), _params(img.shape[0], pr=0.6, pf=0.75),
                        torch.Generator().manual_seed(0), phase=torch.from_numpy(phi), noise=False)["noisy"].numpy()
    assert np.abs(out - ref).max() < 1e-4
    # with zero phase the background phase is undefined; inside the head they still agree
    ref0, _ = degrade(img, sp, AX, prot, 0.0, seed=1, phase="zero")
    out0 = degrade_batch(torch.from_numpy(img), _params(img.shape[0], pr=0.6, pf=0.75),
                         torch.Generator().manual_seed(0), phase=torch.zeros(img.shape), noise=False)["noisy"].numpy()
    assert np.abs(out0 - ref0)[seg > 0].max() < 1e-3


def test_torch_noise_scales_like_numpy():
    B, H, W = 8, 64, 48
    out = degrade_batch(torch.zeros(B, H, W), _params(B, pr=0.5, sigma_k=1.0), torch.Generator().manual_seed(1),
                        phase=torch.zeros(B, H, W))
    rms = math.sqrt(float((out["noisy"] ** 2).mean()) / 2)          # Rayleigh: E m^2 = 2 sigma^2
    assert math.isclose(rms, math.sqrt(float(out["fraction"][0])), rel_tol=0.03)
    assert torch.allclose(out["sigma_img_g1"], out["fraction"].sqrt())


def test_torch_degradation_is_seed_deterministic():
    x = torch.rand(4, 32, 32)
    p = _params(4, pr=0.6, pf=0.75, R=2.0, gmax=1.1, sigma_k=0.05)
    a = degrade_batch(x, p, torch.Generator().manual_seed(3))["noisy"]
    b = degrade_batch(x, p, torch.Generator().manual_seed(3))["noisy"]
    c = degrade_batch(x, p, torch.Generator().manual_seed(4))["noisy"]
    assert torch.equal(a, b) and not torch.equal(a, c)


# ---------------------------------------------------------------- noise estimation (train vs inference)

def test_volume_noise_estimator_accuracy(phantom):
    img, seg, sp = phantom
    sk = calibrate_sigma_k(img, seg == 2, sp, AX, JUNG2024["conv"], 25.0)
    for name, tol in (("conv", 0.05), ("L3_pr40", 0.05), ("VAL_pr60_R3", 0.08)):
        out, info = degrade(img, sp, AX, JUNG2024[name], sk, seed=3)
        est = estimate_noise_sigma(out)
        assert est["method"] == "rayleigh_background"
        assert abs(est["sigma"] / info["image_noise_std_g1"] - 1) < tol   # g > 1 near the head biases up


def test_2d_training_estimator_agrees_with_volume_estimator(phantom):
    # training conditions on estimate_sigma_2d, inference on estimate_noise_sigma: same quantity
    img, seg, sp = phantom
    sk = calibrate_sigma_k(img, seg == 2, sp, AX, JUNG2024["conv"], 25.0)
    out, _ = degrade(img, sp, AX, JUNG2024["L3_pr40"], sk, seed=3)
    vol_est = estimate_noise_sigma(out)["sigma"]
    sl = slice(40, 88)
    s2d = estimate_sigma_2d(torch.from_numpy(out[sl])[None], torch.from_numpy(img[sl])[None])
    assert abs(float(s2d) / vol_est - 1) < 0.1


def test_noise_estimator_falls_back_when_background_is_masked(phantom):
    img, seg, sp = phantom
    sk = calibrate_sigma_k(img, seg == 2, sp, AX, JUNG2024["conv"], 25.0)
    out, _ = degrade(img, sp, AX, JUNG2024["conv"], sk, seed=3)
    out[seg == 0] = 0                                    # skull-stripped / masked export
    est = estimate_noise_sigma(out)
    assert est["method"] == "laplacian_mad_fallback" and est["sigma"] > 0


# ---------------------------------------------------------------- network and losses

def test_unet_starts_as_identity_and_handles_odd_sizes():
    m = ContextUNet(in_slices=3, base=8, depth=3, emb=16)
    x = torch.randn(2, 3, 37, 53)
    y = m(x, torch.randn(2, 5))
    assert y.shape == (2, 1, 37, 53) and torch.equal(y[:, 0], x[:, 1])


def test_context_pathway_changes_the_output():
    torch.manual_seed(0)
    m = ContextUNet(in_slices=3, base=8, depth=3, emb=16)
    for p in m.parameters():                        # break the zero-init so context can act
        torch.nn.init.normal_(p, std=0.05)
    x = torch.randn(1, 3, 32, 32)
    assert not torch.allclose(m(x, torch.zeros(1, 5)), m(x, torch.ones(1, 5)))


@torch.no_grad()
def test_commutator_is_zero_for_identity_and_one_when_change_is_erased():
    gen = torch.Generator().manual_seed(0)
    y = torch.rand(2, 3, 48, 48)
    d = random_volume_change_field(2, 48, 48, gen, amp_px=(0.4, 0.4))
    ident = ContextUNet(in_slices=3, base=8, depth=2, emb=8)
    assert float(commutator_loss(ident, y, torch.zeros(2, 5), d)) < 1e-6
    template = torch.from_numpy(ndi.gaussian_filter(np.random.default_rng(1).random((48, 48)), 3)).float()

    class Eraser(torch.nn.Module):          # output ignores the input: any change is erased
        def forward(self, y, ctx):
            return template.expand(y.shape[0], 1, 48, 48)

    assert math.isclose(float(commutator_loss(Eraser(), y, torch.zeros(2, 5), d)), 1.0, rel_tol=1e-5)


def test_random_field_amplitude_and_divergence():
    d = random_volume_change_field(3, 64, 64, torch.Generator().manual_seed(2), amp_px=(0.3, 0.3))
    mag = d.pow(2).sum(1).sqrt().flatten(1).max(1).values
    assert torch.allclose(mag, torch.full((3,), 0.3), atol=1e-5)
    div = np.gradient(d[0, 0].numpy(), axis=0) + np.gradient(d[0, 1].numpy(), axis=1)
    assert np.abs(div).max() > 1e-3                 # volume change, not a rigid motion


def test_warp_zero_displacement_is_identity():
    x = torch.rand(1, 2, 20, 24)
    assert torch.allclose(warp2d(x, torch.zeros(1, 2, 20, 24)), x, atol=1e-6)


# ---------------------------------------------------------------- data, split

def test_split_excludes_e1_and_is_deterministic():
    stems = [f"IXI{i:03d}-HH-0000-T1" for i in range(2, 40)]
    e1 = ["IXI005-HH-0000-T1", "IXI007-HH-0000-T1"]
    a = make_split(stems, e1, n_train=20, n_val=5, seed=0)
    b = make_split(list(reversed(stems)), e1, n_train=20, n_val=5, seed=0)
    assert a == b
    used = set(a["train"]) | set(a["val"])
    assert not used & set(e1) and not set(a["train"]) & set(a["val"])
    assert make_split(stems, e1, 20, 5, seed=1)["train"] != a["train"]


def test_center_fit_crops_and_pads():
    a = np.ones((2, 10, 6), np.float32)
    out = center_fit(a, (8, 8))
    assert out.shape == (2, 8, 8) and out[:, :, 1:7].all() and not out[:, :, 0].any()


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    d = tmp_path_factory.mktemp("prep")
    stems = []
    for i in range(3):
        img, seg, sp = make_phantom(seed=i, fov_mm=(96.0, 112.0, 80.0))
        rng = np.random.default_rng(i)
        img = img * 700 + np.abs(rng.normal(0, 6, img.shape)).astype(np.float32)
        stem = f"IXI{20 + i:03d}-HH-0000-T1"
        nib.save(nib.Nifti1Image(img.astype(np.float32), np.eye(4)), d / f"{stem}.nii.gz")
        prepare_volume(d / f"{stem}.nii.gz", d / "prepared")
        stems.append(stem)
    split = make_split(stems, [], n_train=2, n_val=1, seed=0)
    (d / "split.json").write_text(json.dumps(split))
    return d


def test_dataset_is_index_deterministic(prepared):
    ids = sorted(p.stem for p in (prepared / "prepared").glob("IXI???.npy"))
    ds = SliceStacks(prepared / "prepared", ids, k=1, size=(96, 96), seed=0)
    a, b = ds[17], ds[17]
    assert torch.equal(a["stack"], b["stack"]) and a["stack"].shape == (3, 96, 96)
    assert not torch.equal(ds[17]["stack"], ds[18]["stack"])


def test_training_smoke_and_resume(prepared, tmp_path):
    cfg = load_config(None, {
        "data": {"prepared_dir": str(prepared / "prepared"), "split": str(prepared / "split.json"),
                 "size": [96, 96]},
        "model": {"base": 8, "depth": 3, "emb": 16},
        "optim": {"iters": 12, "batch": 2, "warmup": 2, "lr": 1e-3},
        "eval": {"every": 6, "n_subjects": 1, "slices_per_subject": 1},
        "ckpt_every": 6, "log_every": 3, "device": "cpu"})
    out = tmp_path / "run"
    r1 = train(cfg, out, max_iters=6)
    assert r1["iters_done"] == 6 and (out / "last.pt").exists() and (out / "best.pt").exists()
    r2 = train(cfg, out, resume=True)
    assert r2["iters_done"] == 12 and (out / "final.pt").exists()
    val = (out / "val.csv").read_text().strip().splitlines()
    assert len(val) == 1 + 2 * 4                      # header + 2 evaluations x 4 protocols
    eq = load_config(None, {**{k: v for k, v in cfg.items() if k in ("data", "model", "eval", "device")},
                            "optim": {"iters": 3, "batch": 2, "warmup": 1}, "loss": {"eq_weight": 0.3}})
    assert train(eq, tmp_path / "eq")["iters_done"] == 3


# ---------------------------------------------------------------- inference plumbing

def test_identity_model_reproduces_the_volume_in_any_orientation(phantom, tmp_path):
    img, seg, sp = phantom
    aff = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]])   # non-RAS storage
    vol = np.transpose(img, (1, 2, 0))[::-1, ::-1].copy() * 900 + 5
    m = ContextUNet(in_slices=3, base=8, depth=3, emb=16)
    out, info = enhance_volume(m, vol, aff, {"phase_resolution": 0.4, "pi_factor": 2.0}, 1.0)
    assert np.abs(out - vol).max() / vol.max() < 1e-6
    assert info["sigma_method"] in ("rayleigh_background", "laplacian_mad_fallback")


# ---------------------------------------------------------------- classical control

def test_nlm_matching_reaches_the_target(phantom):
    img, seg, sp = make_phantom(spacing=(1.5, 1.5, 1.5))
    ax = Axes(2, 1, 0)
    sk = calibrate_sigma_k(img, seg == 2, sp, ax, JUNG2024["conv"], 25.0)
    noisy, _ = degrade(img, sp, ax, JUNG2024["conv"], sk, seed=2)
    ref = ndi.gaussian_filter(noisy, 0.7)
    wm = ndi.binary_erosion(seg == 2, iterations=1)
    tuned = tune_h(noisy, ref, wm, crop=48)
    assert tuned["converged"]
    out, info = nlm_apply(noisy, tuned, ref, wm)
    assert abs(info["hf_ratio_full"] / info["hf_ratio_target_full"] - 1) < 0.05
    assert hf_residual(out, wm) < hf_residual(noisy, wm)


# ---------------------------------------------------------------- restart after an interruption

def _tiny_pairs(root, img, seg):
    """Two levels x one protocol, laid out as cmt-degrade writes them."""
    aff = np.eye(4) * 1.5
    aff[3, 3] = 1
    meta = {"baseline": {"protocol": {"phase_resolution": 0.4, "pi_factor": 2.0}},
            "axes": {"readout": 2, "pe1": 1, "pe2": 0}}
    rng = np.random.default_rng(0)
    for lv in ("a0", "a2"):
        d = root / lv / "L3_pr40"
        d.mkdir(parents=True)
        (d / "degrade.json").write_text(json.dumps(meta))
        nib.save(nib.Nifti1Image(seg.astype(np.int32), aff), root / lv / "gtseg_baseline.nii.gz")
        nib.save(nib.Nifti1Image(seg.astype(np.int32), aff), root / lv / "gtseg_followup.nii.gz")
        for tp in ("baseline", "followup"):
            vol = img * 900 + 30 + rng.normal(0, 25, img.shape)
            nib.save(nib.Nifti1Image(vol.astype(np.float32), aff), d / f"{tp}.nii.gz")


def test_enhance_pairs_skips_finished_pairs_and_keeps_the_nlm_operator(tmp_path):
    from commutator.enhance.infer import enhance_pairs
    from commutator.enhance.train import save_ckpt
    img, seg, sp = make_phantom(spacing=(1.5, 1.5, 1.5))
    root = tmp_path / "IXI001"
    _tiny_pairs(root, img, seg)
    cfg = load_config(None, {"model": {"base": 8, "depth": 3, "emb": 16}})
    m = ContextUNet(in_slices=3, base=8, depth=3, emb=16)
    ck = tmp_path / "m.pt"
    save_ckpt(ck, m, torch.optim.Adam(m.parameters()), 0, cfg)

    first = enhance_pairs(root, "dl", m, ck)
    assert len(first) == 2
    out = root / "a2" / "L3_pr40" / "dl" / "followup.nii.gz"
    t0 = out.stat().st_mtime_ns
    assert enhance_pairs(root, "dl", m, ck) == []                     # nothing redone
    assert out.stat().st_mtime_ns == t0
    (root / "a2" / "L3_pr40" / "dl" / "enhance.json").unlink()        # an interrupted pair
    assert [r["level"] for r in enhance_pairs(root, "dl", m, ck)] == ["a2"]

    nlm1 = enhance_pairs(root, "classical", classical_match="dl")
    op = json.loads((root / "classical_L3_pr40_operator.json").read_text())
    assert op["tuned_on"] == "a0/baseline"
    # interrupted after the sham pair: the rerun must reuse the operator tuned on it
    (root / "a2" / "L3_pr40" / "classical" / "enhance.json").unlink()
    nlm2 = enhance_pairs(root, "classical", classical_match="dl")
    assert [r["level"] for r in nlm2] == ["a2"]
    assert nlm2[0]["baseline_h"] == pytest.approx(nlm1[1]["baseline_h"]) == pytest.approx(op["h"])
