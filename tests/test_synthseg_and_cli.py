import json

import numpy as np
import pandas as pd

from commutator import io as dio
from commutator.cli import make_pairs, load_config
from commutator.phantom import make_phantom
from commutator.segment.synthseg import build_command, read_volumes


def test_build_command():
    cmd = build_command("in.nii.gz", "seg.nii.gz", vol_csv="v.csv", resample="res.nii.gz", threads=2)
    assert cmd[:5] == ["mri_synthseg", "--i", "in.nii.gz", "--o", "seg.nii.gz"]
    assert "--robust" in cmd and "--cpu" in cmd
    assert cmd[cmd.index("--resample") + 1] == "res.nii.gz"


def test_read_volumes_canonicalises_headers(tmp_path):
    # Format modelled on SynthSeg's --vol output; verify against a real file on first run.
    p = tmp_path / "vol.csv"
    p.write_text("subject,total intracranial,left hippocampus,Right  Hippocampus,left inferior lateral ventricle\n"
                 "/data/IXI002_bl.nii.gz,1450000.5,3800.25,3900.5,410.0\n")
    df = read_volumes(p)
    assert list(df.index) == ["IXI002_bl.nii.gz"]
    assert df.loc["IXI002_bl.nii.gz", "right_hippocampus"] == 3900.5
    assert {"tiv", "left_hippocampus", "left_inf_lat_vent"} <= set(df.columns)


def test_config_file_roundtrip(tmp_path):
    cfg = load_config("configs/e1_atrophy.yaml")
    assert cfg.mode == "halfway" and cfg.protected_labels == (18, 54) and cfg.compose_order == 3


def test_make_pairs_end_to_end(tmp_path):
    img, seg, sp = make_phantom()
    affine = np.diag(list(sp) + [1.0])
    import nibabel as nib
    nib.save(nib.Nifti1Image(img, affine), tmp_path / "t1.nii.gz")
    nib.save(nib.Nifti1Image(seg, affine), tmp_path / "seg.nii.gz")
    cfg = load_config("configs/e1_atrophy.yaml")
    cfg.compose_order = 1   # speed; precision is covered in test_inject.py
    summary = make_pairs(tmp_path / "t1.nii.gz", tmp_path / "seg.nii.gz", "PH001", [0, 2],
                         ["left", "right"], tmp_path / "out", cfg, provenance={"test": True})
    assert len(summary) == 4
    real = summary[~summary.sham]
    assert (real.ratio_error_rel.abs() <= 1e-4).all()
    assert summary[summary.sham].gt_change_logpct.eq(0).all()
    d = tmp_path / "out" / "PH001"
    for lvl in ("a0", "a2"):
        assert (d / lvl / "baseline.nii.gz").exists() and (d / lvl / "followup.nii.gz").exists()
        man = json.loads((d / lvl / "manifest.json").read_text())
        assert man["provenance"] == {"test": True}
    assert (d / "a2" / "gtpv_left_hippocampus_followup.nii.gz").exists()
    # the saved images carry the injected change: measure it from the PV maps on disk
    bl = dio.load(d / "a2" / "gtpv_right_hippocampus_baseline.nii.gz").data.sum()
    fu = dio.load(d / "a2" / "gtpv_right_hippocampus_followup.nii.gz").data.sum()
    assert abs(fu / bl - 0.98) < 5e-4
    # sham pair: identical images on disk
    a0b = dio.load(d / "a0" / "baseline.nii.gz").data
    a0f = dio.load(d / "a0" / "followup.nii.gz").data
    assert np.array_equal(a0b, a0f)
    assert pd.read_csv(d / "injection_summary.csv").shape[0] == 4


def test_degrade_pairs_end_to_end(tmp_path):
    import math
    import nibabel as nib
    from commutator.cli_degrade import degrade_pairs, load_degradation_config

    img, seg, sp = make_phantom()
    affine = np.diag(list(sp) + [1.0])                     # RAS: readout S=2, PE1 A=1, PE2 R=0
    nib.save(nib.Nifti1Image(img, affine), tmp_path / "t1.nii.gz")
    nib.save(nib.Nifti1Image(seg, affine), tmp_path / "seg.nii.gz")
    cfg = load_config("configs/e1_atrophy.yaml")
    cfg.compose_order = 1
    make_pairs(tmp_path / "t1.nii.gz", tmp_path / "seg.nii.gz", "PH001", [0, 4], ["right"],
               tmp_path / "out", cfg, provenance={})
    dcfg = load_degradation_config("configs/e1_atrophy.yaml")
    df = degrade_pairs(tmp_path / "out" / "PH001", tmp_path / "t1.nii.gz", tmp_path / "seg.nii.gz", dcfg,
                       only=["conv", "L3_pr40", "VAL_pr60_R3"])
    assert len(df) == 2 * 3
    t = df.set_index(["level_pct", "protocol"])
    assert math.isclose(t.loc[(4.0, "L3_pr40"), "relative_scan_time"], 0.4, abs_tol=0.01)
    assert math.isclose(t.loc[(4.0, "VAL_pr60_R3"), "relative_scan_time"], 0.4, abs_tol=0.01)
    # noise per sample is shared: image noise ratio = sqrt(sampled fraction ratio)
    r = t.loc[(4.0, "L3_pr40"), "image_noise_std_g1"] / t.loc[(4.0, "conv"), "image_noise_std_g1"]
    assert math.isclose(r, math.sqrt(t.loc[(4.0, "L3_pr40"), "sampled_fraction"]), rel_tol=1e-6)
    # the change lives at higher spatial frequency than the image
    assert t.loc[(4.0, "L3_pr40"), "uce_change"] > 10 * t.loc[(4.0, "L3_pr40"), "uce_image"]
    assert t.loc[(4.0, "conv"), "uce_change"] == 0.0
    assert np.isnan(t.loc[(0.0, "conv"), "uce_change"])     # sham pair: no change to measure
    d = tmp_path / "out" / "PH001" / "a4" / "L3_pr40"
    a = dio.load(d / "baseline.nii.gz").data
    b = dio.load(d / "followup.nii.gz").data
    assert not np.array_equal(a, b)
    # deterministic: rerunning reproduces the files exactly
    degrade_pairs(tmp_path / "out" / "PH001", tmp_path / "t1.nii.gz", tmp_path / "seg.nii.gz", dcfg,
                  only=["L3_pr40"])
    assert np.array_equal(a, dio.load(d / "baseline.nii.gz").data)
