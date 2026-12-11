import importlib.util
import math
import stat
import sys
import textwrap
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import yaml

spec = importlib.util.spec_from_file_location("reg_kappa", Path(__file__).parents[1] / "scripts" / "reg_kappa.py")
rk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rk)

# stands in for mri_synthmorph: writes, on the fixed grid, the RAS displacement of a uniform
# scaling whose Jacobian equals sum(moving) / sum(fixed). With reject_register it accepts only
# the flat syntax, as an older FreeSurfer would.
FAKE = textwrap.dedent("""\
    #!{python}
    import sys, nibabel as nib, numpy as np
    args = sys.argv[1:]
    if "-h" in args:
        print("usage: fake"); sys.exit(0)
    if args[0] == "register":
        if {reject_register}:
            sys.exit(2)
        args = args[1:]
    a = dict(zip(args[0:-2:2], args[1:-2:2]))
    mov, fix = nib.load(args[-2]), nib.load(args[-1])
    r = float(np.asarray(mov.dataobj, float).sum() / np.asarray(fix.dataobj, float).sum())
    s = r ** (1 / 3)
    ijk = np.stack(np.meshgrid(*[np.arange(n) for n in fix.shape], indexing="ij"), -1).astype(float)
    ras = ijk @ fix.affine[:3, :3].T + fix.affine[:3, 3]
    c = ras.reshape(-1, 3).mean(0)
    nib.save(nib.Nifti1Image(((s - 1) * (ras - c)).astype(np.float32), fix.affine), a["-t"])
""")

SUBJ = ["IXI001", "IXI002", "IXI063"]
LEVELS = [0, 1, 2, 4]


def _setup(tmp_path, reject_register=False):
    aff = np.diag([-1.0, 1.0, 1.0, 1.0])                # a flipped axis: RAS gradients must use the affine
    z, y, x = np.indices((24, 24, 24))
    ball = (((z - 12) ** 2 + (y - 12) ** 2 + (x - 12) ** 2) < 64).astype(np.float32) * 100 + 10
    lab = np.zeros((24, 24, 24), np.int16)
    lab[8:12, 8:16, 8:16] = 17
    lab[12:16, 8:16, 8:16] = 53
    for s in SUBJ:
        rows = []
        for l in LEVELS:
            d = tmp_path / "work/pairs" / s / f"a{l}"
            d.mkdir(parents=True)
            nib.save(nib.Nifti1Image(ball, aff), str(d / "baseline.nii.gz"))
            nib.save(nib.Nifti1Image(ball * (1 - l / 100), aff), str(d / "followup.nii.gz"))
            nib.save(nib.Nifti1Image(lab, aff), str(d / "gtseg_baseline.nii.gz"))
            seg = tmp_path / "work/e1seg/seg"
            seg.mkdir(parents=True, exist_ok=True)
            nib.save(nib.Nifti1Image(lab, aff), str(seg / f"{s}__a{l}__original__baseline.nii.gz"))
            for side in ("left_hippocampus", "right_hippocampus"):
                rows.append({"structure": side, "requested_atrophy_pct": float(l),
                             "gt_change_logpct": 100 * math.log(1 - l / 100)})
        pd.DataFrame(rows).to_csv(tmp_path / "work/pairs" / s / "injection_summary.csv", index=False)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/e1_subjects.txt").write_text("\n".join(SUBJ) + "\n")
    (tmp_path / "configs/e1_atrophy.yaml").write_text(yaml.safe_dump({
        "levels_pct": LEVELS,
        "evaluation": {"annual_atrophy_pct": {"ad": 4.66}, "bootstrap": {"n": 200, "seed": 0},
                       "primary_protocol": "L3_pr40", "equivalence_margin": 0.05}}))
    exe = tmp_path / "mri_synthmorph"
    exe.write_text(FAKE.format(python=sys.executable, reject_register=reject_register))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return str(exe)


def test_jacobian_of_a_uniform_scaling_is_its_volume_ratio(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    exe = _setup(tmp_path)
    assert rk.main(["run", "--exe", exe]) == 0
    j = pd.read_csv(tmp_path / "work/reg/jacobian.csv")
    assert len(j) == len(SUBJ) * len(LEVELS) and set(j.syntax) == {"register"}
    four = j[j.level == 4]
    assert four.meanj_seg_left_hippocampus.to_numpy() == pytest.approx(0.96, rel=1e-4)
    assert four.meanj_gt_right_hippocampus.to_numpy() == pytest.approx(0.96, rel=1e-4)
    k = pd.read_csv(tmp_path / "work/reg/kappa_seg.csv").set_index("condition")
    assert k.loc["original", "kappa"] == pytest.approx(1.0, abs=1e-3)
    kept = sorted(p.name for p in (tmp_path / "work/reg/warps").glob("*.nii.gz"))
    assert kept == ["IXI063__a0__original.nii.gz", "IXI063__a4__original.nii.gz"]
    assert "usage" in (tmp_path / "work/reg/help.txt").read_text()
    # resumable, and the other direction only flips the sign
    assert rk.main(["run", "--exe", exe]) == 0
    assert len(pd.read_csv(tmp_path / "work/reg/jacobian.csv")) == len(j)
    assert rk.main(["analyse", "--direction", "push"]) == 0
    assert pd.read_csv(tmp_path / "work/reg/kappa_seg.csv").kappa[0] == pytest.approx(-1.0, abs=1e-3)


def test_falls_back_to_the_flat_syntax(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    exe = _setup(tmp_path, reject_register=True)
    assert rk.main(["run", "--exe", exe]) == 0
    assert set(pd.read_csv(tmp_path / "work/reg/jacobian.csv").syntax) == {"flat"}


def test_regularisation_reaches_synthmorph_and_compare_pairs_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    exe = _setup(tmp_path)
    log = tmp_path / "echo.log"
    echo = tmp_path / "echo"
    echo.write_text(f"#!{sys.executable}\nimport sys; open({str(log)!r}, 'w').write(' '.join(sys.argv[1:]))\n")
    echo.chmod(echo.stat().st_mode | stat.S_IEXEC)
    rk.register(str(echo), "w.nii.gz", "mov.nii.gz", "fix.nii.gz", "register", tmp_path / "x.log", 0.25)
    assert log.read_text() == "register -m deform -r 0.25 -t w.nii.gz mov.nii.gz fix.nii.gz"
    assert rk.main(["run", "--exe", exe]) == 0
    assert rk.main(["run", "--exe", exe, "--reg", "0.25", "--only", "IXI001", "IXI063",
                    "--levels", "0", "4", "--out", "work/reg_r0.25"]) == 0
    j = pd.read_csv(tmp_path / "work/reg_r0.25/jacobian.csv")
    assert sorted(set(j.subject)) == ["IXI001", "IXI063"] and sorted(set(j.level)) == [0.0, 4.0]
    assert rk.main(["compare", "work/reg", "work/reg_r0.25"]) == 0
    text = (tmp_path / "work/reg_r0.25/compare.txt").read_text()
    assert "8 observations shared by 2 runs (2 subjects, levels [0.0, 4.0])" in text
    assert "+0.000" in text
