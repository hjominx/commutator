import importlib.util
import math
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import yaml

spec = importlib.util.spec_from_file_location("bsi", Path(__file__).parents[1] / "scripts" / "bsi.py")
bsi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bsi)

SUBJ = ["IXI001", "IXI002", "IXI003"]


def _labels():
    lab = np.full((48, 48, 48), 2, np.int16)            # white matter everywhere else
    lab[5:15, 5:15, 5:15] = 4                          # lateral ventricle (pure CSF reference)
    lab[20:30, 20:30, 10:20] = 17                      # left hippocampus, 1000 voxels
    lab[30:34, 20:30, 10:20] = 24                      # CSF beside it
    lab[20:30, 20:30, 20:26] = 18                      # amygdala, grey matter against grey matter
    lab[20:30, 20:30, 30:40] = 53                      # right hippocampus
    return lab


def _image(lab, scale=1.0, offset=0.0):
    img = np.select([np.isin(lab, (4, 24)), np.isin(lab, (17, 18, 53))], [20.0, 100.0], 130.0)
    return (img * scale + offset).astype(np.float32)


def _vol_csv(path, lab):
    cols = ["total intracranial", "left hippocampus", "right hippocampus"]
    vals = [lab.size, (lab == 17).sum(), (lab == 53).sum()]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("," + ",".join(cols) + "\n" + path.stem + "," + ",".join(map(str, vals)) + "\n")


def _setup(tmp_path):
    for s in SUBJ:
        rows = []
        for lvl in (0, 4):
            d = tmp_path / "work/pairs" / s / f"a{lvl}"
            d.mkdir(parents=True)
            lab_bl = _labels()
            lab_fu = lab_bl.copy()
            if lvl:
                lab_fu[29, 20:30, 10:20] = 24              # 100 voxels of hippocampus become CSF
            nib.save(nib.Nifti1Image(_image(lab_bl), np.eye(4)), str(d / "baseline.nii.gz"))
            # follow-up scanned with another gain and offset: the normalisation must absorb it
            nib.save(nib.Nifti1Image(_image(lab_fu, 1.3, 7.0), np.eye(4)), str(d / "followup.nii.gz"))
            for tp, lab in (("baseline", lab_bl), ("followup", lab_fu)):
                name = f"{s}__a{lvl}__original__{tp}"
                seg = tmp_path / "work/e1seg/seg"
                seg.mkdir(parents=True, exist_ok=True)
                nib.save(nib.Nifti1Image(lab, np.eye(4)), str(seg / f"{name}.nii.gz"))
                _vol_csv(tmp_path / "work/e1seg/vol" / f"{name}.csv", lab)
            for side in ("left_hippocampus", "right_hippocampus"):
                inj = 100 * math.log(0.9) if (lvl and side.startswith("left")) else 0.0
                rows.append({"structure": side, "requested_atrophy_pct": float(lvl), "gt_change_logpct": inj})
        pd.DataFrame(rows).to_csv(tmp_path / "work/pairs" / s / "injection_summary.csv", index=False)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/e1_subjects.txt").write_text("\n".join(SUBJ) + "\n")
    (tmp_path / "configs/e1_atrophy.yaml").write_text(yaml.safe_dump({
        "levels_pct": [0, 4],
        "evaluation": {"conditions": ["original"], "mixed": {"protocols": []}, "primary_protocol": "L3_pr40",
                       "equivalence_margin": 0.05, "annual_atrophy_pct": {"ad": 4.66},
                       "bootstrap": {"n": 200, "seed": 0}}}))


def test_bsi_counts_the_tissue_exchanged_for_csf(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _setup(tmp_path)
    assert bsi.main(["run", "--workers", "1"]) == 0
    d = pd.read_csv(tmp_path / "work/bsi/changes.csv")
    left4 = d[(d.level == 4) & (d.structure == "left_hippocampus")]
    assert left4.bsi_r6.to_numpy() == pytest.approx(100.0, abs=1e-6)
    assert left4.measured_r6.to_numpy() == pytest.approx(100 * math.log(0.9), abs=1e-6)
    assert d[d.level == 0].bsi_r6.abs().max() == pytest.approx(0.0, abs=1e-6)
    assert d[d.structure == "right_hippocampus"].bsi_r6.abs().max() == pytest.approx(0.0, abs=1e-6)
    k = pd.read_csv(tmp_path / "work/bsi/kappa_r6.csv").set_index("condition")
    assert k.loc["original", "kappa"] == pytest.approx(1.0, abs=1e-6)
    assert "region: 6 mm" in (tmp_path / "work/bsi/summary.txt").read_text()
    # resumable: a second run measures nothing again
    assert bsi.main(["run", "--workers", "1"]) == 0
