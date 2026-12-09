import importlib.util
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("floor_analysis",
                                              Path(__file__).parents[1] / "scripts" / "floor_analysis.py")
fa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fa)


def _manifest(loss_l, loss_r, csf_gain, roi=((0, 20), (0, 20), (0, 20))):
    return {"report": {
        "roi": [list(r) for r in roi],
        "targets": [{"name": "left_hippocampus", "gt_volume_baseline_mm3": 4000.0, "gt_volume_followup_mm3": 4000.0 - loss_l},
                    {"name": "right_hippocampus", "gt_volume_baseline_mm3": 4000.0, "gt_volume_followup_mm3": 4000.0 - loss_r}],
        "compensation_change": [{"label": 24, "change_pct": 100.0 * csf_gain / 200000.0, "voxels_total": 200000}],
        "collateral_top": [{"label": 18, "change_pct": -0.1, "voxels_total": 2000}]}}


def _csv(path, values: dict):
    names = list(fa.LUT.values())
    path.parent.mkdir(parents=True, exist_ok=True)
    row = [values.get(n, 1000.0) for n in names]
    path.write_text(",total intracranial," + ",".join(names) + "\n" + path.stem + "," +
                    str(sum(row)) + "," + ",".join(map(str, row)) + "\n")


def test_ground_truth_reads_targets_compensation_and_collateral():
    gt = fa.ground_truth(_manifest(100.0, 80.0, 170.0))
    assert gt[17] == pytest.approx(-100.0) and gt[53] == pytest.approx(-80.0)
    assert gt[24] == pytest.approx(170.0) and gt[18] == pytest.approx(-2.0)


def test_mass_balance_of_a_segmenter_that_sees_half(tmp_path):
    for s in ("IXI001", "IXI002"):
        for lvl, loss in ((1, 40.0), (4, 160.0)):
            d = tmp_path / "pairs" / s / f"a{lvl}"
            d.mkdir(parents=True)
            (d / "manifest.json").write_text(json.dumps(_manifest(loss, loss, 2 * loss)))
            base = {"left hippocampus": 4000.0, "right hippocampus": 4000.0, "csf": 200000.0}
            half = {"left hippocampus": 4000.0 - loss / 2, "right hippocampus": 4000.0 - loss / 2, "csf": 200000.0 + loss}
            _csv(tmp_path / "vol" / f"{s}__a{lvl}__original__baseline.csv", base)
            _csv(tmp_path / "vol" / f"{s}__a{lvl}__original__followup.csv", half)
    per, s = fa.mass_balance(["IXI001", "IXI002"], [1, 4], tmp_path / "vol", tmp_path / "pairs")
    s = s.set_index("group")
    assert s.loc["hippocampi", "measured"] == pytest.approx(-0.5)
    assert s.loc["hippocampi", "truth"] == pytest.approx(-1.0)
    assert s.loc["CSF and ventricles", "measured"] == pytest.approx(0.5)
    assert s.loc["intracranial", "measured"] == pytest.approx(0.0)    # its labels still add up


def test_intensity_check_recovers_a_known_exchange(tmp_path):
    d = tmp_path / "pairs" / "IXI001" / "a4"
    d.mkdir(parents=True)
    lab = np.zeros((20, 20, 20), np.int32)
    lab[5:10, 5:10, 5:10] = 17                       # 125 voxels of hippocampus, intensity 100
    lab[10:14, 5:10, 5:10] = 24                      # CSF next to it, intensity 20
    bl = np.where(lab == 17, 100.0, np.where(lab == 24, 20.0, 60.0)).astype(np.float32)
    fu = bl.copy()
    fu[9, 5:10, 5:10] = 20.0                          # one slab (25 voxels) of hippocampus becomes CSF
    for name, arr in (("baseline", bl), ("followup", fu), ("gtseg_baseline", lab)):
        nib.save(nib.Nifti1Image(arr, np.eye(4)), str(d / f"{name}.nii.gz"))
    man = _manifest(25.0, 0.0, 25.0)
    man["report"]["compensation_change"] = [{"label": 24, "change_pct": 25.0, "voxels_total": 100}]
    man["report"]["collateral_top"] = []
    (d / "manifest.json").write_text(json.dumps(man))
    per, s = fa.intensity(["IXI001"], 4, tmp_path / "pairs")
    assert per.image_change[0] == pytest.approx(-25 * 80.0)
    assert s.set_index("intensities").loc["roi_means", "mean_ratio"] == pytest.approx(1.0)
