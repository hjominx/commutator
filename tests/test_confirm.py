import importlib.util
import json
import math
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


cf, sh = _load("confirm"), _load("select_heldout")
SUBJ = [f"IXI{100 + i:03d}" for i in range(8)]


def _vol(path, name, lh, rh):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(",total intracranial,left hippocampus,right hippocampus\n"
                    f"{name},1500000,{lh},{rh}\n")


def _qc(path, name, q=0.8):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f",general white matter,hippocampus+amygdala\n{name},{q},{q}\n")


def _study(root, pairs, seg, subjects, kappas: dict):
    """kappas: condition token -> share of the injected change that is measured."""
    for i, s in enumerate(subjects):
        rows = []
        for lvl in (0, 1, 2, 4):
            inj = 100 * math.log(1 - lvl / 100)
            for side in ("left_hippocampus", "right_hippocampus"):
                rows.append({"structure": side, "requested_atrophy_pct": float(lvl), "gt_change_logpct": inj})
            for tok, k in kappas.items():
                v0 = 4000.0 + 10 * i
                for tp, v in (("baseline", v0), ("followup", v0 * math.exp(k * inj / 100))):
                    n = f"{s}__a{lvl}__{tok}__{tp}"
                    _vol(root / seg / "vol" / f"{n}.csv", n, v, v)
                    _qc(root / seg / "qc" / f"{n}.csv", n, 0.5 if (s == subjects[-1] and seg == "work/cseg") else 0.8)
        (root / pairs / s).mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(root / pairs / s / "injection_summary.csv", index=False)


def test_confirmatory_analysis_reads_the_registered_hypotheses(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/c1_subjects.txt").write_text("\n".join(SUBJ) + "\n")
    (tmp_path / "configs/c1_advect_subjects.txt").write_text("\n".join(SUBJ[:4]) + "\n")
    _study(tmp_path, "work/pairs_c", "work/cseg", SUBJ, {"original": 0.65, "dl.L3_pr40": 0.65})
    _study(tmp_path, "work/pairs_ca", "work/caseg", SUBJ[:4], {"original": 0.50})
    cfg = yaml.safe_load((ROOT / "configs/c1_confirm.yaml").read_text())
    cfg["decision"]["bootstrap"]["n"] = 200
    base = {"evaluation": {"structures": ["left_hippocampus", "right_hippocampus"]}}
    r = cf.analyse(cfg, base, tmp_path / "work", tmp_path / "out")
    assert r["excluded_by_qc"] == [SUBJ[-1]]                      # QC below 0.65 on the sham baseline
    assert r["C1"]["kappa"] == pytest.approx(0.65, abs=1e-6) and r["C1"]["confirmed"]
    assert r["C1"]["n_subjects"] == 7
    assert r["C2"]["delta"] == pytest.approx(0.15, abs=1e-6) and r["C2"]["confirmed"]
    assert r["C3"]["delta"] == pytest.approx(0.0, abs=1e-6) and r["C3"]["equivalent"]
    assert json.loads((tmp_path / "out/confirm.json").read_text())["C3"]["decision"].endswith("±0.05")


def test_heldout_selection_never_picks_a_seen_subject(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    stems = [f"IXI{i:03d}-{site}-0000-T1" for i, site in zip(range(1, 400), ["Guys", "HH", "IOP"] * 200)]
    demo = pd.DataFrame({"id": range(1, 400), "age": [20 + (i * 7) % 60 for i in range(1, 400)]})
    seen = stems[:50]
    (tmp_path / "configs/split.json").write_text(json.dumps({"train": seen[:40], "val": seen[40:45]}))
    (tmp_path / "configs/e1.txt").write_text("\n".join(seen[45:50]) + "\n")
    cfg = {"subjects": {"n": 12, "seed": 0, "sites": ["Guys", "HH", "IOP"],
                        "strata": [["lt40", 0, 40, 4], ["40to59", 40, 60, 4], ["ge60", 60, 200, 4]],
                        "exclude_from": {"split": "configs/split.json", "lists": ["configs/e1.txt"], "ids": ["IXI002"]}}}
    res = sh.select(stems, demo, cfg, {})
    got = {r["stem"] for r in res["selected"]}
    assert len(got) == 12 and not got & set(seen) and "IXI002-HH-0000-T1" not in got
    again = sh.select(stems, demo, cfg, {})
    assert [r["stem"] for r in again["selected"]] == [r["stem"] for r in res["selected"]]
    first = res["selected"][0]["stem"]
    replaced = sh.select(stems, demo, cfg, {int(first[3:6]): "qc"})
    assert first not in {r["stem"] for r in replaced["selected"]}
