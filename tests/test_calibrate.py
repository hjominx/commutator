import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("calibrate", Path(__file__).parents[1] / "scripts" / "calibrate.py")
cb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cb)


def _changes(kappas: dict, noise=0.0, seed=0):
    """Each subject reads a fixed share kappa_s of every injected change."""
    rng = np.random.default_rng(seed)
    rows = []
    for s, k in kappas.items():
        for side in cb.SIDES:
            for lvl in (0.0, 1.0, 2.0, 4.0):
                inj = 100 * math.log(1 - lvl / 100)
                rows.append({"condition": "c", "subject": s, "structure": side, "level": lvl,
                             "injected": inj, "measured": k * inj + noise * rng.standard_normal()})
    return pd.DataFrame(rows)


def test_subject_calibration_removes_subject_specific_kappa():
    ks = {f"S{i:02d}": k for i, k in enumerate(np.linspace(0.3, 0.7, 10))}
    cal = cb.calibrate(_changes(ks))
    assert np.abs(cal.err_subject).max() == pytest.approx(0.0, abs=1e-9)
    s = cb.summarise(cal, n_boot=200).iloc[0]
    assert s.rmse_subject < s.rmse_population < s.rmse_raw
    assert s.verdict == "subject calibration better"


def test_with_one_shared_kappa_subject_calibration_cannot_win():
    cal = cb.calibrate(_changes({f"S{i:02d}": 0.5 for i in range(10)}, noise=0.3))
    s = cb.summarise(cal, n_boot=200).iloc[0]
    assert s.rmse_population < s.rmse_raw
    assert s.rmse_subject >= s.rmse_population            # it only adds estimation noise


def test_detectability_divides_mdc_by_kappa(tmp_path):
    p = tmp_path / "kappa.csv"
    pd.DataFrame({"condition": ["a", "b"], "kappa": [0.5, 0.5], "mdc95": [0.0, 1.0]}).to_csv(p, index=False)
    d = cb.detectability(p)
    assert list(d.condition) == ["b"] and d.mdc95_true_logpct.iloc[0] == pytest.approx(2.0)
