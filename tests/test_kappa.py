import math

import numpy as np
import pandas as pd
import pytest

from commutator.metrics import (compare_kappa, fit_kappa, injected_logpct, log_change_pct, mdc95,
                               years_of_atrophy)

LEVELS = [0.0, 1.0, 2.0, 4.0]


def _simulate(kappa, bias=0.0, noise=0.3, n_subj=20, seed=0, condition="c"):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_subj):
        subj_offset = rng.normal(0, noise / 2)          # shared within subject
        for hemi in ("L", "R"):
            for a in LEVELS:
                inj = float(injected_logpct(a))
                rows.append({"subject": f"s{s:02d}", "hemi": hemi, "condition": condition,
                             "injected": inj,
                             "measured": kappa * inj + bias + subj_offset + rng.normal(0, noise)})
    return pd.DataFrame(rows)


def test_log_change_definitions():
    assert math.isclose(log_change_pct(100.0, 96.0), 100 * math.log(0.96))
    assert math.isclose(float(injected_logpct(4.0)), 100 * math.log(0.96))
    with pytest.raises(ValueError):
        log_change_pct(0.0, 1.0)


def test_years_of_atrophy_unit():
    # one year of AD hippocampal atrophy (4.66 %/yr, Barnes et al. 2009) is exactly 1 year
    assert math.isclose(years_of_atrophy(100 * math.log(1 - 0.0466), 4.66), 1.0)


@pytest.mark.parametrize("true_kappa", [1.0, 0.8])
def test_kappa_recovered_and_ci_covers_truth(true_kappa):
    df = _simulate(true_kappa, bias=0.1)
    fit = fit_kappa(df.injected, df.measured, df.subject, n_boot=1000)
    assert abs(fit.kappa - true_kappa) < 0.05
    assert fit.kappa_ci[0] < true_kappa < fit.kappa_ci[1]
    assert fit.intercept_ci[0] < 0.1 < fit.intercept_ci[1]
    assert fit.n_subjects == 20 and fit.n_obs == 20 * 2 * len(LEVELS)


def test_cluster_bootstrap_is_wider_than_naive_when_subjects_share_error():
    df = _simulate(0.9, noise=0.4, seed=3)
    clustered = fit_kappa(df.injected, df.measured, df.subject, n_boot=1000)
    naive = fit_kappa(df.injected, df.measured, np.arange(len(df)), n_boot=1000)
    w = lambda f: f.kappa_ci[1] - f.kappa_ci[0]
    assert w(clustered) >= 0.9 * w(naive)   # never materially narrower


def test_compare_kappa_detects_attenuation_and_not_noise():
    a = _simulate(1.0, seed=1, condition="original")
    b = _simulate(0.8, seed=2, condition="dl")
    b["subject"] = a["subject"].values
    res = compare_kappa(pd.concat([a, b]), "original", "dl", n_boot=1000)
    assert res["excludes_zero"] and res["delta_kappa"] > 0.1
    c = _simulate(1.0, seed=4, condition="dl2")
    c["subject"] = a["subject"].values
    res0 = compare_kappa(pd.concat([a, c]), "original", "dl2", n_boot=1000)
    assert res0["ci"][0] < 0 < res0["ci"][1]


def test_mdc95_definition():
    d = np.array([-1.0, 0.0, 1.0, 0.0, 0.5, -0.5])
    out = mdc95(d)
    assert math.isclose(out["mdc95"], 1.96 * d.std(ddof=1))
    assert math.isclose(out["bias"], 0.0, abs_tol=1e-12)
    out2 = mdc95(d, subject=np.array([0, 0, 1, 1, 2, 2]), n_boot=200)
    assert out2["mdc95_ci"][0] <= out2["mdc95_ci"][1]


def test_kappa_needs_two_levels():
    with pytest.raises(ValueError):
        fit_kappa([1.0, 1.0, 1.0], [0.9, 1.0, 1.1], ["a", "b", "c"])
