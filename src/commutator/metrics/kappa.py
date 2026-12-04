"""Change-transfer slope (kappa) and minimal detectable change (MDC).

Definitions (pre-registered in HYPOTHESES.md)
--------------------------------------------
Change is expressed as a log-percentage, 100 * ln(V_followup / V_baseline):
symmetric in time, additive over intervals, and ~ equal to percent change for
the few-percent changes studied here.

kappa
    OLS slope of measured change on injected change, pooled over subjects,
    hemispheres and atrophy levels:  measured = kappa * injected + b.
    kappa = 1: change fully transferred. kappa < 1: the pipeline attenuates
    real change (e.g. regression toward a learned anatomical prior).
    The intercept b is the change reported when nothing changed (bias).

MDC95
    From zero-change pairs: SD of measured change d,  MDC95 = 1.96 * SD(d).
    d is already a difference of two measurements, so no extra sqrt(2).
    (Equivalently 1.96 * sqrt(2) * SEM with SEM = SD(d) / sqrt(2).)

Uncertainty
    Cluster bootstrap over subjects: both hemispheres and all levels of a
    subject are resampled together, because they share anatomy and noise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def log_change_pct(v_baseline, v_followup):
    v0 = np.asarray(v_baseline, dtype=float)
    v1 = np.asarray(v_followup, dtype=float)
    if np.any(v0 <= 0) or np.any(v1 <= 0):
        raise ValueError("volumes must be positive")
    return 100.0 * np.log(v1 / v0)


def injected_logpct(atrophy_pct):
    """Nominal injected change for a requested atrophy (use the measured gt where available)."""
    return 100.0 * np.log1p(-np.asarray(atrophy_pct, dtype=float) / 100.0)


@dataclass
class KappaFit:
    kappa: float
    intercept: float
    kappa_ci: tuple[float, float]
    intercept_ci: tuple[float, float]
    n_obs: int
    n_subjects: int
    n_boot: int

    def as_dict(self):
        return self.__dict__.copy()


def _ols(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    xm, ym = x.mean(), y.mean()
    sxx = ((x - xm) ** 2).sum()
    if sxx == 0:
        raise ValueError("injected change has zero variance; need at least two levels")
    slope = ((x - xm) * (y - ym)).sum() / sxx
    return slope, ym - slope * xm


def _cluster_indices(groups: np.ndarray):
    uniq = pd.unique(groups)
    return uniq, [np.flatnonzero(groups == g) for g in uniq]


def fit_kappa(injected, measured, subject, n_boot: int = 4000, seed: int = 0,
              ci: float = 0.95) -> KappaFit:
    injected = np.asarray(injected, float)
    measured = np.asarray(measured, float)
    subject = np.asarray(subject)
    if not (len(injected) == len(measured) == len(subject)):
        raise ValueError("length mismatch")
    k, b = _ols(injected, measured)
    uniq, idx = _cluster_indices(subject)
    rng = np.random.default_rng(seed)
    ks, bs = [], []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        sel = np.concatenate([idx[p] for p in pick])
        try:
            kk, bb = _ols(injected[sel], measured[sel])
        except ValueError:
            continue
        ks.append(kk)
        bs.append(bb)
    a = (1 - ci) / 2
    return KappaFit(kappa=float(k), intercept=float(b),
                    kappa_ci=(float(np.quantile(ks, a)), float(np.quantile(ks, 1 - a))),
                    intercept_ci=(float(np.quantile(bs, a)), float(np.quantile(bs, 1 - a))),
                    n_obs=len(injected), n_subjects=len(uniq), n_boot=len(ks))


def compare_kappa(df: pd.DataFrame, condition_a: str, condition_b: str, n_boot: int = 4000,
                  seed: int = 0, ci: float = 0.95) -> dict:
    """Paired difference kappa_a - kappa_b, bootstrapping subjects jointly.

    ``df`` columns: subject, condition, injected, measured (one row per
    subject x hemisphere x level x condition).
    """
    need = {"subject", "condition", "injected", "measured"}
    if not need <= set(df.columns):
        raise ValueError(f"df needs columns {need}")
    a = df[df.condition == condition_a]
    b = df[df.condition == condition_b]
    ka, _ = _ols(a.injected, a.measured)
    kb, _ = _ols(b.injected, b.measured)
    subjects = pd.unique(df.subject)
    ia = {s: np.flatnonzero(a.subject.values == s) for s in subjects}
    ib = {s: np.flatnonzero(b.subject.values == s) for s in subjects}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        pick = subjects[rng.integers(0, len(subjects), len(subjects))]
        sa = np.concatenate([ia[s] for s in pick])
        sb = np.concatenate([ib[s] for s in pick])
        try:
            diffs.append(_ols(a.injected.values[sa], a.measured.values[sa])[0]
                         - _ols(b.injected.values[sb], b.measured.values[sb])[0])
        except ValueError:
            continue
    q = (1 - ci) / 2
    lo, hi = np.quantile(diffs, q), np.quantile(diffs, 1 - q)
    return {"delta_kappa": float(ka - kb), "ci": (float(lo), float(hi)),
            "excludes_zero": bool(lo > 0 or hi < 0), "n_boot": len(diffs)}


def mdc95(zero_change_measured, subject=None, n_boot: int = 4000, seed: int = 0) -> dict:
    """MDC95 = 1.96 * SD of measured change on pairs with no true change."""
    d = np.asarray(zero_change_measured, float)
    if len(d) < 3:
        raise ValueError("need at least 3 zero-change pairs")
    out = {"mdc95": float(1.96 * d.std(ddof=1)), "bias": float(d.mean()), "n": int(len(d))}
    if subject is not None:
        subject = np.asarray(subject)
        uniq, idx = _cluster_indices(subject)
        rng = np.random.default_rng(seed)
        vals = []
        for _ in range(n_boot):
            sel = np.concatenate([idx[p] for p in rng.integers(0, len(uniq), len(uniq))])
            if len(sel) >= 3:
                vals.append(1.96 * d[sel].std(ddof=1))
        out["mdc95_ci"] = (float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975)))
    return out


def years_of_atrophy(change_logpct: float, annual_rate_pct: float) -> float:
    """Express a volume change as years of atrophy at a given annual rate (%/year)."""
    return abs(change_logpct) / abs(100.0 * np.log1p(-annual_rate_pct / 100.0))
