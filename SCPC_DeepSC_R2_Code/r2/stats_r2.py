"""Paired statistics used for the R2 claims (pure numpy/scipy; unit-tested).

* paired_seed_summary: mean difference over seeds, two-sided 95% t-CI and the
  90% t-CI used by TOST.
* tost: two one-sided tests for equivalence within +/- delta (alpha = 0.05).
* mde80: smallest true difference detectable with 80% power (two-sided 5%).
* seeds_for_tost: number of seeds for 80% TOST power at true difference 0.
* cluster_bootstrap: seed-then-sentence bootstrap of a paired difference.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


def paired_seed_summary(diffs) -> dict:
    d = np.asarray(list(diffs), dtype=float)
    n = d.size
    m = float(d.mean()) if n else float("nan")
    if n < 2:
        return {"n": n, "mean": m, "sd": float("nan"), "ci95": (float("nan"),) * 2, "ci90": (float("nan"),) * 2, "p": float("nan")}
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    t95, t90 = stats.t.ppf(0.975, n - 1), stats.t.ppf(0.95, n - 1)
    p = float(2 * stats.t.sf(abs(m) / se, n - 1)) if se > 0 else (0.0 if m != 0 else 1.0)
    return {"n": n, "mean": m, "sd": sd, "ci95": (m - t95 * se, m + t95 * se), "ci90": (m - t90 * se, m + t90 * se), "p": p}


def tost(diffs, delta: float) -> dict:
    s = paired_seed_summary(diffs)
    lo, hi = s["ci90"]
    equivalent = bool(lo > -delta and hi < delta)
    return {"delta": delta, "ci90": (lo, hi), "equivalent": equivalent,
            "smallest_margin": max(abs(lo), abs(hi)) if not math.isnan(lo) else float("nan")}


def mde80(sd: float, n: int) -> float:
    if n < 2 or not np.isfinite(sd):
        return float("nan")
    return float((stats.t.ppf(0.975, n - 1) + stats.t.ppf(0.80, n - 1)) * sd / math.sqrt(n))


def seeds_for_tost(sd: float, delta: float, power: float = 0.80, n_max: int = 500) -> int:
    beta2 = 1 - (1 - power) / 2
    for n in range(3, n_max + 1):
        if (stats.t.ppf(0.95, n - 1) + stats.t.ppf(beta2, n - 1)) * sd / math.sqrt(n) <= delta:
            return n
    return n_max


def cluster_bootstrap(per_seed_diffs: dict, n_boot: int = 2000, seed: int = 20266) -> tuple[float, float]:
    """per_seed_diffs: {seed: 1-D array of sentence-level paired differences}."""
    rng = np.random.default_rng(seed)
    keys = list(per_seed_diffs)
    arrays = [np.asarray(per_seed_diffs[k], dtype=float) for k in keys]
    if not arrays:
        return (float("nan"), float("nan"))
    means = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(arrays), len(arrays))
        means[b] = np.mean([arrays[i][rng.integers(0, arrays[i].size, arrays[i].size)].mean() for i in pick])
    return (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)))


def resolved(ci) -> str:
    lo, hi = ci
    if lo > 0:
        return "+"
    if hi < 0:
        return "-"
    return "ns"
