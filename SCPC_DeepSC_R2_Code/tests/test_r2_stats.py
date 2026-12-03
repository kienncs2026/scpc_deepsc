"""Unit tests for r2.stats_r2. The reference numbers reproduce the R1 seed-level
analysis of SCPC 16.75M minus DeepSC 16.84M (Rayleigh, seeds 42-46)."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from r2.stats_r2 import cluster_bootstrap, mde80, paired_seed_summary, resolved, seeds_for_tost, tost  # noqa: E402

D15 = [0.0128, -0.0057, 0.0162, 0.0068, -0.0279]   # 15 dB, per-seed EM differences (rounded)


def test_seed_summary_matches_r1():
    s = paired_seed_summary(D15)
    assert abs(s["mean"] - 0.00044) < 1e-4
    assert abs(s["sd"] - 0.0179) < 5e-4
    lo, hi = s["ci90"]
    assert abs(lo + 0.0166) < 1e-3 and abs(hi - 0.0175) < 1e-3


def test_tost_margins():
    assert not tost(D15, 0.01)["equivalent"]
    assert tost(D15, 0.02)["equivalent"]
    assert abs(tost(D15, 0.02)["smallest_margin"] - 0.0175) < 1e-3


def test_power_helpers():
    assert abs(mde80(0.0179, 5) - 0.030) < 2e-3
    assert seeds_for_tost(0.0179, 0.02) == 9
    assert seeds_for_tost(0.0179, 0.015) == 14
    assert seeds_for_tost(0.0179, 0.01) == 30


def test_cluster_bootstrap_and_resolved():
    lo, hi = cluster_bootstrap({1: [0.1] * 50, 2: [0.1] * 50}, n_boot=200)
    assert abs(lo - 0.1) < 1e-12 and abs(hi - 0.1) < 1e-12
    assert resolved((0.01, 0.02)) == "+" and resolved((-0.02, -0.01)) == "-" and resolved((-0.01, 0.01)) == "ns"
    assert math.isnan(paired_seed_summary([0.1])["sd"])


def test_holm():
    from r2.final_stats import holm
    assert holm([0.01, 0.04, 0.03, 0.5]) == [0.04, 0.09, 0.09, 0.5]
