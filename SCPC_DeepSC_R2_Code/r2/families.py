"""Model families, their result directories and the comparisons reported in the revised paper and response.

Two views of the same experiments:
  platform  every model trained on the R2 platform (GV100): DeepSC 10.58M / SCPC / DeepSC 16.84M seeds 42-46
            come from the Tier-4 retraining, seeds 47-51 from Tier 1. Without Tier 4 this view has seeds 47-51 only.
            Primary view of the revised paper.
  mixed     seeds 42-46 of those three families are the R1 checkpoints (RTX 3060). Reported as sensitivity.
A family label maps to (stage, family, channel, tag); tag=None means a training unit (results in <unit>/test_eval).
"""
from __future__ import annotations

import os

R, A = "Rayleigh", "AWGN"
COMMON = {
    (R, "A1"): [("tier1", "A1_tx_only", R, None)],
    (R, "A2"): [("tier1", "A2_rx_only", R, None)],
    (R, "A4"): [("tier1", "A4_no_context_full", R, None)],
    (R, "A6"): [("tier1", "A6_deepsc_csi_16.8M", R, None)],
    (R, "A7"): [("tier1", "A7_flop_matched", R, None)],
    (R, "B3"): [("tier2", "B3_at_deepsc", R, None)],
    (R, "B3_0"): [("tier4", "B3_0_two_pass", R, None)],
    (R, "A0_e160"): [("tier4", "A0_e160", R, None)],
    (A, "A5"): [("tier1", "pm16", A, None)],
}
VIEWS = {
    "mixed": {
        **COMMON,
        (R, "A0"): [("tier0", "baseline", R, "default"), ("tier1", "baseline", R, None)],
        (R, "A3"): [("tier0", "scpc", R, "tau0.6"), ("tier1", "scpc", R, None)],
        (R, "A5"): [("tier0", "pm16", R, "default"), ("tier1", "pm16", R, None)],
        (R, "A5b"): [("tier0", "pm13", R, "default")],
        (A, "A0"): [("tier0", "baseline", A, "default"), ("tier1", "baseline", A, None)],
        (A, "A3"): [("tier0", "scpc", A, "tau0.6"), ("tier1", "scpc", A, None)],
    },
    "platform": {
        **COMMON,
        (R, "A0"): [("tier4", "baseline_gv", R, None), ("tier1", "baseline", R, None)],
        (R, "A3"): [("tier4", "scpc_gv", R, None), ("tier1", "scpc", R, None)],
        (R, "A5"): [("tier4", "pm16_gv", R, None), ("tier1", "pm16", R, None)],
        (A, "A0"): [("tier4", "baseline_gv", A, None), ("tier1", "baseline", A, None)],
        (A, "A3"): [("tier4", "scpc_gv", A, None), ("tier1", "scpc", A, None)],
    },
}
FAMILIES = VIEWS["mixed"]  # backward compatibility
NAMES = {
    "A0": "DeepSC (10.58 M)", "A1": "DeepSC + Tx protection", "A2": "DeepSC + Rx correction",
    "A3": "SCPC-DeepSC (16.75 M)", "A4": "SCPC-DeepSC, zero context", "A5b": "DeepSC (13.47 M)",
    "A5": "DeepSC (16.84 M)", "A6": "DeepSC-CSI (16.89 M)", "A7": "DeepSC, FLOP-matched (21.60 M)",
    "B3": "AT-DeepSC (10.58 M)", "B3_0": "DeepSC, two-pass training (10.58 M)", "A0_e160": "DeepSC, 160 epochs (10.58 M)",
}
# (channel, x, y): difference x - y
COMPARISONS = [
    (R, "A3", "A0"), (R, "A1", "A0"), (R, "A2", "A0"), (R, "A3", "A1"), (R, "A3", "A2"), (R, "A3", "A4"),
    (R, "A5b", "A0"), (R, "A5", "A5b"), (R, "A3", "A5"), (R, "A3", "A6"), (R, "A3", "A7"), (R, "A3", "B3"),
    (R, "A6", "A5"), (R, "B3", "A0"), (A, "A3", "A0"), (A, "A3", "A5"),
    # controls of B3 (Tier 4)
    (R, "B3", "B3_0"), (R, "B3_0", "A0"), (R, "A0_e160", "A0"), (R, "B3_0", "A0_e160"), (R, "A3", "B3_0"), (R, "A3", "A0_e160"),
]


def run_dir(out_root: str, stage: str, family: str, channel: str, seed: int, tag) -> str:
    base = os.path.join(out_root, stage, family, channel, f"seed{seed}")
    return os.path.join(base, tag) if tag else os.path.join(base, "test_eval")


def seed_dirs(out_root: str, channel: str, label: str, seeds=range(42, 52), view: str = "mixed") -> dict:
    """{seed: directory with evaluation.json and predictions_snr_*.csv}; the first source that exists wins."""
    out = {}
    for s in seeds:
        for st, fam, ch, tag in VIEWS[view].get((channel, label), []):
            d = run_dir(out_root, st, fam, ch, s, tag)
            if os.path.isfile(os.path.join(d, "evaluation.json")):
                out[s] = d
                break
    return out
