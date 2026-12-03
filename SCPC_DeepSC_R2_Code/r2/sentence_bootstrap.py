#!/usr/bin/env python3
"""Sentence-level paired statistics for the comparisons of the revised paper.

For each comparison x - y, channel and SNR:
  * seeds present for both models are paired by seed number;
  * sentences are paired by sample_index (the test order is fixed); the script checks that the
    reference sentences are identical in both files (CP-B1) and stops otherwise;
  * seed-level 95% t-CI of the per-seed mean difference;
  * cluster bootstrap 95% CI: resample seeds, then sentences within each resampled seed (5000 draws, seed 20266);
  * metrics: exact match, token accuracy, BLEU-1.
  * two-sided p-values: seed-level paired t-test and cluster-bootstrap p = 2 min(P(b <= 0), P(b >= 0));
    Holm adjustment is applied later in r2/final_stats.py over the whole family of exact-match tests.
Output: <out_root>/analysis/paper/<view>/sentence_bootstrap.csv and sentence_bootstrap_checks.json

  python r2/sentence_bootstrap.py --paths r2/paths.json --view platform|mixed [--n-boot 5000]
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from r2.common import SNRS, load_paths, save_json, write_csv  # noqa: E402
from r2.families import COMPARISONS, seed_dirs  # noqa: E402
from r2.stats_r2 import paired_seed_summary, resolved  # noqa: E402

METRICS = ("exact_match", "token_accuracy", "bleu1")


def load_pred(d: str, snr: int):
    p = os.path.join(d, f"predictions_snr_{snr:g}.csv")
    if not os.path.isfile(p):
        p = os.path.join(d, f"predictions_snr_{float(snr):g}.csv")
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["sample_index"]))
    return {"ref": [r["reference"] for r in rows], **{m: np.array([float(r[m]) for r in rows]) for m in METRICS}}


def cluster_boot(diffs: list[np.ndarray], n_boot: int, rng) -> tuple[float, float, float]:
    k = len(diffs)
    means = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, k, k)
        means[b] = np.mean([diffs[i][rng.integers(0, diffs[i].size, diffs[i].size)].mean() for i in pick])
    p = min(1.0, 2 * max(min((means <= 0).mean(), (means >= 0).mean()), 1.0 / n_boot))
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)), float(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", default=None)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--view", choices=["platform", "mixed"], default="platform")
    a = ap.parse_args()
    cfg = load_paths(a.paths)
    R = cfg["out_root"]
    rows, checks, missing = [], {"reference_mismatch": [], "n_sentences": set()}, []
    cache = {}

    def get(ch, label, seed, d, snr):
        key = (ch, label, seed, snr)
        if key not in cache:
            cache[key] = load_pred(d, snr)
        return cache[key]

    for ch, x, y in COMPARISONS:
        dx, dy = seed_dirs(R, ch, x, view=a.view), seed_dirs(R, ch, y, view=a.view)
        seeds = sorted(set(dx) & set(dy))
        if not seeds:
            missing.append(f"{ch} {x}-{y}: no common seeds")
            continue
        for snr in SNRS:
            per = {m: [] for m in METRICS}
            ok = True
            for s in seeds:
                px, py = get(ch, x, s, dx[s], snr), get(ch, y, s, dy[s], snr)
                if px is None or py is None:
                    missing.append(f"{ch} {x}-{y} seed {s} {snr} dB: predictions file missing")
                    ok = False
                    break
                if px["ref"] != py["ref"]:
                    checks["reference_mismatch"].append(f"{ch} {x}-{y} seed {s} {snr} dB")
                    ok = False
                    break
                checks["n_sentences"].add(len(px["ref"]))
                for m in METRICS:
                    per[m].append(px[m] - py[m])
            if not ok:
                continue
            rng = np.random.default_rng(20266)
            for m in METRICS:
                st = paired_seed_summary([d.mean() for d in per[m]])
                lo, hi, pb = cluster_boot(per[m], a.n_boot, rng)
                rows.append({"channel": ch, "comparison": f"{x} - {y}", "x": x, "y": y, "metric": m, "snr_db": snr,
                             "n_seeds": len(seeds), "n_sentences": int(per[m][0].size), "mean_diff": st["mean"],
                             "seed_ci95_low": st["ci95"][0], "seed_ci95_high": st["ci95"][1], "seed_resolved": resolved(st["ci95"]),
                             "seed_p": st["p"], "cluster_p": pb,
                             "cluster_ci95_low": lo, "cluster_ci95_high": hi, "cluster_resolved": resolved((lo, hi)),
                             "both_resolved": resolved(st["ci95"]) if resolved(st["ci95"]) == resolved((lo, hi)) else "ns"})
            print(f"{ch} {x}-{y} {snr} dB done", flush=True)
    out = os.path.join(R, "analysis", "paper", a.view)
    write_csv(os.path.join(out, "sentence_bootstrap.csv"), rows)
    res = {"view": a.view, "CP_B1_references_identical": not checks["reference_mismatch"], "reference_mismatch": checks["reference_mismatch"],
           "n_sentences": sorted(checks["n_sentences"]), "missing": missing,
           "rule": "a difference is reported as significant only when the seed CI and the cluster CI exclude 0 on the same side"}
    save_json(os.path.join(out, "sentence_bootstrap_checks.json"), res)
    print(res)
    if checks["reference_mismatch"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
