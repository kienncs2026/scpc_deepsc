#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np

METHODS = [
    "baseline",
    "confidence_gate_only",
    "always_on_control",
    "rate_matched_random_control",
]
PROPOSED = "confidence_gate_only"
METRICS = ["exact_match", "token_accuracy", "bleu1"]
COMPARISONS = [
    (PROPOSED, "baseline", "proposed-minus-baseline"),
    (PROPOSED, "always_on_control", "proposed-minus-always-on"),
    (
        PROPOSED,
        "rate_matched_random_control",
        "proposed-minus-rate-matched-random",
    ),
]


def parse_args():
    p = argparse.ArgumentParser(
        description="Aggregate final confidence-correction evidence and bounded gates"
    )
    p.add_argument("--input-root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--bootstrap-samples", type=int, default=5000)
    p.add_argument("--bootstrap-seed", type=int, default=20266)
    p.add_argument("--complexity-root", default=None)
    return p.parse_args()


def bootstrap_seed_ci(values, n_samples, rng):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan")
    if len(values) == 1:
        return float(values[0]), float(values[0])
    idx = rng.integers(0, len(values), size=(n_samples, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def hierarchical_ci(per_seed_diffs, n_samples, rng):
    seeds = sorted(per_seed_diffs)
    if not seeds:
        return float("nan"), float("nan")
    draws = []
    for _ in range(n_samples):
        sampled_seeds = rng.choice(seeds, size=len(seeds), replace=True)
        seed_means = []
        for seed in sampled_seeds:
            vector = np.asarray(per_seed_diffs[int(seed)], dtype=float)
            idx = rng.integers(0, len(vector), size=len(vector))
            seed_means.append(float(np.mean(vector[idx])))
        draws.append(float(np.mean(seed_means)))
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def read_eval_records(root):
    records = []
    for path in glob.glob(os.path.join(root, "**", "evaluation.json"), recursive=True):
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        for snr, row in data.items():
            if row.get("method") not in METHODS:
                continue
            item = dict(row)
            item["snr_db"] = float(snr)
            item["evaluation_dir"] = os.path.dirname(path)
            records.append(item)
    return records


def read_prediction_vectors(records, metric):
    out = {}
    for row in records:
        path = os.path.join(
            row["evaluation_dir"], f"predictions_snr_{row['snr_db']:g}.csv"
        )
        if not os.path.isfile(path):
            continue
        values = {}
        with open(path, "r", encoding="utf-8") as handle:
            for pred in csv.DictReader(handle):
                values[int(pred["sample_index"])] = float(pred[metric])
        out[(row["method"], int(row["seed"]), row["snr_db"])] = values
    return out


def read_training_status(root):
    rows = []
    for path in glob.glob(
        os.path.join(root, "**", "training_status.json"), recursive=True
    ):
        with open(path, "r", encoding="utf-8") as handle:
            row = json.load(handle)
        if row.get("method") in METHODS:
            rows.append(row | {"status_path": path})
    return rows


def write_csv(path, rows):
    if not rows:
        return
    fields = sorted({key for row in rows for key in row})
    preferred = [
        key
        for key in ["method", "comparison", "snr_db", "metric", "seed"]
        if key in fields
    ]
    fields = preferred + [key for key in fields if key not in preferred]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.bootstrap_seed)
    records = read_eval_records(args.input_root)
    if not records:
        raise RuntimeError("No final evaluation.json records found")
    by_key = {
        (r["method"], int(r["seed"]), float(r["snr_db"])): r for r in records
    }

    summary_rows = []
    grouped = defaultdict(list)
    for row in records:
        grouped[(row["method"], row["snr_db"])].append(row)
    diagnostics = [
        "correction_activation_rate",
        "confidence_reference_activation_rate",
        "rate_match_mean_absolute_count_error",
        "rate_match_max_absolute_count_error",
        "correction_success_rate_all_tokens",
        "correction_harm_rate_all_tokens",
        "net_correction_rate_all_tokens",
        "pre_correction_confidence_ece",
        "mean_tx_power",
    ]
    for (method, snr), group in sorted(grouped.items()):
        summary = {
            "method": method,
            "channel": "Rayleigh",
            "snr_db": snr,
            "n_seeds": len(group),
        }
        for metric in METRICS + diagnostics:
            values = [
                float(item[metric])
                for item in group
                if metric in item and np.isfinite(float(item[metric]))
            ]
            if values:
                low, high = bootstrap_seed_ci(values, args.bootstrap_samples, rng)
                summary[f"{metric}_mean"] = float(np.mean(values))
                summary[f"{metric}_std"] = (
                    float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                )
                summary[f"{metric}_ci_low"] = low
                summary[f"{metric}_ci_high"] = high
        summary_rows.append(summary)

    prediction_cache = {
        metric: read_prediction_vectors(records, metric) for metric in METRICS
    }
    comparison_rows = []
    snrs = sorted({float(r["snr_db"]) for r in records})
    for method_a, method_b, name in COMPARISONS:
        for snr in snrs:
            seeds = sorted(
                {
                    int(r["seed"])
                    for r in records
                    if float(r["snr_db"]) == snr
                }
            )
            for metric in METRICS:
                seed_diffs, per_seed_sample_diffs = [], {}
                for seed in seeds:
                    a = by_key.get((method_a, seed, snr))
                    b = by_key.get((method_b, seed, snr))
                    if not a or not b:
                        continue
                    seed_diffs.append(float(a[metric]) - float(b[metric]))
                    va = prediction_cache[metric].get((method_a, seed, snr), {})
                    vb = prediction_cache[metric].get((method_b, seed, snr), {})
                    common = sorted(set(va) & set(vb))
                    if common:
                        per_seed_sample_diffs[seed] = [
                            va[index] - vb[index] for index in common
                        ]
                if not seed_diffs:
                    continue
                seed_low, seed_high = bootstrap_seed_ci(
                    seed_diffs, args.bootstrap_samples, rng
                )
                cluster_low, cluster_high = hierarchical_ci(
                    per_seed_sample_diffs, args.bootstrap_samples, rng
                )
                comparison_rows.append(
                    {
                        "comparison": name,
                        "method_a": method_a,
                        "method_b": method_b,
                        "snr_db": snr,
                        "metric": metric,
                        "n_paired_seeds": len(seed_diffs),
                        "mean_difference": float(np.mean(seed_diffs)),
                        "seed_bootstrap_ci_low": seed_low,
                        "seed_bootstrap_ci_high": seed_high,
                        "cluster_bootstrap_ci_low": cluster_low,
                        "cluster_bootstrap_ci_high": cluster_high,
                        "supports_positive_gain": bool(
                            seed_low > 0.0 and cluster_low > 0.0
                        ),
                    }
                )

    complexity = {}
    complexity_root = args.complexity_root or args.input_root
    for path in glob.glob(
        os.path.join(complexity_root, "**", "complexity.json"), recursive=True
    ):
        with open(path, "r", encoding="utf-8") as handle:
            row = json.load(handle)
        if row.get("method") in METHODS:
            complexity[row["method"]] = row

    training_rows = read_training_status(args.input_root)
    final_training = [
        row
        for row in training_rows
        if row.get("method") in {
            PROPOSED,
            "always_on_control",
            "rate_matched_random_control",
        }
    ]
    expected_runs = 3 * 5
    all_training_present = len(final_training) == expected_runs
    all_training_converged = bool(
        all_training_present and all(bool(row.get("converged", False)) for row in final_training)
    )

    comp_lookup = {
        (r["comparison"], r["snr_db"], r["metric"]): r
        for r in comparison_rows
    }
    summary_lookup = {(r["method"], r["snr_db"]): r for r in summary_rows}

    metric_gate_rows = []
    claim_rows = []
    for snr in snrs:
        proposed_summary = summary_lookup.get((PROPOSED, snr), {})
        random_summary = summary_lookup.get(("rate_matched_random_control", snr), {})
        activation = float(
            proposed_summary.get("correction_activation_rate_mean", float("nan"))
        )
        net = float(
            proposed_summary.get("net_correction_rate_all_tokens_mean", float("nan"))
        )
        random_rate_error = float(
            random_summary.get(
                "rate_match_max_absolute_count_error_mean", float("nan")
            )
        )
        random_activation = float(
            random_summary.get("correction_activation_rate_mean", float("nan"))
        )
        rate_match_activation_gap = abs(random_activation - activation)
        gate_nontrivial = bool(np.isfinite(activation) and 0.05 <= activation <= 0.95)
        net_positive = bool(np.isfinite(net) and net > 0.0)
        rate_match_valid = bool(
            np.isfinite(random_rate_error)
            and random_rate_error <= 1e-8
            and np.isfinite(rate_match_activation_gap)
            and rate_match_activation_gap <= 1e-8
        )
        complexity_reported = "baseline" in complexity and PROPOSED in complexity

        by_metric = {}
        for metric in METRICS:
            versus = {}
            for comparison in [
                "proposed-minus-baseline",
                "proposed-minus-always-on",
                "proposed-minus-rate-matched-random",
            ]:
                row = comp_lookup.get((comparison, snr, metric), {})
                versus[comparison] = bool(row.get("supports_positive_gain", False))
            by_metric[metric] = versus
            metric_gate_rows.append(
                {
                    "snr_db": snr,
                    "metric": metric,
                    "gain_vs_baseline": versus["proposed-minus-baseline"],
                    "gain_vs_always_on_capacity_control": versus[
                        "proposed-minus-always-on"
                    ],
                    "gain_vs_rate_matched_random_control": versus[
                        "proposed-minus-rate-matched-random"
                    ],
                    "confidence_targeting_metric_gate": bool(
                        versus["proposed-minus-baseline"]
                        and versus["proposed-minus-always-on"]
                        and versus["proposed-minus-rate-matched-random"]
                    ),
                }
            )

        exact = by_metric["exact_match"]
        all_vs_baseline = all(
            by_metric[m]["proposed-minus-baseline"] for m in METRICS
        )
        all_vs_always = all(
            by_metric[m]["proposed-minus-always-on"] for m in METRICS
        )
        all_vs_random = all(
            by_metric[m]["proposed-minus-rate-matched-random"] for m in METRICS
        )
        sentence_exact_recovery_claim = bool(
            exact["proposed-minus-baseline"]
            and gate_nontrivial
            and net_positive
            and complexity_reported
            and all_training_converged
        )
        confidence_targeting_exact_claim = bool(
            sentence_exact_recovery_claim
            and exact["proposed-minus-always-on"]
            and exact["proposed-minus-rate-matched-random"]
            and rate_match_valid
        )
        general_lexical_reconstruction_claim = bool(
            all_vs_baseline
            and gate_nontrivial
            and net_positive
            and complexity_reported
            and all_training_converged
        )
        strict_all_metric_claim = bool(
            general_lexical_reconstruction_claim
            and all_vs_always
            and all_vs_random
            and rate_match_valid
        )
        claim_rows.append(
            {
                "snr_db": snr,
                "exact_gain_vs_baseline": exact["proposed-minus-baseline"],
                "exact_gain_vs_always_on_capacity_control": exact[
                    "proposed-minus-always-on"
                ],
                "exact_gain_vs_rate_matched_random_control": exact[
                    "proposed-minus-rate-matched-random"
                ],
                "all_metrics_gain_vs_baseline": all_vs_baseline,
                "all_metrics_gain_vs_always_on_capacity_control": all_vs_always,
                "all_metrics_gain_vs_rate_matched_random_control": all_vs_random,
                "activation_rate": activation,
                "gate_nontrivial": gate_nontrivial,
                "net_correction_rate": net,
                "net_correction_positive": net_positive,
                "rate_match_max_absolute_count_error": random_rate_error,
                "rate_match_activation_gap_vs_proposed": rate_match_activation_gap,
                "rate_match_valid": rate_match_valid,
                "complexity_reported": complexity_reported,
                "training_runs_present": all_training_present,
                "training_converged_all_methods_and_seeds": all_training_converged,
                "sentence_exact_recovery_claim": sentence_exact_recovery_claim,
                "confidence_targeting_exact_claim": confidence_targeting_exact_claim,
                "general_lexical_reconstruction_claim": general_lexical_reconstruction_claim,
                "strict_confidence_targeting_all_metrics_claim": strict_all_metric_claim,
                "low_snr_tradeoff": bool(
                    exact["proposed-minus-baseline"] and not all_vs_baseline
                ),
            }
        )

    write_csv(os.path.join(args.out_dir, "multi_seed_summary.csv"), summary_rows)
    write_csv(
        os.path.join(args.out_dir, "paired_clustered_comparison.csv"),
        comparison_rows,
    )
    write_csv(os.path.join(args.out_dir, "claim_gate_by_metric.csv"), metric_gate_rows)
    write_csv(os.path.join(args.out_dir, "claim_gate.csv"), claim_rows)
    write_csv(os.path.join(args.out_dir, "convergence_summary.csv"), final_training)

    if complexity:
        write_csv(
            os.path.join(args.out_dir, "complexity_summary.csv"),
            list(complexity.values()),
        )
        if "baseline" in complexity and PROPOSED in complexity:
            base = complexity["baseline"]
            proposed = complexity[PROPOSED]
            tradeoff = {
                "proposed_method": PROPOSED,
                "additional_parameters": proposed["total_active_parameters"]
                - base["total_active_parameters"],
                "parameter_overhead_percent": proposed[
                    "parameter_overhead_percent"
                ],
                "additional_full_flops": proposed["full_forward_flops"]
                - base["full_forward_flops"],
                "flop_overhead_percent": 100.0
                * (
                    proposed["full_forward_flops"] - base["full_forward_flops"]
                )
                / max(base["full_forward_flops"], 1),
                "latency_overhead_ms_mean": proposed["full_latency_ms_mean"]
                - base["full_latency_ms_mean"],
                "latency_overhead_percent": 100.0
                * (
                    proposed["full_latency_ms_mean"]
                    - base["full_latency_ms_mean"]
                )
                / max(base["full_latency_ms_mean"], 1e-12),
                "latency_overhead_ms_p50": proposed["full_latency_ms_p50"]
                - base["full_latency_ms_p50"],
                "latency_overhead_ms_p95": proposed["full_latency_ms_p95"]
                - base["full_latency_ms_p95"],
                "corrector_only_latency_ms_mean": proposed[
                    "corrector_latency_ms_mean"
                ],
            }
            with open(
                os.path.join(args.out_dir, "complexity_tradeoff.json"),
                "w",
                encoding="utf-8",
            ) as handle:
                json.dump(tradeoff, handle, indent=2)

    manifest = {
        "n_records": len(records),
        "methods": sorted({r["method"] for r in records}),
        "n_training_status_records": len(final_training),
        "all_training_present": all_training_present,
        "all_training_converged": all_training_converged,
        "claim_policy": {
            "proposed": PROPOSED,
            "sentence_exact_recovery": "Exact Match gain versus baseline",
            "general_lexical_reconstruction": "Exact Match, Token Accuracy and BLEU-1 all gain versus baseline",
            "strict_confidence_targeting": "All three metrics gain versus baseline, always-on and exactly rate-matched random control",
        },
    }
    with open(
        os.path.join(args.out_dir, "aggregation_manifest.json"),
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(manifest, handle, indent=2)
    print(f"[DONE] {args.out_dir}")


if __name__ == "__main__":
    main()
