#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import sys


def as_bool(value):
    return str(value).strip().lower() in {"true", "1", "yes"}


def main():
    p = argparse.ArgumentParser(description="Check v6 completion and claim gates")
    p.add_argument("--aggregate-dir", required=True)
    args = p.parse_args()
    claim_path = os.path.join(args.aggregate_dir, "claim_gate.csv")
    manifest_path = os.path.join(args.aggregate_dir, "aggregation_manifest.json")
    if not os.path.isfile(claim_path) or not os.path.isfile(manifest_path):
        print("[FAIL] Missing aggregate gate files")
        return 2
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    with open(claim_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    completion = bool(manifest.get("all_training_present")) and bool(
        manifest.get("all_training_converged")
    )
    rate_valid = all(as_bool(row["rate_match_valid"]) for row in rows)
    complexity = all(as_bool(row["complexity_reported"]) for row in rows)

    print("\nSNR | Exact recovery | Exact targeting | All-metric | Strict all-metric | Trade-off")
    print("----|----------------|-----------------|------------|-------------------|----------")
    for row in rows:
        print(
            f"{float(row['snr_db']):>3g} | "
            f"{row['sentence_exact_recovery_claim']:^14} | "
            f"{row['confidence_targeting_exact_claim']:^15} | "
            f"{row['general_lexical_reconstruction_claim']:^10} | "
            f"{row['strict_confidence_targeting_all_metrics_claim']:^17} | "
            f"{row['low_snr_tradeoff']}"
        )
    print(f"\nTraining complete/converged: {completion}")
    print(f"Rate matching exact:          {rate_valid}")
    print(f"Complexity reported:          {complexity}")
    if completion and rate_valid and complexity:
        print("[PASS] Final evidence package is structurally complete.")
        return 0
    print("[FAIL] Do not lock the manuscript; inspect convergence_summary.csv and claim_gate.csv.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
