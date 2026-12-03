#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import zipfile

METHODS = [
    "confidence_gate_only",
    "always_on_control",
    "rate_matched_random_control",
]
SEEDS = [42, 43, 44, 45, 46]


def parse_args():
    p = argparse.ArgumentParser(description="Package final v6 checkpoints and evidence")
    p.add_argument("--input-root", required=True)
    p.add_argument("--out-zip", required=True)
    p.add_argument("--include-predictions", action="store_true")
    return p.parse_args()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def add_if_exists(zf, root, rel, manifest):
    path = os.path.join(root, rel)
    if not os.path.isfile(path):
        return False
    zf.write(path, arcname=rel)
    manifest.append({"path": rel, "size_bytes": os.path.getsize(path), "sha256": sha256(path)})
    return True


def main():
    args = parse_args()
    root = os.path.abspath(args.input_root)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_zip)) or ".", exist_ok=True)
    manifest = []
    missing = []
    with zipfile.ZipFile(args.out_zip, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
        for folder in ["aggregate", "protocol_selection", "complexity"]:
            base = os.path.join(root, folder)
            if not os.path.isdir(base):
                missing.append(folder + "/")
                continue
            for current, _, files in os.walk(base):
                for name in files:
                    rel = os.path.relpath(os.path.join(current, name), root)
                    add_if_exists(zf, root, rel, manifest)

        for seed in SEEDS:
            baseline = f"baseline_Rayleigh_seed{seed}/evaluation"
            for name in ["evaluation.json", "evaluation_config.json"]:
                if not add_if_exists(zf, root, f"{baseline}/{name}", manifest):
                    missing.append(f"{baseline}/{name}")
            if args.include_predictions:
                for snr in [0, 5, 10, 15, 20]:
                    rel = f"{baseline}/predictions_snr_{snr}.csv"
                    if not add_if_exists(zf, root, rel, manifest):
                        missing.append(rel)

            for method in METHODS:
                run = f"{method}_Rayleigh_seed{seed}"
                required = [
                    "best_corrector.pt",
                    "checkpoint_last.pt",
                    "run_config.json",
                    "training_status.json",
                    "train_history.csv",
                    "split_manifest.json",
                    "evaluation/evaluation.json",
                    "evaluation/evaluation_config.json",
                ]
                for name in required:
                    rel = f"{run}/{name}"
                    if not add_if_exists(zf, root, rel, manifest):
                        missing.append(rel)
                if args.include_predictions:
                    for snr in [0, 5, 10, 15, 20]:
                        rel = f"{run}/evaluation/predictions_snr_{snr}.csv"
                        if not add_if_exists(zf, root, rel, manifest):
                            missing.append(rel)

        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=["path", "size_bytes", "sha256"])
        writer.writeheader()
        writer.writerows(manifest)
        zf.writestr("final_file_manifest.csv", output.getvalue())
        zf.writestr(
            "package_status.json",
            json.dumps(
                {
                    "input_root": root,
                    "include_predictions": args.include_predictions,
                    "n_files": len(manifest),
                    "missing": missing,
                    "complete": len(missing) == 0,
                },
                indent=2,
            ),
        )
    if missing:
        print("[WARN] Package created with missing files:")
        for item in missing:
            print("  -", item)
    else:
        print("[PASS] Complete package:", args.out_zip)


if __name__ == "__main__":
    main()
