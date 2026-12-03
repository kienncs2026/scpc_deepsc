#!/usr/bin/env python3
"""Locate the R1 checkpoints that R2 reuses and write them into paths.json.

Families
  scpc        full SCPC, alpha 0.4 / lambda_prot 0 (stage A seed 42 Rayleigh + stage B)
  pm16        DeepSC 16.84M (L4, d192, dff640)
  pm13        DeepSC 13.47M (L4, d160, dff512), phase-1 E2 v2 (capacity curve 10.58 / 13.47 / 16.84 M)
  baseline    original DeepSC 10.58M, identified by the SHA-256 list of input_lock.json

Run:  python r2/discover_checkpoints.py [--paths r2/paths.json]
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from r2.common import load_json, load_paths, save_json, sha256  # noqa: E402


def entry(ckpt: str) -> dict:
    train_dir = os.path.dirname(ckpt)
    calib = os.path.join(train_dir, "calibration.json")
    return {"checkpoint": os.path.abspath(ckpt), "calibration": os.path.abspath(calib) if os.path.isfile(calib) else None,
            "sha256": sha256(ckpt)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", default=None)
    a = ap.parse_args()
    cfg = load_paths(a.paths)
    found = {"scpc": {}, "pm16": {}, "pm13": {}, "baseline": {}}

    roots = [cfg.get("r1_runs_root")] + list(cfg.get("extra_search_roots", []))
    for r1 in [r for r in roots if r and os.path.isdir(r)]:
        for root, _, files in os.walk(r1):
            if "best_model.pt" not in files:
                continue
            ck = os.path.join(root, "best_model.pt")
            run_dir = os.path.dirname(root) if os.path.basename(root) == "train" else root
            rc = load_json(os.path.join(run_dir, "run_config.json"), {}) or {}
            args = rc.get("adapter_args") or rc.get("args") or {}
            legacy = rc.get("legacy_run_config") or (rc if "model_config" in rc else {})
            if not legacy:  # no run_config next to the checkpoint: read the checkpoint itself
                import torch
                pay = torch.load(ck, map_location="cpu", weights_only=False)
                legacy = {k: pay.get(k) for k in ("method", "model_config", "channel_config", "training_config")}
            method = (legacy.get("method") or rc.get("method") or "")
            ch = args.get("channel") or legacy.get("channel_config", {}).get("channel") or "Rayleigh"
            seed = str(args.get("seed") or legacy.get("training_config", {}).get("seed") or "")
            if method == "scpc_full":
                tc = legacy.get("training_config", {})
                mc = legacy.get("model_config", {})
                if abs(float(mc.get("alpha", -1)) - 0.4) < 1e-9 and abs(float(tc.get("lambda_protection", -1))) < 1e-12:
                    found["scpc"].setdefault(ch, {})[seed] = entry(ck)
            elif method == "baseline" and int(legacy.get("model_config", {}).get("d_model", 0)) == 192:
                found["pm16"].setdefault(ch, {})[seed] = entry(ck)
            elif method == "baseline" and int(legacy.get("model_config", {}).get("d_model", 0)) == 160:
                found["pm13"].setdefault(ch, {})[seed] = entry(ck)

    lock = load_json(cfg.get("input_lock", ""), {}) or {}
    want = {v: k for k, v in (lock.get("baseline_checkpoints_sha256") or {}).items()}
    broot = cfg.get("baseline_root")
    if want and broot and os.path.isdir(broot):
        for root, _, files in os.walk(broot):
            for fn in files:
                if fn.endswith(".pt"):
                    p = os.path.join(root, fn)
                    h = sha256(p)
                    if h in want:
                        _, ch, s = want[h].split("_")  # baseline_<channel>_seed<k>
                        found["baseline"].setdefault(ch, {})[s.replace("seed", "")] = {"checkpoint": os.path.abspath(p), "calibration": None, "sha256": h}

    cfg_out = {k: v for k, v in cfg.items() if not k.startswith("_")}
    cfg_out["checkpoints"] = found
    save_json(cfg["_path"], cfg_out)
    for fam, d in found.items():
        print(fam, {ch: sorted(v) for ch, v in d.items()})
    exp = {"scpc": {"Rayleigh": 5, "AWGN": 5}, "pm16": {"Rayleigh": 5}, "baseline": {"Rayleigh": 5, "AWGN": 5}}
    missing = [f"{f}/{c}" for f, d in exp.items() for c, n in d.items() if len(found[f].get(c, {})) < n]
    print("CP0-b", "PASS" if not missing else f"FAIL missing {missing}")
    raise SystemExit(0 if not missing else 2)


if __name__ == "__main__":
    main()
