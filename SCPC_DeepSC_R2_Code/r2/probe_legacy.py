#!/usr/bin/env python3
"""CP0: verify the locked legacy full-SCPC code and the interfaces R2 extends.

Checks: SHA-256 manifest (16 files), METHODS table of the trainer, evaluator options,
class and attribute names used by r2/legacy_patch.py, and one SCPC checkpoint.
Output: <out_root>/cp0/probe.json.   Run: python r2/probe_legacy.py [--paths r2/paths.json]
"""
from __future__ import annotations

import argparse
import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from r2.common import load_json, load_paths, save_json, sha256  # noqa: E402

DEFAULT_SUMS = os.path.join(HERE, "legacy_full_scpc_SHA256SUMS.txt")


def options(path):
    tree = ast.parse(open(path, encoding="utf-8").read())
    return sorted({a.value for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"
                   for a in n.args if isinstance(a, ast.Constant) and isinstance(a.value, str)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", default=None)
    a = ap.parse_args()
    cfg = load_paths(a.paths)
    L = os.path.abspath(cfg["legacy_root"])
    items = {}
    sums = cfg.get("legacy_sha256sums") or DEFAULT_SUMS
    bad, n = [], 0
    for line in open(sums, encoding="utf-8"):
        if line.strip():
            h, rel = line.split(maxsplit=1)
            rel = rel.strip().lstrip("*")
            n += 1
            p = os.path.join(L, rel)
            if not os.path.isfile(p) or sha256(p) != h:
                bad.append(rel)
    items["sha256_manifest"] = {"pass": not bad and n == 16, "checked": n, "mismatch": bad}

    ev = options(os.path.join(L, "scripts/reviewer_revision/evaluate_revision.py"))
    need = ["--checkpoint", "--split", "--snr-list", "--calibration-file", "--evaluation-seed", "--semantic-metrics"]
    items["evaluator_options"] = {"pass": all(o in ev for o in need), "options": ev}

    sys.path[:] = [L] + [p for p in sys.path if os.path.abspath(p or ".") != L]
    for name in list(sys.modules):
        if name.split(".")[0] in ("reviewer_revision", "models", "scripts"):
            del sys.modules[name]
    import importlib.util
    import torch
    import reviewer_revision.model as rm
    import reviewer_revision.physical_channel as pc
    import reviewer_revision.pipeline as pl
    import reviewer_revision.semantic_corrector as sc
    import reviewer_revision.semantic_protection as sp
    spec = importlib.util.spec_from_file_location("legacy_train", os.path.join(L, "scripts/reviewer_revision/train_revision.py"))
    tr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tr)
    items["trainer_methods"] = {"pass": {"baseline", "tx_only", "rx_only", "no_context_full", "scpc_full"} <= set(tr.METHODS),
                                "methods": tr.METHODS}
    items["interfaces"] = {"pass": all([
        hasattr(rm, "ReviewerRevisionDeepSC"), hasattr(pc, "normalize_complex_power"),
        hasattr(pc.PilotAidedBlockFadingChannel, "sample_state"), hasattr(pc.PilotAidedBlockFadingChannel, "transmit"),
        hasattr(pl, "teacher_forcing_forward"), hasattr(pl, "LossOutput"),
        hasattr(sp, "CausalTokenProtection"), hasattr(sc, "CalibratedReliabilityCorrector")])}

    ck = (cfg.get("checkpoints", {}).get("scpc", {}).get("Rayleigh", {}) or {}).get("42")
    if ck and os.path.isfile(ck.get("checkpoint", "")):
        pay = torch.load(ck["checkpoint"], map_location="cpu", weights_only=False)
        pref = sorted({k.split(".")[0] for k in pay["state_dict"]})
        mc = pay["model_config"]
        items["scpc_checkpoint"] = {
            "pass": pay.get("method") == "scpc_full" and abs(mc["alpha"] - 0.4) < 1e-9 and abs(mc["confidence_threshold"] - 0.6) < 1e-9
            and {"semantic_corrector", "semantic_protection", "context_encoder", "base"} <= set(pref),
            "method": pay.get("method"), "state_prefixes": pref, "model_config": mc,
            "training_config": pay.get("training_config"), "calibration": load_json(ck.get("calibration") or "")}
    else:
        items["scpc_checkpoint"] = {"pass": False, "note": "checkpoints.scpc.Rayleigh.42 missing: run discover_checkpoints.py"}
    out = {"legacy_root": L, "items": items, "CP0": "PASS" if all(v["pass"] for v in items.values()) else "FAIL"}
    path = os.path.join(cfg["out_root"], "cp0", "probe.json")
    save_json(path, out)
    print(f"CP0 {out['CP0']} -> {path}")
    for k, v in items.items():
        print(f"  {k:20s} {v['pass']}")
    raise SystemExit(0 if out["CP0"] == "PASS" else 2)


if __name__ == "__main__":
    main()
