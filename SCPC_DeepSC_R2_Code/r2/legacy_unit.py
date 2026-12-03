#!/usr/bin/env python3
"""One training unit with the locked legacy trainer: train -> (calibrate) -> evaluate validation and test.

Methods (all trained by legacy scripts/reviewer_revision/train_revision.py, evaluated by
legacy evaluate_revision.py; hyper-parameters of the locked R1 protocol)
  scpc_full         A3  protection + corrector, causal context
  tx_only           A1  protection only (built-in legacy method)
  rx_only           A2  corrector only (built-in legacy method)
  no_context_full   A4  protection + corrector, context = 0 (built-in legacy method)
  baseline          A0/A5/A5b/A7  plain DeepSC; size via --num-layers/--d-model/--dff
  r2_deepsc_csi     A6  DeepSC + FiLM on the same 9-dim Tx/Rx descriptors as SCPC (R2 extension)
  r2_deepsc_at      B3  DeepSC + FGSM adversarial training of the source embedding (R2 extension)
  r2_deepsc_2pass   B3-0 control: the two passes per batch of B3 with eps = 0 (R2 extension)

Idempotent (R2_DONE.json). Exit 4 = R1 divergence rule flagged (outputs kept). --smoke = CP2 (1 epoch).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from r2.common import CODE_ROOT, SNRS, is_done, load_json, load_paths, mark_done, python_exe, read_csv, run, save_json, sha256, write_csv  # noqa: E402

FLAGS = {
    "scpc_full": (True, True, "causal"),
    "tx_only": (True, False, "causal"),
    "rx_only": (False, True, "causal"),
    "no_context_full": (True, True, "zero"),
    "baseline": (False, False, "zero"),
    "r2_deepsc_csi": (False, False, "causal"),
    "r2_deepsc_at": (False, False, "zero"),
    "r2_deepsc_2pass": (False, False, "zero"),
}


def legacy(cfg, script, args, log, overrides=None, report=None):
    cmd = [python_exe(), os.path.join(CODE_ROOT, "r2", "run_legacy.py"), "--legacy-root", cfg["legacy_root"],
           "--script", script, "--overrides", json.dumps(overrides or {})]
    if report:
        cmd += ["--report", report]
    return run(cmd + ["--"] + [str(x) for x in args], log)


def active_parameters(state_dict: dict, method: str) -> dict:
    prot, corr, ctx = FLAGS[method]
    groups: dict[str, int] = {}
    for k, v in state_dict.items():
        if "pos_encoding" in k:
            continue
        g = ".".join(k.split(".")[:2]) if k.startswith("context_encoder.") else k.split(".")[0]
        groups[g] = groups.get(g, 0) + v.numel()
    active = groups.get("base", 0)
    active += groups.get("r2_tx_film", 0) + groups.get("r2_rx_film", 0)
    if prot:
        active += groups.get("semantic_protection", 0) + (groups.get("context_encoder.tx_encoder", 0) if ctx == "causal" else 0)
    if corr:
        active += groups.get("semantic_corrector", 0) + (groups.get("context_encoder.rx_encoder", 0) if ctx == "causal" else 0)
    return {"groups": groups, "active": active, "stored": sum(groups.values())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", default=None)
    ap.add_argument("--method", choices=list(FLAGS), required=True)
    ap.add_argument("--label", default=None)
    ap.add_argument("--channel", choices=["Rayleigh", "AWGN"], default="Rayleigh")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--num-layers", type=int, default=4)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--dff", type=int, default=512)
    ap.add_argument("--num-heads", type=int, default=8)
    ap.add_argument("--at-eps", type=float, default=0.0)
    ap.add_argument("--snr-list", nargs="+", default=[str(s) for s in SNRS])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = load_paths(a.paths)
    out = os.path.abspath(a.out_dir)
    if is_done(out) and not a.smoke:
        print("already done", out)
        return 0
    os.makedirs(out, exist_ok=True)
    log = os.path.join(out, "unit.log")
    train_dir = os.path.join(out, "train")
    epochs = 1 if a.smoke else a.epochs
    film = a.method == "r2_deepsc_csi"
    if a.method == "r2_deepsc_at" and a.at_eps <= 0:
        raise SystemExit("r2_deepsc_at needs --at-eps > 0")
    ov_train = {"r2_methods": a.method.startswith("r2_"), "film": film, "at_eps": a.at_eps,
                "two_pass": a.method == "r2_deepsc_2pass"}
    ov_eval = {"film": film}

    hist = os.path.join(train_dir, "train_history.csv")
    if len(read_csv(hist)) < epochs:
        targs = ["--data-root", cfg["data_root"], "--out-dir", train_dir, "--method", a.method, "--channel", a.channel,
                 "--seed", a.seed, "--epochs", epochs, "--batch-size", 128, "--alpha", 0.4, "--lambda-protection", 0.0,
                 "--scale-min", 0.5, "--confidence-threshold", 0.6, "--num-layers", a.num_layers, "--d-model", a.d_model,
                 "--dff", a.dff, "--num-heads", a.num_heads, "--resume"]
        rc = legacy(cfg, "scripts/reviewer_revision/train_revision.py", targs, log, ov_train, os.path.join(out, "r2_report_train.json"))
        if rc != 0:
            raise SystemExit(f"training failed rc={rc}; see {log}")

    import torch
    ckpt = os.path.join(train_dir, "best_model.pt")
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    par = active_parameters(payload["state_dict"], a.method)
    stored_flags = (load_json(os.path.join(train_dir, "run_config.json"), {}) or {}).get("method_config", {})
    want = dict(zip(("use_protection", "use_corrector", "context_mode"), FLAGS[a.method]))
    check = {"method": a.method, "stored_method_config": stored_flags, "flags_match": stored_flags == want,
             "film_params": par["groups"].get("r2_tx_film", 0) + par["groups"].get("r2_rx_film", 0),
             "parameters": par, "r2_report": load_json(os.path.join(out, "r2_report_train.json"))}
    if film and check["film_params"] == 0:
        check["flags_match"] = False
    if a.method in ("r2_deepsc_at", "r2_deepsc_2pass"):
        key = "adversarial_steps" if a.method == "r2_deepsc_at" else "two_pass_steps"
        check[key] = (check["r2_report"] or {}).get("counters", {}).get(key, 0)
        check["flags_match"] = check["flags_match"] and check[key] > 0
    save_json(os.path.join(out, "cp2_method_check.json"), check)
    if not check["flags_match"]:
        raise SystemExit(f"CP2 FAIL for {a.method}: {json.dumps({k: check[k] for k in ('stored_method_config', 'film_params')})}")
    if a.smoke:
        print(json.dumps({k: check[k] for k in ("method", "stored_method_config", "flags_match", "film_params")} |
                         {"active_parameters": par["active"]}, indent=1))
        return 0

    calib = os.path.join(train_dir, "calibration.json")
    if FLAGS[a.method][1] and not os.path.isfile(calib):
        if legacy(cfg, "scripts/reviewer_revision/calibrate_confidence.py",
                  ["--data-root", cfg["data_root"], "--checkpoint", ckpt, "--out-file", calib, "--batch-size", 128], log) != 0:
            raise SystemExit("calibration failed")
    evals = {}
    for split in ("validation", "test"):
        ed = os.path.join(out, f"{split}_eval")
        if not os.path.isfile(os.path.join(ed, "evaluation.json")):
            args = ["--data-root", cfg["data_root"], "--checkpoint", ckpt, "--out-dir", ed, "--split", split, "--batch-size", 128,
                    "--evaluation-seed", 20260, "--no-semantic-metrics", "--snr-list"] + list(a.snr_list)
            if FLAGS[a.method][1]:
                args += ["--calibration-file", calib]
            if legacy(cfg, "scripts/reviewer_revision/evaluate_revision.py", args, log, ov_eval) != 0:
                raise SystemExit("evaluation failed")
        evals[split] = load_json(os.path.join(ed, "evaluation.json"))

    label = a.label or a.method
    common = {"method": label, "legacy_method": a.method, "seed": a.seed, "channel": a.channel,
              "active_parameters": par["active"], "checkpoint_sha256": sha256(ckpt)}
    for split, fname in (("test", "evaluation.csv"), ("validation", "validation_evaluation.csv")):
        rows = []
        for snr in a.snr_list:
            r = next(v for k, v in evals[split].items() if float(k) == float(snr))
            rows.append({**common, "split": split, "snr_db": int(float(snr)), **{k: r.get(k, "") for k in (
                "exact_match", "token_accuracy", "bleu1", "correction_activation_rate", "decode_correction_activation_rate",
                "std_protection_scale", "data_channel_uses", "pilot_channel_uses", "feedback_bits_total")}})
        write_csv(os.path.join(out, fname), rows)

    h = read_csv(hist)
    v = [float(r["validation_total"]) for r in h]
    vb = [float(r["train_base"]) for r in h]
    bi = min(range(len(v)), key=v.__getitem__)
    dv, dt = v[-1] > 1.10 * v[bi], vb[-1] > 1.10 * min(vb)
    status = {"method": a.method, "seed": a.seed, "channel": a.channel, "last_epoch": len(h), "best_epoch": bi + 1,
              "diverged_validation_clause": dv, "diverged_train_clause": dt,
              "status": "DIVERGED" if (dv or dt) else "PASS",
              "note": "both clauses of the R1 rule reported; the train clause alone flagged AWGN seeds 43-45 in R1"}
    save_json(os.path.join(out, "training_status.json"), status)
    mark_done(out, {"status": status["status"]})
    return 4 if status["status"] == "DIVERGED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
