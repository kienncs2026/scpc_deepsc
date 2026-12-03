#!/usr/bin/env python3
"""Reproduce the R1 checkpoints and R1 result tables from scratch with the locked legacy code.

Every model is trained by legacy scripts/reviewer_revision/train_revision.py, calibrated by calibrate_confidence.py
(models with a corrector) and evaluated by evaluate_revision.py (evaluation seed 20260, batch 128), i.e. the same
scripts and hyper-parameters recorded in the R1 checkpoints / run_config.json files.

Stages (idempotent; rerun the same command after any interruption)
  baseline  DeepSC 10.58M (L4 d128 dff512), Rayleigh + AWGN, seeds 42-46      -> reviewer_revision_final/
  e2        parameter-matched DeepSC, Rayleigh, seeds 42-46:
              13.47M (L4 d160 dff512)                                          -> e2_param_matched_v2/
              16.84M (L4 d192 dff640)                                          -> r1_finish/e2_param_matched_16p75M/
  e3a       full SCPC sweep, seed 42, Rayleigh: alpha {0.1..0.5} x lambda_prot {0, 0.005, 0.01, 0.02, 0.05}
                                                                               -> r1_finish/e3_full_scpc/
  e3b       chosen full SCPC (default alpha 0.4, lambda_prot 0): Rayleigh seeds 43-46, AWGN seeds 42-46
                                                                               -> r1_finish/e3_stageB/
  lock      input_lock.json (data / vocabulary / baseline-checkpoint SHA-256, split, legacy code SHA)
  summary   R1 tables (family EM, E3 sweep, paired SCPC - DeepSC) and r1_reference.json for R2 CP1;
            --write-r2-paths updates an R2 paths.json so the R2 pipeline runs on these checkpoints
  all       baseline -> e2 -> e3a -> e3b -> lock -> summary

Recorded R1 hyper-parameters: batch 128, 80 epochs, lr 1e-4, weight decay 5e-4, lambda_correction 0.5,
lambda_gate 0.01, scale_min 0.5, confidence threshold 0.6, 8 pilots, 4 feedback bits, split seed 2026.
DeepSC families were trained with alpha 0.2 / lambda_prot 0.01 (unused by plain DeepSC, kept for fidelity).

  python r1_repro/run_r1.py --paths r2/paths.json --out-root /path/r1_repro_runs --stage all
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics as st
import sys

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
from r2.common import SNRS, is_done, load_json, load_paths, mark_done, python_exe, read_csv, run, save_json, sha256, write_csv  # noqa: E402

SEEDS = [42, 43, 44, 45, 46]
ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.5]
LAMS = [0.0, 0.005, 0.01, 0.02, 0.05]
DEEPSC_HP = {"alpha": 0.2, "lp": 0.01}
FAMILIES = {  # name: (num_layers, d_model, dff)
    "deepsc_10.58M": (4, 128, 512), "deepsc_13.47M": (4, 160, 512), "deepsc_16.84M": (4, 192, 640), "scpc": (4, 128, 512)}


def spec(family, method, channel, seed, run_dir, alpha, lp, group):
    L, d, f = FAMILIES[family]
    return {"family": family, "method": method, "channel": channel, "seed": seed, "dir": run_dir, "alpha": alpha,
            "lp": lp, "L": L, "d": d, "dff": f, "group": group}


def jobs_for(stage, R, a):
    J = []
    if stage == "baseline":
        for ch in a.channels:
            for s in a.seeds:
                J.append(spec("deepsc_10.58M", "baseline", ch, s, os.path.join(R, "reviewer_revision_final", f"baseline_{ch}_seed{s}"),
                              DEEPSC_HP["alpha"], DEEPSC_HP["lp"], "A0"))
    elif stage == "e2":
        for s in a.seeds:
            J.append(spec("deepsc_13.47M", "baseline", "Rayleigh", s,
                          os.path.join(R, "e2_param_matched_v2", f"deepsc_pm_L4_d160_dff512_h8_Rayleigh_seed{s}"),
                          DEEPSC_HP["alpha"], DEEPSC_HP["lp"], "A5b"))
            J.append(spec("deepsc_16.84M", "baseline", "Rayleigh", s,
                          os.path.join(R, "r1_finish", "e2_param_matched_16p75M", f"deepsc_pm_L4_d192_dff640_h8_Rayleigh_seed{s}"),
                          DEEPSC_HP["alpha"], DEEPSC_HP["lp"], "A5"))
    elif stage == "e3a":
        for al in a.alphas:
            for lp in a.lams:
                J.append(spec("scpc", "scpc_full", "Rayleigh", 42, os.path.join(R, "r1_finish", "e3_full_scpc", f"a{al:g}_lp{lp:g}_seed42"),
                              al, lp, "E3A"))
    elif stage == "e3b":
        for ch in a.channels:
            for s in a.seeds:
                if ch == "Rayleigh" and s == 42:
                    continue  # stage A already trained this point
                J.append(spec("scpc", "scpc_full", ch, s,
                              os.path.join(R, "r1_finish", "e3_stageB", f"a{a.e3b_alpha:g}_lp{a.e3b_lp:g}_{ch}_seed{s}"),
                              a.e3b_alpha, a.e3b_lp, "A3"))
    return J


def legacy(cfg, script, args, log):
    return run([python_exe(), os.path.join(CODE, "r2", "run_legacy.py"), "--legacy-root", cfg["legacy_root"], "--script", script,
                "--overrides", "{}", "--"] + [str(x) for x in args], log)


def train_unit(cfg, j, epochs):
    out = j["dir"]
    if is_done(out):
        return 0
    os.makedirs(out, exist_ok=True)
    log, train = os.path.join(out, "unit.log"), os.path.join(out, "train")
    if len(read_csv(os.path.join(train, "train_history.csv"))) < epochs:
        targs = ["--data-root", cfg["data_root"], "--out-dir", train, "--method", j["method"], "--channel", j["channel"],
                 "--seed", j["seed"], "--epochs", epochs, "--batch-size", 128, "--alpha", j["alpha"],
                 "--lambda-protection", j["lp"], "--scale-min", 0.5, "--confidence-threshold", 0.6,
                 "--num-layers", j["L"], "--d-model", j["d"], "--dff", j["dff"], "--num-heads", 8, "--resume"]
        if legacy(cfg, "scripts/reviewer_revision/train_revision.py", targs, log) != 0:
            print(f"  training failed, see {log}")
            return 1
    ckpt = os.path.join(train, "best_model.pt")
    corr = j["method"] == "scpc_full"
    calib = os.path.join(train, "calibration.json")
    if corr and not os.path.isfile(calib):
        if legacy(cfg, "scripts/reviewer_revision/calibrate_confidence.py",
                  ["--data-root", cfg["data_root"], "--checkpoint", ckpt, "--out-file", calib, "--batch-size", 128], log) != 0:
            return 1
    for split in ("validation", "test"):
        ed = os.path.join(out, f"{split}_eval")
        if not os.path.isfile(os.path.join(ed, "evaluation.json")):
            args = ["--data-root", cfg["data_root"], "--checkpoint", ckpt, "--out-dir", ed, "--split", split, "--batch-size", 128,
                    "--evaluation-seed", 20260, "--no-semantic-metrics", "--snr-list"] + SNRS
            if corr:
                args += ["--calibration-file", calib]
            if legacy(cfg, "scripts/reviewer_revision/evaluate_revision.py", args, log) != 0:
                return 1
    # run_config.json next to train/ in the R1 adapter layout (read by r2/discover_checkpoints.py)
    save_json(os.path.join(out, "run_config.json"), {
        "args": {"channel": j["channel"], "seed": j["seed"], "alpha": j["alpha"], "lambda_protection": j["lp"], "scale_min": 0.5,
                 "num_layers": j["L"], "d_model": j["d"], "dff": j["dff"], "num_heads": 8, "epochs": epochs},
        "legacy_run_config": load_json(os.path.join(train, "run_config.json"), {}),
        "generator": "r1_repro/run_r1.py", "calibration_file": calib if corr else None})
    h = read_csv(os.path.join(train, "train_history.csv"))
    v = [float(r["validation_total"]) for r in h]
    tb = [float(r["train_base"]) for r in h]
    bi = min(range(len(v)), key=v.__getitem__)
    dv, dt = v[-1] > 1.10 * v[bi], tb[-1] > 1.10 * min(tb)
    status = {"family": j["family"], "method": j["method"], "channel": j["channel"], "seed": j["seed"], "alpha": j["alpha"],
              "lambda_protection": j["lp"], "last_epoch": len(h), "best_epoch": bi + 1, "diverged_validation_clause": dv,
              "diverged_train_clause": dt, "status": "DIVERGED" if (dv or dt) else "PASS"}
    save_json(os.path.join(out, "training_status.json"), status)
    mark_done(out, {"status": status["status"]})
    if os.environ.get("R2_SLIM", "weights").lower() not in ("0", "off", "keep", ""):
        from r2.run_suite import slim_unit
        slim_unit(out)
    return 4 if status["status"] == "DIVERGED" else 0


def ev(d):
    e = load_json(os.path.join(d, "evaluation.json"), {}) or {}
    return {int(float(k)): v for k, v in e.items()}


def stage_lock(cfg, R, a):
    data = os.path.join(cfg["data_root"], "europarl")
    base = {}
    for ch in ("Rayleigh", "AWGN"):
        for s in SEEDS:
            p = os.path.join(R, "reviewer_revision_final", f"baseline_{ch}_seed{s}", "train", "best_model.pt")
            if os.path.isfile(p):
                base[f"baseline_{ch}_seed{s}"] = sha256(p)
    split = None
    for ch in ("Rayleigh", "AWGN"):
        m = load_json(os.path.join(R, "reviewer_revision_final", f"baseline_{ch}_seed42", "train", "split_manifest.json"))
        if m:
            split = {"split_seed": m["split_seed"], "validation_fraction": 0.1, "n_train": m["n_train"],
                     "n_validation": m["n_validation"],
                     "split_id": hashlib.sha256(json.dumps([m["train_indices"], m["validation_indices"]]).encode()).hexdigest()}
            break
    sums = os.path.join(CODE, "r2", "legacy_full_scpc_SHA256SUMS.txt")
    lock = {"data": {f: sha256(os.path.join(data, f)) for f in ("train_data.pkl", "test_data.pkl")},
            "vocabulary_sha256": sha256(os.path.join(data, "vocab.json")), "data_split": split,
            "channel_protocol": {"snr_db": SNRS, "csi_mode": "estimated", "pilot_symbols": 8, "target_power": 1.0,
                                 "equalizer_eps": 1e-4, "fading": "block, one coefficient per sentence"},
            "baseline_checkpoints_sha256": base,
            "legacy_full_scpc_files": dict(reversed(l.split()) for l in open(sums, encoding="utf-8") if l.strip()),
            "generator": "r1_repro/run_r1.py"}
    for p in (os.path.join(R, "r1_finish", "cp0_input_lock", "input_lock.json"), os.path.join(R, "input_lock.json")):
        save_json(p, lock)
    print(f"input_lock: {len(base)} baseline checkpoints -> {os.path.join(R, 'input_lock.json')}")
    return 0 if len(base) == 10 else 2


def stage_summary(cfg, R, a):
    from r2.stats_r2 import paired_seed_summary, resolved
    S = os.path.join(R, "r1_summary")
    fams = {g: {} for g in ("A0", "A5b", "A5", "A3")}
    for stage in ("baseline", "e2", "e3b"):
        for j in jobs_for(stage, R, argparse.Namespace(**{**vars(a), "seeds": SEEDS, "channels": ["Rayleigh", "AWGN"]})):
            e = ev(os.path.join(j["dir"], "test_eval"))
            if e:
                fams[j["group"]].setdefault(j["channel"], {})[j["seed"]] = e
    e42 = ev(os.path.join(R, "r1_finish", "e3_full_scpc", f"a{a.e3b_alpha:g}_lp{a.e3b_lp:g}_seed42", "test_eval"))
    if e42:
        fams["A3"].setdefault("Rayleigh", {})[42] = e42
    rows = []
    for g, chs in fams.items():
        for ch, seeds in chs.items():
            for snr in SNRS:
                v = [e[snr]["exact_match"] for e in seeds.values() if snr in e]
                rows.append({"family": g, "channel": ch, "snr_db": snr, "n_seeds": len(v), "seeds": " ".join(map(str, sorted(seeds))),
                             "em_mean": st.mean(v) if v else "", "em_sd": st.stdev(v) if len(v) > 1 else ""})
    write_csv(os.path.join(S, "family_em.csv"), rows)
    paired = []
    for ch, x, y in (("Rayleigh", "A3", "A0"), ("AWGN", "A3", "A0"), ("Rayleigh", "A3", "A5"), ("Rayleigh", "A5", "A0"), ("Rayleigh", "A5b", "A0")):
        X, Y = fams[x].get(ch, {}), fams[y].get(ch, {})
        seeds = sorted(set(X) & set(Y))
        if len(seeds) < 2:
            continue
        for snr in SNRS:
            sm = paired_seed_summary([X[s][snr]["exact_match"] - Y[s][snr]["exact_match"] for s in seeds])
            paired.append({"channel": ch, "comparison": f"{x} - {y}", "snr_db": snr, "n_seeds": len(seeds), "mean_diff": sm["mean"],
                           "ci95_low": sm["ci95"][0], "ci95_high": sm["ci95"][1], "resolved": resolved(sm["ci95"])})
    write_csv(os.path.join(S, "paired_em.csv"), paired)
    sweep = []
    for al in ALPHAS:
        for lp in LAMS:
            d = os.path.join(R, "r1_finish", "e3_full_scpc", f"a{al:g}_lp{lp:g}_seed42")
            t, v = ev(os.path.join(d, "test_eval")), ev(os.path.join(d, "validation_eval"))
            if t:
                sweep.append({"alpha": al, "lambda_prot": lp, "val_em_mean5": st.mean(v[s]["exact_match"] for s in SNRS) if v else "",
                              **{f"test_em_{s}dB": t[s]["exact_match"] for s in SNRS},
                              "status": (load_json(os.path.join(d, "training_status.json"), {}) or {}).get("status")})
    write_csv(os.path.join(S, "e3_sweep_seed42.csv"), sweep)
    b42 = fams["A0"].get("Rayleigh", {}).get(42)
    ref = {"scpc_Rayleigh_seed42_test_em": {str(s): e42[s]["exact_match"] for s in SNRS} if e42 else {},
           "baseline_Rayleigh_seed42_test_em": {str(s): b42[s]["exact_match"] for s in SNRS} if b42 else {},
           "comment": f"reproduced R1: SCPC alpha {a.e3b_alpha:g} lambda_prot {a.e3b_lp:g} and DeepSC 10.58M, Rayleigh seed 42, "
                      "legacy evaluator, evaluation seed 20260"}
    save_json(os.path.join(S, "r1_reference.json"), ref)
    print(f"R1 summary -> {S}: {len(rows)} family rows, {len(paired)} paired rows, {len(sweep)} sweep points")
    for r in paired:
        if r["snr_db"] in (0, 20):
            print(f"  {r['channel']:8s} {r['comparison']:9s} {r['snr_db']:2d} dB  {100 * r['mean_diff']:+.2f} pp  {r['resolved']}")
    if a.write_r2_paths:
        p = a.write_r2_paths
        c = load_json(p)
        c.update({"r1_runs_root": R, "extra_search_roots": [], "baseline_root": R, "input_lock": os.path.join(R, "input_lock.json"),
                  "checkpoints": {}})
        c["r1_reference"] = {**c.get("r1_reference", {}), **ref}
        save_json(p, c)
        print(f"R2 paths updated: {p}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", required=True, help="R2 paths.json (uses legacy_root and data_root)")
    ap.add_argument("--out-root", required=True, help="output folder for the reproduced R1 runs")
    ap.add_argument("--stage", required=True, choices=["baseline", "e2", "e3a", "e3b", "lock", "summary", "all"])
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--channels", nargs="+", default=["Rayleigh", "AWGN"])
    ap.add_argument("--alphas", nargs="+", type=float, default=ALPHAS)
    ap.add_argument("--lams", nargs="+", type=float, default=LAMS)
    ap.add_argument("--e3b-alpha", type=float, default=0.4)
    ap.add_argument("--e3b-lp", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=80, help="80 = R1 protocol; smaller only for smoke tests")
    ap.add_argument("--write-r2-paths", default=None, help="summary: update this R2 paths.json to use the reproduced R1 runs")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = load_paths(a.paths)
    R = os.path.abspath(a.out_root)
    os.makedirs(R, exist_ok=True)
    stages = ["baseline", "e2", "e3a", "e3b", "lock", "summary"] if a.stage == "all" else [a.stage]
    worst = 0
    for stage in stages:
        if stage == "lock":
            worst = max(worst, 0 if a.dry_run else stage_lock(cfg, R, a))
            continue
        if stage == "summary":
            worst = max(worst, 0 if a.dry_run else stage_summary(cfg, R, a))
            continue
        J = jobs_for(stage, R, a)
        todo = [j for j in J if not is_done(j["dir"])]
        print(f"{stage}: {len(J)} runs, {len(J) - len(todo)} finished, {len(todo)} to run", flush=True)
        for i, j in enumerate(todo):
            if a.dry_run:
                print("  ", os.path.relpath(j["dir"], R))
                continue
            rc = train_unit(cfg, j, a.epochs)
            print(f"[{i + 1}/{len(todo)}] {stage} {os.path.relpath(j['dir'], R)} rc={rc}", flush=True)
            worst = max(worst, 0 if rc in (0, 4) else 1)
    return worst


if __name__ == "__main__":
    raise SystemExit(main())
