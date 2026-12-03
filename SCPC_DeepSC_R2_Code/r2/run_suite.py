#!/usr/bin/env python3
"""R2 experiment runner (idempotent; rerun the same command after any interruption).

Every model, baseline or SCPC, is evaluated with the same locked legacy evaluator
(evaluate_revision.py) through r2/run_legacy.py, so all numbers share one test protocol.

Stages
  cp0       verify the legacy code (SHA-256, interfaces) and discover the R1 checkpoints   (CP0)
  cp1       harmlessness and control checks of the run-time overrides                      (CP1)
  cp2       1-epoch smoke run of every new training method                                 (CP2)
  tier0     inference tests on trained models: I1 gate, I2 Tx-CSI, I4 power normalization  (gates G1-G3)
  tier0csi  I3 imperfect CSI (pilots, feedback bits, delay) and I5 net efficiency
  tier3     complexity profile (+ FLOP-matched choice for A7) and intra-sentence fading
  tier1     training: A1 tx_only, A2 rx_only, A4 no_context_full, A6 DeepSC-CSI, A7 FLOP-matched,
            DeepSC 16.84M on AWGN, seeds 47-51 for SCPC / DeepSC 10.58M / DeepSC 16.84M
  tier2     B3 AT-DeepSC (epsilon selection on seed 42, then 10 seeds)
  analyze   tables, paired tests, TOST, decision gates -> analysis/REPORT_R2.md
  tier4     controls for the response: B3-0 two-pass DeepSC (eps = 0), DeepSC 160 epochs, and retraining of
            DeepSC 10.58M / SCPC / DeepSC 16.84M seeds 42-46 on the current platform (removes the RTX 3060 / GV100 mix)
  paper     direction 1 (evaluation paper): complexity of every model on one platform, sentence-level
            cluster bootstrap, refreshed analysis, LaTeX tables + figures + numbers.json -> analysis/paper/
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from r2.common import CODE_ROOT, SNRS, is_done, load_json, load_paths, log, python_exe, run, save_json  # noqa: E402

SEEDS_A = [42, 43, 44, 45, 46]
SEEDS_B = [47, 48, 49, 50, 51]
TAUS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
TX_MODES = ["default", "true", "zero", "shuffle", "unquantized"]
CSI_GRID = (
    [("p8_ref", {"pilots": 8})]
    + [(f"p{p}", {"pilots": p}) for p in (1, 2, 4, 16)] + [("p_perfect", {"pilots": "perfect"})]
    + [(f"b{b}", {"pilots": 8, "fb_bits": b}) for b in (1, 2, 3, 6, "inf")]
    + [(f"d{d}_r{r}", {"pilots": 8, "fb_delay": d, "fb_rho": r}) for d in (1, 2, 4) for r in (0.95, 0.8, 0.5)]
    + [("joint_p4_b2_d2_r0.8", {"pilots": 4, "fb_bits": 2, "fb_delay": 2, "fb_rho": 0.8})]
)
PILOT_GRID = [g for g in CSI_GRID if set(g[1]) == {"pilots"}]


def J(job_id, kind, out, meta, **kw):
    return {"id": job_id, "kind": kind, "out": out, "meta": meta, **kw}


def pad_idx(cfg) -> int:
    t = (load_json(os.path.join(cfg["data_root"], "europarl", "vocab.json"), {}) or {}).get("token_to_idx", {})
    return int(t.get("<PAD>", t.get("", 0)))


def eval_jobs(cfg, stage, family, seeds, channels, grid, snrs):
    """Legacy-evaluator jobs for checkpoints of one family listed in paths.json."""
    jobs, pad = [], pad_idx(cfg)
    for ch in channels:
        for s in seeds:
            ck = cfg.get("checkpoints", {}).get(family, {}).get(ch, {}).get(str(s))
            if not ck:
                continue
            for tag, ov in grid:
                ov = dict(ov)
                if ov.pop("_energy", False):
                    ov.update({"record_energy": "__OUT__/energy.npz", "pad_idx": pad})
                out = os.path.join(cfg["out_root"], stage, family, ch, f"seed{s}", tag)
                jobs.append(J(f"{stage}/{family}/{ch}/{s}/{tag}", "legacy_eval", out,
                              {"family": family, "channel": ch, "seed": s, "tag": tag, "overrides": ov},
                              checkpoint=ck["checkpoint"], calibration=ck.get("calibration"), overrides=ov, snrs=snrs))
    return jobs


def tier0_jobs(cfg, seeds):
    g1 = [(f"tau{t:g}", {"tau": t}) for t in TAUS]
    g2 = [(f"tx_{m}", {"tx_csi": m}) for m in TX_MODES]
    g4 = [("energy_default", {"_energy": True}), ("alpha0_energy", {"alpha": 0.0, "_energy": True})]
    jobs = eval_jobs(cfg, "tier0", "scpc", seeds, ["Rayleigh"], g1 + g2 + g4, SNRS)
    jobs += eval_jobs(cfg, "tier0", "scpc", seeds, ["AWGN"], [g for g in g1 if g[0] in ("tau0", "tau0.6", "tau1")] + g4, SNRS)
    for fam in ("baseline", "pm13", "pm16"):  # same evaluator for the reference models
        jobs += eval_jobs(cfg, "tier0", fam, seeds, ["Rayleigh", "AWGN"], [("default", {})], SNRS)
    return jobs


def tier0csi_jobs(cfg, seeds, snrs):
    jobs = eval_jobs(cfg, "tier0csi", "scpc", seeds, ["Rayleigh"], CSI_GRID, snrs)
    for fam in ("baseline", "pm16"):
        jobs += eval_jobs(cfg, "tier0csi", fam, seeds, ["Rayleigh"], PILOT_GRID, snrs)
    return jobs


def tier3_jobs(cfg, seeds):
    grid = [("tokrho1_ref", {})] + [(f"tokrho{r}", {"token_rho": r}) for r in (0.999, 0.99, 0.95)]
    jobs = []
    for fam in ("scpc", "baseline", "pm16"):
        jobs += eval_jobs(cfg, "tier3", fam, seeds, ["Rayleigh"], grid, [10, 20])
    return jobs


def unit(R, tier, tag, ch, s, method, dims=None, at_eps=None, epochs=None):
    return J(f"{tier}/{tag}/{ch}/{s}", "legacy_unit", os.path.join(R, tier, tag, ch, f"seed{s}"),
             {"family": tag, "channel": ch, "seed": s}, method=method, channel=ch, seed=s, dims=dims, at_eps=at_eps,
             epochs=epochs, label=tag)


def tier4_jobs(cfg, seeds, with_awgn=False):
    """Order: the two B3 controls first (they decide how B3 is named), then the platform-consistent retraining."""
    R = cfg["out_root"]
    jobs = []
    for s in seeds:
        jobs.append(unit(R, "tier4", "B3_0_two_pass", "Rayleigh", s, "r2_deepsc_2pass", [4, 128, 512]))
        jobs.append(unit(R, "tier4", "A0_e160", "Rayleigh", s, "baseline", [4, 128, 512], epochs=160))
    for s in seeds:
        jobs.append(unit(R, "tier4", "baseline_gv", "Rayleigh", s, "baseline", [4, 128, 512]))
        jobs.append(unit(R, "tier4", "scpc_gv", "Rayleigh", s, "scpc_full"))
        jobs.append(unit(R, "tier4", "pm16_gv", "Rayleigh", s, "baseline", [4, 192, 640]))
    if with_awgn:
        for s in seeds:
            jobs.append(unit(R, "tier4", "baseline_gv", "AWGN", s, "baseline", [4, 128, 512]))
            jobs.append(unit(R, "tier4", "scpc_gv", "AWGN", s, "scpc_full"))
    return jobs


def tier1_jobs(cfg, seeds):
    R = cfg["out_root"]
    fm = (load_json(os.path.join(R, "tier3", "profile", "complexity_r2.json"), {}) or {}).get("flop_matched") or cfg.get("flop_matched")
    jobs = []
    for s in seeds:
        jobs += [unit(R, "tier1", "A4_no_context_full", "Rayleigh", s, "no_context_full"),
                 unit(R, "tier1", "A1_tx_only", "Rayleigh", s, "tx_only"),
                 unit(R, "tier1", "A2_rx_only", "Rayleigh", s, "rx_only"),
                 unit(R, "tier1", "A6_deepsc_csi_16.8M", "Rayleigh", s, "r2_deepsc_csi", [4, 192, 640])]
        if fm:
            jobs.append(unit(R, "tier1", "A7_flop_matched", "Rayleigh", s, "baseline", [fm["L"], fm["d_model"], fm["dff"]]))
        jobs.append(unit(R, "tier1", "pm16", "AWGN", s, "baseline", [4, 192, 640]))
        if s in SEEDS_B:
            for ch in ("Rayleigh", "AWGN"):
                jobs.append(unit(R, "tier1", "scpc", ch, s, "scpc_full"))
                jobs.append(unit(R, "tier1", "baseline", ch, s, "baseline", [4, 128, 512]))
            jobs.append(unit(R, "tier1", "pm16", "Rayleigh", s, "baseline", [4, 192, 640]))
    if not fm:
        print("NOTE: A7 skipped. Run --stage tier3 first (or set flop_matched in paths.json).")
    return jobs


def tier2_jobs(cfg, seeds):
    R = cfg["out_root"]
    sel = load_json(os.path.join(R, "tier2", "at_eps_selection.json"))
    if sel is None:
        return [unit(R, "tier2", f"at_select_eps{e}", "Rayleigh", 42, "r2_deepsc_at", [4, 128, 512], e) for e in (0.01, 0.05, 0.1)]
    return [unit(R, "tier2", "B3_at_deepsc", "Rayleigh", s, "r2_deepsc_at", [4, 128, 512], sel["eps"]) for s in seeds]


# ------------------------------------------------------------------ execute ---
def run_job(cfg, j, logp) -> int:
    out, py = j["out"], python_exe()
    os.makedirs(out, exist_ok=True)
    save_json(os.path.join(out, "job_meta.json"), j)
    if j["kind"] == "legacy_eval":
        if os.path.isfile(os.path.join(out, "evaluation.json")):
            return 0
        ov = json.loads(json.dumps(j["overrides"]).replace("__OUT__", out.replace("\\", "/")))
        args = ["--data-root", cfg["data_root"], "--checkpoint", j["checkpoint"], "--out-dir", out, "--split", "test",
                "--batch-size", "128", "--evaluation-seed", "20260", "--no-semantic-metrics", "--snr-list"] + [str(s) for s in j["snrs"]]
        if j.get("calibration"):
            args += ["--calibration-file", j["calibration"]]
        return run([py, os.path.join(CODE_ROOT, "r2", "run_legacy.py"), "--legacy-root", cfg["legacy_root"],
                    "--script", "scripts/reviewer_revision/evaluate_revision.py", "--overrides", json.dumps(ov),
                    "--report", os.path.join(out, "r2_report.json"), "--"] + args, logp)
    cmd = [py, os.path.join(CODE_ROOT, "r2", "legacy_unit.py"), "--paths", cfg["_path"], "--method", j["method"],
           "--label", j["label"], "--channel", j["channel"], "--seed", str(j["seed"]), "--out-dir", out]
    if j.get("dims"):
        L, d, f = j["dims"]
        cmd += ["--num-layers", str(L), "--d-model", str(d), "--dff", str(f)]
    if j.get("at_eps"):
        cmd += ["--at-eps", str(j["at_eps"])]
    if j.get("epochs"):
        cmd += ["--epochs", str(j["epochs"])]
    return run(cmd, logp)


def finished(j) -> bool:
    return os.path.isfile(os.path.join(j["out"], "evaluation.json")) if j["kind"] == "legacy_eval" else is_done(j["out"])


# ------------------------------------------------------------- disk saving ---
def slim_unit(out: str) -> None:
    """After a training unit is DONE (R2_DONE.json) nothing reads its checkpoints again (analysis uses CSV/JSON;
    the checkpoint SHA-256 is already in evaluation.csv). R2_SLIM=weights (default): delete checkpoint_last.pt and
    rewrite best_model.pt without optimizer state (still loadable by the legacy evaluator); R2_SLIM=delete: remove
    both; R2_SLIM=0: keep everything. The original hash/size is kept in train/slim.json."""
    mode = os.environ.get("R2_SLIM", "weights").lower()
    train = os.path.join(out, "train")
    if mode in ("0", "off", "keep", "") or not os.path.isdir(train):
        return
    if not is_done(out) and not os.path.isfile(os.path.join(out, "cp2_method_check.json")):
        return  # unfinished training: checkpoint_last.pt is needed to resume
    last, best = os.path.join(train, "checkpoint_last.pt"), os.path.join(train, "best_model.pt")
    if os.path.isfile(last):
        os.remove(last)
    if not os.path.isfile(best):
        return
    info = load_json(os.path.join(train, "slim.json"), {}) or {}
    if mode == "delete":
        info.setdefault("best_model_original_bytes", os.path.getsize(best))
        os.remove(best)
        info["best_model"] = "deleted"
    elif not info.get("best_model"):
        import torch
        from r2.common import sha256
        info = {"best_model_original_sha256": sha256(best), "best_model_original_bytes": os.path.getsize(best)}
        pay = torch.load(best, map_location="cpu", weights_only=False)
        pay.pop("optimizer_state", None)
        tmp = best + ".tmp"
        torch.save(pay, tmp)
        os.replace(tmp, best)
        info.update({"best_model": "weights_only", "best_model_bytes": os.path.getsize(best)})
    save_json(os.path.join(train, "slim.json"), info)


def execute(cfg, stage, jobs, dry):
    reg_path = os.path.join(cfg["out_root"], "jobs_registry.json")
    reg = load_json(reg_path, {}) or {}
    logp = os.path.join(cfg["out_root"], "logs", f"{stage}.log")
    todo = [j for j in jobs if not finished(j)]
    print(f"{stage}: {len(jobs)} jobs, {len(jobs) - len(todo)} finished, {len(todo)} to run")
    if dry:
        for j in todo[:60]:
            print("  ", j["id"], j["meta"].get("overrides", j.get("method", "")))
        return 0
    fails = 0
    for i, j in enumerate(todo):
        t = time.time()
        log(logp, f"START {j['id']}")
        rc = run_job(cfg, j, logp)
        dt = (time.time() - t) / 60
        log(logp, f"END {j['id']} rc={rc} {dt:.1f} min")
        reg[j["id"]] = {"out": j["out"], "meta": j["meta"], "kind": j["kind"], "rc": rc, "minutes": round(dt, 2)}
        save_json(reg_path, reg)
        if j["kind"] == "legacy_unit" and rc in (0, 4):
            slim_unit(j["out"])
        fails += rc not in (0, 4)
        print(f"[{i + 1}/{len(todo)}] {j['id']} rc={rc} {dt:.1f} min", flush=True)
    for j in jobs:
        if j["id"] not in reg:
            reg[j["id"]] = {"out": j["out"], "meta": j["meta"], "kind": j["kind"], "rc": 0 if finished(j) else None}
    save_json(reg_path, reg)
    return 1 if fails else 0


# -------------------------------------------------------------------- CP1 ----
def cp1(cfg, dry):
    """SCPC Rayleigh seed 42 and DeepSC 10.58M Rayleigh seed 42, full SNR list (the evaluator seeds by SNR index)."""
    grid = [("plain", {}), ("tx_default_recomputed", {"tx_csi": "default"}), ("tau0", {"tau": 0.0}), ("tau1", {"tau": 1.0}),
            ("alpha0", {"alpha": 0.0}), ("tokrho1", {"token_rho": 1.0}), ("energy", {"_energy": True})]
    jobs = eval_jobs(cfg, "cp1", "scpc", [42], ["Rayleigh"], grid, SNRS)
    jobs += eval_jobs(cfg, "cp1", "baseline", [42], ["Rayleigh"], [("plain", {})], SNRS)
    rc = execute(cfg, "cp1", jobs, dry)
    if dry:
        return 0
    R = os.path.join(cfg["out_root"], "cp1")

    def ev(fam, tag):
        d = load_json(os.path.join(R, fam, "Rayleigh", "seed42", tag, "evaluation.json"), {}) or {}
        return {str(int(float(k))): v for k, v in d.items()}

    refs = cfg.get("r1_reference", {})
    p, chk = ev("scpc", "plain"), {}

    def same_em(a, b):
        return bool(a) and all(abs(a[k]["exact_match"] - b[k]["exact_match"]) < 1e-12 for k in a if k in b) and set(a) == set(b)

    r_s = refs.get("scpc_Rayleigh_seed42_test_em", {})
    chk["c1a_scpc_reproduces_R1"] = {"r2": {k: v["exact_match"] for k, v in p.items()}, "r1": r_s,
                                     "pass": bool(r_s) and all(k in p and abs(p[k]["exact_match"] - r_s[k]) < 1e-9 for k in r_s)}
    b = ev("baseline", "plain")
    r_b = refs.get("baseline_Rayleigh_seed42_test_em", {})
    chk["c1b_baseline_reproduces_R1"] = {"r2": {k: v["exact_match"] for k, v in b.items()}, "r1": r_b,
                                         "pass": bool(r_b) and all(k in b and abs(b[k]["exact_match"] - r_b[k]) < 1e-9 for k in r_b)}
    chk["c1c_quantizer_identical"] = {"pass": same_em(p, ev("scpc", "tx_default_recomputed"))}
    t0, t1 = ev("scpc", "tau0"), ev("scpc", "tau1")
    chk["c1d_gate_override"] = {"activation_tau0": {k: v.get("correction_activation_rate") for k, v in t0.items()},
                                "activation_tau1": {k: v.get("correction_activation_rate") for k, v in t1.items()},
                                # tau=1 opens every position with p<1; float32 softmax can round p to exactly 1, so require
                                # activation strictly above the locked tau=0.6 value instead of a fixed 0.95
                                "pass": bool(t0) and all(v.get("correction_activation_rate") == 0 for v in t0.values())
                                and all((t1[k].get("correction_activation_rate") or 0) > (p[k].get("correction_activation_rate") or 0)
                                        for k in t1 if k in p)}
    a0 = ev("scpc", "alpha0")
    chk["c1e_alpha_override"] = {"std_scale_plain": {k: v.get("std_protection_scale") for k, v in p.items()},
                                 "std_scale_alpha0": {k: v.get("std_protection_scale") for k, v in a0.items()},
                                 "pass": bool(a0) and all((v.get("std_protection_scale") or 0) < 1e-6 for v in a0.values())}
    chk["c1f_tokrho1_noop"] = {"pass": same_em(p, ev("scpc", "tokrho1"))}
    rep = load_json(os.path.join(R, "scpc", "Rayleigh", "seed42", "energy", "r2_report.json"), {}) or {}
    chk["c1g_energy_record_harmless"] = {"record": rep.get("energy_record"), "pass": bool(rep.get("energy_record")) and same_em(p, ev("scpc", "energy"))}
    reg = load_json(os.path.join(cfg["out_root"], "jobs_registry.json"), {}) or {}
    mins = [v["minutes"] for k, v in reg.items() if k.startswith("cp1/scpc") and v.get("minutes")]
    out = {"checks": chk, "minutes_per_scpc_eval_5snr": (sum(mins) / len(mins)) if mins else None,
           "CP1": "PASS" if all(c["pass"] for c in chk.values()) else "FAIL"}
    save_json(os.path.join(R, "cp1_checks.json"), out)
    print(json.dumps(out, indent=1))
    return 0 if out["CP1"] == "PASS" and rc == 0 else 2


def cp2(cfg, dry):
    R, logp, res = os.path.join(cfg["out_root"], "cp2"), os.path.join(cfg["out_root"], "logs", "cp2.log"), {}
    plan = [("tx_only", []), ("rx_only", []), ("no_context_full", []),
            ("r2_deepsc_csi", ["--d-model", "192", "--dff", "640"]), ("r2_deepsc_at", ["--at-eps", "0.05"])]
    for m, extra in plan:
        out = os.path.join(R, m)
        if dry:
            print("smoke", m, out)
            continue
        rc = run([python_exe(), os.path.join(CODE_ROOT, "r2", "legacy_unit.py"), "--paths", cfg["_path"], "--method", m,
                  "--seed", "42", "--out-dir", out, "--smoke"] + extra, logp)
        res[m] = {"rc": rc, "check": load_json(os.path.join(out, "cp2_method_check.json"))}
    if dry:
        return 0
    ok = all(v["rc"] == 0 for v in res.values())
    save_json(os.path.join(R, "cp2_summary.json"), {"CP2": "PASS" if ok else "FAIL", "results": res})
    print("CP2", "PASS" if ok else "FAIL", {k: v["rc"] for k, v in res.items()})
    return 0 if ok else 2


def require(cfg, cp):
    path = os.path.join(cfg["out_root"], cp, {"cp0": "probe.json", "cp1": "cp1_checks.json", "cp2": "cp2_summary.json"}[cp])
    if (load_json(path, {}) or {}).get(cp.upper()) != "PASS" and not os.environ.get("R2_FORCE"):
        raise SystemExit(f"{cp.upper()} has not passed ({path}). Fix it first, or set R2_FORCE=1 and document why.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["cp0", "cp1", "cp2", "tier0", "tier0csi", "tier1", "tier2", "tier3", "tier4", "analyze", "paper"])
    ap.add_argument("--with-awgn", action="store_true", help="tier4: also retrain AWGN DeepSC 10.58M and SCPC seeds 42-46")
    ap.add_argument("--paths", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--csi-snrs", nargs="+", type=int, default=[5, 10, 20])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = load_paths(a.paths)
    py, logs = python_exe(), os.path.join(cfg["out_root"], "logs")
    if a.stage == "cp0":
        r1 = run([py, os.path.join(CODE_ROOT, "r2", "discover_checkpoints.py"), "--paths", cfg["_path"]], os.path.join(logs, "cp0.log"))
        r2 = run([py, os.path.join(CODE_ROOT, "r2", "probe_legacy.py"), "--paths", cfg["_path"]], os.path.join(logs, "cp0.log"))
        print(open(os.path.join(logs, "cp0.log"), encoding="utf-8").read()[-3000:])
        return 0 if r1 == 0 and r2 == 0 else 2
    if a.stage == "analyze":
        return run([py, os.path.join(CODE_ROOT, "r2", "analyze_r2.py"), "--paths", cfg["_path"]], os.path.join(logs, "analyze.log"))
    if a.stage == "paper":
        lp = os.path.join(logs, "paper.log")
        prof = os.path.join(cfg["out_root"], "tier3", "profile_paper")
        steps = []
        if not os.path.isfile(os.path.join(prof, "complexity_paper.csv")):
            steps.append(("P1 complexity of all paper models", [py, os.path.join(CODE_ROOT, "r2", "profile_r2.py"), "--paths", cfg["_path"],
                                                               "--out-dir", prof, "--paper-set"]))
        steps += [("P2 refresh analysis CSVs", [py, os.path.join(CODE_ROOT, "r2", "analyze_r2.py"), "--paths", cfg["_path"]])]
        for view in ("platform", "mixed"):
            steps.append((f"P3 sentence-level cluster bootstrap, view={view}",
                          [py, os.path.join(CODE_ROOT, "r2", "sentence_bootstrap.py"), "--paths", cfg["_path"], "--view", view]))
        steps += [("P4 family statistics, paired tests, TOST, Holm, decisions",
                   [py, os.path.join(CODE_ROOT, "r2", "final_stats.py"), "--paths", cfg["_path"]]),
                  ("P5 tables, figures, numbers.json, macros.tex", [py, os.path.join(CODE_ROOT, "r2", "paper_tables.py"), "--paths", cfg["_path"]])]
        for name, cmd in steps:
            print(name, flush=True)
            if a.dry_run:
                continue
            rc = run(cmd, lp)
            if rc != 0:
                print(f"{name} failed (rc={rc}); see {lp}")
                return rc
        print("paper assets ->", os.path.join(cfg["out_root"], "analysis", "paper"))
        return 0
    require(cfg, "cp0")
    if a.stage == "cp1":
        return cp1(cfg, a.dry_run)
    require(cfg, "cp1")
    if a.stage == "cp2":
        return cp2(cfg, a.dry_run)
    if a.stage == "tier0":
        return execute(cfg, a.stage, tier0_jobs(cfg, a.seeds or SEEDS_A), a.dry_run)
    if a.stage == "tier0csi":
        return execute(cfg, a.stage, tier0csi_jobs(cfg, a.seeds or SEEDS_A, a.csi_snrs), a.dry_run)
    if a.stage == "tier4":
        return execute(cfg, a.stage, tier4_jobs(cfg, a.seeds or SEEDS_A, a.with_awgn), a.dry_run)
    if a.stage == "tier3":
        prof = os.path.join(cfg["out_root"], "tier3", "profile")
        if not a.dry_run and not os.path.isfile(os.path.join(prof, "complexity_r2.json")):
            run([py, os.path.join(CODE_ROOT, "r2", "profile_r2.py"), "--paths", cfg["_path"], "--out-dir", prof], os.path.join(logs, "tier3.log"))
        return execute(cfg, a.stage, tier3_jobs(cfg, a.seeds or SEEDS_A), a.dry_run)
    require(cfg, "cp2")
    if a.stage == "tier1":
        return execute(cfg, a.stage, tier1_jobs(cfg, a.seeds or SEEDS_A + SEEDS_B), a.dry_run)
    if a.stage == "tier2":
        rc = execute(cfg, a.stage, tier2_jobs(cfg, a.seeds or SEEDS_A + SEEDS_B), a.dry_run)
        sel_path = os.path.join(cfg["out_root"], "tier2", "at_eps_selection.json")
        if not a.dry_run and not os.path.isfile(sel_path):
            best = None
            for e in (0.01, 0.05, 0.1):
                f = os.path.join(cfg["out_root"], "tier2", f"at_select_eps{e}", "Rayleigh", "seed42", "validation_evaluation.csv")
                if os.path.isfile(f):
                    rows = list(csv.DictReader(open(f, encoding="utf-8")))
                    m = sum(float(r["exact_match"]) for r in rows) / len(rows)
                    best = (e, m) if best is None or m > best[1] else best
            if best:
                save_json(sel_path, {"eps": best[0], "validation_mean_em": best[1], "rule": "max mean validation EM over 5 SNRs, seed 42"})
                print("AT epsilon selected:", best, "-> run --stage tier2 again for the 10-seed runs")
        return rc


if __name__ == "__main__":
    raise SystemExit(main())
