#!/usr/bin/env python3
"""One statistical source for the revised paper and the response letter.

For each view (platform, mixed), from the legacy evaluation files:
  family_table.csv  mean / sd / n of EM, token accuracy and BLEU-1 per family, channel and SNR
  paired.csv        every comparison of r2/families.COMPARISONS: seed-level t-CI and p; cluster-bootstrap CI and p
                    (when sentence_bootstrap.py has run); Holm-adjusted p; final decision
  tost.csv          equivalence of SCPC with DeepSC 16.84M, DeepSC-CSI and FLOP-matched DeepSC
and analysis/paper/decisions.json with the pre-registered decision rules below.

Pre-registered rules (fixed on 2026-12-01, before the Tier-4 controls were run):
  Significance  Holm-adjusted p < 0.05, with p = max(seed p, cluster p); when the cluster bootstrap exists, the seed CI
                and the cluster CI must also exclude 0 on the same side. Holm families: "primary" = the 16 comparisons of
                the paper (exact match x 5 SNRs), "controls" = the 6 B3 control comparisons (exact match x 5 SNRs).
  Primary view  "platform" when SCPC, DeepSC 10.58M and DeepSC 16.84M have 10 platform seeds (Rayleigh); else "mixed".
  B3 wording    AT effect   = B3 - B3_0 significant > 0 at >= 2 of 5/10/15/20 dB  -> keep the name "AT-DeepSC".
                two-pass    = otherwise, and B3_0 - A0 significant > 0 at >= 2 of 5/10/15/20 dB -> call B3 "DeepSC with
                              two-pass training"; the gain is attributed to the training schedule (about 2x training compute).
                unresolved  = controls missing or neither effect -> B3 is not cited as a robust baseline.
  A7 wording    "higher" when SCPC - A7 is significant < 0 at >= 2 of 10/15/20 dB in the primary view; else "not exceeded".
  G4            SCPC - A6 and SCPC - A7 significant > 0 at >= 2 of 10/15/20 dB.
  G5            TOST, SCPC vs DeepSC 16.84M, delta = 0.015 EM, all 5 SNRs.

  python r2/final_stats.py --paths r2/paths.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from r2.common import SNRS, load_json, load_paths, save_json, write_csv  # noqa: E402
from r2.families import COMPARISONS, VIEWS, seed_dirs  # noqa: E402
from r2.stats_r2 import mde80, paired_seed_summary, resolved, seeds_for_tost, tost  # noqa: E402

METRICS = ("exact_match", "token_accuracy", "bleu1")
CONTROL = {("Rayleigh", "B3", "B3_0"), ("Rayleigh", "B3_0", "A0"), ("Rayleigh", "A0_e160", "A0"),
           ("Rayleigh", "B3_0", "A0_e160"), ("Rayleigh", "A3", "B3_0"), ("Rayleigh", "A3", "A0_e160")}
GATE_SNRS = (5, 10, 15, 20)


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj, run = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvals[i]))
        adj[i] = run
    return adj


def load_eval(d: str) -> dict:
    j = load_json(os.path.join(d, "evaluation.json"), {}) or {}
    return {int(float(k)): v for k, v in j.items()}


def view_stats(R: str, view: str) -> dict:
    data = {}
    fam_rows = []
    for (ch, lab) in VIEWS[view]:
        dirs = seed_dirs(R, ch, lab, view=view)
        if not dirs:
            continue
        data[(ch, lab)] = {s: load_eval(d) for s, d in dirs.items()}
        for snr in SNRS:
            row = {"view": view, "channel": ch, "family": lab, "snr_db": snr, "seeds": " ".join(map(str, sorted(dirs)))}
            for m in METRICS:
                v = [e[snr][m] for e in data[(ch, lab)].values() if snr in e]
                row[f"{m}_mean"] = st.mean(v) if v else float("nan")
                row[f"{m}_sd"] = st.stdev(v) if len(v) > 1 else float("nan")
            row["n_seeds"] = len(dirs)
            fam_rows.append(row)

    boot = {}
    bp = os.path.join(R, "analysis", "paper", view, "sentence_bootstrap.csv")
    if os.path.isfile(bp):
        for r in csv.DictReader(open(bp, encoding="utf-8")):
            boot[(r["channel"], r["x"], r["y"], r["metric"], int(r["snr_db"]))] = r

    paired = []
    for ch, x, y in COMPARISONS:
        if (ch, x) not in data or (ch, y) not in data:
            continue
        seeds = sorted(set(data[(ch, x)]) & set(data[(ch, y)]))
        if len(seeds) < 2:
            continue
        for snr in SNRS:
            for m in METRICS:
                d = [data[(ch, x)][s][snr][m] - data[(ch, y)][s][snr][m] for s in seeds]
                sm = paired_seed_summary(d)
                b = boot.get((ch, x, y, m, snr))
                row = {"view": view, "family_holm": "controls" if (ch, x, y) in CONTROL else "primary", "channel": ch,
                       "comparison": f"{x} - {y}", "x": x, "y": y, "metric": m, "snr_db": snr, "n_seeds": len(seeds),
                       "mean_diff": sm["mean"], "seed_ci95_low": sm["ci95"][0], "seed_ci95_high": sm["ci95"][1], "seed_p": sm["p"],
                       "mde80": mde80(sm["sd"], len(seeds)), "cluster_ci95_low": "", "cluster_ci95_high": "", "cluster_p": ""}
                if b:
                    row.update({"cluster_ci95_low": float(b["cluster_ci95_low"]), "cluster_ci95_high": float(b["cluster_ci95_high"]),
                                "cluster_p": float(b["cluster_p"])})
                paired.append(row)
    for fam in ("primary", "controls"):
        idx = [i for i, r in enumerate(paired) if r["family_holm"] == fam and r["metric"] == "exact_match"]
        ps = [max(paired[i]["seed_p"], paired[i]["cluster_p"] if paired[i]["cluster_p"] != "" else 0.0) for i in idx]
        for i, pa in zip(idx, holm(ps)):
            paired[i]["p_combined"] = max(paired[i]["seed_p"], paired[i]["cluster_p"] if paired[i]["cluster_p"] != "" else 0.0)
            paired[i]["p_holm"] = pa
    for r in paired:
        s_res = resolved((r["seed_ci95_low"], r["seed_ci95_high"]))
        c_res = resolved((r["cluster_ci95_low"], r["cluster_ci95_high"])) if r["cluster_p"] != "" else s_res
        if r["metric"] == "exact_match":
            ok = r["p_holm"] < 0.05 and s_res == c_res and s_res != "ns"
        else:  # secondary metrics: no multiplicity claim, CIs only
            ok = s_res == c_res and s_res != "ns"
        r["ci_source"] = "cluster+seed" if r["cluster_p"] != "" else "seed"
        r["decision"] = s_res if ok else "ns"

    tost_rows = []
    for y in ("A5", "A6", "A7"):
        if ("Rayleigh", "A3") not in data or ("Rayleigh", y) not in data:
            continue
        seeds = sorted(set(data[("Rayleigh", "A3")]) & set(data[("Rayleigh", y)]))
        for snr in SNRS:
            d = [data[("Rayleigh", "A3")][s][snr]["exact_match"] - data[("Rayleigh", y)][s][snr]["exact_match"] for s in seeds]
            sm = paired_seed_summary(d)
            row = {"view": view, "comparison": f"A3 - {y}", "snr_db": snr, "n_seeds": len(seeds), "mean_diff": sm["mean"],
                   "ci90_low": sm["ci90"][0], "ci90_high": sm["ci90"][1], "smallest_equivalence_margin": tost(d, 1)["smallest_margin"],
                   "mde80": mde80(sm["sd"], len(seeds))}
            for delta in (0.01, 0.015, 0.02):
                row[f"equivalent_at_{delta}"] = tost(d, delta)["equivalent"]
                row[f"seeds_needed_{delta}"] = seeds_for_tost(sm["sd"], delta)
            tost_rows.append(row)
    out = os.path.join(R, "analysis", "paper", view)
    write_csv(os.path.join(out, "family_table.csv"), fam_rows)
    write_csv(os.path.join(out, "paired.csv"), paired)
    write_csv(os.path.join(out, "tost.csv"), tost_rows)
    n = {k: len(v) for k, v in data.items()}
    return {"paired": paired, "tost": tost_rows, "n_seeds": {f"{c}/{l}": v for (c, l), v in n.items()}, "bootstrap": bool(boot)}


def count(paired, ch, x, y, sign, snrs):
    return sum(1 for r in paired if r["channel"] == ch and r["x"] == x and r["y"] == y and r["metric"] == "exact_match"
               and r["snr_db"] in snrs and r["decision"] == sign)


def has(paired, ch, x, y):
    return any(r["channel"] == ch and r["x"] == x and r["y"] == y for r in paired)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", default=None)
    a = ap.parse_args()
    cfg = load_paths(a.paths)
    R = cfg["out_root"]
    res = {v: view_stats(R, v) for v in ("platform", "mixed")}
    full = all(res["platform"]["n_seeds"].get(f"Rayleigh/{k}", 0) >= 10 for k in ("A0", "A3", "A5"))
    primary = "platform" if full else "mixed"
    P = res[primary]["paired"]
    dec = {"primary_view": primary, "sensitivity_view": "mixed" if primary == "platform" else "platform",
           "platform_view_complete": full, "n_seeds": {v: res[v]["n_seeds"] for v in res},
           "sentence_bootstrap": {v: res[v]["bootstrap"] for v in res}}
    # B3 wording (controls are trained on the platform; use the primary view's paired rows)
    if not (has(P, "Rayleigh", "B3", "B3_0") and has(P, "Rayleigh", "B3_0", "A0")):
        dec["B3"] = {"verdict": "unresolved", "label": None, "cite_as_robust_baseline": False,
                     "reason": "Tier-4 controls missing"}
    elif count(P, "Rayleigh", "B3", "B3_0", "+", GATE_SNRS) >= 2:
        dec["B3"] = {"verdict": "adversarial_effect", "label": "AT-DeepSC", "cite_as_robust_baseline": True}
    elif count(P, "Rayleigh", "B3_0", "A0", "+", GATE_SNRS) >= 2:
        dec["B3"] = {"verdict": "two_pass_schedule", "label": "DeepSC, two-pass training", "cite_as_robust_baseline": False,
                     "budget_160_epochs_effect": count(P, "Rayleigh", "A0_e160", "A0", "+", GATE_SNRS) >= 2}
    else:
        dec["B3"] = {"verdict": "unresolved", "label": None, "cite_as_robust_baseline": False,
                     "reason": "neither the perturbation nor the two-pass schedule reproduces the gain"}
    neg7 = count(P, "Rayleigh", "A3", "A7", "-", (10, 15, 20))
    dec["A7"] = {"wording": "higher" if neg7 >= 2 else "not_exceeded", "significant_snrs_10_20": neg7}
    g4 = all(count(P, "Rayleigh", "A3", y, "+", (10, 15, 20)) >= 2 for y in ("A6", "A7")) if has(P, "Rayleigh", "A3", "A7") else None
    dec["G4_architecture_gain"] = g4
    t5 = [r for r in res[primary]["tost"] if r["comparison"] == "A3 - A5"]
    dec["G5_equivalent_to_A5_at_0.015"] = all(r["equivalent_at_0.015"] for r in t5) if t5 else None
    # agreement of the two views on the key comparisons
    agree = []
    for ch, x, y in [("Rayleigh", "A3", "A0"), ("Rayleigh", "A3", "A5"), ("Rayleigh", "A3", "A6"), ("Rayleigh", "A3", "A7"),
                     ("Rayleigh", "A3", "B3"), ("Rayleigh", "A3", "A2"), ("Rayleigh", "A1", "A0"), ("AWGN", "A3", "A5")]:
        for snr in (5, 20):
            rv = {v: next((r for r in res[v]["paired"] if (r["channel"], r["x"], r["y"], r["snr_db"], r["metric"]) ==
                           (ch, x, y, snr, "exact_match")), None) for v in res}
            if all(rv.values()):
                agree.append({"comparison": f"{ch} {x}-{y}", "snr_db": snr,
                              **{f"{v}_pp": 100 * rv[v]["mean_diff"] for v in rv}, **{f"{v}_decision": rv[v]["decision"] for v in rv},
                              "same_sign": (rv["platform"]["mean_diff"] > 0) == (rv["mixed"]["mean_diff"] > 0)})
    dec["view_agreement"] = agree
    save_json(os.path.join(R, "analysis", "paper", "decisions.json"), dec)
    print(json.dumps({k: dec[k] for k in ("primary_view", "platform_view_complete", "B3", "A7", "G4_architecture_gain",
                                          "G5_equivalent_to_A5_at_0.015")}, indent=1))


if __name__ == "__main__":
    main()
