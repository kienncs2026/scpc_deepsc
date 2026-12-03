#!/usr/bin/env python3
"""Aggregate R2 results: tables, paired seed statistics, TOST, decision gates.

Outputs in <out_root>/analysis/: one CSV per experiment, decision_gates.json, REPORT_R2.md.
Pre-registered decision rules (fixed before Tier 0 is run; do not edit after seeing results):

  G1 receiver correction does useful work      EM(tau 0.6) - EM(tau 0) > 0, 95% seed CI above 0, at >= 2 of 5/10/15/20 dB (Rayleigh)
  G2 transmitter uses the fed-back CSI          EM(tx default) - EM(tx shuffle) > 0, same rule
  G3 transmitter protection survives normalization and matters
                                                std of s_i >= 0.01  AND  EM(default) - EM(alpha 0) > 0, same rule
  G4 architecture gain beyond side information and compute
                                                SCPC - A6 and SCPC - A7 > 0, 95% CI above 0, at >= 2 of 10/15/20 dB
  G5 equivalence with DeepSC 16.84M             TOST at delta = 0.015 EM (report 0.01 and 0.02 as well)
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from r2.common import SNRS, load_json, load_paths, read_csv, save_json, write_csv  # noqa: E402
from r2.stats_r2 import mde80, paired_seed_summary, resolved, seeds_for_tost, tost  # noqa: E402

GATE_SNRS = [5, 10, 15, 20]


def eval_rows(out_dir: str) -> dict:
    """{snr(int): row} from evaluation.json (eval jobs) or evaluation.csv (training units)."""
    d = load_json(os.path.join(out_dir, "evaluation.json"))
    if d:
        return {int(float(k)): v for k, v in d.items()}
    return {int(float(r["snr_db"])): {k: _num(v) for k, v in r.items()} for r in read_csv(os.path.join(out_dir, "evaluation.csv"))}


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def collect(reg: dict) -> dict:
    """index[(stage, family, channel, tag)][seed] = {snr: row}"""
    idx = defaultdict(dict)
    for jid, j in reg.items():
        if j.get("rc") not in (0, 4):
            continue
        parts = jid.split("/")
        m = j["meta"]
        stage = parts[0]
        tag = m.get("tag", "unit")
        rows = eval_rows(j["out"])
        if rows:
            idx[(stage, m["family"], m["channel"], tag)][int(m["seed"])] = rows
    return idx


def paired(a: dict, b: dict, metric="exact_match", snrs=SNRS) -> list[dict]:
    out = []
    for snr in snrs:
        seeds = sorted(set(a) & set(b))
        d = [a[s][snr][metric] - b[s][snr][metric] for s in seeds if snr in a[s] and snr in b[s]]
        if not d:
            continue
        st = paired_seed_summary(d)
        out.append({"snr_db": snr, "n_seeds": st["n"], "mean_diff": st["mean"], "sd": st["sd"],
                    "ci95_low": st["ci95"][0], "ci95_high": st["ci95"][1], "resolved": resolved(st["ci95"]),
                    "mde80": mde80(st["sd"], st["n"])})
    return out


def gate(rows: list[dict], snrs=GATE_SNRS, need=2) -> bool:
    return sum(1 for r in rows if r["snr_db"] in snrs and r["resolved"] == "+") >= need


def merge(*families: dict) -> dict:
    out = {}
    for f in families:
        for s, v in (f or {}).items():
            out.setdefault(s, v)
    return out


def energy_stats(path_default: str, path_alpha0: str) -> dict:
    """Per-token transmit energy after power normalization, with and without protection (alpha = 0)."""
    if not (os.path.isfile(path_default) and os.path.isfile(path_alpha0)):
        return {}
    from scipy.stats import spearmanr
    a, b = np.load(path_default), np.load(path_alpha0)
    ea, eb, pad, sc = a["energy"], b["energy"], a["pad"], a["scale"]
    if ea.shape != eb.shape or not np.array_equal(pad, b["pad"]):
        return {"error": f"rows do not align {ea.shape} vs {eb.shape}"}
    valid = (~pad) & np.isfinite(ea) & np.isfinite(eb) & (eb > 0) & np.isfinite(sc)
    lr = 10 * np.log10(ea[valid] / eb[valid])
    rel = ea / np.nanmean(np.where(valid, ea, np.nan), axis=1, keepdims=True)
    tot = np.nansum(ea)
    # within-sentence rank correlation between s_i and the token energy after normalization
    rhos = []
    for i in range(ea.shape[0]):
        v = valid[i]
        if v.sum() >= 4 and np.std(sc[i][v]) > 0:
            rhos.append(spearmanr(sc[i][v], ea[i][v]).correlation)
    return {"n_tokens": int(valid.sum()),
            "scale_std": float(np.std(sc[valid])), "scale_p10": float(np.percentile(sc[valid], 10)), "scale_p90": float(np.percentile(sc[valid], 90)),
            "spearman_scale_energy_median": float(np.nanmedian(rhos)) if rhos else float("nan"),
            "energy_logratio_db_std": float(lr.std()), "energy_logratio_db_p10": float(np.percentile(lr, 10)),
            "energy_logratio_db_p90": float(np.percentile(lr, 90)),
            "token_energy_spread_db_p90_p10": float(10 * np.log10(np.nanpercentile(rel[valid], 90) / np.nanpercentile(rel[valid], 10))),
            "padding_energy_share": float(np.nansum(np.where(pad, ea, 0.0)) / tot) if tot > 0 else float("nan")}


def md_table(rows: list[dict], cols: list[str]) -> str:
    if not rows:
        return "_no data_\n"
    def f(v):
        return f"{v:.4f}" if isinstance(v, float) and not math.isnan(v) else str(v)
    s = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for r in rows:
        s += "| " + " | ".join(f(r.get(c, "")) for c in cols) + " |\n"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", default=None)
    a = ap.parse_args()
    cfg = load_paths(a.paths)
    R = cfg["out_root"]
    A = os.path.join(R, "analysis")
    reg = load_json(os.path.join(R, "jobs_registry.json"), {}) or {}
    idx = collect(reg)
    get = lambda st, fam, ch, tag="unit": idx.get((st, fam, ch, tag), {})  # noqa: E731
    report, gates = ["# R2 results report\n"], {}
    cols = ["comparison", "channel", "snr_db", "n_seeds", "mean_diff", "ci95_low", "ci95_high", "resolved", "mde80"]

    # ---- I1 gate sweep ------------------------------------------------------
    i1 = []
    for ch in ("Rayleigh", "AWGN"):
        for tag in [k[3] for k in idx if k[0] == "tier0" and k[1] == "scpc" and k[2] == ch and k[3].startswith("tau")]:
            for s, rows in get("tier0", "scpc", ch, tag).items():
                for snr, r in rows.items():
                    i1.append({"channel": ch, "tag": tag, "seed": s, "snr_db": snr, "exact_match": r.get("exact_match"),
                               "activation_hard_gate_tf": r.get("correction_activation_rate"),
                               "mean_applied_gate_decode": r.get("decode_correction_activation_rate"),
                               "success_all": r.get("correction_success_rate_all_tokens"),
                               "harm_all": r.get("correction_harm_rate_all_tokens")})
    write_csv(os.path.join(A, "I1_gate_sweep.csv"), i1)
    g1rows = [{"comparison": "tau0.6 - tau0", "channel": "Rayleigh", **r}
              for r in paired(get("tier0", "scpc", "Rayleigh", "tau0.6"), get("tier0", "scpc", "Rayleigh", "tau0"))]
    g1rows += [{"comparison": "tau1 - tau0.6", "channel": "Rayleigh", **r}
               for r in paired(get("tier0", "scpc", "Rayleigh", "tau1"), get("tier0", "scpc", "Rayleigh", "tau0.6"))]
    g1rows += [{"comparison": "tau0.6 - tau0", "channel": "AWGN", **r}
               for r in paired(get("tier0", "scpc", "AWGN", "tau0.6"), get("tier0", "scpc", "AWGN", "tau0"))]
    gates["G1_receiver_correction_useful"] = gate([r for r in g1rows if r["comparison"] == "tau0.6 - tau0" and r["channel"] == "Rayleigh"])
    report += ["## I1 Receiver gate (full SCPC)\n", md_table(g1rows, cols)]

    # ---- I2 transmitter CSI -------------------------------------------------
    ref = get("tier0", "scpc", "Rayleigh", "tx_default")
    i2 = []
    for m in ("true", "zero", "shuffle", "unquantized"):
        i2 += [{"comparison": f"tx_default - tx_{m}", "channel": "Rayleigh", **r}
               for r in paired(ref, get("tier0", "scpc", "Rayleigh", f"tx_{m}"))]
    gates["G2_tx_uses_csi"] = gate([r for r in i2 if r["comparison"] == "tx_default - tx_shuffle"])
    report += ["## I2 Transmitter-side CSI (full SCPC)\n", md_table(i2, cols)]
    write_csv(os.path.join(A, "I2_tx_csi_paired.csv"), i2)

    # ---- I4 protection after power normalization ----------------------------
    i4, en = [], []
    for ch in ("Rayleigh", "AWGN"):
        i4 += [{"comparison": "default - alpha0", "channel": ch, **r}
               for r in paired(get("tier0", "scpc", ch, "energy_default"), get("tier0", "scpc", ch, "alpha0_energy"))]
        for s in sorted(get("tier0", "scpc", ch, "energy_default")):
            base = os.path.join(R, "tier0", "scpc", ch, f"seed{s}")
            row10 = get("tier0", "scpc", ch, "energy_default")[s].get(10, {})
            en.append({"channel": ch, "seed": s, "std_protection_scale": row10.get("std_protection_scale"),
                       "min_scale": row10.get("min_protection_scale"), "max_scale": row10.get("max_protection_scale"),
                       **energy_stats(os.path.join(base, "energy_default", "energy.npz"), os.path.join(base, "alpha0_energy", "energy.npz"))})
    write_csv(os.path.join(A, "I4_power_normalization.csv"), en)
    write_csv(os.path.join(A, "I4_alpha0_paired.csv"), i4)
    std_ok = bool(en) and all((e.get("std_protection_scale") or 0) >= 0.01 for e in en if e["channel"] == "Rayleigh")
    gates["G3_tx_protection_active"] = std_ok and gate([r for r in i4 if r["channel"] == "Rayleigh"])
    report += ["## I4 Protection after power normalization\n", md_table(i4, cols),
               md_table(en, ["channel", "seed", "std_protection_scale", "scale_p10", "scale_p90", "spearman_scale_energy_median",
                             "energy_logratio_db_std", "token_energy_spread_db_p90_p10", "padding_energy_share"])]

    # ---- I3 imperfect CSI and I5 net efficiency -----------------------------
    i3, i5 = [], []
    for fam in ("scpc", "baseline", "pm16"):
        tags = sorted({k[3] for k in idx if k[0] == "tier0csi" and k[1] == fam})
        refd = get("tier0csi", fam, "Rayleigh", "p8_ref")
        for tag in tags:
            cur = get("tier0csi", fam, "Rayleigh", tag)
            for r in paired(cur, refd):
                i3.append({"family": fam, "condition": tag, **r})
            for s, rows in cur.items():
                meta = load_json(os.path.join(R, "tier0csi", fam, "Rayleigh", f"seed{s}", tag, "job_meta.json"), {}) or {}
                ov = meta.get("overrides", {})
                p = ov.get("pilots", 8)
                npil = 0 if p == "perfect" else int(p)
                bits = ov.get("fb_bits", 4)
                fb = 0 if fam != "scpc" else ("unquantized" if bits == "inf" else 2 * int(bits))
                rep = load_json(os.path.join(R, "tier0csi", fam, "Rayleigh", f"seed{s}", tag, "r2_report.json"), {}) or {}
                for snr, r in rows.items():
                    cs = rep.get("csi_stats", {}).get(f"{float(snr):g}", {})
                    r = {**r, "csi_nmse_ratio_of_means": cs["err_rx"] / cs["pow_h"] if cs.get("pow_h") else float("nan"),
                         "feedback_nmse_ratio_of_means": cs["err_tx"] / cs["pow_h"] if cs.get("pow_h") else float("nan")}
                    nd = r.get("data_channel_uses")
                    nd = float(nd) if isinstance(nd, (int, float)) and nd > 0 else float("nan")
                    em = r.get("exact_match")
                    i5.append({"family": fam, "condition": tag, "seed": s, "snr_db": snr, "exact_match": em,
                               "csi_nmse_ratio_of_means": r.get("csi_nmse_ratio_of_means"),
                               "feedback_nmse_ratio_of_means": r.get("feedback_nmse_ratio_of_means"),
                               "data_symbols": nd, "pilot_symbols": npil, "feedback_bits_per_sentence": fb,
                               "pilot_overhead": npil / (nd + npil), "em_per_1000_channel_uses": 1000 * em / (nd + npil)})
    write_csv(os.path.join(A, "I3_imperfect_csi_paired_vs_p8.csv"), i3)
    write_csv(os.path.join(A, "I5_net_efficiency.csv"), i5)
    report += ["## I3 Imperfect CSI (difference to the 8-pilot / 4-bit / zero-delay reference, same evaluator)\n",
               md_table(i3, ["family", "condition", "snr_db", "n_seeds", "mean_diff", "ci95_low", "ci95_high", "resolved"])]
    scpc_vs_base = []
    for tag in [t for t, _ in [("p1", 0), ("p2", 0), ("p4", 0), ("p8_ref", 0), ("p16", 0), ("p_perfect", 0)]]:
        scpc_vs_base += [{"comparison": f"SCPC - DeepSC10.58M | {tag}", "channel": "Rayleigh", **r}
                         for r in paired(get("tier0csi", "scpc", "Rayleigh", tag), get("tier0csi", "baseline", "Rayleigh", tag))]
        scpc_vs_base += [{"comparison": f"SCPC - DeepSC16.84M | {tag}", "channel": "Rayleigh", **r}
                         for r in paired(get("tier0csi", "scpc", "Rayleigh", tag), get("tier0csi", "pm16", "Rayleigh", tag))]
    report += ["### SCPC versus baselines under the same pilot budget\n", md_table(scpc_vs_base, cols)]

    # ---- Tier 1/2 ablation and matched baselines ----------------------------
    fam = {
        "A0 DeepSC 10.58M": merge(get("tier0", "baseline", "Rayleigh", "default"), get("tier1", "baseline", "Rayleigh")),
        "A1 +Tx protection only": get("tier1", "A1_tx_only", "Rayleigh"),
        "A2 +Rx correction only": get("tier1", "A2_rx_only", "Rayleigh"),
        "A3 full SCPC": merge(get("tier0", "scpc", "Rayleigh", "tau0.6"), get("tier1", "scpc", "Rayleigh")),
        "A4 SCPC, context zero": get("tier1", "A4_no_context_full", "Rayleigh"),
        "A5b DeepSC 13.47M": get("tier0", "pm13", "Rayleigh", "default"),
        "A5 DeepSC 16.84M": merge(get("tier0", "pm16", "Rayleigh", "default"), get("tier1", "pm16", "Rayleigh")),
        "A6 DeepSC-CSI 16.8M": get("tier1", "A6_deepsc_csi_16.8M", "Rayleigh"),
        "A7 DeepSC FLOP-matched": get("tier1", "A7_flop_matched", "Rayleigh"),
        "B3 AT-DeepSC": get("tier2", "B3_at_deepsc", "Rayleigh"),
    }
    awgn = {"A0 DeepSC 10.58M": merge(get("tier0", "baseline", "AWGN", "default"), get("tier1", "baseline", "AWGN")),
            "A3 full SCPC": merge(get("tier0", "scpc", "AWGN", "tau0.6"), get("tier1", "scpc", "AWGN")),
            "A5 DeepSC 16.84M": get("tier1", "pm16", "AWGN")}
    abl = []
    for ch, fams in (("Rayleigh", fam), ("AWGN", awgn)):
        for name, d in fams.items():
            for snr in SNRS:
                v = [d[s][snr]["exact_match"] for s in d if snr in d[s]]
                ta = [d[s][snr].get("token_accuracy") for s in d if snr in d[s]]
                if v:
                    abl.append({"channel": ch, "model": name, "snr_db": snr, "n_seeds": len(v), "em_mean": float(np.mean(v)),
                                "em_sd": float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"),
                                "token_acc_mean": float(np.nanmean([float(x) for x in ta if x not in (None, "")])) if ta else float("nan")})
    write_csv(os.path.join(A, "ablation_table.csv"), abl)
    report += ["## Ablation and matched baselines (exact match, mean over seeds)\n",
               md_table(abl, ["channel", "model", "snr_db", "n_seeds", "em_mean", "em_sd", "token_acc_mean"])]
    comps = [("A3 full SCPC", "A0 DeepSC 10.58M"), ("A1 +Tx protection only", "A0 DeepSC 10.58M"),
             ("A2 +Rx correction only", "A0 DeepSC 10.58M"), ("A3 full SCPC", "A1 +Tx protection only"),
             ("A3 full SCPC", "A2 +Rx correction only"), ("A3 full SCPC", "A4 SCPC, context zero"),
             ("A3 full SCPC", "A5 DeepSC 16.84M"), ("A3 full SCPC", "A6 DeepSC-CSI 16.8M"),
             ("A3 full SCPC", "A7 DeepSC FLOP-matched"), ("A3 full SCPC", "B3 AT-DeepSC"),
             ("A6 DeepSC-CSI 16.8M", "A5 DeepSC 16.84M"), ("A5b DeepSC 13.47M", "A0 DeepSC 10.58M"),
             ("A5 DeepSC 16.84M", "A5b DeepSC 13.47M")]
    pr = []
    for x, y in comps:
        pr += [{"comparison": f"{x} - {y}", "channel": "Rayleigh", **r} for r in paired(fam[x], fam[y])]
    pr += [{"comparison": "A3 full SCPC - A5 DeepSC 16.84M", "channel": "AWGN", **r} for r in paired(awgn["A3 full SCPC"], awgn["A5 DeepSC 16.84M"])]
    pr += [{"comparison": "A3 full SCPC - A0 DeepSC 10.58M", "channel": "AWGN", **r} for r in paired(awgn["A3 full SCPC"], awgn["A0 DeepSC 10.58M"])]
    write_csv(os.path.join(A, "paired_comparisons.csv"), pr)
    report += ["## Paired comparisons (seed-level, 95% t-CI)\n", md_table(pr, cols)]
    g4a = [r for r in pr if r["comparison"] == "A3 full SCPC - A6 DeepSC-CSI 16.8M"]
    g4b = [r for r in pr if r["comparison"] == "A3 full SCPC - A7 DeepSC FLOP-matched"]
    gates["G4_architecture_gain"] = (gate(g4a, [10, 15, 20]) and gate(g4b, [10, 15, 20])) if (g4a and g4b) else None

    eq = []
    for y in ("A5 DeepSC 16.84M", "A6 DeepSC-CSI 16.8M", "A7 DeepSC FLOP-matched"):
        for snr in SNRS:
            seeds = sorted(set(fam["A3 full SCPC"]) & set(fam[y]))
            d = [fam["A3 full SCPC"][s][snr]["exact_match"] - fam[y][s][snr]["exact_match"] for s in seeds
                 if snr in fam["A3 full SCPC"][s] and snr in fam[y][s]]
            if len(d) < 2:
                continue
            st = paired_seed_summary(d)
            row = {"comparison": f"A3 - {y}", "snr_db": snr, "n_seeds": len(d), "mean_diff": st["mean"],
                   "ci90_low": st["ci90"][0], "ci90_high": st["ci90"][1], "smallest_equivalence_margin": tost(d, 1)["smallest_margin"],
                   "mde80": mde80(st["sd"], len(d))}
            for delta in (0.01, 0.015, 0.02):
                row[f"equivalent_at_{delta}"] = tost(d, delta)["equivalent"]
                row[f"seeds_needed_{delta}"] = seeds_for_tost(st["sd"], delta)
            eq.append(row)
    write_csv(os.path.join(A, "equivalence_tost.csv"), eq)
    g5 = [r for r in eq if r["comparison"] == "A3 - A5 DeepSC 16.84M"]
    gates["G5_equivalent_to_pm16_at_0.015"] = all(r["equivalent_at_0.015"] for r in g5) if g5 else None
    report += ["## Equivalence (TOST, 90% CI)\n", md_table(eq, ["comparison", "snr_db", "n_seeds", "mean_diff", "ci90_low", "ci90_high",
                                                               "smallest_equivalence_margin", "equivalent_at_0.015", "seeds_needed_0.015", "mde80"])]

    # ---- Tier 3 ---------------------------------------------------------------
    t3 = []
    for fm in ("scpc", "baseline", "pm16"):
        for tag in ("tokrho0.999", "tokrho0.99", "tokrho0.95"):
            t3 += [{"family": fm, "condition": tag, **r} for r in paired(get("tier3", fm, "Rayleigh", tag), get("tier3", fm, "Rayleigh", "tokrho1_ref"), snrs=[10, 20])]
    write_csv(os.path.join(A, "T3_intra_sentence_fading.csv"), t3)
    report += ["## Tier 3 intra-sentence fading (difference to block fading)\n",
               md_table(t3, ["family", "condition", "snr_db", "n_seeds", "mean_diff", "ci95_low", "ci95_high", "resolved"])]
    prof = load_json(os.path.join(R, "tier3", "profile", "complexity_r2.json"))
    if prof:
        report += ["## Complexity profile (R2 protocol)\n", "```\n", str(prof), "\n```\n"]

    # ---- decision ------------------------------------------------------------
    t0 = [gates.get(k) for k in ("G1_receiver_correction_useful", "G2_tx_uses_csi", "G3_tx_protection_active")]
    gates["tier0_verdict"] = ("MODULES INACTIVE: reposition title/claims before Tier 1" if t0 == [False, False, False]
                              else "at least one module active: run Tier 1 for the ablation")
    save_json(os.path.join(A, "decision_gates.json"), gates)
    report.insert(1, "## Decision gates (pre-registered)\n" + "\n".join(f"- {k}: **{v}**" for k, v in gates.items()) + "\n")
    with open(os.path.join(A, "REPORT_R2.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(report))
    print(open(os.path.join(A, "REPORT_R2.md"), encoding="utf-8").read()[:4000])


if __name__ == "__main__":
    main()
