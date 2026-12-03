#!/usr/bin/env python3
"""Complexity profile with the legacy model class, and choice of the FLOP-matched DeepSC (A7).

R1 protocol (legacy profile_complexity.py): batch 1, length 30, SNR 10 dB, 30 warm-up, 200 timed
passes of ONE teacher-forced forward (channel sampling included), cuda.synchronize + perf_counter,
FLOPs from torch.profiler(with_flops=True). R2 adds: full greedy decoding to max_length (what a
receiver executes), CPU timing, and the hardware/software record.

  python r2/profile_r2.py --paths r2/paths.json --out-dir <out>/tier3/profile
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from r2.common import load_paths, save_json, write_csv  # noqa: E402

REF_BASE_FLOPS = 289.0e6       # R1 Table 7, DeepSC 10.58M
REF_SCPC_FLOPS = 638.359363e6  # R1 Table 7, full SCPC 16.75M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--devices", nargs="+", default=["cuda", "cpu"])
    ap.add_argument("--tolerance", type=float, default=0.05)
    ap.add_argument("--paper-set", action="store_true",
                    help="profile every model of the revised paper (A0-A7, B3) and skip the A7 selection")
    a = ap.parse_args()
    cfg = load_paths(a.paths)
    L = os.path.abspath(cfg["legacy_root"])
    sys.path.insert(0, L)
    os.environ["R2_OVERRIDES"] = json.dumps({"film": False})
    import torch
    from r2 import legacy_patch
    legacy_patch._patch_model_class()
    import reviewer_revision.model as rm
    from reviewer_revision.config import ChannelConfig, ModelConfig
    from reviewer_revision.pipeline import greedy_decode_revision, teacher_forcing_forward

    vocab = json.load(open(os.path.join(cfg["data_root"], "europarl", "vocab.json"), encoding="utf-8"))["token_to_idx"]
    V, pad, start = len(vocab), vocab.get("<PAD>", 0), vocab.get("<START>", 1)
    crit = torch.nn.CrossEntropyLoss(reduction="none")

    def build(Lr, d, dff, prot=False, corr=False, film=False, calib_T=None):
        legacy_patch.OV["film"] = film
        mc = ModelConfig(num_layers=Lr, d_model=d, dff=dff, alpha=0.4, confidence_threshold=0.6)
        m = rm.ReviewerRevisionDeepSC(V, V, mc, ChannelConfig(channel="Rayleigh"), use_protection=prot, use_corrector=corr)
        if calib_T:
            m.semantic_corrector.set_temperature(calib_T)
        return m.eval()

    def active(m, prot, corr, film):
        n = sum(p.numel() for p in m.base.parameters())
        if prot:
            n += sum(p.numel() for p in m.semantic_protection.parameters()) + sum(p.numel() for p in m.context_encoder.tx_encoder.parameters())
        if corr:
            n += sum(p.numel() for p in m.semantic_corrector.parameters()) + sum(p.numel() for p in m.context_encoder.rx_encoder.parameters())
        if film:
            n += sum(p.numel() for p in m.r2_tx_film.parameters()) + sum(p.numel() for p in m.r2_rx_film.parameters())
        return n

    def run_profile(m, dev, ctx, warm=30, rep=200, greedy=True):
        m = m.to(dev)
        src = torch.randint(4, min(V, 1000), (1, 30), device=dev)
        src[:, 0] = start
        sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)

        def tf():
            teacher_forcing_forward(m, src, src, 10.0, pad, crit, 0.0, 0.0, 0.0, context_mode=ctx)

        def gr():
            greedy_decode_revision(m, src, 10.0, m.model_config.max_length, pad, start, context_mode=ctx)

        def timed(fn, w, r):
            v = []
            with torch.no_grad():
                for _ in range(w):
                    fn()
                for _ in range(r):
                    sync()
                    t = time.perf_counter()
                    fn()
                    sync()
                    v.append((time.perf_counter() - t) * 1e3)
            v = np.asarray(v)
            return {"mean": float(v.mean()), "std": float(v.std()), "p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95))}

        acts = [torch.profiler.ProfilerActivity.CPU] + ([torch.profiler.ProfilerActivity.CUDA] if dev.type == "cuda" else [])
        with torch.no_grad(), torch.profiler.profile(activities=acts, with_flops=True) as prof:
            tf()
        out = {"flops_tf": int(sum(getattr(e, "flops", 0) or 0 for e in prof.key_averages())), "tf": timed(tf, warm, rep)}
        if greedy:
            out["greedy"] = timed(gr, max(3, warm // 10), max(20, rep // 10))
        return out

    models = {"DeepSC 10.58M": (4, 128, 512, False, False, False, "zero"),
              "DeepSC 13.47M": (4, 160, 512, False, False, False, "zero"),
              "DeepSC 16.84M": (4, 192, 640, False, False, False, "zero"),
              "DeepSC-CSI 16.8M (A6)": (4, 192, 640, False, False, True, "causal"),
              "SCPC 16.75M": (4, 128, 512, True, True, False, "causal")}
    if a.paper_set:
        models = {"A0 DeepSC 10.58M": (4, 128, 512, False, False, False, "zero"),
                  "A1 DeepSC + Tx protection": (4, 128, 512, True, False, False, "causal"),
                  "A2 DeepSC + Rx correction": (4, 128, 512, False, True, False, "causal"),
                  "A3 SCPC-DeepSC 16.75M": (4, 128, 512, True, True, False, "causal"),
                  "A4 SCPC-DeepSC zero context": (4, 128, 512, True, True, False, "zero"),
                  "A5b DeepSC 13.47M": (4, 160, 512, False, False, False, "zero"),
                  "A5 DeepSC 16.84M": (4, 192, 640, False, False, False, "zero"),
                  "A6 DeepSC-CSI 16.89M": (4, 192, 640, False, False, True, "causal"),
                  "A7 DeepSC FLOP-matched 21.60M": (4, 240, 640, False, False, False, "zero"),
                  # B3 has the DeepSC 10.58M inference graph: adversarial training changes only the weights
                  "B3 AT-DeepSC 10.58M": (4, 128, 512, False, False, False, "zero")}
    env = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "cpu": platform.processor(), "os": platform.platform(), "threads": torch.get_num_threads()}
    rows = []
    for dn in a.devices:
        if dn == "cuda" and not torch.cuda.is_available():
            continue
        dev = torch.device(dn)
        for name, (Lr, d, f, pr, co, fi, ctx) in models.items():
            torch.manual_seed(0)
            m = build(Lr, d, f, pr, co, fi)
            r = run_profile(m, dev, ctx, rep=200 if dn == "cuda" else 50)
            rows.append({"model": name, "device": dn, "active_params": active(m, pr, co, fi), "flops_tf": r["flops_tf"],
                         **{f"tf_{k}_ms": v for k, v in r["tf"].items()}, **{f"greedy_{k}_ms": v for k, v in r["greedy"].items()}})
            print(rows[-1], flush=True)
    base = next((r["flops_tf"] for r in rows if r["model"] in ("DeepSC 10.58M", "A0 DeepSC 10.58M")), None)
    scpc = next((r["flops_tf"] for r in rows if r["model"] in ("SCPC 16.75M", "A3 SCPC-DeepSC 16.75M")), None)
    res = {"env": env, "protocol": "batch 1, length 30, SNR 10 dB; tf = one teacher-forced forward incl. channel sampling "
                                   "(R1 definition); greedy = autoregressive decoding to max_length",
           "flops_base_measured": base, "flops_scpc_measured": scpc,
           "CP_P1": "PASS" if base and scpc and abs(base / REF_BASE_FLOPS - 1) < 0.02 and abs(scpc / REF_SCPC_FLOPS - 1) < 0.02
           else "CHECK: FLOPs differ from R1 Table 7 by > 2%"}
    if a.paper_set:
        write_csv(os.path.join(a.out_dir, "complexity_paper.csv"), rows)
        save_json(os.path.join(a.out_dir, "complexity_paper.json"), res)
        print(res["CP_P1"])
        return
    target = scpc or REF_SCPC_FLOPS
    cands = []
    dev = torch.device("cpu")
    # 8-layer DeepSC diverged with the locked recipe in phase 1 (E2 v1): depth <= 6 only
    for Lr, d, f in itertools.product([4, 5, 6], [192, 208, 224, 240, 256], [512, 640, 768, 1024]):
        m = build(Lr, d, f)
        src = torch.randint(4, min(V, 1000), (1, 30))
        src[:, 0] = start
        with torch.no_grad(), torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], with_flops=True) as prof:
            teacher_forcing_forward(m, src, src, 10.0, pad, crit, 0.0, 0.0, 0.0, context_mode="zero")
        fl = int(sum(getattr(e, "flops", 0) or 0 for e in prof.key_averages()))
        cands.append({"L": Lr, "d_model": d, "dff": f, "active_params": active(m, False, False, False), "flops_tf": fl, "rel_err": fl / target - 1})
    cands.sort(key=lambda c: (abs(c["rel_err"]) > a.tolerance, c["L"], abs(c["rel_err"])))
    res["flop_matched"] = {"target_flops": target, **cands[0], "within_tolerance": abs(cands[0]["rel_err"]) <= a.tolerance}
    write_csv(os.path.join(a.out_dir, "flop_matched_candidates.csv"), cands)
    write_csv(os.path.join(a.out_dir, "complexity_r2.csv"), rows)
    save_json(os.path.join(a.out_dir, "complexity_r2.json"), res)
    print(json.dumps({k: res[k] for k in ("CP_P1", "flop_matched")}, indent=1))


if __name__ == "__main__":
    main()
