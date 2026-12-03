#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from receiver_correction.pipeline import teacher_forcing_forward
from scripts.receiver_correction.common import build_model, load_vocab, save_json


def parse_args():
    p = argparse.ArgumentParser(description="Profile end-to-end and receiver-corrector complexity")
    p.add_argument("--data-root", required=True)
    p.add_argument("--backbone-checkpoint", required=True)
    p.add_argument("--corrector-checkpoint", default=None)
    p.add_argument("--variant", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--protocol-config", default=None)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--sequence-length", type=int, default=30)
    p.add_argument("--snr-db", type=float, default=10.0)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--repeats", type=int, default=200)
    return p.parse_args()


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure(fn, device, warmup, repeats):
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        sync(device)
        values = []
        for _ in range(repeats):
            start = time.perf_counter()
            fn()
            sync(device)
            values.append((time.perf_counter() - start) * 1000.0)
    tensor = torch.tensor(values)
    return {
        "mean": statistics.mean(values),
        "std": statistics.pstdev(values),
        "p50": float(tensor.quantile(0.50).item()),
        "p95": float(tensor.quantile(0.95).item()),
    }


def profile_flops(fn, device):
    try:
        activities = [torch.profiler.ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.no_grad(), torch.profiler.profile(activities=activities, with_flops=True) as prof:
            fn()
        return int(sum(getattr(item, "flops", 0) or 0 for item in prof.key_averages()))
    except Exception:
        return 0


def main():
    args = parse_args()
    protocol = {}
    if args.protocol_config:
        with open(args.protocol_config, "r", encoding="utf-8") as handle:
            protocol = json.load(handle)
    variant = None if args.variant == "baseline" else args.variant
    model, model_cfg, _ = build_model(
        args.data_root,
        args.backbone_checkpoint,
        args.corrector_checkpoint,
        variant,
        threshold=float(protocol.get("confidence_threshold", 0.95)),
        temperature=float(protocol.get("confidence_temperature", 1.0)),
        random_gate_rate=float(protocol.get("random_gate_rate", 0.70)),
    )
    device = next(model.parameters()).device
    token_to_idx, vocab_size, pad_idx, start_idx, end_idx = load_vocab(args.data_root)
    length = min(args.sequence_length, model_cfg.max_length)
    src = torch.randint(3, vocab_size, (args.batch_size, length), device=device)
    src[:, 0] = start_idx
    src[:, -1] = end_idx
    criterion = nn.CrossEntropyLoss(reduction="none")

    def full_forward():
        return teacher_forcing_forward(
            model, src, src, args.snr_db, pad_idx, criterion,
            lambda_harm=0.0, lambda_delta=0.0,
        )

    # Receiver-corrector-only input uses the same batch, length and vocabulary.
    logits = torch.randn(args.batch_size, length - 1, vocab_size, device=device)
    padding = torch.zeros(args.batch_size, length - 1, dtype=torch.bool, device=device)

    def corrector_forward():
        if model.corrector is None:
            return logits
        return model.corrector(logits, padding)[0]

    full_latency = measure(full_forward, device, args.warmup, args.repeats)
    corrector_latency = measure(corrector_forward, device, args.warmup, args.repeats)
    base_params = sum(p.numel() for p in model.base.parameters())
    corrector_params = sum(p.numel() for p in model.corrector.parameters()) if model.corrector else 0
    payload = {
        "method": args.variant,
        "device": str(device),
        "batch_size": args.batch_size,
        "sequence_length": length,
        "base_parameters": base_params,
        "corrector_parameters": corrector_params,
        "total_active_parameters": base_params + corrector_params,
        "parameter_overhead_percent": 100.0 * corrector_params / max(base_params, 1),
        "full_forward_flops": profile_flops(full_forward, device),
        "corrector_only_flops": profile_flops(corrector_forward, device),
        "full_latency_ms_mean": full_latency["mean"],
        "full_latency_ms_std": full_latency["std"],
        "full_latency_ms_p50": full_latency["p50"],
        "full_latency_ms_p95": full_latency["p95"],
        "corrector_latency_ms_mean": corrector_latency["mean"],
        "corrector_latency_ms_p50": corrector_latency["p50"],
        "corrector_latency_ms_p95": corrector_latency["p95"],
        "warmup": args.warmup,
        "repeats": args.repeats,
    }
    save_json(args.out_json, payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
