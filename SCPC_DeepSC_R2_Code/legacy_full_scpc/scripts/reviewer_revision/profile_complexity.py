#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from dataclasses import fields

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from reviewer_revision.config import ChannelConfig, ModelConfig
from reviewer_revision.model import ReviewerRevisionDeepSC
from reviewer_revision.pipeline import teacher_forcing_forward


def parse_args():
    p = argparse.ArgumentParser(description="Profile parameters, FLOPs, and latency")
    p.add_argument("--data-root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--sequence-length", type=int, default=30)
    p.add_argument("--snr-db", type=float, default=10.0)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--repeats", type=int, default=200)
    return p.parse_args()


def build_dataclass(cls, payload):
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in payload.items() if k in names})


def count_parameters(module):
    return sum(p.numel() for p in module.parameters())


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model_cfg = build_dataclass(ModelConfig, checkpoint["model_config"])
    channel_cfg = build_dataclass(ChannelConfig, checkpoint["channel_config"])
    with open(os.path.join(args.data_root, "europarl", "vocab.json"), "r", encoding="utf-8") as handle:
        token_to_idx = json.load(handle)["token_to_idx"]
    vocab_size = len(token_to_idx)
    pad_idx = token_to_idx.get("<PAD>", token_to_idx.get("", 0))
    method = checkpoint["method"]
    model = ReviewerRevisionDeepSC(
        vocab_size,
        vocab_size,
        model_cfg,
        channel_cfg,
        use_protection=method in {"tx_only", "no_context_full", "scpc_full"},
        use_corrector=method in {"rx_only", "no_context_full", "scpc_full"},
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    context_mode = checkpoint.get("context_mode", "causal")
    sequence_length = min(args.sequence_length, model_cfg.max_length)
    src = torch.randint(3, vocab_size, (args.batch_size, sequence_length), device=device)
    src[:, 0] = token_to_idx.get("<START>", 1)
    src[:, -1] = token_to_idx.get("<END>", 2)
    criterion = nn.CrossEntropyLoss(reduction="none")

    def forward_once():
        return teacher_forcing_forward(
            model,
            src,
            src,
            args.snr_db,
            pad_idx,
            criterion,
            0.0,
            0.0,
            0.0,
            context_mode=context_mode,
        )

    with torch.no_grad():
        for _ in range(args.warmup):
            forward_once()
        synchronize(device)
        times = []
        for _ in range(args.repeats):
            started = time.perf_counter()
            forward_once()
            synchronize(device)
            times.append((time.perf_counter() - started) * 1000.0)

    profiler_flops = 0
    try:
        activities = [torch.profiler.ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.no_grad(), torch.profiler.profile(activities=activities, with_flops=True) as prof:
            forward_once()
        profiler_flops = int(sum(getattr(item, "flops", 0) or 0 for item in prof.key_averages()))
    except Exception:
        profiler_flops = 0

    module_parameters = {
        "base": count_parameters(model.base),
        "tx_context_encoder": count_parameters(model.context_encoder.tx_encoder),
        "rx_context_encoder": count_parameters(model.context_encoder.rx_encoder),
        "protection": count_parameters(model.semantic_protection),
        "corrector": count_parameters(model.semantic_corrector),
        "stored_total": count_parameters(model),
    }
    active_total = module_parameters["base"]
    if model.use_protection:
        active_total += module_parameters["tx_context_encoder"] + module_parameters["protection"]
    if model.use_corrector:
        active_total += module_parameters["rx_context_encoder"] + module_parameters["corrector"]
    payload = {
        "method": method,
        "device": str(device),
        "batch_size": args.batch_size,
        "sequence_length": sequence_length,
        "active_parameters": active_total,
        "module_parameters": module_parameters,
        "profiler_flops_per_forward": profiler_flops,
        "latency_ms_mean": statistics.mean(times),
        "latency_ms_std": statistics.pstdev(times),
        "latency_ms_p50": float(torch.tensor(times).quantile(0.50).item()),
        "latency_ms_p95": float(torch.tensor(times).quantile(0.95).item()),
        "warmup": args.warmup,
        "repeats": args.repeats,
    }
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    csv_path = os.path.splitext(args.out_json)[0] + ".csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[k for k, v in payload.items() if not isinstance(v, dict)])
        writer.writeheader()
        writer.writerow({k: v for k, v in payload.items() if not isinstance(v, dict)})
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
