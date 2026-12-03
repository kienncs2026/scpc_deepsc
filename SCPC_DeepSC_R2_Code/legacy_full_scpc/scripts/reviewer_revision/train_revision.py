#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from reviewer_revision.config import ChannelConfig, ModelConfig, TrainingConfig
from reviewer_revision.data import build_data_bundle, save_split_manifest
from reviewer_revision.model import ReviewerRevisionDeepSC
from reviewer_revision.pipeline import teacher_forcing_forward


def initialize_parameters(model):
    for parameter in model.parameters():
        if parameter.dim() > 1:
            nn.init.xavier_uniform_(parameter)
    return model


METHODS = {
    "baseline": {"use_protection": False, "use_corrector": False, "context_mode": "zero"},
    "tx_only": {"use_protection": True, "use_corrector": False, "context_mode": "causal"},
    "rx_only": {"use_protection": False, "use_corrector": True, "context_mode": "causal"},
    "no_context_full": {"use_protection": True, "use_corrector": True, "context_mode": "zero"},
    "scpc_full": {"use_protection": True, "use_corrector": True, "context_mode": "causal"},
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train reviewer-revision SCPC-DeepSC")
    p.add_argument("--data-root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--method", choices=METHODS, default="scpc_full")
    p.add_argument("--channel", choices=["AWGN", "Rayleigh", "Rician"], default="Rayleigh")
    p.add_argument("--csi-mode", choices=["perfect", "estimated", "none"], default="estimated")
    p.add_argument("--pilot-symbols", type=int, default=8)
    p.add_argument("--feedback-bits", type=int, default=4)
    p.add_argument("--feedback-delay", type=int, default=0)
    p.add_argument("--temporal-rho", type=float, default=0.95)
    p.add_argument("--rician-k", type=float, default=3.0)
    p.add_argument("--target-power", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split-seed", type=int, default=2026)
    p.add_argument("--validation-fraction", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--train-snr-list", nargs="+", type=float, default=[0, 5, 10, 15, 20])
    p.add_argument("--validation-snr-list", nargs="+", type=float, default=[0, 5, 10, 15, 20])
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--dff", type=int, default=512)
    p.add_argument("--num-heads", type=int, default=8)
    p.add_argument("--max-length", type=int, default=32)
    p.add_argument("--context-dim", type=int, default=32)
    p.add_argument("--protection-hidden-dim", type=int, default=128)
    p.add_argument("--corrector-layers", type=int, default=2)
    p.add_argument("--alpha", type=float, default=0.3)
    p.add_argument("--scale-min", type=float, default=0.5)
    p.add_argument("--scale-max", type=float, default=1.5)
    p.add_argument("--confidence-threshold", type=float, default=0.95)
    p.add_argument("--lambda-correction", type=float, default=0.5)
    p.add_argument("--lambda-protection", type=float, default=0.02)
    p.add_argument("--lambda-gate", type=float, default=0.01)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_vocab(data_root: str) -> tuple[dict, int, int]:
    path = os.path.join(data_root, "europarl", "vocab.json")
    with open(path, "r", encoding="utf-8") as handle:
        vocab = json.load(handle)
    token_to_idx = vocab["token_to_idx"]
    pad_idx = token_to_idx.get("<PAD>", token_to_idx.get("", 0))
    return token_to_idx, len(token_to_idx), pad_idx


def configure_trainable_parameters(model: ReviewerRevisionDeepSC, method: str) -> None:
    cfg = METHODS[method]
    for parameter in model.parameters():
        parameter.requires_grad = True
    if not cfg["use_protection"]:
        for parameter in model.semantic_protection.parameters():
            parameter.requires_grad = False
        for parameter in model.context_encoder.tx_encoder.parameters():
            parameter.requires_grad = False
    if not cfg["use_corrector"]:
        for parameter in model.semantic_corrector.parameters():
            parameter.requires_grad = False
        for parameter in model.context_encoder.rx_encoder.parameters():
            parameter.requires_grad = False
    if cfg["context_mode"] == "zero":
        for parameter in model.context_encoder.parameters():
            parameter.requires_grad = False


def checkpoint_payload(model, optimizer, epoch, best_validation, args, model_cfg, channel_cfg, train_cfg):
    return {
        "state_dict": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch,
        "best_validation": best_validation,
        "method": args.method,
        "model_config": asdict(model_cfg),
        "channel_config": asdict(channel_cfg),
        "training_config": asdict(train_cfg),
        "context_mode": METHODS[args.method]["context_mode"],
    }


@torch.no_grad()
def validation_loss(model, loader, snr_list, pad_idx, criterion, train_cfg, context_mode, seed):
    model.eval()
    values = []
    # fork_rng isolates the deterministic validation reseeding from the global
    # RNG stream. Without it, torch.manual_seed inside this loop leaves the
    # global RNG in the SAME state after every epoch, so every training epoch
    # would replay an identical channel fading/noise sequence.
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        for snr_index, snr in enumerate(snr_list):
            for batch_index, sentences in enumerate(loader):
                eval_seed = seed * 100000 + snr_index * 1000 + batch_index
                torch.manual_seed(eval_seed)
                torch.cuda.manual_seed_all(eval_seed)
                sentences = sentences.to(next(model.parameters()).device)
                output = teacher_forcing_forward(
                    model,
                    sentences,
                    sentences,
                    snr,
                    pad_idx,
                    criterion,
                    train_cfg.lambda_correction if model.use_corrector else 0.0,
                    train_cfg.lambda_protection if model.use_protection else 0.0,
                    train_cfg.lambda_gate if model.use_corrector else 0.0,
                    context_mode=context_mode,
                )
                values.append(float(output.total.item()))
    return float(np.mean(values))


def append_history_csv(path: str, row: dict) -> None:
    exists = os.path.isfile(path)
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    args = parse_args()
    if args.force and os.path.isdir(args.out_dir):
        import shutil
        shutil.rmtree(args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    setup_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_cfg = ModelConfig(
        num_layers=args.num_layers,
        d_model=args.d_model,
        dff=args.dff,
        num_heads=args.num_heads,
        max_length=args.max_length,
        context_dim=args.context_dim,
        protection_hidden_dim=args.protection_hidden_dim,
        corrector_layers=args.corrector_layers,
        alpha=args.alpha,
        scale_min=args.scale_min,
        scale_max=args.scale_max,
        confidence_threshold=args.confidence_threshold,
    )
    channel_cfg = ChannelConfig(
        channel=args.channel,
        target_power=args.target_power,
        pilot_symbols=args.pilot_symbols,
        rician_k=args.rician_k,
        csi_mode=args.csi_mode,
        feedback_bits=args.feedback_bits,
        feedback_delay=args.feedback_delay,
        temporal_rho=args.temporal_rho,
    )
    train_cfg = TrainingConfig(
        seed=args.seed,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        lambda_correction=args.lambda_correction,
        lambda_protection=args.lambda_protection,
        lambda_gate=args.lambda_gate,
        validation_fraction=args.validation_fraction,
        split_seed=args.split_seed,
        train_snr_list=tuple(args.train_snr_list),
        validation_snr_list=tuple(args.validation_snr_list),
    )

    tokens, vocab_size, pad_idx = load_vocab(args.data_root)
    data = build_data_bundle(
        args.data_root,
        args.batch_size,
        args.validation_fraction,
        args.split_seed,
        args.num_workers,
    )
    save_split_manifest(
        os.path.join(args.out_dir, "split_manifest.json"),
        data.train_indices,
        data.validation_indices,
        args.split_seed,
    )

    method_cfg = METHODS[args.method]
    model = ReviewerRevisionDeepSC(
        vocab_size,
        vocab_size,
        model_cfg,
        channel_cfg,
        use_protection=method_cfg["use_protection"],
        use_corrector=method_cfg["use_corrector"],
    ).to(device)
    initialize_parameters(model)
    configure_trainable_parameters(model, args.method)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        betas=(0.9, 0.98),
        eps=1e-8,
        weight_decay=args.weight_decay,
    )
    criterion = nn.CrossEntropyLoss(reduction="none")

    config_payload = {
        "method": args.method,
        "method_config": method_cfg,
        "model_config": asdict(model_cfg),
        "channel_config": asdict(channel_cfg),
        "training_config": asdict(train_cfg),
        "device": str(device),
        "vocab_size": vocab_size,
    }
    with open(os.path.join(args.out_dir, "run_config.json"), "w", encoding="utf-8") as handle:
        json.dump(config_payload, handle, indent=2)

    start_epoch = 0
    best_validation = float("inf")
    last_path = os.path.join(args.out_dir, "checkpoint_last.pt")
    if args.resume and os.path.isfile(last_path) and not args.force:
        payload = torch.load(last_path, map_location=device)
        model.load_state_dict(payload["state_dict"])
        optimizer.load_state_dict(payload["optimizer_state"])
        start_epoch = int(payload["epoch"])
        best_validation = float(payload["best_validation"])
        print(f"[RESUME] epoch={start_epoch} best_validation={best_validation:.6f}")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        running = {"total": 0.0, "base": 0.0, "correction": 0.0, "protection": 0.0, "gate": 0.0}
        n_batches = 0
        started = time.time()
        progress = tqdm(data.train_loader, desc=f"[{args.method}/{args.channel}/s{args.seed}] E{epoch+1}")
        for sentences in progress:
            sentences = sentences.to(device)
            snr = random.choice(args.train_snr_list)
            optimizer.zero_grad(set_to_none=True)
            output = teacher_forcing_forward(
                model,
                sentences,
                sentences,
                snr,
                pad_idx,
                criterion,
                args.lambda_correction if model.use_corrector else 0.0,
                args.lambda_protection if model.use_protection else 0.0,
                args.lambda_gate if model.use_corrector else 0.0,
                context_mode=method_cfg["context_mode"],
            )
            output.total.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            optimizer.step()
            running["total"] += float(output.total.item())
            running["base"] += float(output.base.item())
            running["correction"] += float(output.correction.item())
            running["protection"] += float(output.protection.item())
            running["gate"] += float(output.gate.item())
            n_batches += 1
            progress.set_postfix(loss=f"{output.total.item():.4f}", snr=snr)

        val = validation_loss(
            model,
            data.validation_loader,
            args.validation_snr_list,
            pad_idx,
            criterion,
            train_cfg,
            method_cfg["context_mode"],
            args.seed,
        )
        row = {
            "epoch": epoch + 1,
            "train_total": running["total"] / max(n_batches, 1),
            "train_base": running["base"] / max(n_batches, 1),
            "train_correction": running["correction"] / max(n_batches, 1),
            "train_protection": running["protection"] / max(n_batches, 1),
            "train_gate": running["gate"] / max(n_batches, 1),
            "validation_total": val,
            "epoch_seconds": time.time() - started,
        }
        append_history_csv(os.path.join(args.out_dir, "train_history.csv"), row)
        payload = checkpoint_payload(model, optimizer, epoch + 1, min(best_validation, val), args, model_cfg, channel_cfg, train_cfg)
        torch.save(payload, last_path)
        if val < best_validation:
            best_validation = val
            payload["best_validation"] = val
            torch.save(payload, os.path.join(args.out_dir, "best_model.pt"))
        print(
            f"[DONE] epoch={epoch+1} train={row['train_total']:.6f} "
            f"validation={val:.6f} best={best_validation:.6f}"
        )


if __name__ == "__main__":
    main()
