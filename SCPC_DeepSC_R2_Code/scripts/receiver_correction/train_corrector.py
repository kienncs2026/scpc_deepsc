#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from receiver_correction.config import CorrectorConfig, CorrectorTrainingConfig
from receiver_correction.model import ReceiverCorrectionDeepSC
from receiver_correction.pipeline import teacher_forcing_forward
from reviewer_revision.data import build_data_bundle, save_split_manifest
from scripts.receiver_correction.common import (
    file_sha256,
    initialize_corrector,
    load_backbone_metadata,
    load_vocab,
    save_json,
    set_seed,
)

VARIANTS = [
    "confidence_gate_only",
    "always_on_control",
    "rate_matched_random_control",
    "confidence_full",  # diagnostic/backward compatibility only
]


def parse_args():
    p = argparse.ArgumentParser(
        description="Continue or train a receiver-only corrector with convergence locks"
    )
    p.add_argument("--data-root", required=True)
    p.add_argument("--backbone-checkpoint", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-epochs", type=int, default=80)
    p.add_argument("--min-epochs", type=int, default=50)
    p.add_argument("--early-stopping-patience", type=int, default=10)
    p.add_argument("--min-relative-improvement", type=float, default=1e-4)
    p.add_argument("--convergence-window", type=int, default=5)
    p.add_argument("--convergence-tolerance", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--lambda-harm", type=float, default=0.5)
    p.add_argument("--lambda-delta", type=float, default=1e-4)
    p.add_argument("--corrector-d-model", type=int, default=64)
    p.add_argument("--corrector-layers", type=int, default=1)
    p.add_argument("--corrector-heads", type=int, default=4)
    p.add_argument("--corrector-ff-dim", type=int, default=256)
    p.add_argument("--confidence-threshold", type=float, default=0.60)
    p.add_argument("--temperature", type=float, default=0.75)
    p.add_argument("--validation-fraction", type=float, default=0.1)
    p.add_argument("--split-seed", type=int, default=2026)
    p.add_argument("--train-snr-list", nargs="+", type=float, default=[0, 5, 10, 15, 20])
    p.add_argument("--validation-snr-list", nargs="+", type=float, default=[0, 5, 10, 15, 20])
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--resume-checkpoint",
        default=None,
        help="Optional v5 checkpoint_last.pt or best_corrector.pt used when OUT_DIR is new",
    )
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def append_csv(path: str, row: dict) -> None:
    exists = os.path.isfile(path)
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def read_history(path: str) -> list[dict]:
    if not os.path.isfile(path):
        return []
    with open(path, "r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@torch.no_grad()
def validation_loss(model, loader, snrs, pad_idx, criterion, cfg, seed):
    model.eval()
    values = []
    for snr_index, snr in enumerate(snrs):
        for batch_index, sentences in enumerate(loader):
            matched_seed = seed * 100000 + snr_index * 1000 + batch_index
            torch.manual_seed(matched_seed)
            torch.cuda.manual_seed_all(matched_seed)
            sentences = sentences.to(next(model.parameters()).device)
            out = teacher_forcing_forward(
                model,
                sentences,
                sentences,
                snr,
                pad_idx,
                criterion,
                cfg.lambda_harm,
                cfg.lambda_delta,
            )
            values.append(float(out.total.item()))
    return float(np.mean(values))


def trailing_relative_improvement(history: list[dict], window: int) -> float:
    values = [float(row["validation_total"]) for row in history]
    if len(values) < 2 * window:
        return float("nan")
    previous = float(np.mean(values[-2 * window : -window]))
    recent = float(np.mean(values[-window:]))
    return (previous - recent) / max(abs(previous), 1e-12)


def main():
    args = parse_args()
    if args.force and os.path.isdir(args.out_dir):
        shutil.rmtree(args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    backbone_payload, model_cfg, channel_cfg = load_backbone_metadata(
        args.backbone_checkpoint, "Rayleigh"
    )
    _, vocab_size, pad_idx, _, _ = load_vocab(args.data_root)

    # Resolve the saved architecture before constructing the module. This permits
    # continuation even when v5 used non-default corrector dimensions.
    preexisting_last = os.path.join(args.out_dir, "checkpoint_last.pt")
    architecture_probe = None
    if args.resume and os.path.isfile(preexisting_last) and not args.force:
        architecture_probe = preexisting_last
    elif args.resume and args.resume_checkpoint and os.path.isfile(args.resume_checkpoint):
        architecture_probe = args.resume_checkpoint
    if architecture_probe:
        probe = torch.load(architecture_probe, map_location="cpu")
        saved_variant = probe.get("variant")
        if saved_variant and saved_variant != args.variant:
            raise ValueError(
                f"Resume variant mismatch: checkpoint={saved_variant}, requested={args.variant}"
            )
        saved_cfg = probe.get("corrector_config", {})
        args.corrector_d_model = int(saved_cfg.get("d_model", args.corrector_d_model))
        args.corrector_layers = int(saved_cfg.get("num_layers", args.corrector_layers))
        args.corrector_heads = int(saved_cfg.get("num_heads", args.corrector_heads))
        args.corrector_ff_dim = int(saved_cfg.get("ff_dim", args.corrector_ff_dim))

    corrector_cfg = CorrectorConfig(
        d_model=args.corrector_d_model,
        num_layers=args.corrector_layers,
        num_heads=args.corrector_heads,
        ff_dim=args.corrector_ff_dim,
        dropout=model_cfg.dropout,
        confidence_threshold=args.confidence_threshold,
        confidence_temperature=args.temperature,
        variant=args.variant,
    )
    train_cfg = CorrectorTrainingConfig(
        seed=args.seed,
        max_epochs=args.max_epochs,
        min_epochs=args.min_epochs,
        early_stopping_patience=args.early_stopping_patience,
        min_relative_improvement=args.min_relative_improvement,
        convergence_window=args.convergence_window,
        convergence_tolerance=args.convergence_tolerance,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        lambda_harm=args.lambda_harm,
        lambda_delta=args.lambda_delta,
        validation_fraction=args.validation_fraction,
        split_seed=args.split_seed,
        train_snr_list=tuple(args.train_snr_list),
        validation_snr_list=tuple(args.validation_snr_list),
    )
    model = ReceiverCorrectionDeepSC(
        vocab_size, vocab_size, model_cfg, channel_cfg, corrector_cfg
    ).to(device)
    model.load_frozen_backbone(backbone_payload)
    initialize_corrector(model.corrector)
    optimizer = torch.optim.Adam(
        model.corrector.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    criterion = nn.CrossEntropyLoss(reduction="none")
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

    history_path = os.path.join(args.out_dir, "train_history.csv")
    last_path = os.path.join(args.out_dir, "checkpoint_last.pt")
    best_path = os.path.join(args.out_dir, "best_corrector.pt")
    best = float("inf")
    best_epoch = 0
    start_epoch = 0
    patience_count = 0
    resumed_from = None

    resume_candidate = None
    if args.resume and os.path.isfile(last_path) and not args.force:
        resume_candidate = last_path
    elif args.resume and args.resume_checkpoint and os.path.isfile(args.resume_checkpoint):
        resume_candidate = args.resume_checkpoint

    if resume_candidate:
        state = torch.load(resume_candidate, map_location=device)
        saved_variant = state.get("variant")
        if saved_variant and saved_variant != args.variant:
            raise ValueError(
                f"Resume variant mismatch: checkpoint={saved_variant}, requested={args.variant}"
            )
        model.corrector.load_state_dict(state["corrector_state_dict"], strict=True)
        if "optimizer_state" in state:
            optimizer.load_state_dict(state["optimizer_state"])
        best = float(state.get("best_validation", float("inf")))
        best_epoch = int(state.get("best_epoch", state.get("epoch", 0)))
        start_epoch = int(state.get("epoch", 0))
        patience_count = int(state.get("epochs_without_meaningful_improvement", 0))
        resumed_from = os.path.abspath(resume_candidate)
        if resume_candidate != last_path:
            shutil.copy2(resume_candidate, last_path)
        if not os.path.isfile(best_path):
            # Fallback for archives that retained only one corrector checkpoint.
            # When v5 best_corrector.pt exists, the launcher copies it first.
            shutil.copy2(resume_candidate, best_path)
        print(
            f"[RESUME] source={resume_candidate} epoch={start_epoch} "
            f"best={best:.6f} best_epoch={best_epoch}"
        )

    # If a v5 history is copied beside the checkpoint, preserve it. Otherwise,
    # training continues with a new history beginning at the checkpoint epoch.
    existing_history = read_history(history_path)

    run_config = {
        "method": args.variant,
        "backbone_checkpoint": os.path.abspath(args.backbone_checkpoint),
        "backbone_sha256": file_sha256(args.backbone_checkpoint),
        "model_config": asdict(model_cfg),
        "channel_config": asdict(channel_cfg),
        "corrector_config": asdict(corrector_cfg),
        "training_config": asdict(train_cfg),
        "device": str(device),
        "backbone_frozen": True,
        "resume_source": resumed_from,
        "resume_start_epoch": start_epoch,
    }
    save_json(os.path.join(args.out_dir, "run_config.json"), run_config)

    early_stopped = False
    last_epoch = start_epoch
    for epoch in range(start_epoch, args.max_epochs):
        model.train()
        totals = {"total": 0.0, "corrected_ce": 0.0, "harm": 0.0, "delta": 0.0}
        n_batches = 0
        started = time.time()
        progress = tqdm(data.train_loader, desc=f"[{args.variant}/s{args.seed}] E{epoch+1}")
        for sentences in progress:
            sentences = sentences.to(device)
            snr = random.choice(args.train_snr_list)
            optimizer.zero_grad(set_to_none=True)
            out = teacher_forcing_forward(
                model,
                sentences,
                sentences,
                snr,
                pad_idx,
                criterion,
                args.lambda_harm,
                args.lambda_delta,
            )
            out.total.backward()
            torch.nn.utils.clip_grad_norm_(model.corrector.parameters(), 1.0)
            optimizer.step()
            totals["total"] += float(out.total.item())
            totals["corrected_ce"] += float(out.corrected_ce.item())
            totals["harm"] += float(out.harm.item())
            totals["delta"] += float(out.delta.item())
            n_batches += 1
            progress.set_postfix(loss=f"{out.total.item():.4f}", snr=snr)

        val = validation_loss(
            model,
            data.validation_loader,
            args.validation_snr_list,
            pad_idx,
            criterion,
            train_cfg,
            args.seed,
        )
        relative_improvement = (
            float("inf")
            if not np.isfinite(best)
            else (best - val) / max(abs(best), 1e-12)
        )
        raw_best = val < best
        meaningful = raw_best and (
            not np.isfinite(best)
            or relative_improvement >= args.min_relative_improvement
        )
        if raw_best:
            best = val
            best_epoch = epoch + 1
        if meaningful:
            patience_count = 0
        else:
            patience_count += 1

        row = {
            "epoch": epoch + 1,
            "train_total": totals["total"] / max(n_batches, 1),
            "train_corrected_ce": totals["corrected_ce"] / max(n_batches, 1),
            "train_harm": totals["harm"] / max(n_batches, 1),
            "train_delta": totals["delta"] / max(n_batches, 1),
            "validation_total": val,
            "relative_improvement_vs_best_before_epoch": relative_improvement,
            "meaningful_improvement": bool(meaningful),
            "epochs_without_meaningful_improvement": patience_count,
            "seconds": time.time() - started,
        }
        append_csv(history_path, row)
        payload = {
            "corrector_state_dict": model.corrector.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": epoch + 1,
            "best_validation": best,
            "best_epoch": best_epoch,
            "epochs_without_meaningful_improvement": patience_count,
            "variant": args.variant,
            "corrector_config": asdict(corrector_cfg),
            "model_config": asdict(model_cfg),
            "channel_config": asdict(channel_cfg),
            "training_config": asdict(train_cfg),
            "backbone_sha256": file_sha256(args.backbone_checkpoint),
        }
        torch.save(payload, last_path)
        if raw_best:
            torch.save(payload, best_path)
        last_epoch = epoch + 1
        print(json.dumps(row))

        if (
            last_epoch >= args.min_epochs
            and patience_count >= args.early_stopping_patience
        ):
            early_stopped = True
            print(
                f"[EARLY_STOP] epoch={last_epoch} best_epoch={best_epoch} "
                f"patience={patience_count}"
            )
            break

    final_history = read_history(history_path)
    trailing = trailing_relative_improvement(final_history, args.convergence_window)
    reached_max = last_epoch >= args.max_epochs
    plateau_at_max = bool(
        reached_max
        and np.isfinite(trailing)
        and trailing <= args.convergence_tolerance
    )
    converged = bool(early_stopped or plateau_at_max)
    status = {
        "method": args.variant,
        "seed": args.seed,
        "resume_start_epoch": start_epoch,
        "last_epoch": last_epoch,
        "best_epoch": best_epoch,
        "best_validation": best,
        "early_stopped": early_stopped,
        "reached_max_epochs": reached_max,
        "trailing_relative_improvement": trailing,
        "convergence_tolerance": args.convergence_tolerance,
        "converged": converged,
        "status": "PASS" if converged else "STILL_IMPROVING",
        "best_checkpoint": os.path.abspath(best_path),
        "last_checkpoint": os.path.abspath(last_path),
    }
    save_json(os.path.join(args.out_dir, "training_status.json"), status)
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
