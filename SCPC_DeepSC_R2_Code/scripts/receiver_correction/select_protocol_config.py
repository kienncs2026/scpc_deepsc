#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from receiver_correction.pipeline import create_masks, greedy_decode, teacher_forcing_forward
from reviewer_revision.data import build_data_bundle
from reviewer_revision.metrics import SequenceToText, exact_match
from scripts.receiver_correction.common import build_model, load_vocab, save_json


def parse_args():
    p = argparse.ArgumentParser(
        description="Select temperature and confidence threshold on validation only"
    )
    p.add_argument("--data-root", required=True)
    p.add_argument("--backbone-checkpoint", required=True)
    p.add_argument("--provisional-corrector", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--snr-list", nargs="+", type=float, default=[0, 5, 10, 15, 20])
    p.add_argument(
        "--temperature-list",
        nargs="+",
        type=float,
        default=[0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
    )
    p.add_argument(
        "--threshold-list",
        nargs="+",
        type=float,
        default=[0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95],
    )
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--evaluation-seed", type=int, default=33000)
    p.add_argument("--max-batches", type=int, default=0)
    return p.parse_args()


@torch.no_grad()
def calibration_nll(model, loader, snrs, pad_idx, temperature, seed, max_batches):
    model.eval()
    total, count = 0.0, 0
    for snr_index, snr in enumerate(snrs):
        for batch_index, sentences in enumerate(loader):
            if max_batches and batch_index >= max_batches:
                break
            sentences = sentences.to(next(model.parameters()).device)
            matched = seed + snr_index * 100000 + batch_index
            torch.manual_seed(matched)
            torch.cuda.manual_seed_all(matched)
            src_mask, look = create_masks(sentences, sentences[:, :-1], pad_idx)
            memory, _ = model.encode_channel(sentences, src_mask, snr)
            logits = model.base_logits(sentences[:, :-1], memory, look, src_mask)
            target = sentences[:, 1:]
            valid = target.ne(pad_idx)
            raw = nn.functional.cross_entropy(
                (logits / temperature).reshape(-1, logits.size(-1)),
                target.reshape(-1),
                reduction="none",
            ).reshape_as(target)
            total += float((raw * valid).sum().item())
            count += int(valid.sum().item())
    return total / max(count, 1)


@torch.no_grad()
def threshold_score(
    model,
    loader,
    snrs,
    pad_idx,
    start_idx,
    end_idx,
    token_to_idx,
    threshold,
    seed,
    max_batches,
):
    model.corrector.set_threshold(threshold)
    to_text = SequenceToText(token_to_idx, end_idx)
    criterion = nn.CrossEntropyLoss(reduction="none")
    exact_values, activation_values, success_values, harm_values = [], [], [], []
    per_snr = {}
    for snr_index, snr in enumerate(snrs):
        snr_exact, snr_activation, snr_success, snr_harm = [], [], [], []
        for batch_index, sentences in enumerate(loader):
            if max_batches and batch_index >= max_batches:
                break
            sentences = sentences.to(next(model.parameters()).device)
            matched = seed + snr_index * 100000 + batch_index
            torch.manual_seed(matched)
            torch.cuda.manual_seed_all(matched)
            state = model.sample_channel_state(
                sentences.size(0), snr, sentences.device, torch.float32
            )
            generated, _ = greedy_decode(
                model,
                sentences,
                snr,
                model.model_config.max_length,
                pad_idx,
                start_idx,
                fixed_state=state,
            )
            preds = [to_text(item) for item in generated.detach().cpu().tolist()]
            refs = [to_text(item) for item in sentences.detach().cpu().tolist()]
            snr_exact.extend(exact_match(p, r) for p, r in zip(preds, refs))

            torch.manual_seed(matched)
            torch.cuda.manual_seed_all(matched)
            tf = teacher_forcing_forward(
                model,
                sentences,
                sentences,
                snr,
                pad_idx,
                criterion,
                lambda_harm=0.0,
                lambda_delta=0.0,
                fixed_state=state,
            )
            target = tf.aux["target"]
            valid = target.ne(pad_idx)
            gate = tf.aux["applied_gate"].bool() & valid
            base_correct = tf.aux["base_logits"].argmax(-1).eq(target)
            corr_correct = tf.aux["corrected_logits"].argmax(-1).eq(target)
            snr_activation.extend(
                tf.aux["applied_gate"][valid].detach().cpu().tolist()
            )
            snr_success.extend(
                (gate & ~base_correct & corr_correct)[valid]
                .float()
                .detach()
                .cpu()
                .tolist()
            )
            snr_harm.extend(
                (gate & base_correct & ~corr_correct)[valid]
                .float()
                .detach()
                .cpu()
                .tolist()
            )
        per_snr[str(snr)] = {
            "exact_match": float(np.mean(snr_exact)) if snr_exact else float("nan"),
            "activation_rate": (
                float(np.mean(snr_activation)) if snr_activation else 0.0
            ),
            "success_rate_all_tokens": (
                float(np.mean(snr_success)) if snr_success else 0.0
            ),
            "harm_rate_all_tokens": (
                float(np.mean(snr_harm)) if snr_harm else 0.0
            ),
        }
        exact_values.extend(snr_exact)
        activation_values.extend(snr_activation)
        success_values.extend(snr_success)
        harm_values.extend(snr_harm)
    return {
        "threshold": threshold,
        "mean_exact_match": float(np.mean(exact_values)) if exact_values else float("nan"),
        "activation_rate": (
            float(np.mean(activation_values)) if activation_values else 0.0
        ),
        "success_rate_all_tokens": (
            float(np.mean(success_values)) if success_values else 0.0
        ),
        "harm_rate_all_tokens": float(np.mean(harm_values)) if harm_values else 0.0,
        "net_correction_rate_all_tokens": (
            float(np.mean(success_values)) - float(np.mean(harm_values))
            if success_values and harm_values
            else 0.0
        ),
        "per_snr": per_snr,
    }


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    token_to_idx, _, pad_idx, start_idx, end_idx = load_vocab(args.data_root)
    loader = build_data_bundle(
        args.data_root,
        args.batch_size,
        0.1,
        2026,
        args.num_workers,
        include_test=False,
    ).validation_loader

    baseline, _, _ = build_model(
        args.data_root, args.backbone_checkpoint, None, None
    )
    temp_rows = []
    for temperature in args.temperature_list:
        nll = calibration_nll(
            baseline,
            loader,
            args.snr_list,
            pad_idx,
            temperature,
            args.evaluation_seed,
            args.max_batches,
        )
        temp_rows.append({"temperature": temperature, "validation_nll": nll})
    best_temp = min(temp_rows, key=lambda row: row["validation_nll"])["temperature"]

    model, _, _ = build_model(
        args.data_root,
        args.backbone_checkpoint,
        args.provisional_corrector,
        "confidence_gate_only",
        temperature=best_temp,
    )
    model.corrector.set_temperature(best_temp)
    threshold_rows = []
    for threshold in args.threshold_list:
        threshold_rows.append(
            threshold_score(
                model,
                loader,
                args.snr_list,
                pad_idx,
                start_idx,
                end_idx,
                token_to_idx,
                threshold,
                args.evaluation_seed,
                args.max_batches,
            )
        )

    feasible = [
        row for row in threshold_rows if 0.05 <= row["activation_rate"] <= 0.95
    ]
    selection_pool = feasible if feasible else threshold_rows
    selected = max(
        selection_pool,
        key=lambda row: (
            row["mean_exact_match"],
            row["net_correction_rate_all_tokens"],
            -row["activation_rate"],
        ),
    )
    payload = {
        "selection_split": "validation",
        "selection_seed": args.evaluation_seed,
        "proposed_variant": "confidence_gate_only",
        "confidence_temperature": float(best_temp),
        "confidence_threshold": float(selected["threshold"]),
        "random_control": "exact_per_sentence_rate_matching",
        "activation_constraint_satisfied": bool(
            0.05 <= selected["activation_rate"] <= 0.95
        ),
        "selected_validation_exact_match": selected["mean_exact_match"],
        "selected_validation_net_correction_rate": selected[
            "net_correction_rate_all_tokens"
        ],
        "selected_activation_rate_over_validation_grid": selected[
            "activation_rate"
        ],
        "selected_activation_rate_by_snr": selected["per_snr"],
        "temperature_candidates": temp_rows,
        "threshold_candidates": threshold_rows,
    }
    save_json(os.path.join(args.out_dir, "protocol_config.json"), payload)
    with open(
        os.path.join(args.out_dir, "temperature_sweep.csv"),
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(temp_rows[0].keys()))
        writer.writeheader()
        writer.writerows(temp_rows)
    flat = [
        {key: value for key, value in row.items() if key != "per_snr"}
        for row in threshold_rows
    ]
    with open(
        os.path.join(args.out_dir, "threshold_sweep.csv"),
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0].keys()))
        writer.writeheader()
        writer.writerows(flat)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
