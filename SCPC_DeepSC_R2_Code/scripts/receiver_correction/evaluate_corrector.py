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
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from receiver_correction.pipeline import greedy_decode, teacher_forcing_forward
from reviewer_revision.data import EuroparlPickleDataset, build_data_bundle, collate_sentences
from reviewer_revision.metrics import (
    SequenceToText,
    bleu1,
    exact_match,
    expected_calibration_error,
    token_accuracy,
)
from scripts.receiver_correction.common import build_model, load_vocab, save_json

VARIANTS = [
    "baseline",
    "confidence_gate_only",
    "always_on_control",
    "rate_matched_random_control",
    "confidence_full",
]


def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate confidence correction and exact rate-matched controls"
    )
    p.add_argument("--data-root", required=True)
    p.add_argument("--backbone-checkpoint", required=True)
    p.add_argument("--corrector-checkpoint", default=None)
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--snr-list", nargs="+", type=float, default=[0, 5, 10, 15, 20])
    p.add_argument("--split", choices=["test", "validation"], default="test")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--evaluation-seed", type=int, default=20260)
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--protocol-config", default=None)
    p.add_argument("--max-batches", type=int, default=0)
    p.add_argument("--save-predictions", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def mean(values):
    return float(np.mean(values)) if values else float("nan")


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    protocol = {}
    if args.protocol_config:
        with open(args.protocol_config, "r", encoding="utf-8") as handle:
            protocol = json.load(handle)
    threshold = (
        args.threshold
        if args.threshold is not None
        else float(protocol.get("confidence_threshold", 0.60))
    )
    temperature = (
        args.temperature
        if args.temperature is not None
        else float(protocol.get("confidence_temperature", 0.75))
    )

    variant = None if args.variant == "baseline" else args.variant
    model, model_cfg, _ = build_model(
        args.data_root,
        args.backbone_checkpoint,
        args.corrector_checkpoint,
        variant,
        threshold,
        temperature,
        0.0,
    )
    device = next(model.parameters()).device
    if model.corrector is not None:
        model.corrector.set_threshold(threshold)
        model.corrector.set_temperature(temperature)
    model.eval()
    token_to_idx, _, pad_idx, start_idx, end_idx = load_vocab(args.data_root)
    to_text = SequenceToText(token_to_idx, end_idx)

    if args.split == "test":
        loader = DataLoader(
            EuroparlPickleDataset(args.data_root, "test"),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
            collate_fn=collate_sentences,
        )
    else:
        loader = build_data_bundle(
            args.data_root,
            args.batch_size,
            validation_fraction=0.1,
            split_seed=2026,
            num_workers=args.num_workers,
            include_test=False,
        ).validation_loader

    criterion = nn.CrossEntropyLoss(reduction="none")
    all_results = {}
    for snr_index, snr in enumerate(args.snr_list):
        rows = []
        activations, reference_activations, successes, harms = [], [], [], []
        confidences, correctness = [], []
        delta_norms, tx_powers, csi_nmses, effective_snrs = [], [], [], []
        gate_count_errors = []
        tf_last = None

        for batch_index, sentences in enumerate(
            tqdm(loader, desc=f"{args.variant}/SNR={snr:g}")
        ):
            if args.max_batches and batch_index >= args.max_batches:
                break
            sentences = sentences.to(device)
            matched_seed = args.evaluation_seed + snr_index * 100000 + batch_index
            torch.manual_seed(matched_seed)
            torch.cuda.manual_seed_all(matched_seed)
            state = model.sample_channel_state(
                sentences.size(0), snr, device, torch.float32
            )
            generated, _ = greedy_decode(
                model,
                sentences,
                snr,
                model_cfg.max_length,
                pad_idx,
                start_idx,
                fixed_state=state,
                random_seed=matched_seed + 777,
            )
            predictions = [to_text(item) for item in generated.detach().cpu().tolist()]
            references = [to_text(item) for item in sentences.detach().cpu().tolist()]

            torch.manual_seed(matched_seed + 777)
            torch.cuda.manual_seed_all(matched_seed + 777)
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
            tf_last = tf
            target = tf.aux["target"]
            valid = target.ne(pad_idx)
            base_pred = tf.aux["base_logits"].argmax(dim=-1)
            corr_pred = tf.aux["corrected_logits"].argmax(dim=-1)
            gate = tf.aux["applied_gate"].bool() & valid
            reference_gate = tf.aux["confidence_reference_gate"].bool() & valid
            base_correct = base_pred.eq(target)
            corr_correct = corr_pred.eq(target)
            activations.extend(tf.aux["applied_gate"][valid].detach().cpu().tolist())
            reference_activations.extend(
                tf.aux["confidence_reference_gate"][valid].detach().cpu().tolist()
            )
            successes.extend(
                (gate & ~base_correct & corr_correct)[valid]
                .float()
                .detach()
                .cpu()
                .tolist()
            )
            harms.extend(
                (gate & base_correct & ~corr_correct)[valid]
                .float()
                .detach()
                .cpu()
                .tolist()
            )
            confidences.extend(tf.aux["confidence"][valid].detach().cpu().tolist())
            correctness.extend(base_correct[valid].float().detach().cpu().tolist())
            delta_norms.extend(
                tf.aux["corrected_delta_norm"][valid].detach().cpu().tolist()
            )
            gate_count_errors.extend(
                tf.aux["gate_count_abs_error"].detach().cpu().tolist()
            )
            tx_powers.extend(tf.aux["tx_power"].detach().cpu().tolist())
            csi_nmses.extend(tf.aux["csi_nmse"].detach().cpu().tolist())
            effective_snrs.extend(
                tf.aux["effective_snr_db"].detach().cpu().tolist()
            )

            start = len(rows)
            for local, (prediction, reference) in enumerate(
                zip(predictions, references)
            ):
                rows.append(
                    {
                        "sample_index": start + local,
                        "seed": args.seed,
                        "snr_db": snr,
                        "method": args.variant,
                        "prediction": prediction,
                        "reference": reference,
                        "exact_match": exact_match(prediction, reference),
                        "token_accuracy": token_accuracy(prediction, reference),
                        "bleu1": bleu1(prediction, reference),
                    }
                )

        activation_count = float(np.sum(activations)) if activations else 0.0
        success_count = float(np.sum(successes)) if successes else 0.0
        harm_count = float(np.sum(harms)) if harms else 0.0
        result = {
            "method": args.variant,
            "seed": args.seed,
            "channel": "Rayleigh",
            "snr_db": snr,
            "split": args.split,
            "n_samples": len(rows),
            "exact_match": mean([row["exact_match"] for row in rows]),
            "token_accuracy": mean([row["token_accuracy"] for row in rows]),
            "bleu1": mean([row["bleu1"] for row in rows]),
            "correction_activation_rate": mean(activations) if activations else 0.0,
            "confidence_reference_activation_rate": (
                mean(reference_activations) if reference_activations else 0.0
            ),
            "rate_match_mean_absolute_count_error": mean(gate_count_errors),
            "rate_match_max_absolute_count_error": (
                float(np.max(gate_count_errors)) if gate_count_errors else 0.0
            ),
            "correction_success_rate_all_tokens": mean(successes) if successes else 0.0,
            "correction_harm_rate_all_tokens": mean(harms) if harms else 0.0,
            "correction_success_rate_given_activation": success_count
            / max(activation_count, 1.0),
            "correction_harm_rate_given_activation": harm_count
            / max(activation_count, 1.0),
            "net_correction_rate_all_tokens": (success_count - harm_count)
            / max(len(activations), 1),
            "pre_correction_confidence_ece": expected_calibration_error(
                np.asarray(confidences), np.asarray(correctness)
            ),
            "mean_pre_correction_confidence": mean(confidences),
            "mean_corrected_delta_norm": mean(delta_norms),
            "mean_tx_power": mean(tx_powers),
            "std_tx_power": float(np.std(tx_powers)) if tx_powers else float("nan"),
            "mean_csi_nmse": mean(csi_nmses),
            "mean_effective_snr_db": mean(effective_snrs),
            "data_channel_uses": int(tf_last.aux["data_channel_uses"]) if tf_last else 0,
            "pilot_channel_uses": int(tf_last.aux["pilot_channel_uses"]) if tf_last else 0,
            "forward_channel_uses_total": (
                int(tf_last.aux["forward_channel_uses_total"]) if tf_last else 0
            ),
            "feedback_bits_total": 0,
            "confidence_threshold": threshold,
            "confidence_temperature": temperature,
        }
        all_results[str(snr)] = result
        if args.save_predictions:
            path = os.path.join(args.out_dir, f"predictions_snr_{snr:g}.csv")
            with open(path, "w", newline="", encoding="utf-8") as handle:
                fields = list(rows[0].keys()) if rows else ["sample_index"]
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)

    save_json(os.path.join(args.out_dir, "evaluation.json"), all_results)
    save_json(
        os.path.join(args.out_dir, "evaluation_config.json"),
        vars(args)
        | {
            "resolved_threshold": threshold,
            "resolved_temperature": temperature,
            "random_control": "exact_per_sentence_rate_matching",
        },
    )
    print(json.dumps(all_results, indent=2, allow_nan=True))


if __name__ == "__main__":
    main()
