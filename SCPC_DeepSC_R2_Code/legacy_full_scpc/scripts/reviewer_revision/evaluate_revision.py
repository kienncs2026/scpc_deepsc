#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import fields

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from reviewer_revision.config import ChannelConfig, ModelConfig
from reviewer_revision.data import EuroparlPickleDataset, build_data_bundle, collate_sentences
from reviewer_revision.metrics import (
    DiagnosticAccumulator,
    SequenceToText,
    bleu1,
    critical_token_recall,
    exact_match,
    token_accuracy,
)
from reviewer_revision.model import ReviewerRevisionDeepSC
from reviewer_revision.pipeline import greedy_decode_revision, teacher_forcing_forward
from torch.utils.data import DataLoader

try:
    from bert_score import score as bertscore_fn
    HAS_BERTSCORE = True
except Exception:
    HAS_BERTSCORE = False


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate reviewer-revision SCPC-DeepSC")
    p.add_argument("--data-root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--snr-list", nargs="+", type=float, default=[0, 5, 10, 15, 20])
    p.add_argument("--split", choices=["test", "validation"], default="test")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--evaluation-seed", type=int, default=20260)
    p.add_argument("--context-mode", choices=["checkpoint", "causal", "zero", "shuffled"], default="checkpoint")
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--calibration-file", default=None)
    p.add_argument("--semantic-metrics", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--semantic-outage-threshold", type=float, default=0.85)
    p.add_argument("--save-predictions", action=argparse.BooleanOptionalAction, default=True)
    # Optional channel sensitivity overrides.
    p.add_argument("--csi-mode", choices=["checkpoint", "perfect", "estimated", "none"], default="checkpoint")
    p.add_argument("--pilot-symbols", type=int, default=None)
    p.add_argument("--feedback-bits", type=int, default=None)
    p.add_argument("--feedback-delay", type=int, default=None)
    p.add_argument("--temporal-rho", type=float, default=None)
    return p.parse_args()


def dataclass_from_dict(cls, payload: dict):
    names = {item.name for item in fields(cls)}
    return cls(**{key: value for key, value in payload.items() if key in names})


def load_vocab(data_root: str):
    path = os.path.join(data_root, "europarl", "vocab.json")
    with open(path, "r", encoding="utf-8") as handle:
        vocab = json.load(handle)
    token_to_idx = vocab["token_to_idx"]
    pad = token_to_idx.get("<PAD>", token_to_idx.get("", 0))
    start = token_to_idx.get("<START>", pad)
    end = token_to_idx.get("<END>", pad)
    return token_to_idx, len(token_to_idx), pad, start, end


def safe_nanmean(values: list[float]) -> float:
    arr = np.asarray(values, dtype=float)
    return float(np.nanmean(arr)) if arr.size and np.any(~np.isnan(arr)) else float("nan")


def compute_bertscore(predictions: list[str], references: list[str], threshold: float) -> dict[str, float]:
    if not HAS_BERTSCORE or not predictions:
        return {"bertscore_available": False}
    try:
        _, _, f1 = bertscore_fn(predictions, references, lang="en", verbose=False)
        values = f1.detach().cpu().numpy()
        return {
            "bertscore_available": True,
            "bertscore_f1": float(values.mean()),
            "semantic_outage_probability": float(np.mean(values < threshold)),
        }
    except Exception as error:
        return {"bertscore_available": False, "bertscore_error": str(error)}


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model_cfg = dataclass_from_dict(ModelConfig, checkpoint["model_config"])
    channel_cfg = dataclass_from_dict(ChannelConfig, checkpoint["channel_config"])
    if args.csi_mode != "checkpoint":
        channel_cfg.csi_mode = args.csi_mode
    for name in ["pilot_symbols", "feedback_bits", "feedback_delay", "temporal_rho"]:
        value = getattr(args, name)
        if value is not None:
            setattr(channel_cfg, name, value)
    channel_cfg.validate()

    token_to_idx, vocab_size, pad_idx, start_idx, end_idx = load_vocab(args.data_root)
    method = checkpoint["method"]
    use_protection = method in {"tx_only", "no_context_full", "scpc_full"}
    use_corrector = method in {"rx_only", "no_context_full", "scpc_full"}
    model = ReviewerRevisionDeepSC(
        vocab_size,
        vocab_size,
        model_cfg,
        channel_cfg,
        use_protection=use_protection,
        use_corrector=use_corrector,
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    if args.calibration_file:
        with open(args.calibration_file, "r", encoding="utf-8") as handle:
            calibration = json.load(handle)
        model.semantic_corrector.set_temperature(float(calibration["temperature"]))
    elif args.temperature is not None:
        model.semantic_corrector.set_temperature(args.temperature)
    model.eval()

    context_mode = checkpoint.get("context_mode", "causal") if args.context_mode == "checkpoint" else args.context_mode
    if args.split == "test":
        evaluation_loader = DataLoader(
            EuroparlPickleDataset(args.data_root, "test"),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available(),
            collate_fn=collate_sentences,
        )
    else:
        training_cfg = checkpoint["training_config"]
        evaluation_loader = build_data_bundle(
            args.data_root,
            args.batch_size,
            training_cfg["validation_fraction"],
            training_cfg["split_seed"],
            args.num_workers,
            include_test=False,
        ).validation_loader
    to_text = SequenceToText(token_to_idx, end_idx)
    criterion = nn.CrossEntropyLoss(reduction="none")
    all_results: dict[str, dict] = {}

    for snr_index, snr in enumerate(args.snr_list):
        predictions: list[str] = []
        references: list[str] = []
        rows: list[dict] = []
        diagnostics = DiagnosticAccumulator()
        decode_gate_values: list[float] = []
        for batch_index, sentences in enumerate(tqdm(evaluation_loader, desc=f"{args.split} SNR={snr:g} dB")):
            sentences = sentences.to(device)
            matched_seed = args.evaluation_seed + snr_index * 100000 + batch_index
            torch.manual_seed(matched_seed)
            torch.cuda.manual_seed_all(matched_seed)
            generated, generation_aux = greedy_decode_revision(
                model,
                sentences,
                snr,
                model_cfg.max_length,
                pad_idx,
                start_idx,
                context_mode=context_mode,
            )
            if "decode_applied_gate" in generation_aux:
                decode_gate_values.extend(
                    generation_aux["decode_applied_gate"].detach().cpu().reshape(-1).tolist()
                )
            batch_predictions = [to_text(item) for item in generated.detach().cpu().tolist()]
            batch_references = [to_text(item) for item in sentences.detach().cpu().tolist()]
            predictions.extend(batch_predictions)
            references.extend(batch_references)

            # Reset the channel RNG so each method sees the same channel samples.
            torch.manual_seed(matched_seed)
            torch.cuda.manual_seed_all(matched_seed)
            tf = teacher_forcing_forward(
                model,
                sentences,
                sentences,
                snr,
                pad_idx,
                criterion,
                lambda_correction=0.0,
                lambda_protection=0.0,
                lambda_gate=0.0,
                context_mode=context_mode,
            )
            diagnostics.update_teacher_forcing(tf.aux, sentences[:, 1:], pad_idx, source=sentences)

            start_row = len(rows)
            for local_index, (prediction, reference) in enumerate(zip(batch_predictions, batch_references)):
                rows.append(
                    {
                        "sample_index": start_row + local_index,
                        "snr_db": snr,
                        "prediction": prediction,
                        "reference": reference,
                        "exact_match": exact_match(prediction, reference),
                        "token_accuracy": token_accuracy(prediction, reference),
                        "bleu1": bleu1(prediction, reference),
                        "critical_token_recall": critical_token_recall(prediction, reference),
                    }
                )

        result = {
            "snr_db": snr,
            "method": method,
            "split": args.split,
            "context_mode": context_mode,
            "channel_config": channel_cfg.__dict__,
            "n_samples": len(rows),
            "exact_match": float(np.mean([row["exact_match"] for row in rows])),
            "token_accuracy": float(np.mean([row["token_accuracy"] for row in rows])),
            "bleu1": float(np.mean([row["bleu1"] for row in rows])),
            "critical_token_recall": safe_nanmean([row["critical_token_recall"] for row in rows]),
            "decode_correction_activation_rate": float(np.mean(decode_gate_values)) if decode_gate_values else 0.0,
            **diagnostics.summary(),
        }
        if args.semantic_metrics:
            result.update(compute_bertscore(predictions, references, args.semantic_outage_threshold))
        all_results[str(snr)] = result

        if args.save_predictions:
            prediction_path = os.path.join(args.out_dir, f"predictions_snr_{snr:g}.csv")
            with open(prediction_path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else ["sample_index"])
                writer.writeheader()
                writer.writerows(rows)

    with open(os.path.join(args.out_dir, "evaluation.json"), "w", encoding="utf-8") as handle:
        json.dump(all_results, handle, indent=2, allow_nan=True)
    with open(os.path.join(args.out_dir, "evaluation_config.json"), "w", encoding="utf-8") as handle:
        json.dump(vars(args), handle, indent=2)
    print(json.dumps(all_results, indent=2, allow_nan=True))


if __name__ == "__main__":
    main()
