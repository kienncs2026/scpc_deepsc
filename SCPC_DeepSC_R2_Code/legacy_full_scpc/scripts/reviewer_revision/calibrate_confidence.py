#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import fields

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from reviewer_revision.config import ChannelConfig, ModelConfig
from reviewer_revision.data import build_data_bundle
from reviewer_revision.metrics import expected_calibration_error
from reviewer_revision.model import ReviewerRevisionDeepSC
from reviewer_revision.pipeline import create_masks_local


def parse_args():
    p = argparse.ArgumentParser(description="Calibrate decoder confidence on the validation split")
    p.add_argument("--data-root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out-file", required=True)
    p.add_argument("--batch-size", type=int, default=128)
    # 20000 tokens is ample to fit a single temperature scalar. The old default
    # (250000) x vocab 22234 x 4 bytes accumulated ~22 GB of logits in RAM (and
    # then tried to move it into 12 GB VRAM), which exhausted memory and thrashed
    # the disk. Keep this small.
    p.add_argument("--max-tokens", type=int, default=20000)
    p.add_argument("--seed", type=int, default=20261)
    return p.parse_args()


def build_dataclass(cls, payload):
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in payload.items() if k in names})


def load_vocab(data_root):
    with open(os.path.join(data_root, "europarl", "vocab.json"), "r", encoding="utf-8") as handle:
        token_to_idx = json.load(handle)["token_to_idx"]
    pad = token_to_idx.get("<PAD>", token_to_idx.get("", 0))
    return len(token_to_idx), pad


def nll_and_ece(logits, targets, temperature):
    scaled = logits / temperature
    nll = nn.functional.cross_entropy(scaled, targets).item()
    probabilities = torch.softmax(scaled, dim=-1)
    confidence, prediction = probabilities.max(dim=-1)
    ece = expected_calibration_error(
        confidence.detach().cpu().numpy(),
        prediction.eq(targets).float().detach().cpu().numpy(),
    )
    return nll, ece


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model_cfg = build_dataclass(ModelConfig, checkpoint["model_config"])
    channel_cfg = build_dataclass(ChannelConfig, checkpoint["channel_config"])
    training_cfg = checkpoint["training_config"]
    vocab_size, pad_idx = load_vocab(args.data_root)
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
    data = build_data_bundle(
        args.data_root,
        args.batch_size,
        training_cfg["validation_fraction"],
        training_cfg["split_seed"],
        num_workers=0,
    )
    context_mode = checkpoint.get("context_mode", "causal")
    snr_list = training_cfg["validation_snr_list"]
    logits_parts = []
    target_parts = []
    collected = 0
    with torch.no_grad():
        for snr_index, snr in enumerate(snr_list):
            for batch_index, sentences in enumerate(data.validation_loader):
                torch.manual_seed(args.seed + snr_index * 100000 + batch_index)
                torch.cuda.manual_seed_all(args.seed + snr_index * 100000 + batch_index)
                sentences = sentences.to(device)
                trg_inp = sentences[:, :-1]
                trg_real = sentences[:, 1:]
                src_mask, look_ahead = create_masks_local(sentences, trg_inp, pad_idx)
                memory, _ = model.encode_and_transmit(
                    sentences,
                    src_mask,
                    pad_idx,
                    snr,
                    context_mode=context_mode,
                )
                logits = model.decode_base_logits(trg_inp, memory, look_ahead, src_mask)
                valid = trg_real.ne(pad_idx)
                logits_parts.append(logits[valid].detach().cpu())
                target_parts.append(trg_real[valid].detach().cpu())
                collected += int(valid.sum())
                if collected >= args.max_tokens:
                    break
            if collected >= args.max_tokens:
                break
    logits = torch.cat(logits_parts, dim=0)[: args.max_tokens].to(device)
    targets = torch.cat(target_parts, dim=0)[: args.max_tokens].to(device)

    log_temperature = torch.zeros((), device=device, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=100)
    def closure():
        optimizer.zero_grad()
        temperature = log_temperature.exp().clamp(0.05, 20.0)
        loss = nn.functional.cross_entropy(logits / temperature, targets)
        loss.backward()
        return loss
    optimizer.step(closure)
    temperature = float(log_temperature.exp().clamp(0.05, 20.0).item())
    before_nll, before_ece = nll_and_ece(logits, targets, 1.0)
    after_nll, after_ece = nll_and_ece(logits, targets, temperature)
    payload = {
        "temperature": temperature,
        "n_validation_tokens": int(targets.numel()),
        "before_nll": before_nll,
        "after_nll": after_nll,
        "before_ece": before_ece,
        "after_ece": after_ece,
        "checkpoint": os.path.abspath(args.checkpoint),
    }
    os.makedirs(os.path.dirname(args.out_file) or ".", exist_ok=True)
    with open(args.out_file, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
