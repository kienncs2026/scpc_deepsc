from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


def subsequent_mask(size: int) -> torch.Tensor:
    return torch.triu(torch.ones(1, size, size, dtype=torch.uint8), diagonal=1)


def create_masks(src: torch.Tensor, trg: torch.Tensor, pad_idx: int):
    src_mask = src.eq(pad_idx).unsqueeze(-2).to(torch.float32)
    trg_padding = trg.eq(pad_idx).unsqueeze(-2).to(torch.float32)
    look_ahead = subsequent_mask(trg.size(-1)).to(trg.device, dtype=torch.float32)
    return src_mask, torch.maximum(trg_padding, look_ahead)


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


@dataclass
class CorrectorLossOutput:
    total: torch.Tensor
    corrected_ce: torch.Tensor
    harm: torch.Tensor
    delta: torch.Tensor
    aux: dict


def teacher_forcing_forward(
    model,
    src: torch.Tensor,
    trg: torch.Tensor,
    snr_db: float,
    pad_idx: int,
    criterion: nn.Module,
    lambda_harm: float,
    lambda_delta: float,
    fixed_state=None,
    random_values: torch.Tensor | None = None,
) -> CorrectorLossOutput:
    trg_inp = trg[:, :-1]
    target = trg[:, 1:]
    src_mask, look_ahead = create_masks(src, trg_inp, pad_idx)
    memory, channel_aux = model.encode_channel(src, src_mask, snr_db, fixed_state)
    base_logits = model.base_logits(trg_inp, memory, look_ahead, src_mask)
    padding_mask = trg_inp.eq(pad_idx)
    # R1-FIX-1: gate only the positions that are scored (target != PAD).
    corrected, corr_aux = model.correct_logits(
        base_logits, padding_mask, random_values, gate_mask=target.ne(pad_idx)
    )

    batch, length, vocab = corrected.shape
    corrected_ce_raw = criterion(
        corrected.reshape(-1, vocab), target.reshape(-1)
    ).reshape(batch, length)
    with torch.no_grad():
        base_ce_raw = criterion(
            base_logits.reshape(-1, vocab), target.reshape(-1)
        ).reshape(batch, length)
        base_correct = base_logits.argmax(dim=-1).eq(target)
    valid = target.ne(pad_idx)
    corrected_ce = masked_mean(corrected_ce_raw, valid)
    active_correct = valid & base_correct & corr_aux["applied_gate"].bool()
    harm = masked_mean(torch.relu(corrected_ce_raw - base_ce_raw), active_correct)
    delta = masked_mean(corr_aux["corrected_delta_norm"].square(), valid)
    total = corrected_ce + lambda_harm * harm + lambda_delta * delta
    return CorrectorLossOutput(
        total=total,
        corrected_ce=corrected_ce,
        harm=harm,
        delta=delta,
        aux={
            **channel_aux,
            **corr_aux,
            "base_logits": base_logits,
            "corrected_logits": corrected,
            "target": target,
        },
    )


@torch.no_grad()
def greedy_decode(
    model,
    src: torch.Tensor,
    snr_db: float,
    max_len: int,
    pad_idx: int,
    start_idx: int,
    fixed_state=None,
    random_seed: int | None = None,
):
    src_mask = src.eq(pad_idx).unsqueeze(-2).to(torch.float32)
    memory, aux = model.encode_channel(src, src_mask, snr_db, fixed_state)
    output = torch.full(
        (src.size(0), 1), start_idx, dtype=src.dtype, device=src.device
    )
    gates, confidences, count_errors = [], [], []

    random_key_table = None
    if (
        model.corrector is not None
        and model.corrector.config.variant == "rate_matched_random_control"
    ):
        generator = torch.Generator(device=src.device)
        generator.manual_seed(int(random_seed or 0))
        random_key_table = torch.rand(
            (src.size(0), max_len, 1),
            device=src.device,
            dtype=torch.float32,
            generator=generator,
        )

    for _ in range(max_len - 1):
        trg_padding = output.eq(pad_idx).unsqueeze(-2).to(torch.float32)
        look_ahead = subsequent_mask(output.size(1)).to(
            src.device, dtype=torch.float32
        )
        mask = torch.maximum(trg_padding, look_ahead)
        base_logits = model.base_logits(output, memory, mask, src_mask)
        random_values = None
        if random_key_table is not None:
            random_values = random_key_table[:, : base_logits.size(1)]
        corrected, corr_aux = model.correct_logits(
            base_logits, output.eq(pad_idx), random_values=random_values
        )
        output = torch.cat(
            [output, corrected[:, -1].argmax(dim=-1, keepdim=True)], dim=1
        )
        gates.append(corr_aux["applied_gate"][:, -1])
        confidences.append(corr_aux["confidence"][:, -1])
        count_errors.append(corr_aux["gate_count_abs_error"])
    if gates:
        aux["decode_applied_gate"] = torch.stack(gates, dim=1)
        aux["decode_confidence"] = torch.stack(confidences, dim=1)
        aux["decode_gate_count_abs_error"] = torch.stack(count_errors, dim=1)
    return output, aux
