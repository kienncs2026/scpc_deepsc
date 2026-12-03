from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from reviewer_revision.semantic_corrector import gate_sparsity_loss
from reviewer_revision.semantic_protection import protection_regularizer


def subsequent_mask(size: int) -> torch.Tensor:
    return torch.triu(torch.ones(1, size, size, dtype=torch.uint8), diagonal=1)


@dataclass
class LossOutput:
    total: torch.Tensor
    base: torch.Tensor
    correction: torch.Tensor
    protection: torch.Tensor
    gate: torch.Tensor
    aux: dict[str, torch.Tensor | int]


def create_masks_local(
    src: torch.Tensor,
    trg: torch.Tensor,
    padding_idx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    src_mask = src.eq(padding_idx).unsqueeze(-2).to(torch.float32)
    trg_padding = trg.eq(padding_idx).unsqueeze(-2).to(torch.float32)
    look_ahead = subsequent_mask(trg.size(-1)).to(trg.device, dtype=torch.float32)
    return src_mask, torch.maximum(trg_padding, look_ahead)


def masked_cross_entropy(
    logits: torch.Tensor,
    target: torch.Tensor,
    padding_idx: int,
    criterion: nn.Module,
    extra_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    batch, length, vocab = logits.shape
    raw = criterion(logits.reshape(-1, vocab), target.reshape(-1)).reshape(batch, length)
    valid = target.ne(padding_idx).to(raw.dtype)
    if extra_mask is not None:
        valid = valid * extra_mask.to(raw.dtype)
    return (raw * valid).sum() / valid.sum().clamp_min(1.0)


def teacher_forcing_forward(
    model,
    src: torch.Tensor,
    trg: torch.Tensor,
    snr_db: float,
    padding_idx: int,
    criterion: nn.Module,
    lambda_correction: float,
    lambda_protection: float,
    lambda_gate: float,
    context_mode: str = "causal",
    fixed_state=None,
) -> LossOutput:
    trg_inp = trg[:, :-1]
    trg_real = trg[:, 1:]
    src_mask, look_ahead_mask = create_masks_local(src, trg_inp, padding_idx)
    memory, aux = model.encode_and_transmit(
        src,
        src_mask,
        padding_idx,
        snr_db,
        context_mode=context_mode,
        fixed_state=fixed_state,
    )
    base_logits = model.decode_base_logits(
        trg_inp, memory, look_ahead_mask, src_mask
    )
    base_loss = masked_cross_entropy(
        base_logits, trg_real, padding_idx, criterion
    )

    target_padding = trg_inp.eq(padding_idx)
    corrected_logits, correction_aux = model.correct_logits(
        base_logits.detach(),
        aux["rx_context"],
        padding_mask=target_padding,
    )
    if model.use_corrector:
        correction_loss = masked_cross_entropy(
            corrected_logits,
            trg_real,
            padding_idx,
            criterion,
            extra_mask=correction_aux["hard_gate"],
        )
        gate_loss = gate_sparsity_loss(
            correction_aux["applied_gate"], target_padding
        )
    else:
        correction_loss = base_loss.new_zeros(())
        gate_loss = base_loss.new_zeros(())

    if model.use_protection:
        protection_loss = protection_regularizer(
            aux["scale"],
            aux["protection_score_weights"],
            padding_mask=src.eq(padding_idx),
        )
    else:
        protection_loss = base_loss.new_zeros(())

    total = (
        base_loss
        + lambda_correction * correction_loss
        + lambda_protection * protection_loss
        + lambda_gate * gate_loss
    )
    full_aux = {**aux, **correction_aux, "base_logits": base_logits, "corrected_logits": corrected_logits}
    return LossOutput(
        total=total,
        base=base_loss,
        correction=correction_loss,
        protection=protection_loss,
        gate=gate_loss,
        aux=full_aux,
    )


@torch.no_grad()
def greedy_decode_revision(
    model,
    src: torch.Tensor,
    snr_db: float,
    max_len: int,
    padding_idx: int,
    start_symbol: int,
    context_mode: str = "causal",
    fixed_state=None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | int]]:
    src_mask = src.eq(padding_idx).unsqueeze(-2).to(torch.float32)
    memory, aux = model.encode_and_transmit(
        src,
        src_mask,
        padding_idx,
        snr_db,
        context_mode=context_mode,
        fixed_state=fixed_state,
    )
    outputs = torch.full(
        (src.size(0), 1), start_symbol, dtype=src.dtype, device=src.device
    )
    gate_steps = []
    confidence_steps = []
    for _ in range(max_len - 1):
        trg_padding = outputs.eq(padding_idx).unsqueeze(-2).to(torch.float32)
        look_ahead = subsequent_mask(outputs.size(1)).to(
            src.device, dtype=torch.float32
        )
        combined = torch.maximum(trg_padding, look_ahead)
        base_logits = model.decode_base_logits(outputs, memory, combined, src_mask)
        corrected, corr_aux = model.correct_logits(
            base_logits,
            aux["rx_context"],
            padding_mask=outputs.eq(padding_idx),
        )
        next_word = corrected[:, -1, :].argmax(dim=-1, keepdim=True)
        outputs = torch.cat([outputs, next_word], dim=1)
        gate_steps.append(corr_aux["applied_gate"][:, -1])
        confidence_steps.append(corr_aux["confidence"][:, -1])
    if gate_steps:
        aux["decode_applied_gate"] = torch.stack(gate_steps, dim=1)
        aux["decode_confidence"] = torch.stack(confidence_steps, dim=1)
    return outputs, aux
