from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import torch


class SequenceToText:
    def __init__(self, token_to_idx: dict[str, int], end_idx: int) -> None:
        self.idx_to_token = {value: key for key, value in token_to_idx.items()}
        self.end_idx = end_idx

    def __call__(self, sequence) -> str:
        words: list[str] = []
        for index in sequence:
            if int(index) == self.end_idx:
                break
            token = self.idx_to_token.get(int(index), "")
            if token not in {"", "<PAD>", "<START>"}:
                words.append(token)
        return " ".join(words)


def exact_match(candidate: str, reference: str) -> float:
    return float(candidate.strip() == reference.strip())


def token_accuracy(candidate: str, reference: str) -> float:
    cand = candidate.split()
    ref = reference.split()
    denom = max(len(cand), len(ref), 1)
    return sum(a == b for a, b in zip(cand, ref)) / denom


def bleu1(candidate: str, reference: str) -> float:
    cand = candidate.split()
    ref = reference.split()
    if not cand:
        return 0.0
    ref_counts = Counter(ref)
    matches = 0
    for token in cand:
        if ref_counts[token] > 0:
            matches += 1
            ref_counts[token] -= 1
    precision = matches / len(cand)
    brevity = 1.0 if len(cand) >= len(ref) else math.exp(1.0 - len(ref) / max(len(cand), 1))
    return brevity * precision


def _critical_tokens(text: str) -> list[str]:
    tokens = text.split()
    out = []
    for token in tokens:
        clean = re.sub(r"[^A-Za-z0-9_.%-]", "", token)
        if not clean:
            continue
        if any(char.isdigit() for char in clean) or clean[:1].isupper():
            out.append(clean)
    return out


def critical_token_recall(candidate: str, reference: str) -> float:
    ref = Counter(_critical_tokens(reference))
    if not ref:
        return float("nan")
    cand = Counter(_critical_tokens(candidate))
    matched = sum(min(count, cand[token]) for token, count in ref.items())
    return matched / sum(ref.values())


def expected_calibration_error(
    confidence: np.ndarray,
    correctness: np.ndarray,
    n_bins: int = 15,
) -> float:
    if confidence.size == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for left, right in zip(edges[:-1], edges[1:]):
        mask = (confidence > left) & (confidence <= right)
        if not np.any(mask):
            continue
        ece += mask.mean() * abs(correctness[mask].mean() - confidence[mask].mean())
    return float(ece)


@dataclass
class DiagnosticAccumulator:
    activation: list[float] = field(default_factory=list)
    success: list[float] = field(default_factory=list)
    harm: list[float] = field(default_factory=list)
    confidence: list[float] = field(default_factory=list)
    correctness: list[float] = field(default_factory=list)
    tx_power: list[float] = field(default_factory=list)
    csi_nmse: list[float] = field(default_factory=list)
    feedback_mse: list[float] = field(default_factory=list)
    effective_snr_db: list[float] = field(default_factory=list)
    scale: list[float] = field(default_factory=list)
    delta_norm: list[float] = field(default_factory=list)
    data_channel_uses: list[int] = field(default_factory=list)
    pilot_channel_uses: list[int] = field(default_factory=list)
    forward_channel_uses_total: list[int] = field(default_factory=list)
    feedback_bits_total: list[int] = field(default_factory=list)

    def update_teacher_forcing(
        self,
        aux: dict,
        target: torch.Tensor,
        padding_idx: int,
        source: torch.Tensor | None = None,
    ) -> None:
        valid = target.ne(padding_idx)
        base_pred = aux["base_logits"].argmax(dim=-1)
        corrected_pred = aux["corrected_logits"].argmax(dim=-1)
        hard_gate = aux["hard_gate"].bool() & valid
        base_correct = base_pred.eq(target)
        corrected_correct = corrected_pred.eq(target)
        self.activation.extend(aux["hard_gate"][valid].detach().cpu().tolist())
        self.success.extend((hard_gate & ~base_correct & corrected_correct)[valid].float().detach().cpu().tolist())
        self.harm.extend((hard_gate & base_correct & ~corrected_correct)[valid].float().detach().cpu().tolist())
        self.confidence.extend(aux["confidence"][valid].detach().cpu().tolist())
        self.correctness.extend(base_correct[valid].float().detach().cpu().tolist())
        self.delta_norm.extend(aux["delta_norm"][valid].detach().cpu().tolist())
        src_valid = source.ne(padding_idx) if source is not None else torch.ones_like(aux["scale"], dtype=torch.bool)
        self.scale.extend(aux["scale"][src_valid].detach().cpu().tolist())
        self.tx_power.extend(aux["tx_power"].detach().cpu().tolist())
        self.csi_nmse.extend(aux["csi_nmse"].detach().cpu().tolist())
        self.feedback_mse.extend(aux["feedback_mse"].detach().cpu().tolist())
        self.effective_snr_db.extend(aux["effective_snr_db"].detach().cpu().tolist())
        self.data_channel_uses.append(int(aux["data_channel_uses"]))
        self.pilot_channel_uses.append(int(aux["pilot_channel_uses"]))
        self.forward_channel_uses_total.append(int(aux["forward_channel_uses_total"]))
        self.feedback_bits_total.append(int(aux["feedback_bits_total"]))

    def summary(self) -> dict[str, float | int]:
        confidence = np.asarray(self.confidence, dtype=float)
        correctness = np.asarray(self.correctness, dtype=float)
        def mean(values):
            return float(np.mean(values)) if values else float("nan")
        activation_count = float(np.sum(self.activation)) if self.activation else 0.0
        success_count = float(np.sum(self.success)) if self.success else 0.0
        harm_count = float(np.sum(self.harm)) if self.harm else 0.0
        return {
            "correction_activation_rate": mean(self.activation),
            "correction_success_rate_all_tokens": mean(self.success),
            "correction_harm_rate_all_tokens": mean(self.harm),
            "correction_success_rate_given_activation": success_count / max(activation_count, 1.0),
            "correction_harm_rate_given_activation": harm_count / max(activation_count, 1.0),
            "confidence_ece": expected_calibration_error(confidence, correctness),
            "mean_confidence": mean(self.confidence),
            "mean_delta_norm": mean(self.delta_norm),
            "mean_tx_power": mean(self.tx_power),
            "std_tx_power": float(np.std(self.tx_power)) if self.tx_power else float("nan"),
            "mean_csi_nmse": mean(self.csi_nmse),
            "mean_feedback_mse": mean(self.feedback_mse),
            "mean_effective_snr_db": mean(self.effective_snr_db),
            "mean_protection_scale": mean(self.scale),
            "std_protection_scale": float(np.std(self.scale)) if self.scale else float("nan"),
            "min_protection_scale": float(np.min(self.scale)) if self.scale else float("nan"),
            "max_protection_scale": float(np.max(self.scale)) if self.scale else float("nan"),
            "data_channel_uses": int(round(mean(self.data_channel_uses))) if self.data_channel_uses else 0,
            "pilot_channel_uses": int(round(mean(self.pilot_channel_uses))) if self.pilot_channel_uses else 0,
            "forward_channel_uses_total": int(round(mean(self.forward_channel_uses_total))) if self.forward_channel_uses_total else 0,
            "feedback_bits_total": int(round(mean(self.feedback_bits_total))) if self.feedback_bits_total else 0,
        }
