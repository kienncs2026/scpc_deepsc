from __future__ import annotations

import torch
import torch.nn as nn

from receiver_correction.config import CorrectorConfig


class TokenConfidenceCorrector(nn.Module):
    """Parameter-matched receiver corrector and causal gate controls.

    The proposed method is ``confidence_gate_only``. The two principal controls
    keep exactly the same trainable modules:

    * ``always_on_control`` applies correction to every non-padding token;
    * ``rate_matched_random_control`` applies correction to a random set with
      exactly the same per-sentence cardinality as the confidence gate.

    Therefore, differences cannot be attributed to model capacity or to a
    different number of corrected tokens.
    """

    def __init__(self, vocab_size: int, config: CorrectorConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.register_buffer(
            "confidence_temperature",
            torch.tensor(float(config.confidence_temperature)),
        )
        self.in_proj = nn.Linear(vocab_size, config.d_model)
        self.rel_proj = nn.Linear(2, config.d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.num_heads,
            dim_feedforward=config.ff_dim,
            dropout=config.dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=config.num_layers)
        self.norm = nn.LayerNorm(config.d_model)
        self.delta_proj = nn.Linear(config.d_model, vocab_size)

    def set_temperature(self, value: float) -> None:
        if value <= 0:
            raise ValueError("temperature must be positive")
        self.confidence_temperature.fill_(float(value))

    def set_threshold(self, value: float) -> None:
        if not 0.0 < value <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        self.config.confidence_threshold = float(value)

    def set_random_gate_rate(self, value: float) -> None:
        # Backward-compatible no-op. v6 uses exact per-sentence rate matching.
        self.config.random_gate_rate = float(value)

    def confidence(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scaled = logits / self.confidence_temperature.clamp_min(1e-3)
        probs = torch.softmax(scaled, dim=-1)
        confidence = probs.max(dim=-1, keepdim=True).values
        entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1, keepdim=True)
        normalizer = torch.log(
            torch.tensor(probs.size(-1), device=probs.device, dtype=probs.dtype)
        )
        return confidence, entropy / normalizer.clamp_min(1e-12)

    @staticmethod
    def _valid_mask(
        confidence: torch.Tensor,
        padding_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        valid = torch.ones_like(confidence.squeeze(-1), dtype=torch.bool)
        if padding_mask is not None:
            valid = valid & (~padding_mask)
        return valid

    def _confidence_reference_gate(
        self,
        confidence: torch.Tensor,
        padding_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        valid = self._valid_mask(confidence, padding_mask)
        gate = (confidence.squeeze(-1) < self.config.confidence_threshold) & valid
        return gate

    def _rate_matched_random_gate(
        self,
        confidence: torch.Tensor,
        padding_mask: torch.Tensor | None,
        random_values: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Randomly select exactly K_b valid positions in each sentence.

        K_b equals the number selected by the confidence gate for sentence b.
        Random values can be supplied externally to make teacher-forcing and
        autoregressive evaluation deterministic.
        """
        reference = self._confidence_reference_gate(confidence, padding_mask)
        valid = self._valid_mask(confidence, padding_mask)
        if random_values is None:
            random_values = torch.rand_like(confidence)
        if random_values.shape != confidence.shape:
            raise ValueError(
                f"random_values shape {tuple(random_values.shape)} must equal "
                f"confidence shape {tuple(confidence.shape)}"
            )
        scores = random_values.squeeze(-1).clone()
        scores = scores.masked_fill(~valid, float("inf"))

        # Stable ranks within each sentence; valid positions with rank < K_b are active.
        order = torch.argsort(scores, dim=1, stable=True)
        ranks = torch.empty_like(order)
        rank_values = torch.arange(order.size(1), device=order.device).unsqueeze(0)
        ranks.scatter_(1, order, rank_values.expand_as(order))
        target_counts = reference.sum(dim=1, keepdim=True)
        gate = (ranks < target_counts) & valid
        return gate, reference

    def _gate(
        self,
        confidence: torch.Tensor,
        padding_mask: torch.Tensor | None,
        random_values: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        variant = self.config.variant
        reference = self._confidence_reference_gate(confidence, padding_mask)
        valid = self._valid_mask(confidence, padding_mask)
        if variant in {"confidence_full", "confidence_gate_only"}:
            gate = reference
        elif variant == "always_on_control":
            gate = valid
        elif variant == "rate_matched_random_control":
            gate, reference = self._rate_matched_random_gate(
                confidence, padding_mask, random_values
            )
        else:
            raise RuntimeError(f"Unknown variant: {variant}")
        return gate.unsqueeze(-1).to(confidence.dtype), reference

    def forward(
        self,
        base_logits: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        random_values: torch.Tensor | None = None,
        gate_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # R1-FIX-1: ``gate_mask`` (True = position may be gated) restricts the
        # gate, its reference count and rate matching to the positions that the
        # loss and the metrics score (target != PAD). Attention still uses
        # ``padding_mask`` only. Without it, the <END>-input position (target =
        # PAD) was eligible for the random gate but never scored.
        gate_padding = padding_mask
        if gate_mask is not None:
            gate_padding = ~gate_mask if padding_mask is None else (padding_mask | ~gate_mask)
        confidence, entropy = self.confidence(base_logits)
        reliability = torch.cat([1.0 - confidence, entropy], dim=-1)
        if self.config.variant != "confidence_full":
            reliability = torch.zeros_like(reliability)
        hidden = self.in_proj(base_logits) + self.rel_proj(reliability)
        hidden = self.norm(hidden)
        encoded = self.encoder(hidden, src_key_padding_mask=padding_mask)
        delta = self.delta_proj(encoded)
        gate, reference = self._gate(confidence, gate_padding, random_values)
        corrected = base_logits + gate * delta

        actual_count = gate.squeeze(-1).sum(dim=1)
        reference_count = reference.sum(dim=1).to(actual_count.dtype)
        count_abs_error = (actual_count - reference_count).abs()
        return corrected, {
            "confidence": confidence.squeeze(-1),
            "entropy": entropy.squeeze(-1),
            "applied_gate": gate.squeeze(-1),
            "confidence_reference_gate": reference.to(gate.dtype),
            "gate_count_actual": actual_count,
            "gate_count_reference": reference_count,
            "gate_count_abs_error": count_abs_error,
            "delta_norm": delta.norm(dim=-1),
            "corrected_delta_norm": (gate * delta).norm(dim=-1),
        }
