from __future__ import annotations

import torch
import torch.nn as nn


class CalibratedReliabilityCorrector(nn.Module):
    """Correct only low-confidence decoder positions and expose diagnostics."""

    def __init__(
        self,
        vocab_size: int,
        context_dim: int,
        d_model: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        ff_dim: int = 256,
        dropout: float = 0.1,
        confidence_threshold: float = 0.95,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.confidence_threshold = float(confidence_threshold)
        self.register_buffer(
            "confidence_temperature", torch.tensor(float(temperature))
        )
        self.in_proj = nn.Linear(vocab_size, d_model)
        self.ctx_proj = nn.Linear(context_dim, d_model)
        self.rel_proj = nn.Linear(2, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.delta_proj = nn.Linear(d_model, vocab_size)
        self.gate_proj = nn.Sequential(
            nn.Linear(d_model, max(8, d_model // 2)),
            nn.ReLU(inplace=True),
            nn.Linear(max(8, d_model // 2), 1),
            nn.Sigmoid(),
        )

    def set_temperature(self, value: float) -> None:
        if value <= 0:
            raise ValueError("temperature must be positive")
        self.confidence_temperature.fill_(float(value))

    def confidence(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scaled = logits / self.confidence_temperature.clamp_min(1e-3)
        probs = torch.softmax(scaled, dim=-1)
        confidence, _ = probs.max(dim=-1, keepdim=True)
        entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1, keepdim=True)
        entropy = entropy / torch.log(
            torch.tensor(probs.size(-1), device=probs.device, dtype=probs.dtype)
        )
        return confidence, entropy

    def forward(
        self,
        base_logits: torch.Tensor,
        rx_context: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        confidence, entropy = self.confidence(base_logits)
        reliability_features = torch.cat([1.0 - confidence, entropy], dim=-1)
        x = (
            self.in_proj(base_logits)
            + self.ctx_proj(rx_context).unsqueeze(1)
            + self.rel_proj(reliability_features)
        )
        x = self.norm(x)
        encoded = self.encoder(x, src_key_padding_mask=padding_mask)
        delta = self.delta_proj(encoded)
        learned_gate = self.gate_proj(encoded)
        hard_gate = (confidence < self.confidence_threshold).to(base_logits.dtype)
        if padding_mask is not None:
            hard_gate = hard_gate * (~padding_mask).to(base_logits.dtype).unsqueeze(-1)
        applied_gate = learned_gate * hard_gate
        refined_logits = base_logits + applied_gate * delta
        return refined_logits, {
            "confidence": confidence.squeeze(-1),
            "entropy": entropy.squeeze(-1),
            "hard_gate": hard_gate.squeeze(-1),
            "learned_gate": learned_gate.squeeze(-1),
            "applied_gate": applied_gate.squeeze(-1),
            "delta_norm": delta.norm(dim=-1),
        }


def gate_sparsity_loss(
    applied_gate: torch.Tensor,
    padding_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if padding_mask is None:
        return applied_gate.mean()
    valid = (~padding_mask).to(applied_gate.dtype)
    return (applied_gate * valid).sum() / valid.sum().clamp_min(1.0)
