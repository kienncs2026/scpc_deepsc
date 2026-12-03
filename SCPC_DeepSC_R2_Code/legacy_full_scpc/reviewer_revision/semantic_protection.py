from __future__ import annotations

import torch
import torch.nn as nn


class TokenProtectionHead(nn.Module):
    """Learn a token-protection score; it is not claimed as semantic importance."""

    def __init__(self, d_model: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits = self.net(hidden_states).squeeze(-1)
        if padding_mask is not None:
            logits = logits.masked_fill(padding_mask, -1e9)
        return logits


class CausalTokenProtection(nn.Module):
    """Redistribute encoder-feature amplitudes using transmitter-side CSI.

    The module produces bounded token-wise scales. Exact transmit-power
    equality is enforced later at the channel-encoder output, not by this block.
    """

    def __init__(
        self,
        d_model: int,
        context_dim: int,
        hidden_dim: int = 128,
        alpha: float = 0.3,
        scale_min: float = 0.5,
        scale_max: float = 1.5,
    ) -> None:
        super().__init__()
        if not 0.0 < scale_min <= 1.0 <= scale_max:
            raise ValueError("Require 0 < scale_min <= 1 <= scale_max")
        self.alpha = alpha
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.score_head = TokenProtectionHead(d_model, hidden_dim)
        self.context_gate = nn.Sequential(
            nn.Linear(d_model + context_dim + 1, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
            nn.Tanh(),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        tx_context: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch, length, _ = hidden_states.shape
        if padding_mask is None:
            padding_mask = torch.zeros(
                batch, length, dtype=torch.bool, device=hidden_states.device
            )
        valid = (~padding_mask).to(hidden_states.dtype).unsqueeze(-1)
        denom = valid.sum(dim=1, keepdim=True).clamp_min(1.0)

        score_logits = self.score_head(hidden_states, padding_mask)
        score_weights = torch.softmax(score_logits, dim=-1).unsqueeze(-1)
        context = tx_context.unsqueeze(1).expand(-1, length, -1)
        response = self.context_gate(
            torch.cat([hidden_states, context, score_weights], dim=-1)
        )
        response = response * valid
        response_mean = response.sum(dim=1, keepdim=True) / denom
        centered = response - response_mean

        scale = 1.0 + self.alpha * centered
        scale = scale.clamp(self.scale_min, self.scale_max)
        # Recenter once after clipping. Final power equality is imposed downstream.
        scale_mean = (scale * valid).sum(dim=1, keepdim=True) / denom
        scale = 1.0 + (scale - scale_mean)
        scale = scale.clamp(self.scale_min, self.scale_max) * valid + (1.0 - valid)
        protected = hidden_states * scale

        aux = {
            "protection_score_logits": score_logits,
            "protection_score_weights": score_weights.squeeze(-1),
            "protection_response": response.squeeze(-1),
            "scale": scale.squeeze(-1),
            "scale_mean": ((scale * valid).sum(dim=1) / denom.squeeze(1)).squeeze(-1),
            "scale_std": torch.sqrt(
                (((scale - 1.0) ** 2) * valid).sum(dim=1).squeeze(-1)
                / denom.squeeze(1).squeeze(-1)
            ),
        }
        return protected, aux


def protection_regularizer(
    scale: torch.Tensor,
    score_weights: torch.Tensor,
    padding_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Penalize budget drift and reward score-scale rank consistency."""
    if padding_mask is None:
        padding_mask = torch.zeros_like(scale, dtype=torch.bool)
    valid = (~padding_mask).to(scale.dtype)
    denom = valid.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean_scale = (scale * valid).sum(dim=1, keepdim=True) / denom
    budget_loss = (mean_scale - 1.0).square().mean()

    score_mean = (score_weights * valid).sum(dim=1, keepdim=True) / denom
    scale_centered = (scale - mean_scale) * valid
    score_centered = (score_weights - score_mean) * valid
    covariance = (scale_centered * score_centered).sum(dim=1) / denom.squeeze(1)
    alignment_loss = -covariance.mean()
    return budget_loss + 0.1 * alignment_loss
