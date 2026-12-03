from __future__ import annotations

import torch
import torch.nn as nn

from reviewer_revision.config import ChannelConfig
from reviewer_revision.physical_channel import ChannelState


CHANNEL_INDEX = {"AWGN": 0, "Rayleigh": 1, "Rician": 2}


class _ContextMLP(nn.Module):
    def __init__(self, input_dim: int, context_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, context_dim),
            nn.LayerNorm(context_dim),
        )

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        return self.net(raw)


class CausalChannelContextEncoder(nn.Module):
    """Construct separate transmitter- and receiver-side context vectors.

    The transmitter context uses only delayed/quantized feedback CSI. The
    receiver context uses the local pilot-based estimate. No receiver-only
    confidence signal is exposed to the transmitter.
    """

    def __init__(self, context_dim: int = 32, hidden_dim: int = 64, snr_min_db: float = -5.0, snr_max_db: float = 25.0) -> None:
        super().__init__()
        self.context_dim = context_dim
        self.snr_min_db = snr_min_db
        self.snr_max_db = snr_max_db
        # snr, real(h), imag(h), |h|^2, CSI age, feedback resolution, one-hot(3)
        self.tx_encoder = _ContextMLP(9, context_dim, hidden_dim)
        # snr, real(h), imag(h), |h|^2, noise std, expected pilot NMSE, one-hot(3)
        self.rx_encoder = _ContextMLP(9, context_dim, hidden_dim)

    def _snr_norm(self, snr_db: torch.Tensor) -> torch.Tensor:
        denom = max(self.snr_max_db - self.snr_min_db, 1e-6)
        return ((snr_db - self.snr_min_db) / denom).clamp(0.0, 1.0)

    @staticmethod
    def _onehot(channel: str, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        out = torch.zeros(batch_size, 3, device=device, dtype=dtype)
        out[:, CHANNEL_INDEX[channel]] = 1.0
        return out

    def forward(self, state: ChannelState, config: ChannelConfig, context_mode: str = "causal") -> dict[str, torch.Tensor]:
        if context_mode not in {"causal", "zero", "shuffled"}:
            raise ValueError("context_mode must be causal, zero, or shuffled")

        snr = state.nominal_snr_db
        dtype = snr.dtype
        device = snr.device
        batch_size = snr.numel()
        onehot = self._onehot(config.channel, batch_size, device, dtype)
        snr_norm = self._snr_norm(snr).unsqueeze(-1)
        noise_std = torch.sqrt(
            torch.tensor(config.target_power, device=device, dtype=dtype)
            / (2.0 * torch.pow(torch.tensor(10.0, device=device, dtype=dtype), snr / 10.0))
        ).unsqueeze(-1)

        tx_h = state.h_tx
        rx_h = state.h_rx
        age = torch.full((batch_size, 1), min(config.feedback_delay / 10.0, 1.0), device=device, dtype=dtype)
        feedback_resolution = torch.full(
            (batch_size, 1), min(config.feedback_bits / 8.0, 1.0), device=device, dtype=dtype
        )
        tx_raw = torch.cat(
            [
                snr_norm,
                tx_h.real.to(dtype).unsqueeze(-1),
                tx_h.imag.to(dtype).unsqueeze(-1),
                tx_h.abs().square().to(dtype).unsqueeze(-1),
                age,
                feedback_resolution,
                onehot,
            ],
            dim=-1,
        )
        # Receiver-computable estimation-quality feature. The true-channel NMSE
        # |h_rx - h_true|^2 / |h_true|^2 is NOT available at the receiver, so it
        # must never enter rx_raw (it would leak non-causal information). The
        # a-priori pilot estimation-error variance is known from the pilot count
        # and noise level: var(h_rx - h_true) = target_power / (snr_linear * N_p),
        # normalized here by the receiver's own estimate |h_rx|^2.
        if config.csi_mode == "perfect":
            expected_pilot_nmse = torch.zeros(batch_size, 1, device=device, dtype=dtype)
        else:
            snr_linear = torch.pow(
                torch.tensor(10.0, device=device, dtype=dtype), snr / 10.0
            ).unsqueeze(-1)
            error_var = torch.tensor(
                config.target_power, device=device, dtype=dtype
            ) / (snr_linear * max(config.pilot_symbols, 1))
            expected_pilot_nmse = (
                error_var / rx_h.abs().square().to(dtype).clamp_min(1e-6).unsqueeze(-1)
            ).clamp_max(10.0) / 10.0
        rx_raw = torch.cat(
            [
                snr_norm,
                rx_h.real.to(dtype).unsqueeze(-1),
                rx_h.imag.to(dtype).unsqueeze(-1),
                rx_h.abs().square().to(dtype).unsqueeze(-1),
                noise_std,
                expected_pilot_nmse,
                onehot,
            ],
            dim=-1,
        )

        tx_context = self.tx_encoder(tx_raw)
        rx_context = self.rx_encoder(rx_raw)
        if context_mode == "zero":
            tx_context = torch.zeros_like(tx_context)
            rx_context = torch.zeros_like(rx_context)
        elif context_mode == "shuffled":
            if batch_size > 1:
                perm = torch.roll(torch.arange(batch_size, device=device), shifts=1)
                tx_context = tx_context[perm]
                rx_context = rx_context[perm]

        return {
            "tx_context": tx_context,
            "rx_context": rx_context,
            "tx_raw": tx_raw,
            "rx_raw": rx_raw,
        }
