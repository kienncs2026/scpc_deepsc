from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class ChannelConfig:
    channel: str = "Rayleigh"
    target_power: float = 1.0
    pilot_symbols: int = 8
    rician_k: float = 3.0
    csi_mode: str = "estimated"  # perfect | estimated | none
    feedback_bits: int = 4
    feedback_delay: int = 0
    temporal_rho: float = 0.95
    equalizer_eps: float = 1e-4

    def validate(self) -> None:
        if self.channel not in {"AWGN", "Rayleigh", "Rician"}:
            raise ValueError(f"Unsupported channel: {self.channel}")
        if self.csi_mode not in {"perfect", "estimated", "none"}:
            raise ValueError(f"Unsupported csi_mode: {self.csi_mode}")
        if self.target_power <= 0:
            raise ValueError("target_power must be positive")
        if self.pilot_symbols < 1:
            raise ValueError("pilot_symbols must be >= 1")
        if self.feedback_bits < 0:
            raise ValueError("feedback_bits must be >= 0")
        if self.csi_mode == "estimated" and self.feedback_bits == 0:
            raise ValueError(
                "feedback_bits=0 with csi_mode='estimated' silently zeroes the "
                "transmitter CSI. Use csi_mode='none' for the no-feedback "
                "control, or feedback_bits >= 1 for quantized feedback."
            )
        if self.feedback_delay < 0:
            raise ValueError("feedback_delay must be >= 0")
        if not 0.0 <= self.temporal_rho <= 1.0:
            raise ValueError("temporal_rho must be in [0, 1]")


@dataclass
class ModelConfig:
    num_layers: int = 4
    d_model: int = 128
    dff: int = 512
    num_heads: int = 8
    max_length: int = 32  # >= longest tokenized Europarl sentence (31 = 29 words + <START>+<END>); was 30 which overflowed the positional-encoding buffer
    dropout: float = 0.1
    context_dim: int = 32
    protection_hidden_dim: int = 128
    corrector_layers: int = 2
    alpha: float = 0.3
    scale_min: float = 0.5
    scale_max: float = 1.5
    confidence_threshold: float = 0.95
    confidence_temperature: float = 1.0


@dataclass
class TrainingConfig:
    seed: int = 42
    batch_size: int = 128
    epochs: int = 80
    learning_rate: float = 1e-4
    weight_decay: float = 5e-4
    lambda_correction: float = 0.5
    lambda_protection: float = 0.02
    lambda_gate: float = 0.01
    validation_fraction: float = 0.1
    split_seed: int = 2026
    train_snr_list: tuple[float, ...] = (0, 5, 10, 15, 20)
    validation_snr_list: tuple[float, ...] = (0, 5, 10, 15, 20)


def to_plain_dict(*objects: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for obj in objects:
        if hasattr(obj, "__dataclass_fields__"):
            out.update(asdict(obj))
        elif isinstance(obj, dict):
            out.update(obj)
        else:
            raise TypeError(f"Cannot serialize object of type {type(obj)!r}")
    return out
