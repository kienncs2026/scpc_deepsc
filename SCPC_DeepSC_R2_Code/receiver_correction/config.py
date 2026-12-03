from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CorrectorConfig:
    d_model: int = 64
    num_layers: int = 1
    num_heads: int = 4
    ff_dim: int = 256
    dropout: float = 0.1
    confidence_threshold: float = 0.60
    confidence_temperature: float = 0.75
    random_gate_rate: float = 0.0  # retained only for backward checkpoint compatibility
    variant: str = "confidence_gate_only"

    def validate(self) -> None:
        allowed = {
            "confidence_full",  # backward-compatible diagnostic only
            "confidence_gate_only",
            "always_on_control",
            "rate_matched_random_control",
        }
        if self.variant not in allowed:
            raise ValueError(f"Unsupported corrector variant: {self.variant}")
        if not 0.0 < self.confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be in (0, 1]")
        if self.confidence_temperature <= 0:
            raise ValueError("confidence_temperature must be positive")
        if self.d_model % self.num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")


@dataclass
class CorrectorTrainingConfig:
    seed: int = 42
    max_epochs: int = 80
    min_epochs: int = 50
    early_stopping_patience: int = 10
    min_relative_improvement: float = 1e-4
    convergence_window: int = 5
    convergence_tolerance: float = 1e-3
    batch_size: int = 128
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    lambda_harm: float = 0.5
    lambda_delta: float = 1e-4
    validation_fraction: float = 0.1
    split_seed: int = 2026
    train_snr_list: tuple[float, ...] = (0, 5, 10, 15, 20)
    validation_snr_list: tuple[float, ...] = (0, 5, 10, 15, 20)
