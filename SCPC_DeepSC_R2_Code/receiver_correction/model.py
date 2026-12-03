from __future__ import annotations

from dataclasses import fields

import torch
import torch.nn as nn

from models.transceiver import DeepSC
from receiver_correction.config import CorrectorConfig
from receiver_correction.corrector import TokenConfidenceCorrector
from reviewer_revision.config import ChannelConfig, ModelConfig
from reviewer_revision.physical_channel import PilotAidedBlockFadingChannel


def dataclass_from_dict(cls, payload: dict):
    allowed = {item.name for item in fields(cls)}
    return cls(**{key: value for key, value in payload.items() if key in allowed})


def extract_base_state_dict(payload: dict) -> dict[str, torch.Tensor]:
    state = payload.get("state_dict", payload)
    prefixed = {key[5:]: value for key, value in state.items() if key.startswith("base.")}
    if prefixed:
        return prefixed
    # Support checkpoints saved directly from upstream DeepSC.
    expected_prefixes = ("encoder.", "channel_encoder.", "channel_decoder.", "decoder.", "dense.")
    direct = {key: value for key, value in state.items() if key.startswith(expected_prefixes)}
    if direct:
        return direct
    raise KeyError("Could not locate DeepSC backbone weights in checkpoint")


class ReceiverCorrectionDeepSC(nn.Module):
    """DeepSC with a frozen backbone and an optional confidence corrector.

    CSI is used only for conventional pilot-based equalization. No CSI vector is
    supplied to the neural corrector, and no transmitter-side protection block is
    present. This matches the narrowed paper claim.
    """

    def __init__(
        self,
        src_vocab_size: int,
        trg_vocab_size: int,
        model_config: ModelConfig,
        channel_config: ChannelConfig,
        corrector_config: CorrectorConfig | None,
    ) -> None:
        super().__init__()
        self.model_config = model_config
        self.channel_config = channel_config
        self.corrector_config = corrector_config
        self.base = DeepSC(
            model_config.num_layers,
            src_vocab_size,
            trg_vocab_size,
            model_config.max_length,
            model_config.max_length,
            model_config.d_model,
            model_config.num_heads,
            model_config.dff,
            model_config.dropout,
        )
        self.physical_channel = PilotAidedBlockFadingChannel(channel_config)
        self.corrector = (
            TokenConfidenceCorrector(trg_vocab_size, corrector_config)
            if corrector_config is not None
            else None
        )

    def load_frozen_backbone(self, checkpoint: dict) -> None:
        self.base.load_state_dict(extract_base_state_dict(checkpoint), strict=True)
        for parameter in self.base.parameters():
            parameter.requires_grad = False
        self.base.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        # The DeepSC backbone is a fixed reference for every correction variant.
        self.base.eval()
        return self

    def sample_channel_state(self, batch_size, snr_db, device, dtype):
        return self.physical_channel.sample_state(batch_size, snr_db, device, dtype)

    def encode_channel(
        self,
        src: torch.Tensor,
        src_mask: torch.Tensor,
        snr_db: float,
        fixed_state=None,
    ) -> tuple[torch.Tensor, dict]:
        with torch.no_grad():
            features = self.base.encoder(src, src_mask)
            encoded = self.base.channel_encoder(features)
            state = fixed_state or self.sample_channel_state(
                src.size(0), snr_db, src.device, features.dtype
            )
            observation = self.physical_channel.transmit(encoded, state)
            memory = self.base.channel_decoder(observation.equalized_signal)
        aux = {
            **observation.detached_diagnostics(),
            "data_channel_uses": observation.channel_uses,
            "pilot_channel_uses": 0
            if self.channel_config.csi_mode == "perfect"
            else self.channel_config.pilot_symbols,
            "forward_channel_uses_total": observation.channel_uses
            + (
                0
                if self.channel_config.csi_mode == "perfect"
                else self.channel_config.pilot_symbols
            ),
            "feedback_bits_total": 0,
        }
        return memory, aux

    def base_logits(self, trg_inp, memory, look_ahead_mask, src_mask):
        with torch.no_grad():
            decoded = self.base.decoder(trg_inp, memory, look_ahead_mask, src_mask)
            return self.base.dense(decoded)

    def correct_logits(
        self,
        base_logits: torch.Tensor,
        padding_mask: torch.Tensor | None,
        random_values: torch.Tensor | None = None,
        gate_mask: torch.Tensor | None = None,  # R1-FIX-1
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if self.corrector is None:
            probs = torch.softmax(base_logits, dim=-1)
            confidence = probs.max(dim=-1).values
            entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
            entropy = entropy / torch.log(
                torch.tensor(probs.size(-1), device=probs.device, dtype=probs.dtype)
            )
            zeros = torch.zeros_like(confidence)
            counts = zeros.sum(dim=1)
            return base_logits, {
                "confidence": confidence,
                "entropy": entropy,
                "applied_gate": zeros,
                "confidence_reference_gate": zeros,
                "gate_count_actual": counts,
                "gate_count_reference": counts,
                "gate_count_abs_error": counts,
                "delta_norm": zeros,
                "corrected_delta_norm": zeros,
            }
        return self.corrector(base_logits.detach(), padding_mask, random_values, gate_mask)
