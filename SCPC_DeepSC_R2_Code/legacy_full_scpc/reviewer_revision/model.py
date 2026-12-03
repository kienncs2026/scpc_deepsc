from __future__ import annotations

import torch
import torch.nn as nn

from models.transceiver import DeepSC
from reviewer_revision.config import ChannelConfig, ModelConfig
from reviewer_revision.context_encoder import CausalChannelContextEncoder
from reviewer_revision.physical_channel import PilotAidedBlockFadingChannel
from reviewer_revision.semantic_corrector import CalibratedReliabilityCorrector
from reviewer_revision.semantic_protection import CausalTokenProtection


class ReviewerRevisionDeepSC(nn.Module):
    """DeepSC with causal channel context, fixed-power protection, and correction."""

    def __init__(
        self,
        src_vocab_size: int,
        trg_vocab_size: int,
        model_config: ModelConfig,
        channel_config: ChannelConfig,
        use_protection: bool = True,
        use_corrector: bool = True,
    ) -> None:
        super().__init__()
        self.model_config = model_config
        self.channel_config = channel_config
        self.use_protection = use_protection
        self.use_corrector = use_corrector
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
        self.context_encoder = CausalChannelContextEncoder(
            context_dim=model_config.context_dim
        )
        self.semantic_protection = CausalTokenProtection(
            d_model=model_config.d_model,
            context_dim=model_config.context_dim,
            hidden_dim=model_config.protection_hidden_dim,
            alpha=model_config.alpha,
            scale_min=model_config.scale_min,
            scale_max=model_config.scale_max,
        )
        self.semantic_corrector = CalibratedReliabilityCorrector(
            vocab_size=trg_vocab_size,
            context_dim=model_config.context_dim,
            d_model=model_config.d_model,
            num_layers=model_config.corrector_layers,
            num_heads=max(1, model_config.num_heads // 2),
            ff_dim=model_config.dff,
            dropout=model_config.dropout,
            confidence_threshold=model_config.confidence_threshold,
            temperature=model_config.confidence_temperature,
        )
        self.physical_channel = PilotAidedBlockFadingChannel(channel_config)

    @property
    def encoder(self):
        return self.base.encoder

    @property
    def channel_encoder(self):
        return self.base.channel_encoder

    @property
    def channel_decoder(self):
        return self.base.channel_decoder

    @property
    def decoder(self):
        return self.base.decoder

    @property
    def dense(self):
        return self.base.dense

    def sample_channel_state(
        self,
        batch_size: int,
        snr_db: float | torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ):
        return self.physical_channel.sample_state(
            batch_size, snr_db, device, dtype
        )

    def encode_and_transmit(
        self,
        src: torch.Tensor,
        src_mask: torch.Tensor,
        pad_idx: int,
        snr_db: float | torch.Tensor,
        context_mode: str = "causal",
        fixed_state=None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | int]]:
        semantic_features = self.base.encoder(src, src_mask)
        state = (
            fixed_state
            if fixed_state is not None
            else self.sample_channel_state(
                src.size(0), snr_db, src.device, semantic_features.dtype
            )
        )
        if not self.use_protection and not self.use_corrector:
            zero_context = torch.zeros(
                src.size(0),
                self.model_config.context_dim,
                device=src.device,
                dtype=semantic_features.dtype,
            )
            contexts = {
                "tx_context": zero_context,
                "rx_context": zero_context,
                "tx_raw": torch.zeros(src.size(0), 9, device=src.device, dtype=semantic_features.dtype),
                "rx_raw": torch.zeros(src.size(0), 9, device=src.device, dtype=semantic_features.dtype),
            }
        else:
            contexts = self.context_encoder(
                state, self.channel_config, context_mode=context_mode
            )
        padding_mask = src.eq(pad_idx)

        if self.use_protection:
            protected, protection_aux = self.semantic_protection(
                semantic_features, contexts["tx_context"], padding_mask
            )
        else:
            protected = semantic_features
            valid = (~padding_mask).to(semantic_features.dtype)
            ones = torch.ones_like(valid)
            protection_aux = {
                "protection_score_logits": torch.zeros_like(valid),
                "protection_score_weights": valid
                / valid.sum(dim=1, keepdim=True).clamp_min(1.0),
                "protection_response": torch.zeros_like(valid),
                "scale": ones,
                "scale_mean": torch.ones(src.size(0), device=src.device),
                "scale_std": torch.zeros(src.size(0), device=src.device),
            }

        encoded_channel = self.base.channel_encoder(protected)
        observation = self.physical_channel.transmit(encoded_channel, state)
        memory = self.base.channel_decoder(observation.equalized_signal)
        uses_feedback = (
            self.use_protection
            and context_mode == "causal"
            and self.channel_config.csi_mode == "estimated"
        )
        pilot_uses = 0 if self.channel_config.csi_mode == "perfect" else self.channel_config.pilot_symbols
        feedback_bits_total = 2 * self.channel_config.feedback_bits if uses_feedback else 0
        aux: dict[str, torch.Tensor | int] = {
            **contexts,
            **protection_aux,
            **observation.detached_diagnostics(),
            "data_channel_uses": observation.channel_uses,
            "pilot_channel_uses": pilot_uses,
            "forward_channel_uses_total": observation.channel_uses + pilot_uses,
            "feedback_bits_total": feedback_bits_total,
            "h_true": state.h_true,
            "h_rx": state.h_rx,
            "h_tx": state.h_tx,
        }
        return memory, aux

    def decode_base_logits(
        self,
        trg_inp: torch.Tensor,
        memory: torch.Tensor,
        look_ahead_mask: torch.Tensor,
        src_mask: torch.Tensor,
    ) -> torch.Tensor:
        decoder_output = self.base.decoder(
            trg_inp, memory, look_ahead_mask, src_mask
        )
        return self.base.dense(decoder_output)

    def correct_logits(
        self,
        base_logits: torch.Tensor,
        rx_context: torch.Tensor,
        padding_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if not self.use_corrector:
            zeros = torch.zeros(
                base_logits.shape[:2],
                device=base_logits.device,
                dtype=base_logits.dtype,
            )
            return base_logits, {
                "confidence": torch.softmax(base_logits, dim=-1).max(dim=-1).values,
                "entropy": zeros,
                "hard_gate": zeros,
                "learned_gate": zeros,
                "applied_gate": zeros,
                "delta_norm": zeros,
            }
        return self.semantic_corrector(
            base_logits, rx_context, padding_mask=padding_mask
        )
