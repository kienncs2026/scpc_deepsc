from __future__ import annotations

import os
import sys
import unittest

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from receiver_correction.config import CorrectorConfig
from receiver_correction.corrector import TokenConfidenceCorrector
from receiver_correction.model import ReceiverCorrectionDeepSC
from receiver_correction.pipeline import teacher_forcing_forward
from reviewer_revision.config import ChannelConfig, ModelConfig


class CorrectorUnitTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.logits = torch.randn(3, 6, 19)
        self.padding = torch.tensor(
            [
                [False, False, False, False, False, False],
                [False, False, False, False, True, True],
                [False, False, False, True, True, True],
            ]
        )

    def build(self, variant):
        cfg = CorrectorConfig(
            d_model=16,
            num_layers=1,
            num_heads=4,
            ff_dim=32,
            dropout=0.0,
            confidence_threshold=0.20,
            variant=variant,
        )
        return TokenConfidenceCorrector(19, cfg)

    def test_parameter_count_is_matched(self):
        variants = [
            "confidence_gate_only",
            "always_on_control",
            "rate_matched_random_control",
        ]
        counts = [sum(p.numel() for p in self.build(v).parameters()) for v in variants]
        self.assertEqual(len(set(counts)), 1)

    def test_always_on_gate_excludes_padding(self):
        model = self.build("always_on_control")
        _, aux = model(self.logits, self.padding)
        expected = (~self.padding).to(aux["applied_gate"].dtype)
        self.assertTrue(torch.equal(aux["applied_gate"], expected))

    def test_confidence_gate_matches_threshold(self):
        model = self.build("confidence_gate_only")
        _, aux = model(self.logits, self.padding)
        expected = (
            (aux["confidence"] < model.config.confidence_threshold)
            & (~self.padding)
        ).to(aux["applied_gate"].dtype)
        self.assertTrue(torch.equal(aux["applied_gate"], expected))

    def test_rate_matched_random_has_exact_per_sentence_count(self):
        model = self.build("rate_matched_random_control")
        random_values = torch.linspace(0, 1, steps=18).reshape(3, 6, 1)
        _, aux = model(self.logits, self.padding, random_values=random_values)
        self.assertTrue(
            torch.equal(aux["gate_count_actual"], aux["gate_count_reference"])
        )
        self.assertTrue(torch.all(aux["gate_count_abs_error"] == 0))
        self.assertTrue(torch.all(aux["applied_gate"][self.padding] == 0))

    def test_rate_matched_random_is_deterministic_with_keys(self):
        model = self.build("rate_matched_random_control")
        keys = torch.rand(3, 6, 1)
        out1, aux1 = model(self.logits, self.padding, random_values=keys)
        out2, aux2 = model(self.logits, self.padding, random_values=keys)
        self.assertTrue(torch.equal(aux1["applied_gate"], aux2["applied_gate"]))
        self.assertTrue(torch.allclose(out1, out2))

    def test_gate_only_and_always_are_equal_if_all_tokens_activated(self):
        gate_only = self.build("confidence_gate_only")
        always = self.build("always_on_control")
        always.load_state_dict(gate_only.state_dict())
        gate_only.set_threshold(1.0)
        out_a, _ = gate_only(self.logits, self.padding)
        out_b, _ = always(self.logits, self.padding)
        self.assertTrue(torch.allclose(out_a, out_b, atol=1e-6))


class EndToEndSmokeTests(unittest.TestCase):
    def test_backbone_is_frozen_and_corrector_receives_gradients(self):
        torch.manual_seed(11)
        model_cfg = ModelConfig(
            num_layers=1,
            d_model=16,
            dff=32,
            num_heads=4,
            max_length=8,
            dropout=0.0,
        )
        channel_cfg = ChannelConfig(
            channel="Rayleigh",
            target_power=1.0,
            pilot_symbols=2,
            csi_mode="estimated",
            feedback_bits=0,
        )
        corr_cfg = CorrectorConfig(
            d_model=16,
            num_layers=1,
            num_heads=4,
            ff_dim=32,
            dropout=0.0,
            confidence_threshold=0.60,
            variant="confidence_gate_only",
        )
        model = ReceiverCorrectionDeepSC(23, 23, model_cfg, channel_cfg, corr_cfg)
        for p in model.base.parameters():
            p.requires_grad = False
        src = torch.tensor(
            [
                [1, 4, 5, 6, 2, 0, 0, 0],
                [1, 7, 8, 9, 10, 11, 2, 0],
            ]
        )
        criterion = nn.CrossEntropyLoss(reduction="none")
        out = teacher_forcing_forward(
            model,
            src,
            src,
            5.0,
            0,
            criterion,
            lambda_harm=0.5,
            lambda_delta=1e-4,
        )
        out.total.backward()
        self.assertTrue(all(p.grad is None for p in model.base.parameters()))
        self.assertTrue(any(p.grad is not None for p in model.corrector.parameters()))
        self.assertAlmostEqual(float(out.aux["tx_power"].mean()), 1.0, places=5)
        self.assertEqual(int(out.aux["feedback_bits_total"]), 0)


if __name__ == "__main__":
    unittest.main()
