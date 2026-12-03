from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from dataclasses import asdict, fields

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from receiver_correction.config import CorrectorConfig
from receiver_correction.model import ReceiverCorrectionDeepSC
from reviewer_revision.config import ChannelConfig, ModelConfig


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_dataclass(cls, payload: dict):
    names = {item.name for item in fields(cls)}
    return cls(**{key: value for key, value in payload.items() if key in names})


def load_vocab(data_root: str):
    path = os.path.join(data_root, "europarl", "vocab.json")
    with open(path, "r", encoding="utf-8") as handle:
        vocab = json.load(handle)
    token_to_idx = vocab["token_to_idx"]
    pad = token_to_idx.get("<PAD>", token_to_idx.get("", 0))
    start = token_to_idx.get("<START>", pad)
    end = token_to_idx.get("<END>", pad)
    return token_to_idx, len(token_to_idx), pad, start, end


def load_backbone_metadata(path: str, channel: str = "Rayleigh"):
    payload = torch.load(path, map_location="cpu")
    model_cfg = build_dataclass(ModelConfig, payload["model_config"])
    channel_cfg = build_dataclass(ChannelConfig, payload["channel_config"])
    channel_cfg.channel = channel
    channel_cfg.feedback_bits = 0
    channel_cfg.feedback_delay = 0
    channel_cfg.validate()
    return payload, model_cfg, channel_cfg


def initialize_corrector(module: nn.Module) -> None:
    for parameter in module.parameters():
        if parameter.dim() > 1:
            nn.init.xavier_uniform_(parameter)
        else:
            nn.init.zeros_(parameter)


def build_model(
    data_root: str,
    backbone_checkpoint: str,
    corrector_checkpoint: str | None,
    variant: str | None,
    threshold: float = 0.95,
    temperature: float = 1.0,
    random_gate_rate: float = 0.70,
    device: torch.device | None = None,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone, model_cfg, channel_cfg = load_backbone_metadata(backbone_checkpoint)
    _, vocab_size, _, _, _ = load_vocab(data_root)
    corrector_cfg = None
    corrector_payload = None
    if corrector_checkpoint:
        corrector_payload = torch.load(corrector_checkpoint, map_location="cpu")
    if variant is not None:
        saved = (corrector_payload or {}).get("corrector_config", {})
        corrector_cfg = CorrectorConfig(
            d_model=int(saved.get("d_model", 64)),
            num_layers=int(saved.get("num_layers", 1)),
            num_heads=int(saved.get("num_heads", 4)),
            ff_dim=int(saved.get("ff_dim", 256)),
            dropout=float(saved.get("dropout", model_cfg.dropout)),
            confidence_threshold=threshold,
            confidence_temperature=temperature,
            random_gate_rate=random_gate_rate,
            variant=variant,
        )
    model = ReceiverCorrectionDeepSC(
        vocab_size,
        vocab_size,
        model_cfg,
        channel_cfg,
        corrector_cfg,
    ).to(device)
    model.load_frozen_backbone(backbone)
    if corrector_checkpoint:
        payload = corrector_payload if corrector_payload is not None else torch.load(corrector_checkpoint, map_location="cpu")
        if model.corrector is None:
            raise ValueError("A corrector checkpoint was provided for the baseline model")
        model.corrector.load_state_dict(payload["corrector_state_dict"], strict=True)
        saved_cfg = payload.get("corrector_config", {})
        model.corrector.set_temperature(float(saved_cfg.get("confidence_temperature", temperature)))
        model.corrector.set_threshold(float(saved_cfg.get("confidence_threshold", threshold)))
        model.corrector.set_random_gate_rate(float(saved_cfg.get("random_gate_rate", random_gate_rate)))
    model.eval()
    return model, model_cfg, channel_cfg


def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)
