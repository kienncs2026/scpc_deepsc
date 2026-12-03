from __future__ import annotations

import json
import os
import pickle
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset


class EuroparlPickleDataset(Dataset):
    def __init__(self, data_root: str, split: str) -> None:
        path = os.path.join(data_root, "europarl", f"{split}_data.pkl")
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Dataset file not found: {path}. Set --data-root to the directory "
                "that contains europarl/train_data.pkl and europarl/test_data.pkl."
            )
        with open(path, "rb") as handle:
            self.data = pickle.load(handle)

    def __getitem__(self, index: int):
        return self.data[index]

    def __len__(self) -> int:
        return len(self.data)


def collate_sentences(batch) -> torch.Tensor:
    if not batch:
        raise ValueError("Empty batch")
    ordered = sorted(batch, key=len, reverse=True)
    max_len = max(len(item) for item in ordered)
    output = np.zeros((len(ordered), max_len), dtype=np.int64)
    for row, sentence in enumerate(ordered):
        output[row, : len(sentence)] = sentence
    return torch.from_numpy(output)


@dataclass
class DataBundle:
    train_loader: DataLoader
    validation_loader: DataLoader
    test_loader: DataLoader | None
    train_indices: list[int]
    validation_indices: list[int]


def deterministic_train_validation_split(
    n_samples: int,
    validation_fraction: float,
    split_seed: int,
) -> tuple[list[int], list[int]]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in (0, 1)")
    generator = np.random.default_rng(split_seed)
    order = generator.permutation(n_samples)
    n_validation = max(1, int(round(n_samples * validation_fraction)))
    validation = order[:n_validation].tolist()
    train = order[n_validation:].tolist()
    return train, validation


def build_data_bundle(
    data_root: str,
    batch_size: int,
    validation_fraction: float = 0.1,
    split_seed: int = 2026,
    num_workers: int = 0,
    include_test: bool = False,
) -> DataBundle:
    full_train = EuroparlPickleDataset(data_root, "train")
    test = EuroparlPickleDataset(data_root, "test") if include_test else None
    train_indices, validation_indices = deterministic_train_validation_split(
        len(full_train), validation_fraction, split_seed
    )
    train = Subset(full_train, train_indices)
    validation = Subset(full_train, validation_indices)
    common = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_sentences,
    )
    return DataBundle(
        train_loader=DataLoader(train, shuffle=True, **common),
        validation_loader=DataLoader(validation, shuffle=False, **common),
        test_loader=DataLoader(test, shuffle=False, **common) if test is not None else None,
        train_indices=train_indices,
        validation_indices=validation_indices,
    )


def save_split_manifest(
    path: str,
    train_indices: list[int],
    validation_indices: list[int],
    split_seed: int,
) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "split_seed": split_seed,
        "n_train": len(train_indices),
        "n_validation": len(validation_indices),
        "train_indices": train_indices,
        "validation_indices": validation_indices,
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
