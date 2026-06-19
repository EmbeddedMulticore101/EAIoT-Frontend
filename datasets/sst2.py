from __future__ import annotations

from collections import Counter
from typing import Tuple

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset


class SST2Dataset(Dataset):
    def __init__(
        self,
        split: str,
        vocab: dict[str, int] | None = None,
        seq_len: int = 32,
        min_freq: int = 2,
    ) -> None:
        super().__init__()

        self.seq_len = seq_len

        dataset = load_dataset("glue", "sst2", split=split)

        self.texts = dataset["sentence"]
        self.labels = dataset["label"]

        if vocab is None:
            self.vocab = self._build_vocab(self.texts, min_freq)
        else:
            self.vocab = vocab

        self.pad_idx = self.vocab["<pad>"]
        self.unk_idx = self.vocab["<unk>"]

    def _tokenize(self, text: str) -> list[str]:
        return text.lower().split()

    def _build_vocab(
        self,
        texts: list[str],
        min_freq: int,
    ) -> dict[str, int]:
        counter = Counter()

        for text in texts:
            counter.update(self._tokenize(text))

        vocab = {
            "<pad>": 0,
            "<unk>": 1,
        }

        for token, freq in counter.items():
            if freq >= min_freq:
                vocab[token] = len(vocab)

        return vocab

    def _encode(self, text: str) -> torch.Tensor:
        tokens = self._tokenize(text)

        ids = [
            self.vocab.get(token, self.unk_idx)
            for token in tokens[: self.seq_len]
        ]

        if len(ids) < self.seq_len:
            ids.extend([self.pad_idx] * (self.seq_len - len(ids)))

        return torch.tensor(ids, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(
        self,
        idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self._encode(self.texts[idx])
        y = torch.tensor(self.labels[idx], dtype=torch.long)

        return x, y


def get_dataloaders(
    seq_len: int = 32,
    batch_size: int = 32,
    num_workers: int = 0,
    shuffle: bool = True,
) -> Tuple[DataLoader, DataLoader]:

    train_dataset = SST2Dataset(
        split="train",
        seq_len=seq_len,
    )

    val_dataset = SST2Dataset(
        split="validation",
        vocab=train_dataset.vocab,
        seq_len=seq_len,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return train_loader, val_loader


def get_calibration_loader(
    num_samples: int = 200,
    seq_len: int = 32,
    batch_size: int = 1,
    num_workers: int = 0,
) -> DataLoader:

    train_dataset = SST2Dataset(
        split="train",
        seq_len=seq_len,
    )

    subset = torch.utils.data.Subset(
        train_dataset,
        range(min(num_samples, len(train_dataset))),
    )

    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )