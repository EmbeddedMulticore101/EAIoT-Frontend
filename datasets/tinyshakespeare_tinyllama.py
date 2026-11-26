"""Tiny Shakespeare dataset loader for byte-level language modeling.

Downloads the "Tiny Shakespeare" corpus (Andrej Karpathy's char-rnn /
nanoGPT toy dataset -- ~1MB of Shakespeare text, one of the most commonly
used small datasets for language model demos) and serves it as
next-token-prediction windows, matching tinyllama_style_lm.py's expected
input/target shapes.

Tokenization is byte-level: every raw UTF-8 byte (0-255) is its own token,
so vocab_size=256 always matches, and no separate tokenizer/vocab file is
needed.
"""

from __future__ import annotations

import os
import urllib.request
from typing import Tuple

import torch
from torch.utils.data import DataLoader, Dataset

_TINYSHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def _load_or_download_text(root: str, download: bool) -> bytes:
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, "tinyshakespeare.txt")

    if not os.path.exists(path):
        if not download:
            raise FileNotFoundError(
                f"{path} not found and download=False. Set download=True to fetch it, "
                f"or place the Tiny Shakespeare text file there manually."
            )
        print(f"Downloading Tiny Shakespeare dataset to {path} ...")
        urllib.request.urlretrieve(_TINYSHAKESPEARE_URL, path)

    with open(path, "rb") as f:
        return f.read()


class ByteLevelLMDataset(Dataset):
    """Next-token byte-level language modeling dataset.

    Each sample is a contiguous window of `seq_len` byte tokens, paired
    with the same window shifted one position to the right as the target
    -- the standard next-token-prediction setup used to train causal LMs.
    """

    def __init__(self, data: torch.Tensor, seq_len: int) -> None:
        if len(data) <= seq_len:
            raise ValueError(
                f"Text split has only {len(data)} tokens, which is not longer than "
                f"seq_len={seq_len}. Use a shorter --seq-len or a larger dataset split."
            )
        self.data = data
        self.seq_len = seq_len

    def __len__(self) -> int:
        return len(self.data) - self.seq_len

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.data[idx: idx + self.seq_len]
        y = self.data[idx + 1: idx + self.seq_len + 1]
        return x, y


def get_dataloaders(
    train_batch_size: int = 64,
    test_batch_size: int = 64,
    root: str = "./data",
    download: bool = True,
    seq_len: int = 12,
    num_workers: int = 0,
    train_split: float = 0.9,
) -> Tuple[DataLoader, DataLoader]:
    """Return training and testing dataloaders for Tiny Shakespeare.

    Parameters
    ----------
    train_batch_size, test_batch_size: int
        Batch sizes for the train/test loaders.
    root: str
        Directory to cache the downloaded text file.
    download: bool
        If True, downloads the dataset if not already cached in `root`.
    seq_len: int
        Length of each training window (forwarded from --seq-len).
    num_workers: int
        DataLoader worker processes.
    train_split: float
        Fraction of the text used for training; the remainder is test data.

    Returns
    -------
    (DataLoader, DataLoader)
        Training and testing dataloaders. Each batch is
        (input_ids, target_ids), both shaped (batch_size, seq_len).
    """
    text_bytes = _load_or_download_text(root, download)
    data = torch.tensor(list(text_bytes), dtype=torch.long)  # each byte (0-255) is one token

    split_idx = int(len(data) * train_split)
    train_data = data[:split_idx]
    test_data = data[split_idx:]

    train_set = ByteLevelLMDataset(train_data, seq_len)
    test_set = ByteLevelLMDataset(test_data, seq_len)

    train_loader = DataLoader(train_set, batch_size=train_batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=test_batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, test_loader


def get_calibration_loader(
    root: str = "./data",
    batch_size: int = 1,
    seq_len: int = 12,
    num_samples: int = 200,
    num_workers: int = 0,
) -> DataLoader:
    """Return a small subset of the training data for quantization calibration."""
    text_bytes = _load_or_download_text(root, download=True)
    data = torch.tensor(list(text_bytes), dtype=torch.long)

    split_idx = int(len(data) * 0.9)
    train_data = data[:split_idx]

    dataset = ByteLevelLMDataset(train_data, seq_len)
    num_samples = min(num_samples, len(dataset))
    subset = torch.utils.data.Subset(dataset, range(num_samples))
    return DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=num_workers)


def decode(token_ids) -> str:
    """Convenience helper: turn a sequence of byte token ids back into text."""
    if isinstance(token_ids, torch.Tensor):
        token_ids = token_ids.tolist()
    return bytes(token_ids).decode("utf-8", errors="replace")