"""Tiny Shakespeare dataset loader for BERT-style masked language modeling.

Same underlying corpus and byte-level tokenization as tinyshakespeare.py
(vocab_size=256, one raw UTF-8 byte per token), but windows are prepared
as masked-LM samples instead of next-token-prediction samples, matching
what bert.py's forward() actually needs.

WHY THIS IS A SEPARATE FILE FROM tinyshakespeare.py
----------------------------------------------------
tinyshakespeare.py's ByteLevelLMDataset builds (x, y) where y is x shifted
one position to the right -- correct for a *causal* model like
tinyllama_style_lm.py, which can only see positions <= i.

bert.py's attention is bidirectional (no causal mask), so every position
can already see every other position, including position i+1. If you fed
that "shift by one" dataset into BERT, position i could just copy the
value it sees at position i+1 -- which is exactly the target -- without
learning anything about language. Loss would look great and mean nothing.

This file instead does real BERT-style masking: some positions in the
input are corrupted (masked / replaced / kept), and only *those*
positions are scored, using the original unmasked token as the label.

MASKING RECIPE
--------------
Standard BERT recipe, applied per position independently with probability
`mask_prob` (default 0.15) of being "selected." For each selected
position:
  - 80% of the time: replace with the [MASK] token id.
  - 10% of the time: replace with a random byte value.
  - 10% of the time: leave unchanged (still scored).
Unselected positions are not scored: their target is set to -100, which
is nn.CrossEntropyLoss's default `ignore_index`, so main.py's plain
CrossEntropyLoss(output, target) already does the right thing with no
extra code -- this is the "ignore_index convention" bert.py's docstring
mentions.

THE [MASK] TOKEN AND vocab_size
--------------------------------
Byte-level tokenization already uses every value 0-255, so there's no
free id for [MASK] without growing the vocabulary to 257. That's a real
option, but it requires bumping vocab_size in bert.py's get_model() --
and main.py only forwards --seq-len to get_model() by default, not
vocab_size, so a 257-vocab dataset paired with an unedited bert.py would
silently mismatch.

Instead, this file scans the actual downloaded text for a byte value
that never occurs in it and reuses that as [MASK], keeping vocab_size=256
untouched. Tiny Shakespeare is plain ASCII prose, so a handful of control
bytes never appear (0x00, 0x01, 0x02, ... are checked in that order). If
somehow every candidate byte does appear (it won't, for this corpus),
get_dataloaders() raises rather than silently reusing a real character as
a fake [MASK].

If you'd rather do it "properly" with a true 257th vocab slot: edit
bert.py's BertStyleMLM/get_model default vocab_size to 257, then call
get_model(vocab_size=257) directly (or add --vocab-size plumbing to
main.py) and set MASK_TOKEN_ID = 256 here instead of scanning for a free
byte.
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

# Candidate byte values to try as [MASK], in preference order. All are
# non-printing control characters vanishingly unlikely to appear in
# English prose; \n (0x0A) and \t (0x09) are deliberately excluded since
# Tiny Shakespeare does use them for formatting.
_MASK_CANDIDATE_BYTES = [0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x0B, 0x0C]

IGNORE_INDEX = -100  # matches nn.CrossEntropyLoss's default ignore_index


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


def _find_unused_byte(text_bytes: bytes) -> int:
    """Return the first candidate byte value that never occurs in text_bytes."""
    present = set(text_bytes)
    for candidate in _MASK_CANDIDATE_BYTES:
        if candidate not in present:
            return candidate
    raise ValueError(
        "None of the reserved control bytes are free in this corpus, so there's no "
        "safe [MASK] id at vocab_size=256. Grow bert.py's vocab_size to 257 and use "
        "a real 257th token id instead (see the module docstring)."
    )


class ByteLevelMLMDataset(Dataset):
    """BERT-style masked-LM dataset over contiguous byte windows.

    Each sample is a contiguous window of `seq_len` byte tokens. A random
    subset of positions is corrupted (masked_input); the returned target
    holds the *original* token id at corrupted positions and IGNORE_INDEX
    everywhere else, so loss is only computed where masking happened.
    """

    def __init__(
        self,
        data: torch.Tensor,
        seq_len: int,
        mask_token_id: int,
        vocab_size: int = 256,
        mask_prob: float = 0.15,
    ) -> None:
        if len(data) <= seq_len:
            raise ValueError(
                f"Text split has only {len(data)} tokens, which is not longer than "
                f"seq_len={seq_len}. Use a shorter --seq-len or a larger dataset split."
            )
        self.data = data
        self.seq_len = seq_len
        self.mask_token_id = mask_token_id
        self.vocab_size = vocab_size
        self.mask_prob = mask_prob

    def __len__(self) -> int:
        # Unlike the next-token dataset, there's no "+1 lookahead" needed,
        # so every start position up to the last full window is valid.
        return len(self.data) - self.seq_len + 1

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        original = self.data[idx: idx + self.seq_len].clone()
        masked_input = original.clone()
        target = torch.full_like(original, IGNORE_INDEX)

        select_mask = torch.rand(self.seq_len) < self.mask_prob
        selected_positions = select_mask.nonzero(as_tuple=True)[0]

        for pos in selected_positions:
            target[pos] = original[pos]  # only scored positions get a real label

            action = torch.rand(1).item()
            if action < 0.8:
                masked_input[pos] = self.mask_token_id
            elif action < 0.9:
                masked_input[pos] = torch.randint(0, self.vocab_size, (1,)).item()
            # else: leave masked_input[pos] unchanged (the "10% keep" case)

        return masked_input, target


def get_dataloaders(
    train_batch_size: int = 64,
    test_batch_size: int = 64,
    root: str = "./data",
    download: bool = True,
    seq_len: int = 12,
    num_workers: int = 0,
    train_split: float = 0.9,
    mask_prob: float = 0.15,
) -> Tuple[DataLoader, DataLoader]:
    """Return training and testing dataloaders for masked-LM Tiny Shakespeare.

    Parameters mirror tinyshakespeare.py's get_dataloaders(), plus
    mask_prob (fraction of positions selected for masking per sample).
    Note main.py only forwards root/batch sizes/seq_len automatically;
    mask_prob keeps its default unless you call this function directly.

    Returns
    -------
    (DataLoader, DataLoader)
        Each batch is (masked_input_ids, target_ids), both shaped
        (batch_size, seq_len). target_ids uses IGNORE_INDEX (-100) at
        every position that wasn't selected for masking.
    """
    text_bytes = _load_or_download_text(root, download)
    mask_token_id = _find_unused_byte(text_bytes)

    data = torch.tensor(list(text_bytes), dtype=torch.long)

    split_idx = int(len(data) * train_split)
    train_data = data[:split_idx]
    test_data = data[split_idx:]

    train_set = ByteLevelMLMDataset(train_data, seq_len, mask_token_id, mask_prob=mask_prob)
    test_set = ByteLevelMLMDataset(test_data, seq_len, mask_token_id, mask_prob=mask_prob)

    train_loader = DataLoader(train_set, batch_size=train_batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=test_batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, test_loader


def get_calibration_loader(
    root: str = "./data",
    batch_size: int = 1,
    seq_len: int = 12,
    num_samples: int = 200,
    num_workers: int = 0,
    mask_prob: float = 0.15,
) -> DataLoader:
    """Return a small subset of the training data for quantization calibration."""
    text_bytes = _load_or_download_text(root, download=True)
    mask_token_id = _find_unused_byte(text_bytes)

    data = torch.tensor(list(text_bytes), dtype=torch.long)
    split_idx = int(len(data) * 0.9)
    train_data = data[:split_idx]

    dataset = ByteLevelMLMDataset(train_data, seq_len, mask_token_id, mask_prob=mask_prob)
    num_samples = min(num_samples, len(dataset))
    subset = torch.utils.data.Subset(dataset, range(num_samples))
    return DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=num_workers)


def decode(token_ids) -> str:
    """Convenience helper: turn a sequence of byte token ids back into text.

    [MASK] tokens (a reserved control byte, see module docstring) decode
    to a non-printing character -- fine for debugging tensors, but don't
    expect readable text where masking happened.
    """
    if isinstance(token_ids, torch.Tensor):
        token_ids = token_ids.tolist()
    return bytes(token_ids).decode("utf-8", errors="replace")