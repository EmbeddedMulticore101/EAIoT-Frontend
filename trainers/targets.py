"""Shape checks shared by loss computation and evaluation."""
from __future__ import annotations

import torch


def classification_targets(outputs: torch.Tensor, targets: torch.Tensor, *,
                           soft_labels: bool = False, ignore_index: int = -100) -> torch.Tensor:
    if outputs.ndim < 2:
        raise ValueError('Classification outputs must have a class dimension at axis 1.')
    expected = outputs.shape[:1] + outputs.shape[2:]
    if targets.shape == outputs.shape and targets.is_floating_point():
        if (not torch.isfinite(targets).all() or (targets < 0).any() or
                not torch.allclose(targets.sum(1), torch.ones_like(targets.sum(1)), atol=1e-5, rtol=1e-4)):
            raise ValueError('Soft classification targets must be finite nonnegative probabilities summing to one.')
        return targets if soft_labels else targets.argmax(1)
    if targets.shape != expected and targets.ndim == 2 and targets.shape[-1] == 1 and len(expected) == 1:
        targets = targets.squeeze(-1)
    if targets.shape != expected:
        raise ValueError(f'Classification target shape {tuple(targets.shape)} must match {tuple(expected)}.')
    if targets.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError('Classification targets must contain integer class indices. Use --classification false for regression.')
    if ((targets != ignore_index) & ((targets < 0) | (targets >= outputs.shape[1]))).any():
        raise ValueError('Classification target index is outside the model class range.')
    return targets.long()


def regression_targets(outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    if outputs.shape == targets.shape:
        return targets
    if outputs.ndim == 2 and outputs.shape[-1] == 1 and targets.shape == outputs.shape[:1]:
        return targets.unsqueeze(-1)
    if targets.ndim == 2 and targets.shape[-1] == 1 and outputs.shape == targets.shape[:1]:
        return targets.squeeze(-1)
    raise ValueError(f'Regression output shape {tuple(outputs.shape)} does not match target shape {tuple(targets.shape)}; broadcasting is disabled.')
