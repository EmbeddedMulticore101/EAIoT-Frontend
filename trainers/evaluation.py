"""Evaluation helpers for trained models."""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader
from typing import Tuple, Optional
from .targets import classification_targets, regression_targets

def evaluate_classification(model: nn.Module, data_loader: DataLoader,
                            device: Optional[str] = None) -> float:
    """Compute classification accuracy over a dataset.

    Parameters
    ----------
    model: nn.Module
        The trained classifier.
    data_loader: DataLoader
        Dataloader providing `(inputs, targets)` pairs.
    device: str, optional
        Device on which to run the evaluation.  If omitted, will use CUDA
        if available.

    Returns
    -------
    float
        The accuracy in the range [0,1].
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.eval()
    model.to(device)
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in data_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            if not torch.isfinite(outputs).all():
                raise ValueError('Classification model returned nonfinite outputs.')
            targets = classification_targets(outputs, targets)
            predicted = outputs.argmax(dim=1)
            valid = targets != -100  # The default CrossEntropyLoss ignore index.
            total += valid.sum().item()
            correct += ((predicted == targets) & valid).sum().item()
    if not total:
        raise ValueError('Classification loader yielded no valid targets.')
    return correct / total

def evaluate_regression(model: nn.Module, data_loader: DataLoader,
                        device: Optional[str] = None) -> float:
    """Compute mean squared error over a regression dataset.

    Parameters
    ----------
    model: nn.Module
        The trained regression model.
    data_loader: DataLoader
        Dataloader providing `(inputs, targets)` pairs.
    device: str, optional
        Device on which to run the evaluation.  If omitted, will use CUDA
        if available.

    Returns
    -------
    float
        The mean squared error.
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.eval()
    model.to(device)
    mse_loss = nn.MSELoss(reduction='sum')
    total_loss = 0.0
    count = 0
    with torch.no_grad():
        for inputs, targets in data_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            targets = regression_targets(outputs, targets)
            if not torch.isfinite(outputs).all() or not torch.isfinite(targets).all():
                raise ValueError('Regression values must be finite.')
            loss = mse_loss(outputs, targets)
            total_loss += loss.item()
            count += targets.numel()
    if not count:
        raise ValueError('Regression loader yielded no targets.')
    return total_loss / count
