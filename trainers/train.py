"""Generic training loop implementation.

This module provides a helper function for running a standard training loop
over a PyTorch dataloader.  It is intentionally simple and intended to
illustrate the basic pattern of training a model.  Users with more
sophisticated requirements should feel free to adapt it.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from typing import Callable, Optional
from .targets import classification_targets, regression_targets


def train_model(model: nn.Module, train_loader: DataLoader, criterion: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
                optimizer: Optimizer, epochs: int = 1, device: Optional[str] = None,
                log_interval: int = 100,
                epoch_end_callback: Optional[Callable[[nn.Module, int], None]] = None) -> nn.Module:
    """Train a model for a number of epochs.

    Parameters
    ----------
    model: nn.Module
        The model to train.
    train_loader: DataLoader
        A dataloader providing batches of `(inputs, targets)`.
    criterion: callable
        Loss function.
    optimizer: Optimizer
        Optimiser used to update model parameters.
    epochs: int
        Number of full passes over the training data.
    device: str, optional
        Device on which to run training (e.g. ``'cuda'`` or ``'cpu'``).  If
        omitted, uses CUDA if available.
    log_interval: int
        How frequently (in batches) to print progress information.
    epoch_end_callback: callable, optional
        Function called as ``epoch_end_callback(model, epoch_number)`` after
        each epoch. This is used by the CLI to apply pruning during training.

    Returns
    -------
    nn.Module
        The trained model (returned for convenience).
    """
    if not isinstance(epochs, int) or epochs < 1:
        raise ValueError('Training epochs must be a positive integer.')
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    before = dict(model.named_parameters())
    before_devices = {name: parameter.device for name, parameter in before.items()}
    optimizer_state = optimizer.state_dict() if optimizer.state else None
    model.to(device)
    after = dict(model.named_parameters())
    replacements = {parameter: after[name] for name, parameter in before.items() if name in after}
    converted = any(parameter is not after[name] or before_devices[name] != after[name].device
                    for name, parameter in before.items() if name in after)
    if converted:
        for group in optimizer.param_groups:
            group['params'] = [replacements.get(parameter, parameter) for parameter in group['params']]
        if optimizer_state is not None:
            optimizer.load_state_dict(optimizer_state)
    if isinstance(criterion, nn.Module):
        criterion.to(device)
    for epoch in range(epochs):
        model.train()
        batches = 0
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            if isinstance(criterion, (nn.CrossEntropyLoss, nn.NLLLoss)):
                targets = classification_targets(outputs, targets,
                    soft_labels=isinstance(criterion, nn.CrossEntropyLoss), ignore_index=criterion.ignore_index)
            elif isinstance(criterion, (nn.MSELoss, nn.L1Loss, nn.SmoothL1Loss, nn.HuberLoss)):
                targets = regression_targets(outputs, targets)

            loss = criterion(outputs, targets)
            if not torch.isfinite(loss).all():
                raise ValueError(f'Training loss is not finite at epoch {epoch + 1}, batch {batch_idx}.')
            loss.backward()
            optimizer.step()
            batches += 1
            if log_interval > 0 and batch_idx % log_interval == 0:
                print(f"Epoch {epoch+1}/{epochs} Batch {batch_idx}/{len(train_loader)}\tLoss: {loss.item():.4f}")
        if not batches:
            raise ValueError('Training loader yielded no batches.')
        epoch_number = epoch + 1
        if epoch_end_callback is not None:
            epoch_end_callback(model, epoch_number)
        print(f"Finished epoch {epoch_number}/{epochs}")
    return model
