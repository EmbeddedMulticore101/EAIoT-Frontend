"""Load plain and masked PyTorch checkpoints without losing pruning masks."""
from __future__ import annotations

from collections.abc import Mapping
import os
from pathlib import Path
import tempfile

import torch
from torch import nn
from torch.nn.utils import prune


def load_model_state(model: nn.Module, state: Mapping[str, torch.Tensor]) -> nn.Module:
    """Recreate pruning parametrizations before loading a framework state dict.

    Keeping the parametrizations allows sparse training to resume. Exporters
    also see the effective masked tensors, rather than the unmasked originals.
    """
    if not isinstance(state, Mapping):
        raise TypeError('Expected a PyTorch state dictionary.')
    for module_name, module in model.named_modules():
        for name, _ in list(module.named_buffers(recurse=False)):
            if not name.endswith('_mask') or not hasattr(module, name[:-5] + '_orig'):
                continue
            base = name[:-5]
            key = f'{module_name}.{base}' if module_name else base
            if key in state and key + '_orig' not in state:
                prune.remove(module, base)
    for key, mask in state.items():
        if not key.endswith('_mask'):
            continue
        parameter_key = key[:-5]
        original_key = parameter_key + '_orig'
        if original_key not in state:
            continue  # A custom model may legitimately have an unrelated buffer.
        module_name, _, parameter_name = parameter_key.rpartition('.')
        module = model.get_submodule(module_name) if module_name else model
        parameter = getattr(module, parameter_name, None)
        if parameter is None or parameter.shape != mask.shape:
            raise ValueError(f'Pruning mask {key} does not match its model parameter.')
        if not torch.all((mask == 0) | (mask == 1)):
            raise ValueError(f'Pruning mask {key} must contain only zeros and ones.')
        if not hasattr(module, parameter_name + '_orig'):
            prune.custom_from_mask(module, parameter_name, mask)
    model.load_state_dict(state)
    # load_state_dict updates *_orig and *_mask, while the effective attribute
    # normally updates only on the next forward pre-hook. Keep immediate
    # inspection, re-pruning and export consistent as well.
    for module in model.modules():
        for name, mask in module.named_buffers(recurse=False):
            if name.endswith('_mask') and hasattr(module, name[:-5] + '_orig'):
                base = name[:-5]
                setattr(module, base, getattr(module, base + '_orig') * mask)
    return model


def load_checkpoint(model: nn.Module, path: str) -> nn.Module:
    state = torch.load(path, map_location='cpu', weights_only=True)
    return load_model_state(model, state)


def save_checkpoint(model: nn.Module, path: str) -> None:
    """Write a complete finite parameter state without destroying an old file."""
    for name, parameter in model.named_parameters():
        if (parameter.is_floating_point() or parameter.is_complex()) and not torch.isfinite(parameter).all():
            raise ValueError(f'Cannot save nonfinite model parameter {name}.')
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        temporary = Path(directory)/'weights.pt'
        torch.save(model.state_dict(), temporary)
        os.replace(temporary, destination)
