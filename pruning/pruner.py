"""PyTorch pruning utilities for MLP and CNN layers.

The functions in this module wrap :mod:`torch.nn.utils.prune` so the main
pipeline can prune ``nn.Linear`` layers in MLPs and ``nn.Conv2d``/``nn.Linear``
layers in CNNs either during training or after training/loading.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Iterable, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

PruneMode = Literal["none", "during", "after"]
PruneMethod = Literal[
    "l1_unstructured",
    "random_unstructured",
    "ln_structured",
    "random_structured",
]
PruneLayerSelection = Literal["linear", "conv", "both"]
PruneScope = Literal["local", "global"]


@dataclass
class PruningConfig:
    """Configuration for pruning supported layers in a model.

    Attributes
    ----------
    mode:
        ``"none"`` disables pruning. ``"during"`` applies pruning from the
        training loop. ``"after"`` applies pruning once after training or after
        loading an existing checkpoint.
    amount:
        Fraction of weights/channels to prune. Values between 0 and 1 are
        interpreted as a proportion by PyTorch's pruning API.
    method:
        PyTorch pruning method to apply.
    layers:
        Which layer classes to prune: fully connected ``Linear`` layers,
        convolutional ``Conv2d`` layers, or both.
    scope:
        ``"local"`` prunes each layer independently. ``"global"`` computes a
        single threshold across all selected parameters. Global pruning is only
        supported for unstructured methods.
    prune_bias:
        Whether to prune layer biases in addition to weights.
    structured_dim:
        Dimension used by structured pruning. For ``Conv2d`` weights, ``0``
        prunes output channels; for ``Linear`` weights, ``0`` prunes output
        neurons.
    structured_norm:
        Norm used by ``ln_structured`` pruning.
    start_epoch:
        First epoch number at which during-training pruning may run.
    frequency:
        Epoch interval for during-training pruning.
    finalize:
        Whether to remove pruning re-parameterisations after the selected
        pruning phase so zeroed weights are stored as normal parameters.
    exclude:
        Optional list of exact module names to skip.
    """

    mode: PruneMode = "none"
    amount: float = 0.0
    method: PruneMethod = "l1_unstructured"
    layers: PruneLayerSelection = "both"
    scope: PruneScope = "local"
    prune_bias: bool = False
    structured_dim: int = 0
    structured_norm: float = 2.0
    start_epoch: int = 1
    frequency: int = 1
    finalize: bool = True
    exclude: Sequence[str] = ()

    @property
    def enabled(self) -> bool:
        return self.mode != "none" and self.amount > 0


def parse_excluded_layers(raw_value: str | None) -> tuple[str, ...]:
    """Parse a comma-separated list of module names to exclude."""
    if not raw_value:
        return ()
    return tuple(item.strip() for item in raw_value.split(",") if item.strip())


def _selected_module_types(layers: PruneLayerSelection) -> tuple[type[nn.Module], ...]:
    if layers == "linear":
        return (nn.Linear,)
    if layers == "conv":
        return (nn.Conv2d,)
    if layers == "both":
        return (nn.Linear, nn.Conv2d)
    raise ValueError(f"Unsupported pruning layer selection: {layers}")


def _iter_prunable_modules(
    model: nn.Module,
    layers: PruneLayerSelection,
    exclude: Sequence[str] = (),
) -> Iterable[tuple[str, nn.Module]]:
    module_types = _selected_module_types(layers)
    excluded = set(exclude)
    for name, module in model.named_modules():
        if name in excluded:
            continue
        if isinstance(module, module_types):
            yield name, module


def _parameters_to_prune(
    model: nn.Module,
    config: PruningConfig,
) -> list[tuple[nn.Module, str]]:
    parameters: list[tuple[nn.Module, str]] = []
    for _, module in _iter_prunable_modules(model, config.layers, config.exclude):
        if getattr(module, "weight", None) is not None:
            parameters.append((module, "weight"))
        if config.prune_bias and getattr(module, "bias", None) is not None:
            parameters.append((module, "bias"))
    return parameters


def validate_pruning_config(config: PruningConfig) -> None:
    """Validate pruning options early and fail with actionable messages."""
    if config.mode not in ("none", "during", "after"):
        raise ValueError("--prune must be one of: none, during, after")
    if not math.isfinite(config.amount) or not 0 <= config.amount <= 1:
        raise ValueError('--prune-amount must be a finite fraction between 0 and 1, inclusive')
    if config.method not in ('l1_unstructured', 'random_unstructured', 'ln_structured', 'random_structured'):
        raise ValueError(f'Unsupported pruning method: {config.method}')
    if config.layers not in ('linear', 'conv', 'both'):
        raise ValueError(f'Unsupported pruning layer selection: {config.layers}')
    if config.scope not in ('local', 'global'):
        raise ValueError(f'Unsupported pruning scope: {config.scope}')
    if not isinstance(config.frequency, int) or config.frequency < 1:
        raise ValueError('--prune-frequency must be a positive integer')
    if not isinstance(config.start_epoch, int) or config.start_epoch < 1:
        raise ValueError('--prune-start-epoch must be a positive integer')
    if not isinstance(config.structured_dim, int):
        raise ValueError('--prune-structured-dim must be an integer')
    if math.isnan(config.structured_norm):
        raise ValueError('--prune-structured-norm must not be NaN')
    if config.scope == "global" and config.method in ("ln_structured", "random_structured"):
        raise ValueError("Global pruning is only supported for unstructured pruning methods")
    if config.prune_bias and config.method in ("ln_structured", "random_structured"):
        raise ValueError("Structured pruning of bias vectors is not supported by this helper")


def should_prune_epoch(epoch: int, config: PruningConfig) -> bool:
    """Return ``True`` when during-training pruning should run for ``epoch``."""
    if not config.enabled or config.mode != "during":
        return False
    return epoch >= config.start_epoch and (epoch - config.start_epoch) % config.frequency == 0


def apply_pruning(model: nn.Module, config: PruningConfig, *, seed: int | None = None) -> nn.Module:
    """Apply the requested pruning method in place and return ``model``."""
    if seed is not None:
        if not isinstance(seed, int):
            raise ValueError('Pruning seed must be an integer.')
        devices = sorted({parameter.device.index for parameter in model.parameters() if parameter.is_cuda})
        with torch.random.fork_rng(devices=devices):
            torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
            for device in devices:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            return apply_pruning(model, config)
    validate_pruning_config(config)
    if not config.enabled:
        return model

    parameters = _parameters_to_prune(model, config)
    if not parameters:
        print("Pruning requested, but no matching Linear/Conv2d layers were found.")
        return model

    # Validate every selected tensor before changing any of them.
    if config.method in ('ln_structured', 'random_structured'):
        for module, parameter_name in parameters:
            rank = getattr(module, parameter_name).ndim
            if not -rank <= config.structured_dim < rank:
                raise ValueError(f'--prune-structured-dim {config.structured_dim} is invalid for a rank-{rank} parameter')

    if config.scope == "global":
        pruning_method = (
            prune.L1Unstructured
            if config.method == "l1_unstructured"
            else prune.RandomUnstructured
        )
        prune.global_unstructured(parameters, pruning_method=pruning_method, amount=config.amount)
    else:
        for module, parameter_name in parameters:
            mask = getattr(module, parameter_name + '_mask', None)
            if mask is not None and torch.count_nonzero(mask).item() == 0:
                continue
            if config.method == "l1_unstructured":
                prune.l1_unstructured(module, name=parameter_name, amount=config.amount)
            elif config.method == "random_unstructured":
                prune.random_unstructured(module, name=parameter_name, amount=config.amount)
            elif config.method == "ln_structured":
                prune.ln_structured(
                    module,
                    name=parameter_name,
                    amount=config.amount,
                    n=config.structured_norm,
                    dim=config.structured_dim,
                )
            elif config.method == "random_structured":
                prune.random_structured(
                    module,
                    name=parameter_name,
                    amount=config.amount,
                    dim=config.structured_dim,
                )
            else:
                raise ValueError(f"Unsupported pruning method: {config.method}")
    return model


def finalize_pruning(model: nn.Module, config: PruningConfig) -> nn.Module:
    """Make active pruning masks permanent by removing re-parameterisations."""
    for _, module in _iter_prunable_modules(model, config.layers, config.exclude):
        for parameter_name in ("weight", "bias"):
            if hasattr(module, f"{parameter_name}_orig"):
                prune.remove(module, parameter_name)
    return model


def prepare_pruning_masks(model: nn.Module, config: PruningConfig) -> None:
    """Preserve pre-existing sparse weights when training a pruned checkpoint."""
    validate_pruning_config(config)
    if not config.enabled:
        return
    parameters = _parameters_to_prune(model, config)
    if config.method in ('ln_structured', 'random_structured'):
        for module, name in parameters:
            if not -getattr(module, name).ndim <= config.structured_dim < getattr(module, name).ndim:
                raise ValueError('Structured pruning dimension is invalid for a selected parameter.')
    for module, name in parameters:
        if not hasattr(module, name + '_mask') and torch.any(getattr(module, name).detach() == 0):
            prune.custom_from_mask(module, name, (getattr(module, name).detach() != 0).to(getattr(module, name).dtype))


def apply_pruning_target(model: nn.Module, config: PruningConfig, *, seed: int | None = None) -> nn.Module:
    """Reach a cumulative sparsity target without re-pruning existing masks.

    Structured targets count channels; unstructured targets count elements.
    Existing sparsity is monotonic and is never undone to meet a lower target.
    """
    if seed is not None:
        devices = sorted({parameter.device.index for parameter in model.parameters() if parameter.is_cuda})
        with torch.random.fork_rng(devices=devices):
            torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
            for device in devices:
                with torch.cuda.device(device): torch.cuda.manual_seed(seed)
            return apply_pruning_target(model, config)
    prepare_pruning_masks(model, config)
    if not config.enabled:
        return model
    parameters = _parameters_to_prune(model, config)
    def counts(module, name):
        mask = getattr(module, name + '_mask', None)
        if mask is None:
            mask = torch.ones_like(getattr(module, name))
        if config.method in ('ln_structured', 'random_structured'):
            axis = config.structured_dim % mask.ndim
            mask = mask.movedim(axis, 0).reshape(mask.shape[axis], -1).any(1)
        return mask.numel(), int(torch.count_nonzero(mask).item())
    if config.scope == 'global':
        total, remaining = 0, 0
        for module, name in parameters:
            size, left = counts(module, name)
            total += size; remaining += left
        needed = max(0, round(config.amount * total) - (total - remaining))
        if needed and remaining:
            apply_pruning(model, replace(config, amount=needed / remaining))
        return model
    for module, name in parameters:
        size, remaining = counts(module, name)
        needed = max(0, round(config.amount * size) - (size - remaining))
        if not needed or not remaining:
            continue
        amount = needed / remaining
        if config.method == 'l1_unstructured': prune.l1_unstructured(module, name, amount)
        elif config.method == 'random_unstructured': prune.random_unstructured(module, name, amount)
        elif config.method == 'ln_structured': prune.ln_structured(module, name, amount, config.structured_norm, config.structured_dim)
        else: prune.random_structured(module, name, amount, config.structured_dim)
    return model


def pruning_sparsity(model: nn.Module, config: PruningConfig) -> tuple[int, int, float]:
    """Count zero values in selected prunable parameters.

    Returns
    -------
    (zero_count, total_count, sparsity)
        Sparsity is returned as a value in ``[0, 1]``. If there are no selected
        parameters, all values are zero.
    """
    zeros = 0
    total = 0
    with torch.no_grad():
        for _, module in _iter_prunable_modules(model, config.layers, config.exclude):
            names = ["weight"]
            if config.prune_bias:
                names.append("bias")
            for parameter_name in names:
                tensor = getattr(module, parameter_name, None)
                if tensor is None:
                    continue
                original = getattr(module, parameter_name + '_orig', None)
                mask = getattr(module, parameter_name + '_mask', None)
                data = (original * mask).detach() if original is not None and mask is not None else tensor.detach()
                zeros += int(torch.count_nonzero(data == 0).item())
                total += data.numel()
    sparsity = (zeros / total) if total else 0.0
    return zeros, total, sparsity
