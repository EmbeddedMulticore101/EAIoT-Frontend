"""Command line interface.

This script ties together the model definitions, dataset loaders, training
code, ONNX export, quantisation and C code generation into a single
entry point. 
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import math
import os
import random
import sys
import tempfile
from dataclasses import replace
from types import ModuleType

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from converters import convert_to_c
from converters.lstm_linear import replace_lstm_with_linear
from pruning import (
    PruningConfig,
    apply_pruning,
    apply_pruning_target,
    prepare_pruning_masks,
    finalize_pruning,
    parse_excluded_layers,
    pruning_sparsity,
    should_prune_epoch,
    validate_pruning_config,
)
from trainers import train_model, evaluate_classification, evaluate_regression
from trainers.checkpoints import load_checkpoint, save_checkpoint
from converters.export_onnx import export_to_onnx


def str2bool(v):
    """Convert a string to boolean for CLI arguments."""
    if isinstance(v, bool):
        return v
    if v is None:
        return False
    if str(v).lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    if str(v).lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError('Boolean value expected.')


def save_one_test_sample_to_bin(test_loader, output_path: str, dtype: str | None = None,
                                expected_shape=None, input_name: str | None = None):
    iterator = iter(test_loader)
    try:
        batch = next(iterator)
    except StopIteration as error:
        raise ValueError('Cannot export input bytes from an empty test loader.') from error

    if isinstance(batch, (tuple, list)):
        inputs = batch[0]
    elif isinstance(batch, dict):
        for key in (input_name, "input", "inputs", "x", "data"):
            if key in batch:
                inputs = batch[key]
                break
        else:
            inputs = next(iter(batch.values()))
    else:
        inputs = batch

    if isinstance(inputs, torch.Tensor):
        sample = inputs.detach().cpu().contiguous()
        array = sample.numpy()
    else:
        array = np.asarray(inputs)
    count = expected_shape[0] if expected_shape and expected_shape[0] > 0 else 1
    if array.ndim:
        arrays = [array[:count]]
        available = len(arrays[0])
        while available < count:
            try:
                following = next(iterator)
            except StopIteration as error:
                raise ValueError(f'Test loader has fewer than {count} examples required by the ONNX batch.') from error
            following = following[0] if isinstance(following, (tuple, list)) else following
            if isinstance(following, dict):
                key = next((name for name in (input_name, 'input', 'inputs', 'x', 'data') if name in following), None)
                following = following[key] if key is not None else next(iter(following.values()))
            if isinstance(following, torch.Tensor):
                following = following.detach().cpu().numpy()
            part = np.asarray(following)[:count - available]
            arrays.append(part)
            available += len(part)
        array = np.concatenate(arrays, axis=0)
    if expected_shape == () and array.size == 1:
        array = array.reshape(())
    if expected_shape is not None and (array.ndim != len(expected_shape) or any(
            size > 0 and actual != size for actual, size in zip(array.shape, expected_shape))):
        raise ValueError(f'Test sample shape {array.shape} does not match ONNX input {expected_shape}.')

    if dtype is not None:
        array = array.astype(dtype, copy=False)
    array = np.ascontiguousarray(array) if array.ndim else array
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with tempfile.TemporaryDirectory(dir=os.path.dirname(output_path) or '.') as directory:
        temporary = os.path.join(directory, 'input.bin')
        array.tofile(temporary)
        os.replace(temporary, output_path)
    return output_path, tuple(array.shape), str(array.dtype)


def _load_module_from_file(path: str, module_name: str) -> ModuleType:
    if not path:
        raise ValueError(f"No path was provided for {module_name}.")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Python file does not exist: {path}")

    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load Python file {path}")
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(module_name)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        if previous is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = previous
        raise
    return module


def _call_with_supported_kwargs(function, **candidate_kwargs):
    """Call ``function`` with only the keyword arguments it accepts."""
    signature = inspect.signature(function)
    accepts_var_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    if accepts_var_kwargs:
        return function(**candidate_kwargs)

    supported_kwargs = {
        name: value
        for name, value in candidate_kwargs.items()
        if name in signature.parameters
    }
    return function(**supported_kwargs)


def _first_input_batch(data_loader) -> torch.Tensor:
    batch = next(iter(data_loader))
    if isinstance(batch, (tuple, list)):
        inputs = batch[0]
    elif isinstance(batch, dict):
        for key in ("input", "inputs", "x", "data"):
            if key in batch:
                inputs = batch[key]
                break
        else:
            inputs = next(iter(batch.values()))
    else:
        inputs = batch

    if not isinstance(inputs, torch.Tensor):
        inputs = torch.as_tensor(inputs)
    return inputs[:1].detach().cpu()


def _load_model_and_dummy_input(args: argparse.Namespace, fallback_loader=None) -> tuple[nn.Module, torch.Tensor | None, str]:
    if args.model_file:
        model_module = _load_module_from_file(args.model_file, 'custom_model')
        model_name = os.path.splitext(os.path.basename(args.model_file))[0]
    else:
        raise ValueError("You must specify --model-file unless --onnx-path is used.")

    if not hasattr(model_module, 'get_model'):
        raise AttributeError(f"Model source for {model_name} must define a get_model() function")

    seq_len = dict(getattr(args, 'dataset_arg', []) or []).get('seq_len', args.seq_len)
    model = _call_with_supported_kwargs(model_module.get_model, seq_len=seq_len)
    dummy_input = None
    if hasattr(model_module, 'get_dummy_input'):
        dummy_input = _call_with_supported_kwargs(
            model_module.get_dummy_input,
            seq_len=seq_len,
        )
    elif fallback_loader is not None:
        dummy_input = _first_input_batch(fallback_loader)

    # Only coerce plain list/array-like values into a Tensor. Objects that
    # already expose their own .to(device) -- e.g. a multi-input wrapper
    # like tinyllama_decode.py's _TupleInput, used when a model genuinely
    # needs several named ONNX inputs rather than one -- are passed through
    # unchanged; torch.as_tensor() has no way to stack differently-shaped
    # tensors into one Tensor and would raise on exactly that case.
    if dummy_input is not None and not isinstance(dummy_input, torch.Tensor) and not hasattr(dummy_input, 'to'):
        dummy_input = torch.as_tensor(dummy_input)

    return model, dummy_input, model_name


def _load_dataloaders(args: argparse.Namespace, *, need_calibration: bool | None = None):
    if not args.dataset_file:
        raise ValueError("You must specify --dataset-file for the PyTorch pipeline or for static ONNX quantization.")

    dataset_module = _load_module_from_file(args.dataset_file, 'custom_dataset')
    dataset_name = os.path.splitext(os.path.basename(args.dataset_file))[0]

    if not hasattr(dataset_module, 'get_dataloaders'):
        raise AttributeError(f"Dataset source for {dataset_name} must define a get_dataloaders() function")

    common_kwargs = {
        'root': args.data_path,
        'train_batch_size': args.batch_size,
        'test_batch_size': args.test_batch_size,
        'batch_size': args.batch_size,
        'seq_len': args.seq_len,
    }
    common_kwargs.update(dict(getattr(args, 'dataset_arg', []) or []))
    train_loader, test_loader = _call_with_supported_kwargs(dataset_module.get_dataloaders, **common_kwargs)

    if need_calibration is None:
        need_calibration = getattr(args, 'quantize', 'none') == 'static'
    if need_calibration and hasattr(dataset_module, 'get_calibration_loader'):
        python_state, numpy_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
        try:
            calib_loader = _call_with_supported_kwargs(
                dataset_module.get_calibration_loader,
                **{**common_kwargs, 'batch_size': 1},
            )
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.set_rng_state(torch_state)
    elif need_calibration:
        calib_loader = train_loader
    else:
        calib_loader = None

    return train_loader, test_loader, calib_loader, dataset_name


def _build_pruning_config(args: argparse.Namespace) -> PruningConfig:
    return PruningConfig(
        mode=args.prune,
        amount=args.prune_amount,
        method=args.prune_method,
        layers=args.prune_layers,
        scope=args.prune_scope,
        prune_bias=args.prune_bias,
        structured_dim=args.prune_structured_dim,
        structured_norm=args.prune_structured_norm,
        start_epoch=args.prune_start_epoch,
        frequency=args.prune_frequency,
        finalize=args.prune_finalize,
        exclude=parse_excluded_layers(args.prune_exclude_layers),
    )


def _print_pruning_summary(model: nn.Module, config: PruningConfig, label: str) -> None:
    zeros, total, sparsity = pruning_sparsity(model, config)
    if total:
        print(f"{label}: {zeros}/{total} selected parameters are zero ({sparsity * 100:.2f}% sparsity).")
    else:
        print(f"{label}: no selected prunable parameters found.")


def _select_device(args: argparse.Namespace) -> str:
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    if str(device).startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested with --device, but CUDA is not available.")
    return device


def _resolve_checkpoint_path(args: argparse.Namespace, model_name: str) -> str:
    raw_value = getattr(args, 'weights_path', None) or getattr(args, 'load_model', None)
    if raw_value is None or str(raw_value).strip() == '' or str(raw_value).lower() in {'auto', 'true', 'yes', '1'}:
        return os.path.join(args.output_dir, f"{model_name}.pt")
    if str(raw_value).lower() in {'false', 'no', '0', 'none'}:
        return os.path.join(args.output_dir, f"{model_name}.pt")

    candidate = str(raw_value)
    if not candidate.endswith('.pt'):
        candidate = f"{candidate}.pt"
    if not os.path.isabs(candidate) and os.path.dirname(candidate) == '':
        candidate = os.path.join(args.output_dir, candidate)
    return candidate


def _checkpoint_stem(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def _append_suffix_once(stem: str, suffix: str) -> str:
    return stem if stem.endswith(suffix) else f"{stem}{suffix}"


def _make_during_pruning_config(args: argparse.Namespace, config: PruningConfig) -> PruningConfig:
    """Optionally convert a desired final sparsity into a per-step amount."""
    if config.mode != 'during' or not config.enabled:
        return config

    pruning_epochs = [
        epoch
        for epoch in range(1, args.epochs + 1)
        if should_prune_epoch(epoch, config)
    ]
    num_pruning_steps = len(pruning_epochs)
    if num_pruning_steps == 0:
        print(
            "Pruning was requested during training, but no epoch matches the pruning schedule. "
            "Check --epochs, --prune-start-epoch, and --prune-frequency."
        )
        return config

    if num_pruning_steps == 1:
        print(
            f"During-training pruning will run {num_pruning_steps} time(s) "
            f"with amount {config.amount * 100:.2f}% each time."
        )
        return config

    # Treat --prune-amount as the desired final sparsity over all scheduled pruning steps.
    target_sparsity = config.amount
    per_step_amount = 1.0 - ((1.0 - target_sparsity) ** (1.0 / num_pruning_steps))
    print(
        f"Target final pruning sparsity: {target_sparsity * 100:.2f}% "
        f"over {num_pruning_steps} pruning steps. "
        f"Using per-step amount: {per_step_amount * 100:.2f}%."
    )
    return replace(config, amount=per_step_amount)


def _prepare_during_pruning(model: nn.Module, args: argparse.Namespace, config: PruningConfig):
    epochs = [epoch for epoch in range(1, args.epochs + 1) if should_prune_epoch(epoch, config)]
    if epochs:
        prepare_pruning_masks(model, config)
        print(f'Target final pruning sparsity: {config.amount * 100:.2f}% over {len(epochs)} pruning steps.')
    elif config.enabled and config.mode == 'during':
        print('Pruning schedule has no events within the requested training epochs.')
    return {epoch: config.amount * (index + 1) / len(epochs) for index, epoch in enumerate(epochs)}


def _quantize_onnx_if_requested(
    args: argparse.Namespace,
    onnx_path: str,
    artifact_name: str,
    calib_loader=None,
) -> str:
    if args.quantize == 'none':
        return onnx_path
    if args.quantize not in ('static', 'dynamic'):
        raise ValueError(f'Unsupported quantization mode: {args.quantize}')

    from quantization import quantize_model

    quantized_path = os.path.join(args.output_dir, f"{_append_suffix_once(artifact_name, '_quant')}.onnx")
    if args.quantize == 'static':
        if calib_loader is None:
            raise ValueError("--quantize static requires --dataset-file so calibration data can be loaded.")
        quantize_model(
            onnx_path,
            quantized_path,
            calibration_loader=calib_loader,
            activation_type=args.act_type,
            weight_type=args.weight_type,
        )
    else:
        quantize_model(
            onnx_path,
            quantized_path,
            calibration_loader=None,
            activation_type=args.act_type,
            weight_type=args.weight_type,
        )
    print(f"Quantized model saved to {quantized_path}")
    return quantized_path


def _convert_onnx_to_c(args: argparse.Namespace, onnx_to_use: str, test_loader=None, dataset_name: str | None = None) -> str | None:
    onnx_name = os.path.splitext(os.path.basename(onnx_to_use))[0]
    c_output_path = args.c_output_path or os.path.join(args.output_dir, f"{onnx_name}.c")
    os.makedirs(os.path.dirname(c_output_path) or '.', exist_ok=True)

    convert_to_c(
        onnx_to_use,
        c_output_path,
        onnx2c_executable=args.onnx2c_executable,
        quant=args.quant_c,
    )

    if test_loader is None or dataset_name is None:
        print("Skipping input.bin generation because --dataset-file was not provided.")
        return

    input_bin_path = os.path.join(args.output_dir, f"{dataset_name}_input.bin")
    import onnx
    graph = onnx.load(onnx_to_use).graph
    initializer_names = {value.name for value in graph.initializer}
    inputs = [value for value in graph.input if value.name not in initializer_names]
    if len(inputs) != 1:
        raise ValueError('Input.bin generation requires a single ONNX input; omit the dataset for multi-input C conversion.')
    tensor_type = inputs[0].type.tensor_type
    expected_shape = tuple(dim.dim_value for dim in tensor_type.shape.dim)
    dtype = onnx.helper.tensor_dtype_to_np_dtype(tensor_type.elem_type)
    written_path, input_shape, input_dtype = save_one_test_sample_to_bin(
        test_loader, input_bin_path, dtype=dtype, expected_shape=expected_shape, input_name=inputs[0].name)
    print(
        f"Saved one test input sample to {written_path} "
        f"with shape {input_shape} and dtype {input_dtype}"
    )
    return input_bin_path


def _validate_args(args: argparse.Namespace) -> None:
    _validate_numeric_args(args)
    if args.quantize not in ('none', 'static', 'dynamic'):
        raise ValueError('Quantization mode must be none, static, or dynamic.')
    validate_pruning_config(_build_pruning_config(args))
    if args.quantize == 'static' and args.act_type.lower() == 'qint8' and args.weight_type.lower() == 'quint8':
        raise ValueError('ONNX Runtime does not support signed activations with unsigned weights.')
    if args.prune == 'during' and not args.train:
        raise ValueError("--prune during requires --train true. Use --prune after when loading existing weights.")
    if args.train and not args.onnx_path and (not isinstance(args.epochs, int) or args.epochs < 1):
        raise ValueError("--epochs must be at least 1")
    if getattr(args, 'batch_size', 1) < 1:
        raise ValueError("--batch-size must be at least 1")
    if getattr(args, 'test_batch_size', 1) < 1:
        raise ValueError("--test-batch-size must be at least 1")

    if args.onnx_path:
        if not os.path.exists(args.onnx_path):
            raise FileNotFoundError(f"ONNX file does not exist: {args.onnx_path}")
        if args.prune != 'none':
            raise ValueError("--onnx-path cannot be combined with --prune. Pruning must happen before ONNX export.")
        if args.quantize == 'none' and not args.export_c:
            raise ValueError("--onnx-path was provided, but no action was requested. Use --export-c and/or --quantize.")
        if args.quantize == 'static' and not getattr(args, 'dataset_file', None):
            raise ValueError("--quantize static with --onnx-path requires --dataset-file for calibration data.")
    else:
        if not args.model_file:
            raise ValueError("You must specify --model-file unless --onnx-path is used.")
        if not args.dataset_file:
            raise ValueError("You must specify --dataset-file unless --onnx-path is used.")

# ==========================================
# GUI Integration APIs
# ==========================================

def _with_defaults(args: argparse.Namespace) -> argparse.Namespace:
    values = vars(parse_args([]))
    values.update(vars(args))
    for name in ('train', 'classification', 'prune_bias', 'prune_finalize', 'quant_c', 'skip_eval', 'export_c'):
        try:
            values[name] = str2bool(values[name])
        except argparse.ArgumentTypeError as error:
            raise ValueError(f'{name} must be a boolean.') from error
    values['act_type'] = values['act_type'] or 'quint8'
    values['weight_type'] = values['weight_type'] or 'qint8'
    values['dataset_arg'] = values['dataset_arg'] or []
    values['prune'] = values['prune'] or 'none'
    values['quantize'] = values['quantize'] or 'none'
    return argparse.Namespace(**values)


def _checkpoint_requested(args: argparse.Namespace) -> bool:
    raw = getattr(args, 'weights_path', None) or getattr(args, 'load_model', None)
    return not args.train or (raw is not None and str(raw).strip().lower() not in ('', 'false', 'no', '0', 'none'))


def _validate_numeric_args(args: argparse.Namespace) -> None:
    for name in ('batch_size', 'test_batch_size', 'seq_len'):
        value = getattr(args, name, 1)
        if not isinstance(value, int) or value < 1:
            raise ValueError(f'--{name.replace("_", "-")} must be a positive integer')
    rate = getattr(args, 'learning_rate', .001)
    if not math.isfinite(rate) or rate < 0:
        raise ValueError('--learning-rate must be finite and nonnegative')
    seed = getattr(args, 'seed', 0)
    if not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError('--seed must be an integer between 0 and 2**32 - 1')
    for name in ('act_type', 'weight_type'):
        if getattr(args, name, 'quint8' if name == 'act_type' else 'qint8').lower() not in ('qint8', 'quint8'):
            raise ValueError(f'--{name.replace("_", "-")} must be qint8 or quint8')
    dataset_options = dict(getattr(args, 'dataset_arg', []) or [])
    if 'seq_len' in dataset_options:
        value = dataset_options['seq_len']
        if not isinstance(value, int) or value < 1:
            raise ValueError('Dataset seq_len must be a positive integer')

def run_training(args: argparse.Namespace) -> str:
    """Trains a PyTorch model and saves the .pt file."""
    args = _with_defaults(args)
    _validate_numeric_args(args)
    if args.train and (not isinstance(args.epochs, int) or args.epochs < 1):
        raise ValueError('--epochs must be at least 1 when training')
    _seed_everything(args)
    os.makedirs(args.output_dir, exist_ok=True)
    device = _select_device(args) if args.train else 'cpu'

    # Legacy GUI backwards compatibility
    if not args.weights_path and hasattr(args, 'load_model') and args.load_model:
        args.weights_path = args.load_model
    if not hasattr(args, 'weights_path'):
        args.weights_path = None

    train_loader = test_loader = None
    if args.train:
        train_loader, test_loader, _, _ = _load_dataloaders(args, need_calibration=False)
    model, _, model_name = _load_model_and_dummy_input(args, fallback_loader=test_loader)

    if args.classification:
        criterion: nn.Module = nn.CrossEntropyLoss()
        eval_fn = evaluate_classification
    else:
        criterion = nn.MSELoss()
        eval_fn = evaluate_regression

    # Load existing weights instead of training if requested
    if not args.train:
        checkpoint_path = _resolve_checkpoint_path(args, model_name)
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Weights file {checkpoint_path} does not exist.")
        load_checkpoint(model, checkpoint_path)
        print(f"Loaded existing weights from {checkpoint_path}")
        return checkpoint_path

    print(f"Starting training with model: {args.model_file}")
    pruning_config = _build_pruning_config(args)
    validate_pruning_config(pruning_config)
    if _checkpoint_requested(args):
        checkpoint_path = _resolve_checkpoint_path(args, model_name)
        load_checkpoint(model, checkpoint_path)
        print(f'Continuing training from {checkpoint_path}')
    pruning_targets = _prepare_during_pruning(model, args, pruning_config)
    pruning_was_applied = False
    base_name = _checkpoint_stem(checkpoint_path) if _checkpoint_requested(args) else model_name

    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

    def pruning_callback(current_model: nn.Module, epoch_number: int) -> None:
        nonlocal pruning_was_applied
        if should_prune_epoch(epoch_number, pruning_config):
            selected = pruning_sparsity(current_model, pruning_config)[1]
            apply_pruning_target(current_model, replace(pruning_config, amount=pruning_targets[epoch_number]),
                                 seed=(args.seed + epoch_number) % 2**32)
            pruning_was_applied = pruning_was_applied or selected > 0
            _print_pruning_summary(current_model, pruning_config, f"Pruning after epoch {epoch_number}")

    callback = pruning_callback if pruning_config.mode == 'during' else None
    model = train_model(
        model,
        train_loader,
        criterion,
        optimizer,
        epochs=args.epochs,
        device=device,
        log_interval=100,
        epoch_end_callback=callback,
    )

    if pruning_was_applied and pruning_config.finalize:
        finalize_pruning(model, pruning_config)
        _print_pruning_summary(model, pruning_config, "Finalized pruning")

    artifact_name = _append_suffix_once(base_name, '_pruned') if pruning_was_applied else base_name
    output_path = os.path.join(args.output_dir, f"{artifact_name}.pt")
    
    if not getattr(args, 'skip_eval', False):
        metric = eval_fn(model, test_loader, device=device)
        metric_str = f"Test accuracy: {metric * 100:.2f}%" if args.classification else f"Test MSE: {metric:.6f}"
        print(metric_str)
    save_checkpoint(model, output_path)
    print(f"Training complete. Saved to {output_path}")

    return output_path


def run_pruning(pt_path: str, model_file: str, dataset_file: str | None, args: argparse.Namespace) -> str:
    """Applies pruning to an existing .pt file and saves a new .pt file."""
    args = _with_defaults(args)
    _validate_numeric_args(args)
    _seed_everything(args)
    args.model_file = model_file
    args.dataset_file = dataset_file
    args.weights_path = pt_path
    
    os.makedirs(args.output_dir, exist_ok=True)

    test_loader = None
    model, _, _ = _load_model_and_dummy_input(args, fallback_loader=test_loader)

    print(f"Starting pruning on weights: {pt_path}")
    load_checkpoint(model, pt_path)

    pruning_config = _build_pruning_config(args)
    if pruning_config.mode == 'none':
        print("Warning: Pruning mode was set to 'none'. Overriding to 'after' for the pruning stage.")
        pruning_config = replace(pruning_config, mode='after')

    apply_pruning(model, pruning_config, seed=args.seed)
    _print_pruning_summary(model, pruning_config, "Pruning applied")
    if not pruning_config.enabled or pruning_sparsity(model, pruning_config)[1] == 0:
        return str(pt_path)

    if pruning_config.finalize:
        finalize_pruning(model, pruning_config)
        _print_pruning_summary(model, pruning_config, "Finalized pruning")

    checkpoint_stem = _checkpoint_stem(pt_path)
    artifact_name = _append_suffix_once(checkpoint_stem, '_pruned')
    output_path = os.path.join(args.output_dir, f"{artifact_name}.pt")
    
    save_checkpoint(model, output_path)
    print(f"Pruning complete. Saved to {output_path}")
    return output_path


def run_export_onnx(pt_path: str, model_file: str, dataset_file: str, args: argparse.Namespace) -> str:
    """Converts a trained/pruned .pt model into ONNX format."""
    args = _with_defaults(args)
    _validate_numeric_args(args)
    _seed_everything(args)
    args.model_file = model_file
    args.dataset_file = dataset_file
    args.weights_path = pt_path
    
    os.makedirs(args.output_dir, exist_ok=True)
    device = _select_device(args)

    model, dummy_input, _ = _load_model_and_dummy_input(args)
    if dummy_input is None and dataset_file:
        _, test_loader, _, _ = _load_dataloaders(args, need_calibration=False)
        dummy_input = _first_input_batch(test_loader)
    
    print(f"Exporting {pt_path} to ONNX format...")
    load_checkpoint(model, pt_path)
    model = replace_lstm_with_linear(model).to(device)

    if dummy_input is None:
        raise ValueError("Could not infer dummy input for ONNX export. Provide get_dummy_input() or a dataset.")

    checkpoint_stem = _checkpoint_stem(pt_path)
    output_path = os.path.join(args.output_dir, f"{checkpoint_stem}.onnx")
    export_to_onnx(model, dummy_input.to(device), output_path, opset_version=14)
    
    print(f"ONNX export complete. Saved to {output_path}")
    return output_path


def run_quantization(onnx_path: str, quant_type: str, dataset_file: str, args: argparse.Namespace) -> str:
    """Quantizes an ONNX model to either static or dynamic int8 format."""
    args = _with_defaults(args)
    _validate_numeric_args(args)
    _seed_everything(args)
    if quant_type not in ('none', 'static', 'dynamic'):
        raise ValueError(f'Unsupported quantization mode: {quant_type}')
    args.onnx_path = onnx_path
    args.quantize = quant_type
    args.dataset_file = dataset_file

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Quantizing {onnx_path} using {quant_type} method...")

    calib_loader = None
    if quant_type == 'static':
        if not dataset_file:
            raise ValueError("--quantize static requires a dataset file for calibration data.")
        _, _, calib_loader, _ = _load_dataloaders(args, need_calibration=True)

    artifact_name = _checkpoint_stem(onnx_path)
    if artifact_name.endswith('_quant'):
        artifact_name = artifact_name[:-6]

    output_path = _quantize_onnx_if_requested(args, onnx_path, artifact_name, calib_loader)
    return output_path

def run_build(c_path, model_name, input_path):
    return f"source <vivado path> \n make add-model MODEL_C={c_path} MODEL_NAME={model_name.upper()} INPUT_BIN={input_path} \n make all \n make deploy \n make host"

def run_convert_c(onnx_path: str, model_file: str | None, dataset_file: str | None, args: argparse.Namespace) -> dict[str, str | None]:
    """Converts an ONNX representation into C code utilizing onnx2c."""
    args = _with_defaults(args)
    _validate_numeric_args(args)
    _seed_everything(args)
    args.onnx_path = onnx_path
    args.model_file = model_file
    args.dataset_file = dataset_file

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Converting {onnx_path} to C implementation...")

    test_loader = None
    dataset_name = None
    if dataset_file:
        _, test_loader, _, dataset_name = _load_dataloaders(args, need_calibration=False)

    input_bin_path =_convert_onnx_to_c(args, onnx_path, test_loader=test_loader, dataset_name=dataset_name)

    onnx_name = os.path.splitext(os.path.basename(onnx_path))[0]
    output_path = getattr(args, 'c_output_path', None) or os.path.join(args.output_dir, f"{onnx_name}.c")
    
    print(f"C conversion complete. Saved to {output_path}")
    output_path = os.path.abspath(output_path)
    if input_bin_path is None:
        return {'out': output_path, 'name': onnx_name.upper(), 'input': None}
    input_bin_path = os.path.abspath(input_bin_path)
    commands = run_build(output_path, onnx_name, input_bin_path)
    print("Follow README of backend repository or run below commands in command line or terminal in the specified order to run hardware codes, inside backend directory:")
    print(commands)
    return {'out': output_path, 'name': onnx_name.upper(), 'input': input_bin_path}


def run_pipeline(args: argparse.Namespace) -> None:
    """
    Executes the entire end-to-end pipeline at once. 
    This is used by the legacy CLI and the original single-page GUI worker.
    """
    args = _with_defaults(args)
    _validate_args(args)
    _seed_everything(args)
    os.makedirs(args.output_dir, exist_ok=True)

    device = _select_device(args) if not args.onnx_path else 'cpu'

    train_loader = test_loader = calib_loader = None
    dataset_name = None
    if args.dataset_file:
        train_loader, test_loader, calib_loader, dataset_name = _load_dataloaders(args)

    # ONNX-only path
    if args.onnx_path:
        print(f"Using existing ONNX model: {args.onnx_path}")
        artifact_name = os.path.splitext(os.path.basename(args.onnx_path))[0]
        onnx_to_use = _quantize_onnx_if_requested(args, args.onnx_path, artifact_name, calib_loader)
        if args.export_c:
            _convert_onnx_to_c(args, onnx_to_use, test_loader=test_loader, dataset_name=dataset_name)
        print("Pipeline completed successfully.")
        return

    pruning_config = _build_pruning_config(args)
    validate_pruning_config(pruning_config)
    if pruning_config.mode == 'during' and not args.train:
        raise ValueError("--prune during requires --train true. Use --prune after when loading existing weights.")

    model, dummy_input, model_name = _load_model_and_dummy_input(args, fallback_loader=test_loader)
    if dummy_input is None:
        if test_loader is None:
            raise ValueError("Could not infer dummy input. Add get_dummy_input() to the model file or provide --dataset-file.")
        dummy_input = _first_input_batch(test_loader)

    if args.classification:
        criterion: nn.Module = nn.CrossEntropyLoss()
        eval_fn = evaluate_classification
    else:
        criterion = nn.MSELoss()
        eval_fn = evaluate_regression

    loaded_checkpoint_stem = None
    pruning_was_applied = False
    
    if _checkpoint_requested(args):
        target_path = _resolve_checkpoint_path(args, model_name)
        if target_path:
            if not os.path.exists(target_path):
                raise FileNotFoundError(
                    f"Weights file {target_path} does not exist. "
                    "Train the model first, pass --weights-path"
                )
            try:
                load_checkpoint(model, target_path)
            except RuntimeError as e:
                raise RuntimeError(
                    f"Error loading state dict from {target_path}: {e}\n"
                    "Check that the checkpoint and model configuration have matching parameter shapes."
                ) from e
            loaded_checkpoint_stem = _checkpoint_stem(target_path)
            print(f"Loaded model weights from {target_path}")
        
    if args.train:
        optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
        pruning_targets = _prepare_during_pruning(model, args, pruning_config)

        def pruning_callback(current_model: nn.Module, epoch_number: int) -> None:
            nonlocal pruning_was_applied
            if should_prune_epoch(epoch_number, pruning_config):
                selected = pruning_sparsity(current_model, pruning_config)[1]
                apply_pruning_target(current_model, replace(pruning_config, amount=pruning_targets[epoch_number]),
                                     seed=(args.seed + epoch_number) % 2**32)
                pruning_was_applied = pruning_was_applied or selected > 0
                _print_pruning_summary(current_model, pruning_config, f"Pruning after epoch {epoch_number}")

        callback = pruning_callback if pruning_config.mode == 'during' else None
        model = train_model(
            model,
            train_loader,
            criterion,
            optimizer,
            epochs=args.epochs,
            device=device,
            log_interval=100,
            epoch_end_callback=callback,
        )

    if pruning_config.mode == 'after':
        apply_pruning(model, pruning_config, seed=args.seed)
        pruning_was_applied = pruning_config.enabled and pruning_sparsity(model, pruning_config)[1] > 0
        _print_pruning_summary(model, pruning_config, "Pruning after training/loading")

    if pruning_was_applied and pruning_config.finalize:
        finalize_pruning(model, pruning_config)
        _print_pruning_summary(model, pruning_config, "Finalized pruning")
    elif pruning_was_applied:
        print('Pruning masks remain active; checkpoint loading restores them automatically.')

    base_artifact_stem = loaded_checkpoint_stem or model_name
    artifact_name = _append_suffix_once(base_artifact_stem, '_pruned') if pruning_was_applied else base_artifact_stem

    if args.skip_eval:
        print('Skipping evaluation (--skip-eval).')
    else:
        metric = eval_fn(model, test_loader, device=device)
        if args.classification:
            print(f"Test accuracy: {metric * 100:.2f}%")
        else:
            print(f"Test mean squared error: {metric:.6f}")

    if args.train or pruning_was_applied:
        final_weights_path = os.path.join(args.output_dir, f"{artifact_name}.pt")
        save_checkpoint(model, final_weights_path)
        print(f"Saved PyTorch weights to {final_weights_path}")

    model = replace_lstm_with_linear(model).to(device)

    onnx_path = os.path.join(args.output_dir, f"{artifact_name}.onnx")
    export_to_onnx(model, dummy_input.to(device), onnx_path)
    print(f"Exported ONNX model to {onnx_path}")

    onnx_to_use = _quantize_onnx_if_requested(args, onnx_path, artifact_name, calib_loader)

    if args.export_c:
        _convert_onnx_to_c(args, onnx_to_use, test_loader=test_loader, dataset_name=dataset_name)

    print("Pipeline completed successfully.")


# ==========================================
# CLI Entry Point
# ==========================================

def _seed_everything(args: argparse.Namespace) -> None:
    seed = getattr(args, 'seed', 0)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _parse_dataset_arg(value: str) -> tuple[str, object]:
    key, separator, raw = value.partition('=')
    if not separator or not key.strip():
        raise argparse.ArgumentTypeError('Expected KEY=VALUE for --dataset-arg.')
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = raw
    return key.strip(), parsed


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train, evaluate, quantise and convert models.")

    # Custom model/dataset selection.
    parser.add_argument('--model-file', type=str,
                        help='Path to a Python file containing a custom model with a get_model() function.')
    parser.add_argument('--dataset-file', type=str,
                        help='Path to a Python file containing a custom dataset loader with a get_dataloaders() function.')
    parser.add_argument('--data-path', type=str, default='./data', help='Absolute path to the data directory')
    parser.add_argument('--dataset-arg', action='append', type=_parse_dataset_arg, default=[],
                        metavar='KEY=VALUE', help='Extra dataset/calibration option; repeat as needed. Values accept JSON.')
    parser.add_argument('--seed', type=int, default=0, help='Random seed for repeatable data splits and training.')
    # Training control.
    parser.add_argument('--train', type=str2bool, default=True,
                        help='If false, skip training and load existing model weights.')
    parser.add_argument('--epochs', type=int, default=1, help='Number of training epochs.')
    parser.add_argument('--batch-size', type=int, default=64, help='Training batch size.')
    parser.add_argument('--test-batch-size', type=int, default=1000, help='Testing batch size.')
    parser.add_argument('--learning-rate', type=float, default=0.001, help='Learning rate for Adam optimiser.')
    parser.add_argument('--output-dir', type=str, default='build', help='Directory to store outputs.')
    parser.add_argument('--device', type=str, default=None, help='Device on which to run training/evaluation/export, e.g. cpu or cuda.')
    parser.add_argument('--seq-len', type=int, default=12,
                        help='Sequence length for synthetic sine dataset and dummy input for LSTM.')
    parser.add_argument('--classification', type=str2bool, default=True,
                        help='Set true for classification, false for regression.')
    parser.add_argument('--weights-path', '--load-model', dest='weights_path', type=str, nargs='?', const='auto', default=None,
                        help='Checkpoint path to load. Alias: --load-model.')

    # PyTorch pruning controls.
    parser.add_argument('--prune', type=str, choices=['none', 'during', 'after'], default='none',
                        help='Apply PyTorch pruning: none, during training, or once after training/loading.')
    parser.add_argument('--prune-amount', type=float, default=0.0,
                        help='Fraction of selected weights/channels to prune, e.g. 0.3 for 30%%.')
    parser.add_argument('--prune-method', type=str,
                        choices=['l1_unstructured', 'random_unstructured', 'ln_structured', 'random_structured'],
                        default='l1_unstructured', help='PyTorch pruning method to use.')
    parser.add_argument('--prune-layers', type=str, choices=['linear', 'conv', 'both'], default='both',
                        help='Layer types to prune: Linear, Conv2d, or both.')
    parser.add_argument('--prune-scope', type=str, choices=['local', 'global'], default='local',
                        help='Local layer-wise pruning or global pruning across selected parameters. Global supports unstructured methods only.')
    parser.add_argument('--prune-bias', type=str2bool, default=False,
                        help='Whether to prune layer bias tensors as well as weights.')
    parser.add_argument('--prune-structured-dim', type=int, default=0,
                        help='Dimension for structured pruning. 0 prunes output channels/neurons.')
    parser.add_argument('--prune-structured-norm', type=float, default=2.0,
                        help='Norm used by ln_structured pruning.')
    parser.add_argument('--prune-start-epoch', type=int, default=1,
                        help='First epoch at which --prune during is applied.')
    parser.add_argument('--prune-frequency', type=int, default=1,
                        help='Epoch interval for --prune during.')
    parser.add_argument('--prune-finalize', type=str2bool, default=True,
                        help='Remove pruning re-parameterisations after pruning so zeros are stored as normal weights.')
    parser.add_argument('--prune-exclude-layers', type=str, default='',
                        help='Comma-separated exact module names to skip, e.g. fc2,l3.')

    # ONNX/quantization/C export controls.
    parser.add_argument('--quantize', type=str, choices=['none', 'static', 'dynamic'], default='none',
                        help='Apply quantisation to the ONNX model.')
    parser.add_argument('--export-c', action='store_true', default=False,
                        help='Convert the selected ONNX model to C using onnx2c.')
    parser.add_argument('--quant-c', type=str2bool, default=True,
                        help='Whether to request quantized helper generation in onnx2c.')
    parser.add_argument('--act-type', type=str.lower, choices=['qint8', 'quint8'], default='quint8', help='Static activation quantization type.')
    parser.add_argument('--weight-type', type=str.lower, choices=['qint8', 'quint8'], default='qint8', help='Weight quantization type.')
    parser.add_argument('--onnx-path', type=str, default=None,
                        help='Path to an already exported ONNX model. If set, skip PyTorch model loading, training, evaluation, and ONNX export.')
    parser.add_argument('--c-output-path', type=str, default=None,
                        help='Optional output path for the generated C file. Defaults to <output-dir>/<onnx_stem>.c.')
    parser.add_argument('--onnx2c-executable', type=str, default='./onnx2c/build/onnx2c',
                        help='Path/name of the onnx2c executable.')
    parser.add_argument('--skip-eval', action='store_true', default=False,
                        help='Skip the evaluate_classification/evaluate_regression call. '
                             'Needed for models whose forward() does not accept a single '
                             'tensor of (inputs) the way those functions assume -- e.g. a '
                             'multi-input KV-cache decode-step model, which takes '
                             '(token_id, pos, *past_kv) and has no single-batch "accuracy".')

    return parser.parse_args(argv)


def main() -> None:
    """Execution triggered by command line."""
    args = parse_args()
    run_pipeline(args)


if __name__ == '__main__':
    main()
