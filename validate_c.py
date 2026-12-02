"""Compile generated C and compare identical inputs with Python inference.

FP32/pruned models can additionally be checked against their original PyTorch
checkpoint. Quantized models use their own ONNX Runtime output as the reference.
Every compared value and the native executable are retained in the output folder.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import re
import subprocess
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch

from main import _call_with_supported_kwargs, _load_module_from_file, _parse_dataset_arg
from trainers.checkpoints import load_checkpoint


_C_TYPES = {
    np.dtype('float32'): 'float', np.dtype('float64'): 'double',
    np.dtype('int64'): 'int64_t', np.dtype('int32'): 'int32_t',
    np.dtype('int16'): 'int16_t', np.dtype('int8'): 'int8_t',
    np.dtype('uint64'): 'uint64_t', np.dtype('uint32'): 'uint32_t',
    np.dtype('uint16'): 'uint16_t', np.dtype('uint8'): 'uint8_t',
    np.dtype('bool'): 'bool',
}


def _tensor_spec(value):
    tensor_type = value.type.tensor_type
    dtype = np.dtype(onnx.helper.tensor_dtype_to_np_dtype(tensor_type.elem_type))
    shape = tuple(dim.dim_value for dim in tensor_type.shape.dim)
    if any(dim < 1 for dim in shape):
        raise ValueError(f'{value.name} needs fixed positive dimensions, got {shape}')
    if dtype not in _C_TYPES:
        raise TypeError(f'Unsupported C input/output type: {dtype}')
    return shape, dtype


def _declaration(name, shape, dtype):
    dimensions = ''.join(f'[{dim}]' for dim in shape) or '[1]'
    return f'static {_C_TYPES[dtype]} {name}{dimensions};'


def compile_runner(onnx_path: Path, c_source: Path, output_dir: Path, cc='gcc'):
    graph = onnx.load(str(onnx_path)).graph
    initializers = {value.name for value in graph.initializer}
    inputs = [value for value in graph.input if value.name not in initializers]
    if len(inputs) != 1:
        raise ValueError('The dataset validator requires exactly one model input.')
    input_shape, input_dtype = _tensor_spec(inputs[0])
    output_specs = [_tensor_spec(value) for value in graph.output]
    signature = re.search(r'\bvoid\s+entry\s*\(([^)]*)\)\s*\{', c_source.read_text())
    if signature is None:
        raise ValueError('Generated C must define the entry function.')
    parameters = [parameter.strip() for parameter in signature.group(1).split(',')]
    expected_specs = [(input_shape, input_dtype), *output_specs]
    if len(parameters) != len(expected_specs):
        raise ValueError('C entry input/output count does not match the ONNX model.')
    for parameter, (shape, dtype) in zip(parameters, expected_specs):
        dimensions = tuple(int(value) for value in re.findall(r'\[(\d+)\]', parameter))
        if not re.search(r'\b' + re.escape(_C_TYPES[dtype]) + r'\b', parameter):
            raise ValueError('C entry element types do not match the ONNX model.')
        if (dimensions and dimensions != shape) or (not dimensions and int(np.prod(shape)) != 1):
            raise ValueError(f'C entry shape {dimensions} does not match ONNX shape {shape}.')
    declarations = [_declaration('input', input_shape, input_dtype)]
    declarations.extend(_declaration(f'output_{i}', shape, dtype)
                        for i, (shape, dtype) in enumerate(output_specs))
    arguments = ', '.join(['input'] + [f'output_{i}' for i in range(len(output_specs))])
    writes = '\n'.join(
        f'        if (fwrite(output_{i}, sizeof(output_{i}), 1, out) != 1) return 4;'
        for i in range(len(output_specs))
    )
    driver = output_dir / 'runner.c'
    driver.write_text(
        '#include <stdio.h>\n'
        f'#include {json.dumps(str(c_source.resolve()))}\n'
        + '\n'.join(declarations)
        + '\nint main(int argc, char **argv) {\n'
        '    if (argc != 3) return 1;\n'
        '    FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[2], "wb");\n'
        '    if (!in || !out) return 2;\n'
        '    size_t count;\n'
        '    while ((count = fread(input, 1, sizeof(input), in)) != 0) {\n'
        '        if (count != sizeof(input)) return 3;\n'
        f'        entry({arguments});\n'
        + writes + '\n'
        '    }\n'
        '    int failed = ferror(in) || ferror(out);\n'
        '    failed |= fclose(in); failed |= fclose(out);\n'
        '    return failed ? 5 : 0;\n}\n', encoding='utf-8'
    )
    executable = output_dir / 'runner'
    command = [cc, '-std=c99', '-O2', '-ffp-contract=off',
               '-Werror=implicit-function-declaration', str(driver), '-lm', '-o', str(executable)]
    result = subprocess.run(command, capture_output=True, text=True)
    (output_dir / 'compile.log').write_text(result.stdout + result.stderr, encoding='utf-8')
    if result.returncode:
        raise RuntimeError(f'C compilation failed:\n{result.stderr[-8000:]}')
    return executable, inputs[0].name, input_shape, input_dtype, output_specs, command


def _session(path, optimized):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_ENABLE_ALL if optimized
                                        else ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
    return ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])


def compare(actual, expected, atol, rtol):
    if not all(math.isfinite(value) and value >= 0 for value in (atol, rtol)):
        raise ValueError('Comparison tolerances must be finite and nonnegative.')
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    if actual.shape != expected.shape:
        raise ValueError(f'Output shape mismatch: {actual.shape} != {expected.shape}')
    finite = bool(np.isfinite(actual).all() and np.isfinite(expected).all())
    difference = np.abs(actual - expected)
    within = np.isclose(actual, expected, atol=atol, rtol=rtol) & np.isfinite(difference)
    return {
        'passed': bool(finite and within.all()), 'finite': finite,
        'values': int(actual.size), 'mismatched_values': int((~within).sum()),
        'max_abs_error': float(difference.max()), 'mean_abs_error': float(difference.mean()),
        'atol': atol, 'rtol': rtol,
    }


def validate(args):
    if not all(math.isfinite(value) and value >= 0 for value in (args.atol, args.rtol)):
        raise ValueError('Comparison tolerances must be finite and nonnegative.')
    started = time.monotonic()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output_dir = Path(args.output_dir or str(Path(args.c_source).with_suffix('')) + '_validation').resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path, c_source = Path(args.onnx_model).resolve(), Path(args.c_source).resolve()
    executable, input_name, input_shape, input_dtype, output_specs, command = compile_runner(
        onnx_path, c_source, output_dir, args.cc)
    dataset_module = _load_module_from_file(args.dataset_file, 'validation_dataset')
    _, loader = _call_with_supported_kwargs(
        dataset_module.get_dataloaders,
        **{'root': args.data_path, 'seq_len': args.seq_len,
           'train_batch_size': 1, 'test_batch_size': 32, 'batch_size': 32,
           **dict(args.dataset_arg)})
    samples = []
    targets = []
    pending_inputs, pending_targets = [], []
    for inputs, labels in loader:
        for item, label in zip(inputs, labels):
            value = item.detach().cpu().numpy() if isinstance(item, torch.Tensor) else np.asarray(item)
            target = label.detach().cpu().numpy() if isinstance(label, torch.Tensor) else np.asarray(label)
            if tuple(value.shape) == input_shape:
                sample = np.asarray(value, dtype=input_dtype)
                sample_target = target
            elif input_shape and tuple(value.shape) == input_shape[1:]:
                pending_inputs.append(value)
                pending_targets.append(target)
                if len(pending_inputs) < input_shape[0]:
                    continue
                sample = np.asarray(pending_inputs, dtype=input_dtype)
                sample_target = pending_targets[0] if input_shape[0] == 1 else np.stack(pending_targets)
                pending_inputs, pending_targets = [], []
            else:
                raise ValueError(f'Dataset example {value.shape} cannot populate ONNX input {input_shape}.')
            sample = np.ascontiguousarray(sample) if sample.ndim else sample
            if sample.shape != input_shape:
                raise ValueError(f'Dataset input {sample.shape} != ONNX input {input_shape}')
            samples.append(sample)
            targets.append(sample_target)
            if len(samples) >= args.num_samples:
                break
        if len(samples) >= args.num_samples:
            break
    if len(samples) != args.num_samples:
        raise ValueError(f'Requested {args.num_samples} samples; loader yielded {len(samples)}')

    # Let the checked runtime validate values (for example embedding indices)
    # before passing them to generated C kernels without bounds checks.
    outputs = {}
    for optimized in (False, True):
        session = _session(onnx_path, optimized)
        values = [np.concatenate([value.reshape(-1) for value in session.run(None, {input_name: sample})])
                  for sample in samples]
        if not all(np.isfinite(value).all() for value in values):
            raise ValueError('Python reference returned nonfinite outputs.')
        outputs['onnx_optimized' if optimized else 'onnx'] = np.stack(values)

    input_file, output_file = output_dir / 'inputs.bin', output_dir / 'c_outputs.bin'
    np.stack(samples).tofile(input_file)
    native = subprocess.run([str(executable), str(input_file), str(output_file)],
                            capture_output=True, text=True)
    if native.returncode:
        raise RuntimeError(f'Native executable failed ({native.returncode}): {native.stderr}')
    raw = output_file.read_bytes()
    stride = sum(int(np.prod(shape)) * dtype.itemsize for shape, dtype in output_specs)
    if len(raw) != stride * len(samples):
        raise ValueError(f'C output size {len(raw)} != expected {stride * len(samples)}')
    c_outputs = []
    for sample_idx in range(len(samples)):
        offset = sample_idx * stride
        values = []
        for shape, dtype in output_specs:
            count = int(np.prod(shape))
            values.append(np.frombuffer(raw, dtype=dtype, count=count, offset=offset).reshape(shape))
            offset += count * dtype.itemsize
        c_outputs.append(np.concatenate([value.reshape(-1) for value in values]))
    c_outputs = np.stack(c_outputs)

    comparisons = {f'c_vs_{name}': compare(c_outputs, value, args.atol, args.rtol)
                   for name, value in outputs.items()}
    if args.model_file:
        module = _load_module_from_file(args.model_file, 'validation_model')
        model = _call_with_supported_kwargs(module.get_model, seq_len=dict(args.dataset_arg).get('seq_len', args.seq_len))
        load_checkpoint(model, args.weights_path)
        model.eval()
        def flatten(value):
            if isinstance(value, torch.Tensor):
                return [value.detach().cpu().numpy().reshape(-1)]
            if isinstance(value, dict):
                return [array for item in value.values() for array in flatten(item)]
            if isinstance(value, (tuple, list)):
                return [array for item in value for array in flatten(item)]
            raise TypeError(f'Unsupported PyTorch output type: {type(value).__name__}')
        with torch.no_grad():
            outputs['pytorch'] = np.stack([
                np.concatenate(flatten(model(torch.from_numpy(sample)))) for sample in samples])
        comparisons['c_vs_pytorch'] = compare(c_outputs, outputs['pytorch'], args.atol, args.rtol)
        comparisons['onnx_vs_pytorch'] = compare(outputs['onnx'], outputs['pytorch'], args.atol, args.rtol)

    predictions = {}
    if len(output_specs) == 1 and len(output_specs[0][0]) >= 2 and output_specs[0][0][1] > 1:
        output_shape = output_specs[0][0]
        c_predictions = c_outputs.reshape((len(samples),) + output_shape).argmax(axis=2)
        for name, value in outputs.items():
            reference = value.reshape((len(samples),) + output_shape).argmax(axis=2)
            predictions[f'c_vs_{name}'] = float(np.mean(c_predictions == reference))
    np.savez_compressed(output_dir / 'outputs.npz', inputs=np.stack(samples), targets=np.stack(targets),
                        c=c_outputs, **outputs)
    result = {
        'passed': all(record['passed'] for record in comparisons.values()),
        'samples': len(samples), 'onnx_model': str(onnx_path), 'c_source': str(c_source),
        'executable': str(executable), 'compile_command': command,
        'input_shape': input_shape, 'input_dtype': str(input_dtype),
        'comparisons': comparisons, 'prediction_agreement': predictions,
        'seconds': time.monotonic() - started,
    }
    (output_dir / 'results.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--onnx-model', required=True)
    parser.add_argument('--c-source', required=True)
    parser.add_argument('--dataset-file', required=True)
    parser.add_argument('--data-path', default='./data')
    parser.add_argument('--dataset-arg', action='append', type=_parse_dataset_arg, default=[])
    parser.add_argument('--model-file', help='Also assert parity with this original PyTorch model.')
    parser.add_argument('--weights-path')
    parser.add_argument('--seq-len', type=int, default=12)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--num-samples', type=int, default=128)
    parser.add_argument('--atol', type=float, default=2e-5)
    parser.add_argument('--rtol', type=float, default=1e-4)
    parser.add_argument('--output-dir')
    parser.add_argument('--cc', default='gcc')
    args = parser.parse_args()
    if args.num_samples < 1 or not all(math.isfinite(value) and value >= 0 for value in (args.atol, args.rtol)):
        parser.error('Samples must be positive and tolerances finite and nonnegative.')
    if args.model_file and not args.weights_path:
        parser.error('--model-file requires --weights-path.')
    return args


if __name__ == '__main__':
    raise SystemExit(0 if validate(parse_args())['passed'] else 1)
