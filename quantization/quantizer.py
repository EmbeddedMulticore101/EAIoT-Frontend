"""Helper functions for exporting PyTorch models to ONNX and applying quantisation."""

from __future__ import annotations

import os
import tempfile
from collections import Counter
import copy
from collections.abc import Mapping
from pathlib import Path
import numpy as np
import torch
import onnx
from onnxsim import simplify
from typing import Optional, Iterable, Any

try:
    from onnxruntime.quantization import (
        quantize_static as ort_quantize_static,
        quantize_dynamic as ort_quantize_dynamic,
        quant_pre_process,
        CalibrationDataReader,
        QuantFormat,
        QuantType,
    )
except ImportError:
    # Provide fallbacks if onnxruntime is not available
    ort_quantize_static = None
    ort_quantize_dynamic = None
    quant_pre_process = None
    CalibrationDataReader = object  # type: ignore
    class QuantFormat:  # type: ignore
        QOperator = None
    class QuantType:  # type: ignore
        QInt8 = None
        QUInt8 = None

class GenericCalibrationDataReader(CalibrationDataReader):
    """A simple calibration data reader for ONNX Runtime quantisation.

    This reader iterates over a PyTorch dataloader and yields input batches
    keyed by the provided input name.  It works with both classification
    datasets (where each batch is a tuple of ``(inputs, targets)``) and
    regression/time‑series datasets.

    Parameters
    ----------
    dataloader: iterable
        An iterable yielding input batches; can be a PyTorch DataLoader.
    input_name: str
        Name of the ONNX model input node.
    max_samples: int, optional
        Maximum number of batches to use for calibration.  If ``None``, the
        entire dataloader is consumed.
    """
    def __init__(self, dataloader: Iterable[Any], input_name: str, max_samples: Optional[int] = None,
                 input_specs: Optional[dict] = None) -> None:
        if max_samples is not None and (not isinstance(max_samples, int) or max_samples < 1):
            raise ValueError('Calibration batch limit must be a positive integer.')
        self.input_name = input_name
        self.max_samples = max_samples
        self.input_specs = input_specs or {input_name: (None, None)}
        self._iter = self._batches(dataloader)
        self._cache = []
        self._position = 0

    def _batches(self, dataloader):
        buffered = None
        emitted = False
        for batch in dataloader:
            inputs = batch[0] if isinstance(batch, (tuple, list)) else batch
            if not isinstance(inputs, Mapping):
                if len(self.input_specs) != 1:
                    raise ValueError('Multi-input calibration batches must map ONNX input names to tensors.')
                inputs = {self.input_name: inputs}
            elif len(self.input_specs) == 1 and self.input_name not in inputs:
                aliases = [key for key in ('input', 'inputs', 'x', 'data') if key in inputs]
                if aliases:
                    inputs = {self.input_name: inputs[aliases[0]]}
            values = {}
            for name, (dtype, shape) in self.input_specs.items():
                if name not in inputs:
                    raise ValueError(f'Calibration batch is missing model input {name!r}.')
                value = inputs[name]
                if isinstance(value, torch.Tensor):
                    value = value.detach().cpu().numpy()
                value = np.ascontiguousarray(value, dtype=dtype) if np.ndim(value) else np.asarray(value, dtype=dtype)
                if np.issubdtype(value.dtype, np.floating) and not np.isfinite(value).all():
                    raise ValueError(f'Calibration input {name} must contain finite values.')
                if shape is not None:
                    if value.ndim != len(shape) or any(
                        expected > 0 and value.shape[index] != expected
                        for index, expected in enumerate(shape) if index > 0):
                        raise ValueError(f'Calibration input {name} has shape {value.shape}, expected {shape}.')
                values[name] = value
            # Fixed-size exports usually have batch size one, even when the
            # fallback training loader supplies larger batches. Repack rather
            # than passing an invalid shape to ONNX Runtime.
            spec_shape = next(iter(self.input_specs.values()))[1]
            if spec_shape and spec_shape[0] > 0 and all(value.ndim for value in values.values()):
                batch_size = spec_shape[0]
                sizes = {value.shape[0] for value in values.values()}
                if len(sizes) != 1:
                    raise ValueError('Calibration inputs must have equal batch sizes.')
                if buffered is not None:
                    values = {key: np.concatenate((buffered[key], value), axis=0) for key, value in values.items()}
                available = next(iter(values.values())).shape[0]
                for start in range(0, available - batch_size + 1, batch_size):
                    emitted = True
                    yield {key: np.array(value[start:start + batch_size], copy=True) for key, value in values.items()}
                remainder = available % batch_size
                buffered = {key: value[-remainder:] for key, value in values.items()} if remainder else None
            else:
                emitted = True
                yield {key: np.array(value, copy=True) for key, value in values.items()}
        if buffered is not None and not emitted:
            raise ValueError('Calibration data does not contain one complete model batch.')

    def rewind(self) -> None:
        self._position = 0

    def get_next(self) -> Optional[dict]:
        if self._position < len(self._cache):
            result = self._cache[self._position]
            self._position += 1
            return result
        if self.max_samples is not None and self._position >= self.max_samples:
            return None
        try:
            result = next(self._iter)
        except StopIteration:
            return None
        self._cache.append(result)
        self._position += 1
        return result

def _quantize_model(onnx_model_path: str, output_model_path: str, calibration_loader: Optional[Iterable[Any]] = None,
                   input_name: str = 'input', quant_format: Optional[str] = 'qoperator',
                   activation_type: Optional[str] = 'quint8', weight_type: Optional[str] = 'qint8',
                   max_calibration_batches: int = 200) -> None:
    """Quantise an ONNX model using ONNX Runtime.

    This helper performs either static or dynamic quantisation depending on
    whether a calibration loader is provided.  For static quantisation
    ``calibration_loader`` must be an iterable yielding only the input tensors.

    Parameters
    ----------
    onnx_model_path: str
        Path to the FP32 ONNX model.
    output_model_path: str
        Path where the quantised model will be saved.
    calibration_loader: iterable, optional
        Dataloader used to collect activation statistics for static
        quantisation.  If ``None``, dynamic quantisation is applied.
    input_name: str
        Name of the input node in the ONNX model.
    quant_format: str
        Quantisation format; currently only 'qoperator' is supported.
    activation_type: str
        Data type for activations; 'quint8' for unsigned 8‑bit.
    weight_type: str
        Data type for weights; 'qint8' for signed 8‑bit.
    max_calibration_batches: int
        Maximum number of batches to use during static calibration.
    """
    if ort_quantize_static is None or ort_quantize_dynamic is None:
        raise RuntimeError("onnxruntime.quantization is not available; please install onnxruntime to use quantisation features.")
    if calibration_loader is None:
        # Use dynamic quantisation
        wt = QuantType.QInt8 if weight_type.lower() == 'qint8' else QuantType.QUInt8
        with tempfile.TemporaryDirectory() as tmpdir:
            model = onnx.load(onnx_model_path)
            initializers = {value.name: value for value in model.graph.initializer}
            uses = Counter(name for node in model.graph.node for name in node.input)
            # ORT 1.22 lowers Gemm by transposing its initializer in place.
            # A shared LSTM weight otherwise gets transposed once per time
            # step, leaving an invalid graph. Give each Gemm its own copy.
            for index, node in enumerate(model.graph.node):
                if node.op_type != 'Gemm':
                    continue
                for operand in (0, 1):
                    name = node.input[operand]
                    if name in initializers and uses[name] > 1:
                        value = copy.deepcopy(initializers[name])
                        value.name = f'{name}__gemm_{index}_{operand}'
                        model.graph.initializer.append(value)
                        node.input[operand] = value.name
            dynamic_source = os.path.join(tmpdir, 'dynamic_source.onnx')
            onnx.save(model, dynamic_source)
            ort_quantize_dynamic(
                dynamic_source,
                output_model_path,
                weight_type=wt,
                op_types_to_quantize=["MatMul", "Gemm"],
                per_channel=False,
                reduce_range=weight_type == 'qint8',
                # Gemm lowering also creates intermediates after shape
                # inference; these FP32 tensors need an explicit default.
                extra_options={'DefaultTensorType': onnx.TensorProto.FLOAT},
            )
    else:
        # Perform static quantisation; first prepare the model
        with tempfile.TemporaryDirectory() as tmpdir:
            preprocessed_path = os.path.join(tmpdir, 'preprocessed.onnx')
            # Preprocess may insert quantisation nodes and fold constants
            quant_pre_process(
                input_model_path=onnx_model_path,
                output_model_path=preprocessed_path,
                skip_optimization=False,
            )
            # Setup calibration reader
            graph = onnx.load(preprocessed_path).graph
            initializer_names = {value.name for value in graph.initializer}
            specs = {value.name: (
                onnx.helper.tensor_dtype_to_np_dtype(value.type.tensor_type.elem_type),
                tuple(dim.dim_value for dim in value.type.tensor_type.shape.dim))
                for value in graph.input if value.name not in initializer_names}
            reader = GenericCalibrationDataReader(calibration_loader, input_name=input_name,
                max_samples=max_calibration_batches, input_specs=specs)
            fmt = QuantFormat.QOperator
            act_type = QuantType.QUInt8 if activation_type.lower() == 'quint8' else QuantType.QInt8
            wt_type = QuantType.QInt8 if weight_type.lower() == 'qint8' else QuantType.QUInt8
            ort_quantize_static(
                model_input=preprocessed_path,
                model_output=output_model_path,
                calibration_data_reader=reader,
                quant_format=fmt,
                activation_type=act_type,
                weight_type=wt_type,
                op_types_to_quantize=['MatMul', 'Gemm', 'Conv'],
                # U8/S8 full-range dot products can saturate on CPUs without
                # VNNI. Reduced weight range avoids that intermediate overflow.
                reduce_range=activation_type == 'quint8' and weight_type == 'qint8',
            )
    # Simplify the quantized model
    onnx_model = onnx.load(output_model_path)
    onnx_model, valid = simplify(onnx_model, dynamic_input_shape=False, skip_fuse_bn=True)
    if not valid:
        raise RuntimeError('Quantized ONNX simplification failed numerical validation.')
    onnx.checker.check_model(onnx_model)
    onnx.save(onnx_model, output_model_path)


def quantize_model(onnx_model_path: str, output_model_path: str,
                   calibration_loader: Optional[Iterable[Any]] = None,
                   input_name: Optional[str] = None, quant_format: Optional[str] = 'qoperator',
                   activation_type: Optional[str] = 'quint8', weight_type: Optional[str] = 'qint8',
                   max_calibration_batches: int = 200) -> None:
    """Validate and atomically quantize an FP32 ONNX graph.

    Input names and calibration shapes are taken from the graph. Existing
    artifacts remain untouched if calibration, conversion, or checking fails.
    """
    activation_type = (activation_type or 'quint8').lower()
    weight_type = (weight_type or 'qint8').lower()
    if activation_type not in ('qint8', 'quint8') or weight_type not in ('qint8', 'quint8'):
        raise ValueError('Quantization types must be qint8 or quint8.')
    if (quant_format or 'qoperator').lower() != 'qoperator':
        raise ValueError('Only qoperator quantization format is supported.')
    if not isinstance(max_calibration_batches, int) or max_calibration_batches < 1:
        raise ValueError('max_calibration_batches must be a positive integer.')
    if calibration_loader is not None and activation_type == 'qint8' and weight_type == 'quint8':
        raise ValueError('ONNX Runtime does not support signed activations with unsigned weights.')
    source, destination = Path(onnx_model_path), Path(output_model_path)
    if source.resolve() == destination.resolve():
        raise ValueError('Quantization output must be different from the source model.')
    model = onnx.load(source)
    quantized_ops = {'QuantizeLinear', 'DequantizeLinear', 'DynamicQuantizeLinear',
                     'MatMulInteger', 'ConvInteger', 'QGemm', 'QLinearConv', 'QLinearMatMul'}
    if any(node.op_type in quantized_ops for node in model.graph.node):
        raise ValueError('The input model is already quantized; provide its FP32 source.')
    initializer_names = {value.name for value in model.graph.initializer}
    input_names = [value.name for value in model.graph.input if value.name not in initializer_names]
    if input_name is not None and input_name not in input_names:
        raise ValueError(f'Input {input_name!r} is not a model input: {input_names}')
    input_name = input_name or (input_names[0] if input_names else 'input')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        temporary_output = os.path.join(directory, 'quantized.onnx')
        _quantize_model(str(source), temporary_output, calibration_loader, input_name,
                        quant_format, activation_type, weight_type, max_calibration_batches)
        onnx.checker.check_model(onnx.load(temporary_output), full_check=True)
        os.replace(temporary_output, destination)
