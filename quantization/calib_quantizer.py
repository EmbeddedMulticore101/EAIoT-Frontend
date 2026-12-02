"""Calibrated floating-point simulation of low-bit Linear and Conv2d layers."""
from __future__ import annotations

import itertools
import torch
from torch import nn
from torch.nn import functional as F


class MinMaxObserver(nn.Module):
    def __init__(self, *, device=None, dtype=torch.float32):
        super().__init__()
        self.register_buffer('min_val', torch.tensor(float('inf'), device=device, dtype=dtype))
        self.register_buffer('max_val', torch.tensor(float('-inf'), device=device, dtype=dtype))

    def forward(self, x):
        if not x.numel() or not torch.isfinite(x).all():
            raise ValueError('Calibration observations must be nonempty and finite.')
        self.min_val.copy_(torch.minimum(self.min_val, x.detach().min()))
        self.max_val.copy_(torch.maximum(self.max_val, x.detach().max()))
        return x


def calc_scale_zero_point(min_val, max_val, q_min, q_max, symmetric=False):
    if q_min >= q_max:
        raise ValueError('Quantization range must contain at least two values.')
    if not torch.isfinite(min_val).all() or not torch.isfinite(max_val).all() or (min_val > max_val).any():
        raise ValueError('Quantization bounds must be observed, finite, and ordered.')
    if symmetric:
        if q_max <= 0:
            raise ValueError('Symmetric quantization requires a positive maximum code.')
        scale = torch.maximum(min_val.abs(), max_val.abs()) / q_max
        scale = scale.clamp(min=1e-7)
        zero_point = torch.zeros_like(scale)
    else:
        # Include zero so positive-only/negative-only calibration does not
        # truncate the observed range when the zero point is clipped.
        minimum = torch.minimum(min_val, torch.zeros_like(min_val))
        maximum = torch.maximum(max_val, torch.zeros_like(max_val))
        scale = ((maximum - minimum) / (q_max - q_min)).clamp(min=1e-7)
        zero_point = (q_min - minimum / scale).round().clamp(q_min, q_max)
    return scale, zero_point


def quantize_dequantize(x, scale, zero_point, q_min, q_max):
    return ((x / scale).round().add(zero_point).clamp(q_min, q_max) - zero_point) * scale


def _validate_bits(weight_bits, activation_bits):
    if not isinstance(weight_bits, int) or not 2 <= weight_bits <= 16:
        raise ValueError('weight_bits must be an integer from 2 through 16.')
    if not isinstance(activation_bits, int) or not 1 <= activation_bits <= 16:
        raise ValueError('activation_bits must be an integer from 1 through 16.')


class _CalibratedLayer(nn.Module):
    def __init__(self, layer, weight_bits=8, activation_bits=8, per_channel_weights=False):
        super().__init__()
        _validate_bits(weight_bits, activation_bits)
        def parameter(name):
            original = getattr(layer, name + '_orig', None)
            value = original * getattr(layer, name + '_mask') if original is not None else getattr(layer, name)
            return value, original if original is not None else value
        weight, source_weight = parameter('weight')
        bias, source_bias = parameter('bias')
        self.weight = nn.Parameter(weight.detach().clone(), requires_grad=source_weight.requires_grad)
        self.bias = (nn.Parameter(bias.detach().clone(), requires_grad=source_bias.requires_grad)
                     if layer.bias is not None else None)
        self.weight_bits, self.activation_bits = weight_bits, activation_bits
        self.per_channel_weights = per_channel_weights
        self.w_qmin, self.w_qmax = -(2 ** (weight_bits - 1)), 2 ** (weight_bits - 1) - 1
        self.a_qmin, self.a_qmax = 0, 2 ** activation_bits - 1
        shape = (self.weight.shape[0],) + (1,) * (self.weight.ndim - 1) if per_channel_weights else ()
        self.register_buffer('w_scale', self.weight.new_ones(shape))
        self.register_buffer('w_zero_point', self.weight.new_zeros(shape))
        self.register_buffer('a_scale', self.weight.new_ones(()))
        self.register_buffer('a_zero_point', self.weight.new_zeros(()))
        self.register_buffer('_calibrated', torch.tensor(False, device=self.weight.device))
        self.observer = MinMaxObserver(device=self.weight.device, dtype=self.weight.dtype)
        self.calibration_mode, self.is_calibrated = True, False
        self.register_load_state_dict_post_hook(self._restore_mode)

    def _restore_mode(self, module, incompatible_keys):
        self.is_calibrated = bool(self._calibrated.item())
        self.calibration_mode = not self.is_calibrated

    def freeze(self):
        activation = calc_scale_zero_point(self.observer.min_val, self.observer.max_val,
                                          self.a_qmin, self.a_qmax)
        weight = self.weight.detach()
        if self.per_channel_weights:
            flat = weight.flatten(1)
            minimum, maximum = flat.amin(1), flat.amax(1)
            minimum, maximum = minimum.reshape(self.w_scale.shape), maximum.reshape(self.w_scale.shape)
        else:
            minimum, maximum = weight.min(), weight.max()
        parameters = calc_scale_zero_point(minimum, maximum, self.w_qmin, self.w_qmax, symmetric=True)
        with torch.no_grad():
            self.a_scale.copy_(activation[0]); self.a_zero_point.copy_(activation[1])
            self.w_scale.copy_(parameters[0]); self.w_zero_point.copy_(parameters[1])
            self._calibrated.fill_(True)
        self.calibration_mode, self.is_calibrated = False, True

    def forward(self, x):
        if self.calibration_mode:
            self.observer(x)
            return self._apply_layer(x, self.weight)
        if not self.is_calibrated:
            self.freeze()
        inputs = quantize_dequantize(x, self.a_scale, self.a_zero_point, self.a_qmin, self.a_qmax)
        weights = quantize_dequantize(self.weight, self.w_scale, self.w_zero_point, self.w_qmin, self.w_qmax)
        return self._apply_layer(inputs, weights)


class QuantConv2d(_CalibratedLayer):
    def __init__(self, conv, weight_bits=8, activation_bits=8, per_channel_weights=False):
        super().__init__(conv, weight_bits, activation_bits, per_channel_weights)
        self.stride, self.padding = conv.stride, conv.padding
        self.dilation, self.groups = conv.dilation, conv.groups
        self.padding_mode = conv.padding_mode
        self._reversed_padding_repeated_twice = conv._reversed_padding_repeated_twice

    def _apply_layer(self, inputs, weights):
        if self.padding_mode != 'zeros':
            inputs = F.pad(inputs, self._reversed_padding_repeated_twice, mode=self.padding_mode)
            return F.conv2d(inputs, weights, self.bias, self.stride, 0, self.dilation, self.groups)
        return F.conv2d(inputs, weights, self.bias, self.stride, self.padding, self.dilation, self.groups)


class QuantLinear(_CalibratedLayer):
    def _apply_layer(self, inputs, weights):
        return F.linear(inputs, weights, self.bias)


def replace_layers_with_quantized(model, exclude_layers=None, _prefix='', **kwargs):
    excluded = set(exclude_layers or ())
    if _prefix in excluded:
        return model
    if isinstance(model, nn.Conv2d):
        return QuantConv2d(model, **kwargs)
    if isinstance(model, nn.Linear):
        return QuantLinear(model, **kwargs)
    for name, child in model.named_children():
        full_name = f'{_prefix}.{name}' if _prefix else name
        setattr(model, name, replace_layers_with_quantized(child, excluded, full_name, **kwargs))
    return model


def add_calibrated_quantization(model, calibration_loader, weight_bits=8, activation_bits=8,
                                quantize_first_layer=False, quantize_last_layer=True,
                                per_channel_weights=False, num_calibration_batches=10, exclude_layers=None):
    _validate_bits(weight_bits, activation_bits)
    if not isinstance(num_calibration_batches, int) or num_calibration_batches < 1:
        raise ValueError('num_calibration_batches must be a positive integer.')
    excludes = list(exclude_layers or ())
    targets = [name for name, module in model.named_modules() if isinstance(module, (nn.Linear, nn.Conv2d))]
    if targets:
        if not quantize_first_layer: excludes.append(targets[0])
        if not quantize_last_layer: excludes.append(targets[-1])
    model = replace_layers_with_quantized(model, excludes, weight_bits=weight_bits,
        activation_bits=activation_bits, per_channel_weights=per_channel_weights)
    quantized_layers = [module for module in model.modules() if isinstance(module, _CalibratedLayer)]
    model.eval()
    if not quantized_layers:
        return model
    parameter = next(model.parameters())
    def prepare(value):
        if isinstance(value, dict): return {key: prepare(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)): return type(value)(prepare(item) for item in value)
        tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
        return tensor.to(device=parameter.device, dtype=parameter.dtype if tensor.is_floating_point() else tensor.dtype)
    with torch.no_grad():
        for batch in itertools.islice(calibration_loader, num_calibration_batches):
            inputs = batch[0] if isinstance(batch, (tuple, list)) else batch
            if isinstance(inputs, dict):
                alias = next((key for key in ('input', 'inputs', 'x', 'data') if key in inputs), None)
                if alias is not None: inputs = inputs[alias]
            inputs = prepare(inputs)
            if isinstance(inputs, dict): model(**inputs)
            else: model(inputs)
    for module in quantized_layers:
        module.freeze()
    return model
