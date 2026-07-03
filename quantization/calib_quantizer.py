import torch
import torch.nn as nn
import torch.nn.functional as F

class MinMaxObserver(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("min_val", torch.tensor(float("inf")))
        self.register_buffer("max_val", torch.tensor(float("-inf")))

    def forward(self, x):
        self.min_val = torch.minimum(self.min_val, x.detach().min())
        self.max_val = torch.maximum(self.max_val, x.detach().max())
        return x

def calc_scale_zero_point(min_val, max_val, q_min, q_max, symmetric=False):
    epsilon = 1e-7
    if symmetric:
        max_abs = torch.max(torch.abs(min_val), torch.abs(max_val))
        scale = max_abs / q_max
        scale = torch.clamp(scale, min=epsilon)
        zero_point = torch.zeros_like(scale)
    else:
        scale = (max_val - min_val) / (q_max - q_min)
        scale = torch.clamp(scale, min=epsilon)
        zero_point = torch.round(q_min - (min_val / scale))
        zero_point = torch.clamp(zero_point, q_min, q_max)
    return scale, zero_point

def quantize_dequantize(x, scale, zero_point, q_min, q_max):
    q = torch.clamp(torch.round(x / scale) + zero_point, q_min, q_max)
    return (q - zero_point) * scale

class QuantConv2d(nn.Module):
    def __init__(self, conv, weight_bits=8, activation_bits=8, per_channel_weights=False):
        super().__init__()
        self.weight = nn.Parameter(conv.weight.data.clone())
        self.bias = nn.Parameter(conv.bias.data.clone()) if conv.bias is not None else None
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups
        
        self.weight_bits = weight_bits
        self.activation_bits = activation_bits
        self.per_channel_weights = per_channel_weights
        
        self.w_qmin = -(2 ** (weight_bits - 1))
        self.w_qmax = (2 ** (weight_bits - 1)) - 1
        self.a_qmin = 0
        self.a_qmax = (2 ** activation_bits) - 1
        
        self.register_buffer("w_scale", torch.tensor(1.0))
        self.register_buffer("w_zero_point", torch.tensor(0.0))
        self.register_buffer("a_scale", torch.tensor(1.0))
        self.register_buffer("a_zero_point", torch.tensor(0.0))
        
        self.observer = MinMaxObserver()
        self.calibration_mode = True
        self.is_calibrated = False

    def forward(self, x):
        if self.calibration_mode:
            self.observer(x)
            return F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        else:
            if not self.is_calibrated:
                self.a_scale, self.a_zero_point = calc_scale_zero_point(
                    self.observer.min_val, self.observer.max_val, self.a_qmin, self.a_qmax, symmetric=False
                )
                if self.per_channel_weights:
                    w_min = self.weight.detach().view(self.weight.size(0), -1).min(dim=1)[0]
                    w_max = self.weight.detach().view(self.weight.size(0), -1).max(dim=1)[0]
                    scales = []
                    zps = []
                    for i in range(self.weight.size(0)):
                        s, z = calc_scale_zero_point(w_min[i], w_max[i], self.w_qmin, self.w_qmax, symmetric=True)
                        scales.append(s)
                        zps.append(z)
                    self.w_scale = torch.stack(scales).view(-1, 1, 1, 1)
                    self.w_zero_point = torch.stack(zps).view(-1, 1, 1, 1)
                else:
                    w_min = self.weight.detach().min()
                    w_max = self.weight.detach().max()
                    self.w_scale, self.w_zero_point = calc_scale_zero_point(w_min, w_max, self.w_qmin, self.w_qmax, symmetric=True)
                self.is_calibrated = True
            
            q_x = quantize_dequantize(x, self.a_scale, self.a_zero_point, self.a_qmin, self.a_qmax)
            q_w = quantize_dequantize(self.weight, self.w_scale, self.w_zero_point, self.w_qmin, self.w_qmax)
            return F.conv2d(q_x, q_w, self.bias, self.stride, self.padding, self.dilation, self.groups)

class QuantLinear(nn.Module):
    def __init__(self, linear, weight_bits=8, activation_bits=8, per_channel_weights=False):
        super().__init__()
        self.weight = nn.Parameter(linear.weight.data.clone())
        self.bias = nn.Parameter(linear.bias.data.clone()) if linear.bias is not None else None
        
        self.weight_bits = weight_bits
        self.activation_bits = activation_bits
        self.per_channel_weights = per_channel_weights
        
        self.w_qmin = -(2 ** (weight_bits - 1))
        self.w_qmax = (2 ** (weight_bits - 1)) - 1
        self.a_qmin = 0
        self.a_qmax = (2 ** activation_bits) - 1
        
        self.register_buffer("w_scale", torch.tensor(1.0))
        self.register_buffer("w_zero_point", torch.tensor(0.0))
        self.register_buffer("a_scale", torch.tensor(1.0))
        self.register_buffer("a_zero_point", torch.tensor(0.0))
        
        self.observer = MinMaxObserver()
        self.calibration_mode = True
        self.is_calibrated = False

    def forward(self, x):
        if self.calibration_mode:
            self.observer(x)
            return F.linear(x, self.weight, self.bias)
        else:
            if not self.is_calibrated:
                self.a_scale, self.a_zero_point = calc_scale_zero_point(
                    self.observer.min_val, self.observer.max_val, self.a_qmin, self.a_qmax, symmetric=False
                )
                if self.per_channel_weights:
                    w_min = self.weight.detach().min(dim=1)[0]
                    w_max = self.weight.detach().max(dim=1)[0]
                    scales = []
                    zps = []
                    for i in range(self.weight.size(0)):
                        s, z = calc_scale_zero_point(w_min[i], w_max[i], self.w_qmin, self.w_qmax, symmetric=True)
                        scales.append(s)
                        zps.append(z)
                    self.w_scale = torch.stack(scales).view(-1, 1)
                    self.w_zero_point = torch.stack(zps).view(-1, 1)
                else:
                    w_min = self.weight.detach().min()
                    w_max = self.weight.detach().max()
                    self.w_scale, self.w_zero_point = calc_scale_zero_point(w_min, w_max, self.w_qmin, self.w_qmax, symmetric=True)
                self.is_calibrated = True
            
            q_x = quantize_dequantize(x, self.a_scale, self.a_zero_point, self.a_qmin, self.a_qmax)
            q_w = quantize_dequantize(self.weight, self.w_scale, self.w_zero_point, self.w_qmin, self.w_qmax)
            return F.linear(q_x, q_w, self.bias)

def replace_layers_with_quantized(model, exclude_layers=None, **kwargs):
    if exclude_layers is None:
        exclude_layers = []
    for name, child in model.named_children():
        if name in exclude_layers:
            continue
        if isinstance(child, nn.Conv2d):
            setattr(model, name, QuantConv2d(child, **kwargs))
        elif isinstance(child, nn.Linear):
            setattr(model, name, QuantLinear(child, **kwargs))
        else:
            replace_layers_with_quantized(child, exclude_layers, **kwargs)

def add_calibrated_quantization(model, calibration_loader, weight_bits=8, activation_bits=8,
                                quantize_first_layer=False, quantize_last_layer=True,
                                per_channel_weights=False, num_calibration_batches=10, exclude_layers=None):
    actual_excludes = list(exclude_layers) if exclude_layers else []
    all_target_names = [name for name, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    if all_target_names:
        if not quantize_first_layer:
            actual_excludes.append(all_target_names[0])
        if not quantize_last_layer:
            actual_excludes.append(all_target_names[-1])
            
    replace_layers_with_quantized(model, exclude_layers=actual_excludes, weight_bits=weight_bits,
                                  activation_bits=activation_bits, per_channel_weights=per_channel_weights)
    model.eval()
    with torch.no_grad():
        for i, batch in enumerate(calibration_loader):
            if i >= num_calibration_batches:
                break
            if isinstance(batch, (tuple, list)):
                inputs = batch[0]
            elif isinstance(batch, dict):
                inputs = next(iter(batch.values()))
            else:
                inputs = batch
            model(inputs)
            
    for module in model.modules():
        if isinstance(module, (QuantConv2d, QuantLinear)):
            module.calibration_mode = False
    return model