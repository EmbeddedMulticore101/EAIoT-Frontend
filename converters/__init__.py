"""Convert quantised ONNX models to C source code."""

from .onnx_to_c import convert_to_c

__all__ = ['convert_to_c']