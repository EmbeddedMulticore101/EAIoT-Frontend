import torch
import onnx
import os
from pathlib import Path
import tempfile
from onnxsim import simplify

def export_to_onnx(model: torch.nn.Module, dummy_input: torch.Tensor, output_path: str,
                   opset_version: int = 14, simplify_model: bool = True) -> None:
    """Export a PyTorch model to ONNX and optionally simplify it.

    Parameters
    ----------
    model: nn.Module
        Trained (or untrained) PyTorch model to export.
    dummy_input: torch.Tensor
        Example input with the correct shape.  Used by ``torch.onnx.export``.
    output_path: str
        Path to write the ONNX file.
    opset_version: int
        ONNX opset version to target.
    simplify_model: bool
        If ``True``, run the ONNX simplifier on the exported graph.
    """
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    training_modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
            temporary_path = os.path.join(directory, 'export.onnx')
            _export(model, dummy_input, temporary_path, opset_version, simplify_model)
            os.replace(temporary_path, destination)
    finally:
        for module, training in training_modes:
            module.training = training


def _export(model, dummy_input, output_path, opset_version, simplify_model):
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy_input,
            output_path,
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes=None,
            dynamo=False
        )
    if simplify_model:
        onnx_model = onnx.load(output_path)
        onnx_model, valid = simplify(onnx_model, dynamic_input_shape=False, skip_fuse_bn=True)
        if not valid:
            raise RuntimeError('ONNX simplification failed numerical validation.')
        onnx.save(onnx_model, output_path)
    onnx.checker.check_model(onnx.load(output_path), full_check=True)
