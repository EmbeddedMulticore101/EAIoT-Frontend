"""Wrapper around the onnx2c CLI tool.

This module exposes a function to invoke the `onnx2c` command line tool
to convert a quantised ONNX model into C source code.  The tool must
already be installed and available on the system PATH.  See
<https://github.com/sixty-north/onnx2c> for installation instructions.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import re
from pathlib import Path

def convert_to_c(onnx_path: str, output_dir: str, onnx2c_executable: str = 'onnx2c',
                 overwrite: bool = True, quant=False) -> None:
    """Convert an ONNX model to a C source file using onnx2c.

    Parameters
    ----------
    onnx_path: str
        Path to the quantised ONNX model.
    output_dir: str
        Output C file path. Parent directories are created as needed.
    onnx2c_executable: str
        Name or path of the onnx2c executable.  Defaults to 'onnx2c'.
    overwrite: bool
        If ``True``, existing output files will be overwritten.  Otherwise
        the function will raise an error if the output file already exists.
    """
    if shutil.which(onnx2c_executable) is None:
        raise RuntimeError(
            f"The onnx2c executable '{onnx2c_executable}' was not found. "
            "Please install onnx2c and ensure it is on your PATH."
        )
    output_path = Path(output_dir)
    if not overwrite and output_path.exists():
        raise FileExistsError(f"Output file '{output_path}' already exists.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [onnx2c_executable, '-l', '1', str(onnx_path)]
    if quant:
        cmd.insert(-1, '-q')
    print(f"Running command: {' '.join(cmd)}")
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=output_path.parent, suffix='.c', delete=False) as f:
            temporary_path = Path(f.name)
            result = subprocess.run(cmd, stdout=f, stderr=subprocess.PIPE, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"onnx2c failed with exit code {result.returncode}:\n{result.stderr}")
        if not re.search(r'\bvoid\s+entry\s*\([^)]*\)\s*\{', temporary_path.read_text()):
            raise RuntimeError('onnx2c returned success without generating a C entry function.')
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    print(f"C source generated in {output_dir}")
