"""YOLO26n classification model (yolo26n-cls), loaded through the
official Ultralytics API and wrapped for this repo's pipeline.

WHAT THIS FILE DOES
-------------------
- get_model() loads `yolo26n-cls.pt` via `ultralytics.YOLO` (downloaded
  automatically from the official release assets on first use, ~5.5 MB),
  swaps the classifier head's output Linear to `num_classes` (default
  10, matching datasets/cifar10.py), and wraps the model in a thin
  adapter.
- THE ADAPTER: the ultralytics ClassificationModel in eval mode
  returns a TUPLE (softmax_probs, logits) -- verified empirically:
  out[0] rows sum to 1.0, out[1] are raw logits. In train mode it
  returns the logits tensor directly. The adapter returns the LOGITS
  in both cases: CrossEntropyLoss (training) applies its own
  log-softmax, and argmax (evaluation) is identical either way.
- get_dummy_input() provides a (1, 3, 32, 32) float image for ONNX
  export, matching CIFAR-10's native resolution. The Classify head
  uses adaptive pooling, so any spatial size works; edit img_size to
  224 for the pretrained resolution.

PIPELINE CONTRACT
-----------------
- main.py calls get_model(seq_len=...); seq_len is accepted and
  ignored (images have no sequence dimension).
- forward(images) -> logits (B, num_classes).
- --train true/false is main.py's EXISTING flag: true = fine-tune
  through the repo training loop; false = load build/<stem>.pt
  (with this file named yolo26n.py: build/yolo26n.pt).
- Checkpoints round-trip through the same adapter, so the 'inner.'
  key prefix is consistent between save and load.

DEPENDENCY (not in requirements.txt)
------------------------------------
    pip install ultralytics

ONNX NOTE
---------
The traced graph may contain a dead Softmax node (the unused probs
half of the tuple); onnxsim removes it during simplification, which
the pipeline applies anyway.

EVALUATOR NOTE
--------------
YOLO26 has skip connections, so evaluate_layers.py falls back to
whole-model comparison (torch vs ONNX vs C on final outputs).

onnx2c NOTE
-----------
The graph decomposes to Conv / Sigmoid / Mul (SiLU) / pooling / Gemm
-- friendly to the pipeline's exporter rules. Gate through
onnx2c -l 1 before --export-c as always.
"""

from __future__ import annotations

import torch
import torch.nn as nn

MODEL_PT = "yolo26n-cls.pt"


def _replace_classifier_head(model: nn.Module, num_classes: int) -> None:
    """Swap the Classify head's output Linear to num_classes.

    Ultralytics' Classify head stores its output projection as
    `linear` (single-layer head) or `linear2` (MLP head); handle both.
    The new Linear is freshly initialized, so training starts as
    fine-tuning: pretrained features + new classifier."""
    head = model.model[-1]
    if getattr(head, "linear2", None) is not None and isinstance(head.linear2, nn.Linear):
        old = head.linear2
        if old.out_features != num_classes:
            head.linear2 = nn.Linear(old.in_features, num_classes)
    elif getattr(head, "linear", None) is not None and isinstance(head.linear, nn.Linear):
        old = head.linear
        if old.out_features != num_classes:
            head.linear = nn.Linear(old.in_features, num_classes)
    else:
        # Fallback: replace the deepest nn.Linear found anywhere.
        last_parent, last_name, last_linear = None, None, None
        for name, module in model.named_modules():
            for child_name, child in module.named_children():
                if isinstance(child, nn.Linear):
                    last_parent, last_name, last_linear = module, child_name, child
        if last_linear is None:
            raise RuntimeError("No classifier Linear found in the model.")
        if last_linear.out_features != num_classes:
            setattr(last_parent, last_name, nn.Linear(last_linear.in_features, num_classes))


class _LogitsAdapter(nn.Module):
    """ultralytics ClassificationModel -> repo contract.

    Empirically verified output structure:
      eval mode:  (softmax_probs (B, C), logits (B, C))  -> take [1]
      train mode: logits (B, C) tensor                    -> take as-is
    Returns logits so CrossEntropyLoss is mathematically correct."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.inner(x)
        if isinstance(out, torch.Tensor):
            return out
        return out[1]


def get_model(
    seq_len: int | None = None,   # accepted and ignored (pipeline plumbing)
    num_classes: int = 10,        # CIFAR-10 default; edit for your dataset
    pretrained: bool = True,
    **kwargs,
) -> nn.Module:
    """Return the YOLO26n classifier as a repo-compatible nn.Module.
    Called by main.py's CLI (which only forwards --seq-len); set
    num_classes to your dataset's class count here."""
    from ultralytics import YOLO

    yolo = YOLO(MODEL_PT)          # downloads on first use
    model = yolo.model             # ClassificationModel (plain nn.Module)
    _replace_classifier_head(model, num_classes)
    return _LogitsAdapter(model)


def get_dummy_input(
    seq_len: int | None = None,    # accepted and ignored
    batch_size: int = 1,
    img_size: int = 32,            # match the dataset's image size
    **kwargs,
) -> torch.Tensor:
    """Dummy input for ONNX export: one float image (batch, 3, H, W)."""
    return torch.randn(batch_size, 3, img_size, img_size, dtype=torch.float32)