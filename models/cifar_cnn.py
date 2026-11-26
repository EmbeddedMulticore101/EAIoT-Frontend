"""Convolutional neural network (CNN) model for CIFAR-10.

Small CNN for 32x32x3 RGB classification with 10 classes. Uses only
onnx2c-friendly ops: Conv2d, ReLU, MaxPool2d, and Linear.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class CIFARCNN(nn.Module):
    """A small convolutional network for 32x32 three-channel images.

    Parameters
    ----------
    in_channels: int, optional
        Number of input channels; defaults to 3 for RGB images.
    num_classes: int, optional
        Number of output classes; defaults to 10.
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 10) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        # conv1+pool -> 16x16, conv2+pool -> 8x8, so flat = 64*8*8
        self.fc1 = nn.Linear(64 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def get_model(in_channels: int = 3, num_classes: int = 10) -> nn.Module:
    """Return a new instance of ``CIFARCNN``."""
    return CIFARCNN(in_channels=in_channels, num_classes=num_classes)


def get_dummy_input(batch_size: int = 1, in_channels: int = 3, height: int = 32, width: int = 32) -> torch.Tensor:
    """Return a dummy 32x32x3 input tensor for ONNX export."""
    return torch.randn(batch_size, in_channels, height, width)