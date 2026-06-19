
from __future__ import annotations

import torch
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from typing import Tuple

def get_dataloaders(
    train_batch_size: int = 64,
    test_batch_size: int = 1000,
    root: str = "./data",
    download: bool = True,
    num_workers: int = 2,
    shuffle: bool = True,
) -> Tuple[DataLoader, DataLoader]:

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2023, 0.1994, 0.2010),
        ),
    ])

    trainset = torchvision.datasets.CIFAR10(
        root=root,
        train=True,
        download=download,
        transform=transform,
    )

    testset = torchvision.datasets.CIFAR10(
        root=root,
        train=False,
        download=download,
        transform=transform,
    )

    train_loader = DataLoader(
        trainset,
        batch_size=train_batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    test_loader = DataLoader(
        testset,
        batch_size=test_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, test_loader

def get_calibration_loader(
    root: str = "./data",
    batch_size: int = 1,
    num_samples: int = 200,
    num_workers: int = 2,
) -> DataLoader:

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2023, 0.1994, 0.2010),
        ),
    ])

    dataset = torchvision.datasets.CIFAR10(
        root=root,
        train=True,
        download=True,
        transform=transform,
    )

    subset = torch.utils.data.Subset(
        dataset,
        range(num_samples),
    )

    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return loader
