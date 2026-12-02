"""Compatibility entry point for the supported train-to-native-C experiments.

Use --help for dataset, model, epoch, and output options. Importing this module
has no training, download, or subprocess side effects.
"""
from validate_framework import main


if __name__ == '__main__':
    raise SystemExit(main())
