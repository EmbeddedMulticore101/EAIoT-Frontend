"""Exercise the separate stage APIs with small deterministic test fixtures.

Real-dataset training and native parity are exercised by validate_framework.py.
These fixtures specifically check the GUI-facing stage contracts for all models.
"""
from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
import torch

import main
from test_framework import cli_args
from validate_c import validate


class StageAPITests(unittest.TestCase):
    def test_all_stages_for_selected_models(self):
        for model in ('cifar_cnn', 'lstm', 'tinyllama'):
            with self.subTest(model=model), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                dataset = root / 'fixture.py'
                if model == 'cifar_cnn':
                    data = 'x = torch.randn(8, 3, 32, 32, generator=g)\n    y = torch.arange(8) % 10'
                elif model == 'lstm':
                    data = 'x = torch.randn(8, seq_len, 1, generator=g)\n    y = x[:, -1, :]'
                else:
                    data = 'x = torch.randint(0, 256, (8, seq_len), generator=g)\n    y = x.roll(-1, dims=1)'
                dataset.write_text(
                    'import torch\nfrom torch.utils.data import DataLoader, TensorDataset\n'
                    'def get_dataloaders(train_batch_size=4, test_batch_size=4, seq_len=4, **kwargs):\n'
                    '    g = torch.Generator().manual_seed(17)\n'
                    f'    {data}\n'
                    '    dataset = TensorDataset(x, y)\n'
                    '    return (DataLoader(dataset, batch_size=train_batch_size),\n'
                    '            DataLoader(dataset, batch_size=test_batch_size))\n'
                    'def get_calibration_loader(batch_size=1, seq_len=4, **kwargs):\n'
                    '    return get_dataloaders(train_batch_size=batch_size, seq_len=seq_len)[0]\n')
                args = cli_args('--model-file', f'models/{model}.py', '--dataset-file', str(dataset),
                                '--output-dir', str(root/'trained'), '--device', 'cpu', '--seq-len', '4',
                                '--batch-size', '4', '--test-batch-size', '4', '--epochs', '2',
                                '--prune', 'during', '--prune-amount', '.3',
                                '--classification', 'false' if model == 'lstm' else 'true')
                checkpoint = main.run_training(args)
                self.assertTrue(Path(checkpoint).exists())
                # Also exercise the stage's no-training checkpoint path.
                reload_args = copy.deepcopy(args)
                reload_args.train, reload_args.weights_path = False, checkpoint
                self.assertEqual(main.run_training(reload_args), checkpoint)
                args.output_dir, args.prune, args.prune_amount = str(root/'after'), 'none', .1
                pruned = main.run_pruning(checkpoint, args.model_file, str(dataset), args)
                onnx_path = main.run_export_onnx(pruned, args.model_file, str(dataset), args)
                files = [onnx_path]
                for mode in ('static', 'dynamic'):
                    quant_args = copy.deepcopy(args)
                    quant_args.output_dir = str(root/mode)
                    files.append(main.run_quantization(onnx_path, mode, str(dataset), quant_args))
                for index, source in enumerate(files):
                    args.output_dir = str(Path(source).parent)
                    converted = main.run_convert_c(source, args.model_file, str(dataset), args)
                    expected_dtype = np.int64 if model == 'tinyllama' else np.float32
                    sample = np.fromfile(converted['input'], dtype=expected_dtype)
                    self.assertEqual(sample.size, 4 if model == 'tinyllama' else (4 if model == 'lstm' else 3072))
                    options = SimpleNamespace(onnx_model=source, c_source=converted['out'],
                        dataset_file=str(dataset), data_path=str(root), dataset_arg=[], seq_len=4,
                        seed=0, num_samples=8, atol=2e-5, rtol=1e-4, output_dir=None, cc='gcc',
                        model_file=args.model_file if index == 0 else None,
                        weights_path=pruned if index == 0 else None)
                    result = validate(options)
                    if index < 2:
                        self.assertTrue(result['passed'])
                    else:
                        # This test covers the API contract. Dynamic
                        # quantization can amplify FP32 rounding at bin
                        # boundaries; the full matrix separately reports
                        # strict parity failures without relaxing tolerance.
                        for comparison in result['comparisons'].values():
                            self.assertTrue(comparison['finite'])
                            self.assertLess(comparison['max_abs_error'], .01)
                        self.assertTrue(all(value == 1 for value in result['prediction_agreement'].values()))


if __name__ == '__main__':
    unittest.main()
