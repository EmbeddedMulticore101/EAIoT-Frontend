"""Regression checks for workflow failures found by the native C validation."""
from __future__ import annotations

import copy
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto as T, helper, numpy_helper
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import main
from converters import convert_to_c, replace_lstm_with_linear
from pruning import PruningConfig, apply_pruning, finalize_pruning, pruning_sparsity
from trainers import evaluate_classification, train_model
from validate_c import compile_runner


ROOT = Path(__file__).resolve().parents[1]


def cli_args(*options):
    with patch.object(sys, 'argv', ['main.py', *options]):
        return main.parse_args()


class WorkflowTests(unittest.TestCase):
    def test_token_accuracy_counts_tokens(self):
        model = nn.Identity()
        logits = torch.tensor([[[3., 3., 3.], [0., 0., 0.]],
                               [[0., 0., 0.], [3., 3., 3.]]])
        targets = torch.tensor([[0, 0, 1], [1, 0, 0]])
        loader = DataLoader(TensorDataset(logits, targets), batch_size=2)
        self.assertEqual(evaluate_classification(model, loader, 'cpu'), 0.5)

    def test_token_binary_preserves_int64(self):
        inputs = torch.tensor([[11, 20, 255]], dtype=torch.int64)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'tokens.bin'
            _, shape, dtype = main.save_one_test_sample_to_bin([(inputs, None)], str(path))
            self.assertEqual(dtype, 'int64')
            self.assertEqual(shape, (1, 3))
            np.testing.assert_array_equal(np.fromfile(path, dtype=np.int64), inputs.numpy().reshape(-1))

    def test_calibration_uses_data_path_and_dataset_options(self):
        calls = []
        def loaders(root, seq_len, train_batch_size, test_batch_size, total_length):
            calls.append(('train', root, total_length))
            return [], []
        def calibration(root, seq_len, batch_size, total_length):
            calls.append(('calib', root, total_length, batch_size))
            return []
        module = SimpleNamespace(get_dataloaders=loaders, get_calibration_loader=calibration)
        args = cli_args('--model-file', 'models/lstm.py', '--dataset-file', 'datasets/sine.py',
                        '--data-path', '/dataset', '--dataset-arg', 'total_length=100', '--quantize', 'static')
        with patch.object(main, '_load_module_from_file', return_value=module):
            main._load_dataloaders(args)
        self.assertEqual(calls, [('train', '/dataset', 100), ('calib', '/dataset', 100, 1)])

    def test_skip_training_loads_default_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            original = nn.Linear(2, 1)
            with torch.no_grad():
                original.weight.fill_(4)
                original.bias.fill_(2)
            torch.save(original.state_dict(), Path(directory) / 'example.pt')
            loaded = nn.Linear(2, 1)
            args = cli_args('--model-file', 'example.py', '--dataset-file', 'example_data.py',
                            '--train', 'false', '--classification', 'false', '--output-dir', directory)
            loader = DataLoader(TensorDataset(torch.ones(4, 2), torch.ones(4, 1)), batch_size=2)
            with patch.object(main, '_load_dataloaders', return_value=(loader, loader, loader, 'example')), \
                 patch.object(main, '_load_model_and_dummy_input', return_value=(loaded, torch.ones(1, 2), 'example')), \
                 patch.object(main, 'export_to_onnx'):
                main.run_pipeline(args)
            torch.testing.assert_close(loaded.weight, original.weight)
            torch.testing.assert_close(loaded.bias, original.bias)

    def test_missing_checkpoint_fails_instead_of_exporting_random_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            args = cli_args('--model-file', 'example.py', '--dataset-file', 'example_data.py',
                            '--train', 'false', '--output-dir', directory)
            with patch.object(main, '_load_dataloaders', return_value=([], [], [], 'example')), \
                 patch.object(main, '_load_model_and_dummy_input', return_value=(nn.Linear(2, 1), torch.ones(1, 2), 'example')), \
                 patch.object(main, 'export_to_onnx') as exporter:
                with self.assertRaises(FileNotFoundError):
                    main.run_pipeline(args)
                exporter.assert_not_called()

    def test_stage_pruning_with_default_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            model = nn.Sequential(nn.Linear(10, 10))
            checkpoint = Path(directory) / 'example.pt'
            torch.save(model.state_dict(), checkpoint)
            args = cli_args('--prune-amount', '.3', '--output-dir', directory)
            with patch.object(main, '_load_dataloaders', return_value=([], [], [], 'example')), \
                 patch.object(main, '_load_model_and_dummy_input', return_value=(copy.deepcopy(model), None, 'example')):
                output = main.run_pruning(str(checkpoint), 'example.py', 'data.py', args)
            state = torch.load(output, weights_only=True)
            self.assertEqual(int((state['0.weight'] == 0).sum()), 30)
            self.assertNotIn('0.weight_orig', state)

    def test_convert_stage_without_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            args = cli_args('--output-dir', directory)
            with patch.object(main, 'convert_to_c'):
                result = main.run_convert_c('model.onnx', None, None, args)
            self.assertIsNone(result['input'])
            self.assertTrue(result['out'].endswith('model.c'))

    def test_converter_failure_keeps_existing_output_and_reports_stderr(self):
        with tempfile.TemporaryDirectory() as directory:
            executable = Path(directory) / 'failed_converter'
            executable.write_text('#!/bin/sh\nprintf partial\nprintf diagnostic >&2\nexit 2\n')
            executable.chmod(0o755)
            output = Path(directory) / 'model.c'
            output.write_text('original')
            with self.assertRaisesRegex(RuntimeError, 'diagnostic'):
                convert_to_c('model.onnx', str(output), str(executable))
            self.assertEqual(output.read_text(), 'original')
            with self.assertRaises(FileExistsError):
                convert_to_c('model.onnx', str(output), str(executable), overwrite=False)

    def test_pruning_methods_scopes_and_exclusions(self):
        for method in ('l1_unstructured', 'random_unstructured', 'ln_structured', 'random_structured'):
            scopes = ('local', 'global') if method.endswith('unstructured') else ('local',)
            for scope in scopes:
                with self.subTest(method=method, scope=scope):
                    model = nn.Sequential(nn.Linear(10, 10), nn.Linear(10, 10))
                    config = PruningConfig(mode='after', amount=.3, method=method, scope=scope, exclude=('1',))
                    unchanged = model[1].weight.detach().clone()
                    apply_pruning(model, config)
                    before = model(torch.ones(1, 10)).detach()
                    finalize_pruning(model, config)
                    zeros, total, sparsity = pruning_sparsity(model, config)
                    self.assertEqual((zeros, total), (30, 100))
                    self.assertAlmostEqual(sparsity, .3)
                    torch.testing.assert_close(model[1].weight, unchanged)
                    torch.testing.assert_close(model(torch.ones(1, 10)), before)

    def test_scheduled_pruning_reaches_final_target(self):
        config = PruningConfig(mode='during', amount=.3)
        step = main._make_during_pruning_config(SimpleNamespace(epochs=3), config)
        model = nn.Sequential(nn.Linear(100, 100))
        loader = DataLoader(TensorDataset(torch.randn(12, 100), torch.randn(12, 100)), batch_size=4)
        optimizer = torch.optim.Adam(model.parameters())
        train_model(model, loader, nn.MSELoss(), optimizer, epochs=3, device='cpu', log_interval=0,
                    epoch_end_callback=lambda current, epoch: apply_pruning(current, step))
        finalize_pruning(model, config)
        self.assertAlmostEqual(pruning_sparsity(model, config)[2], .3, delta=.0002)

    def test_lstm_replacement_preserves_architecture_states_and_dtype(self):
        for options in ({}, {'bidirectional': True, 'num_layers': 2},
                        {'proj_size': 3}, {'batch_first': True, 'bias': False}):
            with self.subTest(options=options):
                torch.manual_seed(5)
                module = nn.LSTM(2, 8, **options).double().eval()
                wrapper = nn.Sequential(copy.deepcopy(module))
                replace_lstm_with_linear(wrapper)
                replacement = wrapper[0]
                inputs = torch.randn((2, 5, 2) if module.batch_first else (5, 2, 2), dtype=torch.float64)
                batch = 2
                states = module.num_layers * (2 if module.bidirectional else 1)
                hidden = (torch.randn(states, batch, module.proj_size or 8, dtype=torch.float64),
                          torch.randn(states, batch, 8, dtype=torch.float64))
                for initial in (None, hidden):
                    expected = module(inputs, initial)
                    actual = replacement(inputs, initial)
                    torch.testing.assert_close(actual[0], expected[0], atol=1e-12, rtol=1e-10)
                    torch.testing.assert_close(actual[1][0], expected[1][0], atol=1e-12, rtol=1e-10)
                    torch.testing.assert_close(actual[1][1], expected[1][1], atol=1e-12, rtol=1e-10)
                self.assertFalse(replacement.training)


class NativeQuantizationTests(unittest.TestCase):
    def check_model(self, model, x):
        import onnxruntime as ort
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / 'model.onnx'
            onnx.save(model, source)
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            expected = ort.InferenceSession(str(source), options, providers=['CPUExecutionProvider']).run(None, {'input': x})
            for quant in (False, True):
                c = directory / 'model.c'
                convert_to_c(str(source), str(c), str(ROOT / 'onnx2c/build/onnx2c'), quant=quant)
                runner, _, _, _, specs, _ = compile_runner(source, c, directory)
                x.tofile(directory / 'input.bin')
                subprocess.run([runner, directory/'input.bin', directory/'out.bin'], check=True)
                raw = (directory/'out.bin').read_bytes()
                offset = 0
                for reference, (shape, dtype) in zip(expected, specs):
                    size = int(np.prod(shape))
                    result = np.frombuffer(raw, dtype=dtype, count=size, offset=offset).reshape(shape)
                    offset += size * dtype.itemsize
                    np.testing.assert_array_equal(result, reference)

    def test_integer_cast_keeps_accumulation_and_multiple_consumers(self):
        weights = np.full((4097, 3), 127, np.int8)
        weights[-1] = [126, 125, 124]
        nodes = [helper.make_node('MatMulInteger', ['input', 'w'], ['acc']),
                 helper.make_node('Cast', ['acc'], ['float_acc'], to=T.FLOAT),
                 helper.make_node('Mul', ['float_acc', 'scale1'], ['left']),
                 helper.make_node('Mul', ['float_acc', 'scale2'], ['right']),
                 helper.make_node('Add', ['left', 'right'], ['output'])]
        graph = helper.make_graph(nodes, 'cast_lifetime',
            [helper.make_tensor_value_info('input', T.UINT8, [1, 4097])],
            [helper.make_tensor_value_info('output', T.FLOAT, [1, 3])],
            [numpy_helper.from_array(weights, 'w'),
             numpy_helper.from_array(np.array(.1, np.float32), 'scale1'),
             numpy_helper.from_array(np.array(.2, np.float32), 'scale2')])
        model = helper.make_model(graph, ir_version=10, opset_imports=[helper.make_opsetid('', 14)])
        self.check_model(model, np.full((1, 4097), 255, np.uint8))

    def test_dynamic_shared_gemm_weights(self):
        from quantization import quantize_model
        nodes = [helper.make_node('Gemm', ['input', 'w', 'bias'], ['first'], transB=1),
                 helper.make_node('Neg', ['input'], ['negative']),
                 helper.make_node('Gemm', ['negative', 'w', 'bias'], ['second'], transB=1),
                 helper.make_node('Add', ['first', 'second'], ['output'])]
        graph = helper.make_graph(nodes, 'shared_gemm',
            [helper.make_tensor_value_info('input', T.FLOAT, [1, 2])],
            [helper.make_tensor_value_info('output', T.FLOAT, [1, 3])],
            [numpy_helper.from_array(np.arange(6, dtype=np.float32).reshape(3, 2), 'w'),
             numpy_helper.from_array(np.array([1., 2., 3.], np.float32), 'bias')])
        model = helper.make_model(graph, ir_version=10, opset_imports=[helper.make_opsetid('', 14)])
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory)/'input.onnx', Path(directory)/'quantized.onnx'
            onnx.save(model, source)
            quantize_model(str(source), str(output))
            self.check_model(onnx.load(output), np.zeros((1, 2), np.float32))

    def native(self, op, x, constants, output_types, output_shapes, domain='', **attributes):
        import onnxruntime as ort
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            inputs = ['input'] + list(constants)
            outputs = [f'output_{i}' for i in range(len(output_types))]
            node = helper.make_node(op, inputs, outputs, domain=domain, **attributes)
            graph = helper.make_graph([node], 'test',
                [helper.make_tensor_value_info('input', helper.np_dtype_to_tensor_dtype(x.dtype), x.shape)],
                [helper.make_tensor_value_info(name, dtype, shape)
                 for name, dtype, shape in zip(outputs, output_types, output_shapes)],
                [numpy_helper.from_array(value, name) for name, value in constants.items()])
            opsets = [helper.make_opsetid('', 14)] + ([helper.make_opsetid(domain, 1)] if domain else [])
            model = helper.make_model(graph, ir_version=10, opset_imports=opsets)
            onnx.checker.check_model(model)
            source = directory / 'model.onnx'
            onnx.save(model, source)
            expected = ort.InferenceSession(str(source), providers=['CPUExecutionProvider']).run(None, {'input': x})
            for quant in (False, True):
                c = directory / 'model.c'
                convert_to_c(str(source), str(c), str(ROOT / 'onnx2c/build/onnx2c'), quant=quant)
                runner, _, _, _, specs, _ = compile_runner(source, c, directory)
                x.tofile(directory / 'input.bin')
                subprocess.run([runner, directory/'input.bin', directory/'out.bin'], check=True)
                raw = (directory/'out.bin').read_bytes()
                offset = 0
                for reference, (shape, dtype) in zip(expected, specs):
                    size = int(np.prod(shape))
                    result = np.frombuffer(raw, dtype=dtype, count=size, offset=offset).reshape(shape)
                    offset += size * dtype.itemsize
                    np.testing.assert_array_equal(result, reference)

    def test_quantize_ties_and_saturation(self):
        self.native('QuantizeLinear', np.array([[-1e20, -2.5, -.5, .5, 1.5, 2.5, 1e20]], np.float32),
                    {'scale': np.array(1, np.float32), 'zp': np.array(0, np.int8)}, [T.INT8], [[1, 7]])

    def test_round_ties_to_even(self):
        self.native('Round', np.array([[-2.5, -1.5, -.5, .5, 1.5, 2.5]], np.float32),
                    {}, [T.FLOAT], [[1, 6]])

    def test_dynamic_quantization_constant_and_tie_inputs(self):
        for x in (np.zeros((1, 5), np.float32), np.full((1, 5), 7., np.float32),
                  np.full((1, 5), -7., np.float32), np.array([[0, .5, 1.5, 127.5, 255]], np.float32),
                  np.array([[-1., .5, 1.5, 2.5, 254.]], np.float32)):
            with self.subTest(x=x.tolist()):
                self.native('DynamicQuantizeLinear', x, {}, [T.UINT8, T.FLOAT, T.UINT8], [[1, 5], [], []])

    def test_qlinear_matmul_ties_and_saturation(self):
        for values, weights, scale in (([[1, 3]], [[1, 0], [0, 1]], .5),
                                        ([[120, 120]], [[120, -120], [120, -120]], 1.)):
            with self.subTest(values=values):
                self.native('QLinearMatMul', np.array(values, np.int8),
                    {'a_scale': np.array(scale, np.float32), 'a_zp': np.array(0, np.int8),
                     'b': np.array(weights, np.int8), 'b_scale': np.array(1., np.float32),
                     'b_zp': np.array(0, np.int8), 'y_scale': np.array(1., np.float32),
                     'y_zp': np.array(1, np.int8)}, [T.INT8], [[1, 2]])

    def test_qlinearconv_grouped_per_channel(self):
        self.native('QLinearConv', np.arange(18, dtype=np.uint8).reshape(1, 2, 3, 3),
            {'x_scale': np.array(.25, np.float32), 'x_zp': np.array(9, np.uint8),
             'w': np.array([10, -10], np.int8).reshape(2, 1, 1, 1),
             'w_scale': np.array([.25, .5], np.float32), 'w_zp': np.array([0, 0], np.int8),
             'y_scale': np.array(.125, np.float32), 'y_zp': np.array(10, np.uint8),
             'bias': np.array([5, -5], np.int32)}, [T.UINT8], [[1, 2, 5, 5]], group=2, pads=[1, 1, 1, 1])

    def test_qgemm_transpose_alpha_and_bias(self):
        self.native('QGemm', np.arange(8, dtype=np.uint8).reshape(4, 2),
            {'a_scale': np.array(.25, np.float32), 'a_zp': np.array(3, np.uint8),
             'b': np.arange(-6, 6, dtype=np.int8).reshape(3, 4), 'b_scale': np.array(.5, np.float32),
             'b_zp': np.array(0, np.int8), 'c': np.array([3, -2, 5], np.int32),
             'y_scale': np.array(.125, np.float32), 'y_zp': np.array(128, np.uint8)},
            [T.UINT8], [[2, 3]], domain='com.microsoft', alpha=.5, transA=1, transB=1)

    def test_dequantize_int32_with_scalar_scale(self):
        self.native('DequantizeLinear', np.array([3, -4], np.int32),
                    {'scale': np.array(.25, np.float32), 'zp': np.array(0, np.int32)}, [T.FLOAT], [[2]])


if __name__ == '__main__':
    unittest.main()
