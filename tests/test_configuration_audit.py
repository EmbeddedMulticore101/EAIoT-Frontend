"""Cartesian configuration checks and regressions for the framework audit."""
from __future__ import annotations

import contextlib
import copy
from dataclasses import replace
import io
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto as T
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import main
import test_framework as baseline
from converters import export_to_onnx, replace_lstm_with_linear
from pruning import (PruningConfig, apply_pruning, apply_pruning_target, finalize_pruning,
                     pruning_sparsity, validate_pruning_config)
from quantization.quantizer import GenericCalibrationDataReader, quantize_model
from quantization.calib_quantizer import (add_calibrated_quantization, replace_layers_with_quantized,
    calc_scale_zero_point, QuantConv2d, QuantLinear)
from trainers import train_model, evaluate_classification, evaluate_regression
from trainers.checkpoints import load_model_state, load_checkpoint


ROOT = Path(__file__).resolve().parents[1]
COUNTS = {}


def record(name, count):
    COUNTS[name] = count
    output = ROOT/'build/audit/configuration_counts.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(COUNTS, indent=2) + '\n')


def small_model(bias=True):
    return nn.Sequential(nn.Conv2d(1, 4, 1, bias=bias), nn.ReLU(), nn.Flatten(),
                         nn.Linear(16, 4, bias=bias), nn.Tanh(), nn.Linear(4, 2, bias=bias))


class ConfigurationTests(unittest.TestCase):
    def test_cli_choice_cartesian_product(self):
        defaults = vars(baseline.cli_args('--model-file', 'models/lstm.py', '--dataset-file', 'datasets/sine.py'))
        count = rejected = 0
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)/'source.onnx'
            source.touch()
            choices = itertools.product(('none', 'during', 'after'),
                ('l1_unstructured', 'random_unstructured', 'ln_structured', 'random_structured'),
                ('linear', 'conv', 'both'), ('local', 'global'), (False, True), (False, True),
                ('none', 'static', 'dynamic'), ('qint8', 'quint8'), ('qint8', 'quint8'),
                (False, True), (False, True), (False, True), (False, True),
                (False, True), (False, True), ('cifar_cnn', 'lstm', 'tinyllama'))
            for mode, method, layers, scope, bias, finalize, quant, act, weight, train, helper_c, skip, onnx_only, classification, export_c, model_name in choices:
                args = type('Args', (), dict(defaults, prune=mode, prune_method=method, prune_layers=layers,
                    prune_scope=scope, prune_bias=bias, prune_finalize=finalize, prune_amount=.3,
                    quantize=quant, act_type=act, weight_type=weight, train=train, quant_c=helper_c,
                    skip_eval=skip, classification=classification, model_file=f'models/{model_name}.py',
                    dataset_file={'cifar_cnn': 'datasets/cifar10.py', 'lstm': 'datasets/sine.py',
                                  'tinyllama': 'datasets/tinyshakespeare_tinyllama.py'}[model_name],
                    onnx_path=str(source) if onnx_only else None, export_c=export_c))()
                structured = method in ('ln_structured', 'random_structured')
                incompatible = ((mode == 'during' and not train) or
                    (structured and (scope == 'global' or bias)) or (onnx_only and mode != 'none') or
                    (quant == 'static' and act == 'qint8' and weight == 'quint8') or
                    (onnx_only and quant == 'none' and not export_c))
                try:
                    main._validate_args(args)
                except ValueError:
                    rejected += 1
                    self.assertTrue(incompatible, vars(args))
                else:
                    self.assertFalse(incompatible, vars(args))
                count += 1
        record('cli_choice_combinations', count)
        record('incompatible_cli_combinations_rejected', rejected)

    def test_pruning_cartesian_masks_finalization_and_reload(self):
        count = rejected = 0
        choices = itertools.product(('l1_unstructured', 'random_unstructured', 'ln_structured', 'random_structured'),
            ('local', 'global'), ('linear', 'conv', 'both'), (False, True), (False, True),
            (0., .3, 1.), (False, True), (False, True))
        x = torch.randn(3, 1, 2, 2)
        with contextlib.redirect_stdout(io.StringIO()):
            for method, scope, layers, bias, finalize, amount, exclude, has_bias in choices:
                config = PruningConfig(mode='after', amount=amount, method=method, scope=scope,
                    layers=layers, prune_bias=bias, finalize=finalize, exclude=('0', '3', '5') if exclude else ())
                model = small_model(has_bias)
                unchanged = copy.deepcopy(model.state_dict())
                incompatible = method in ('ln_structured', 'random_structured') and (scope == 'global' or bias)
                try:
                    apply_pruning(model, config)
                except ValueError:
                    self.assertTrue(incompatible)
                    rejected += 1
                    for key, value in model.state_dict().items():
                        torch.testing.assert_close(value, unchanged[key])
                    count += 1
                    continue
                self.assertFalse(incompatible)
                expected = model(x).detach()
                if finalize:
                    finalize_pruning(model, config)
                restored = small_model(has_bias)
                load_model_state(restored, model.state_dict())
                torch.testing.assert_close(restored(x), expected)
                self.assertEqual(pruning_sparsity(restored, config), pruning_sparsity(model, config))
                if amount == 1. and not exclude:
                    zeros, total, _ = pruning_sparsity(model, config)
                    self.assertEqual(zeros, total)
                if finalize:
                    self.assertFalse(any(key.endswith('_mask') for key in model.state_dict()))
                count += 1
        record('pruning_execution_combinations', count)
        record('incompatible_pruning_combinations_rejected', rejected)

    def test_pruning_root_and_invalid_values(self):
        for method in ('l1_unstructured', 'random_unstructured', 'ln_structured', 'random_structured'):
            root = nn.Linear(10, 10)
            config = PruningConfig(mode='after', amount=1., method=method)
            apply_pruning(root, config)
            apply_pruning(root, config)
            finalize_pruning(root, config)
            self.assertEqual(pruning_sparsity(root, config), (100, 100, 1.))
        for config in (PruningConfig(amount=float('nan')), PruningConfig(amount=float('inf')),
                       PruningConfig(amount=-.1), PruningConfig(amount=1.01),
                       PruningConfig(scope='typo'), PruningConfig(method='typo'), PruningConfig(layers='typo')):
            with self.assertRaises(ValueError): validate_pruning_config(config)
        model = small_model()
        before = copy.deepcopy(model.state_dict())
        with self.assertRaises(ValueError):
            apply_pruning(model, PruningConfig(mode='after', amount=.3, method='ln_structured', structured_dim=2))
        for key, value in model.state_dict().items(): torch.testing.assert_close(value, before[key])

    def test_numeric_boundaries_rejected_before_loading(self):
        options = {'learning_rate': (-1., float('nan'), float('inf')),
                   'batch_size': (0, -1), 'test_batch_size': (0, -1), 'seq_len': (0, -1),
                   'seed': (-1, 2**32), 'act_type': ('typo',), 'weight_type': ('typo',)}
        for key, values in options.items():
            for value in values:
                args = baseline.cli_args('--model-file', 'models/lstm.py', '--dataset-file', 'datasets/sine.py')
                setattr(args, key, value)
                with self.subTest(key=key, value=value), self.assertRaises(ValueError): main._validate_args(args)

    def test_nonfinalized_model_load_resume_and_export(self):
        with tempfile.TemporaryDirectory() as directory:
            model = nn.Sequential(nn.Linear(2, 1))
            config = PruningConfig(mode='after', amount=.5, prune_bias=True)
            apply_pruning(model, config)
            path = Path(directory)/'masked.pt'
            torch.save(model.state_dict(), path)
            restored = nn.Sequential(nn.Linear(2, 1))
            load_checkpoint(restored, str(path))
            torch.testing.assert_close(model(torch.ones(1, 2)), restored(torch.ones(1, 2)))
            optimizer = torch.optim.SGD(restored.parameters(), lr=.1)
            train_model(restored, [(torch.ones(2, 2), torch.zeros(2, 1))], nn.MSELoss(), optimizer,
                        device='cpu', log_interval=0)
            self.assertEqual(int((restored[0].weight == 0).sum()), 1)
            export_to_onnx(restored, torch.ones(1, 2), str(Path(directory)/'nested/model.onnx'))
            self.assertTrue((Path(directory)/'nested/model.onnx').exists())

    def test_stage_resume_and_skip_eval_without_mutating_args(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory)/'initial.pt'
            trained = nn.Linear(2, 1)
            with torch.no_grad(): trained.weight.fill_(2); trained.bias.zero_()
            torch.save(trained.state_dict(), checkpoint)
            args = baseline.cli_args('--model-file', 'model.py', '--dataset-file', 'data.py', '--train', 'true',
                '--weights-path', str(checkpoint), '--learning-rate', '0', '--classification', 'false',
                '--skip-eval', '--output-dir', directory)
            before = copy.deepcopy(vars(args))
            loader = [(torch.ones(2, 2), torch.zeros(2, 1))]
            model = nn.Linear(2, 1)
            with patch.object(main, '_load_dataloaders', return_value=(loader, loader, None, 'test')), \
                 patch.object(main, '_load_model_and_dummy_input', return_value=(model, torch.ones(1, 2), 'model')), \
                 patch.object(main, 'evaluate_regression', side_effect=AssertionError('evaluation was requested')):
                output = main.run_training(args)
            self.assertEqual(vars(args), before)
            loaded = torch.load(output, weights_only=True)
            torch.testing.assert_close(loaded['weight'], trained.weight)
            with patch.object(main, '_quantize_onnx_if_requested', return_value='quant.onnx'):
                main.run_quantization('source.onnx', 'dynamic', None, args)
            self.assertEqual(vars(args), before)

    def test_target_shapes_do_not_broadcast(self):
        logits = torch.tensor([[3., 0.], [0., 3.]])
        labels = torch.tensor([[0], [0]])
        self.assertEqual(evaluate_classification(nn.Identity(), [(logits, labels)], 'cpu'), .5)
        model = nn.Linear(1, 1, bias=False)
        with torch.no_grad(): model.weight.fill_(2.)
        loader = [(torch.tensor([[1.], [2.]]), torch.tensor([2., 4.]))]
        train_model(model, loader, nn.MSELoss(), torch.optim.SGD(model.parameters(), .1), device='cpu', log_interval=0)
        self.assertEqual(model.weight.item(), 2.)
        self.assertEqual(evaluate_regression(model, loader, 'cpu'), 0.)
        with self.assertRaises(ValueError): evaluate_regression(nn.Identity(), [(torch.zeros(2, 2), torch.zeros(2))], 'cpu')
        with self.assertRaises(ValueError): evaluate_classification(nn.Identity(), [], 'cpu')
        with self.assertRaises(ValueError): train_model(model, [], nn.MSELoss(), torch.optim.SGD(model.parameters(), .1))

    def test_optimizer_tracks_parameters_replaced_by_device_conversion(self):
        previous = torch.__future__.get_overwrite_module_params_on_conversion()
        try:
            torch.__future__.set_overwrite_module_params_on_conversion(True)
            model = nn.Linear(1, 1, bias=False)
            with torch.no_grad(): model.weight.fill_(2.)
            optimizer = torch.optim.SGD(model.parameters(), .1, momentum=.9)
            train_model(model, [(torch.ones(1, 1), torch.zeros(1, 1))], nn.MSELoss(), optimizer,
                        device='cpu', log_interval=0)
            self.assertLess(model.weight.item(), 2.)
            self.assertIs(optimizer.param_groups[0]['params'][0], model.weight)
            train_model(model, [(torch.ones(1, 1), torch.zeros(1, 1))], nn.MSELoss(), optimizer,
                        device='cpu', log_interval=0)
            self.assertIs(optimizer.param_groups[0]['params'][0], model.weight)
        finally:
            torch.__future__.set_overwrite_module_params_on_conversion(previous)

    def test_calibration_dictionary_repacking_rewind_and_name(self):
        values = np.arange(24, dtype=np.float64).reshape(8, 3)
        source = [{'features': values[:3]}, {'features': values[3:]}]
        reader = GenericCalibrationDataReader(source, 'features', max_samples=4,
                    input_specs={'features': (np.float32, (2, 3))})
        batches = [reader.get_next()['features'] for _ in range(4)]
        np.testing.assert_array_equal(np.concatenate(batches), values.astype(np.float32))
        self.assertIsNone(reader.get_next())
        reader.rewind()
        np.testing.assert_array_equal(reader.get_next()['features'], batches[0])
        with self.assertRaises(ValueError):
            GenericCalibrationDataReader(source, 'features', max_samples=0)
        reader = GenericCalibrationDataReader([(torch.ones(2, 4), None)], 'x', input_specs={'x': (np.float32, (1, 3))})
        with self.assertRaises(ValueError): reader.get_next()

    def test_lazy_calibration_and_dataset_sequence_override(self):
        args = baseline.cli_args('--model-file', 'models/tinyllama.py', '--dataset-file', 'data.py', '--dataset-arg', 'seq_len=1')
        model, dummy, _ = main._load_model_and_dummy_input(args)
        self.assertEqual(tuple(dummy.shape), (1, 1))
        self.assertEqual(tuple(model.blocks[0].attn.causal_mask.shape), (1, 1))
        module = type('Data', (), {'get_dataloaders': staticmethod(lambda **kwargs: ([], [])),
            'get_calibration_loader': staticmethod(lambda **kwargs: (_ for _ in ()).throw(AssertionError('eager calibration')))})()
        with patch.object(main, '_load_module_from_file', return_value=module):
            self.assertIsNone(main._load_dataloaders(args)[2])

    def test_input_bytes_repack_and_check_shape(self):
        data = torch.arange(8, dtype=torch.float32).reshape(4, 2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'input.bin'
            main.save_one_test_sample_to_bin(DataLoader(TensorDataset(data), batch_size=1), str(path),
                                             dtype='int64', expected_shape=(2, 2))
            np.testing.assert_array_equal(np.fromfile(path, np.int64), np.arange(4))
            with self.assertRaises(ValueError): main.save_one_test_sample_to_bin([], str(path))
            with self.assertRaises(ValueError): main.save_one_test_sample_to_bin([(data,)], str(path), expected_shape=(1, 3))
            _, shape, _ = main.save_one_test_sample_to_bin(
                [{'target': torch.tensor([99]), 'features': torch.tensor([3.])}], str(path),
                expected_shape=(), input_name='features')
            self.assertEqual(shape, ())
            np.testing.assert_array_equal(np.fromfile(path, np.float32), [3.])

    def test_sine_batch_options_and_representative_calibration(self):
        from datasets.sine import get_dataloaders, get_calibration_loader
        train, test = get_dataloaders(total_length=1000, train_batch_size=7, test_batch_size=11)
        self.assertEqual((train.batch_size, test.batch_size), (7, 11))
        calibration = get_calibration_loader(total_length=10000, num_samples=100, noise_std=0)
        observations = torch.cat([batch[0].reshape(-1) for batch in calibration])
        self.assertGreater(observations.max().item(), .99)
        self.assertLess(observations.min().item(), -.99)

    def test_lstm_constructor_choice_combinations_and_unbatched(self):
        count = 0
        for batch_first, bias, bidirectional, layers, projection, dtype, unbatched in itertools.product(
                (False, True), (False, True), (False, True), (1, 2), (0, 2),
                (torch.float32, torch.float64), (False, True)):
            native = nn.LSTM(2, 6, batch_first=batch_first, bias=bias,
                            bidirectional=bidirectional, num_layers=layers, proj_size=projection).to(dtype).eval()
            converted = replace_lstm_with_linear(copy.deepcopy(native))
            shape = (3, 2) if unbatched else ((2, 3, 2) if batch_first else (3, 2, 2))
            inputs = torch.randn(shape, dtype=dtype)
            expected, state = native(inputs)
            actual, converted_state = converted(inputs)
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(converted_state[0], state[0], atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(converted_state[1], state[1], atol=1e-6, rtol=1e-5)
            count += 1
        record('lstm_constructor_combinations', count)

    def test_lstm_recurrent_masks_survive_linear_replacement(self):
        from torch.nn.utils import prune
        module = nn.LSTM(2, 6, bidirectional=True, num_layers=2).eval()
        prune.l1_unstructured(module, 'weight_hh_l0', .3)
        prune.l1_unstructured(module, 'weight_ih_l1_reverse', .3)
        inputs = torch.randn(3, 2, 2)
        with torch.no_grad(): expected = module(inputs)
        replacement = replace_lstm_with_linear(module)
        actual = replacement(inputs)
        torch.testing.assert_close(actual[0], expected[0], atol=1e-6, rtol=1e-5)
        self.assertTrue(replacement.cells[0].linear_hh.weight.requires_grad)

    def test_calibration_does_not_change_training_rng(self):
        import random
        args = baseline.cli_args('--model-file', 'models/lstm.py', '--dataset-file', 'data.py')
        def calibration(**kwargs):
            random.random(); np.random.rand(); torch.rand(10)
            return []
        module = type('Data', (), {'get_dataloaders': staticmethod(lambda **kwargs: ([], [])),
                                   'get_calibration_loader': staticmethod(calibration)})()
        main._seed_everything(args)
        expected = (random.random(), np.random.rand(), torch.rand(10))
        main._seed_everything(args)
        with patch.object(main, '_load_module_from_file', return_value=module):
            main._load_dataloaders(args, need_calibration=True)
        self.assertEqual(random.random(), expected[0])
        self.assertEqual(np.random.rand(), expected[1])
        torch.testing.assert_close(torch.rand(10), expected[2])

    def test_pruning_seed_is_independent_and_preserves_rng(self):
        for method in ('random_unstructured', 'random_structured'):
            first, second = small_model(), small_model()
            second.load_state_dict(first.state_dict())
            config = PruningConfig(mode='after', amount=.3, method=method)
            torch.manual_seed(5)
            state = torch.get_rng_state().clone()
            apply_pruning(first, config, seed=10)
            torch.testing.assert_close(torch.get_rng_state(), state)
            torch.rand(100)
            apply_pruning(second, config, seed=10)
            for name, mask in first.named_buffers():
                if name.endswith('_mask'):
                    torch.testing.assert_close(mask, dict(second.named_buffers())[name])

    def test_plain_and_masked_checkpoint_transitions(self):
        plain = small_model()
        plain_state = copy.deepcopy(plain.state_dict())
        model = small_model()
        apply_pruning(model, PruningConfig(mode='after', amount=.3))
        masked_state = copy.deepcopy(model.state_dict())
        load_model_state(model, plain_state)
        self.assertFalse(any(key.endswith('_mask') for key in model.state_dict()))
        load_model_state(model, masked_state)
        self.assertTrue(any(key.endswith('_mask') for key in model.state_dict()))

    def test_minimal_stage_namespace_boolean_and_false_checkpoint(self):
        from argparse import Namespace
        from models.lstm import get_model
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)/'lstm.pt'
            torch.save(get_model().state_dict(), source)
            options = Namespace(model_file='models/lstm.py', output_dir=directory,
                                train='false', device='cuda', skip_eval='true')
            before = copy.deepcopy(vars(options))
            with patch.object(main, '_load_dataloaders', side_effect=AssertionError('unexpected dataset access')):
                self.assertEqual(main.run_training(options), str(source))
                main.run_pruning(str(source), 'models/lstm.py', None,
                    Namespace(output_dir=directory, prune_amount=.3))
                main.run_export_onnx(str(source), 'models/lstm.py', None, Namespace(output_dir=directory))
            self.assertEqual(vars(options), before)
            for sentinel in ('false', 'no', '0', 'none', False, None):
                self.assertFalse(main._checkpoint_requested(Namespace(train=True, weights_path=sentinel)))

    def test_quantization_input_name_batch_and_atomic_failure(self):
        import onnxruntime as ort
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory)/'source.onnx', Path(directory)/'quantized.onnx'
            export_to_onnx(nn.Linear(3, 2), torch.ones(1, 3), str(source))
            model = onnx.load(source)
            model.graph.input[0].name = 'features'
            for node in model.graph.node:
                for index, name in enumerate(node.input):
                    if name == 'input': node.input[index] = 'features'
            onnx.save(model, source)
            loader = [(torch.randn(4, 3, dtype=torch.float64), None)]
            quantize_model(str(source), str(output), loader, max_calibration_batches=4)
            session = ort.InferenceSession(str(output), providers=['CPUExecutionProvider'])
            self.assertTrue(np.isfinite(session.run(None, {'features': np.ones((1, 3), np.float32)})[0]).all())
            good = output.read_bytes()
            with self.assertRaises(ValueError): quantize_model(str(source), str(output), [], max_calibration_batches=0)
            self.assertEqual(output.read_bytes(), good)
            with self.assertRaises(Exception): quantize_model(str(source), str(output), [])
            self.assertEqual(output.read_bytes(), good)
            with self.assertRaises(ValueError): quantize_model(str(output), str(Path(directory)/'again.onnx'))
            with self.assertRaises(ValueError): quantize_model(str(source), str(source))

    def test_export_failure_preserves_file_and_training_mode(self):
        class Unsupported(nn.Module):
            def forward(self, x): return torch.linalg.eigvals(x)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'model.onnx'
            path.write_bytes(b'original')
            model = Unsupported().train()
            with self.assertRaises(Exception): export_to_onnx(model, torch.eye(2), str(path))
            self.assertEqual(path.read_bytes(), b'original')
            self.assertTrue(model.training)

    def test_soft_labels_and_custom_ignore_index(self):
        logits = torch.tensor([[3., 0.], [0., 3.]])
        soft = torch.tensor([[.9, .1], [.2, .8]])
        self.assertEqual(evaluate_classification(nn.Identity(), [(logits, soft)], 'cpu'), 1.)
        model = nn.Linear(2, 2)
        train_model(model, [(logits, soft)], nn.CrossEntropyLoss(), torch.optim.SGD(model.parameters(), .01),
                    device='cpu', log_interval=0)
        train_model(model, [(logits, torch.tensor([1, -1]))], nn.CrossEntropyLoss(ignore_index=-1),
                    torch.optim.SGD(model.parameters(), .01), device='cpu', log_interval=0)

    def test_language_model_comparison_counts_predictions_per_token(self):
        import test as comparator
        from types import SimpleNamespace
        class Session:
            def get_inputs(self):
                return [SimpleNamespace(name='input', type='tensor(int64)', shape=[1, 2])]
            def run(self, *_):
                return [np.array([[[5., 0.], [0., 5.], [0., 0.]]], np.float32)]
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory)/'model.onnx'
            model.write_bytes(b'model')
            args = SimpleNamespace(fp32_model=str(model), quantized_model=str(model), task='auto',
                num_samples=1, show_samples=0, max_output_values=10, atol=1e-5, rtol=1e-4,
                output_json=None, seq_len=2, dataset_arg=[])
            data = [(torch.tensor([[0, 1]]), torch.tensor([[0, 1]]))]
            with patch.object(comparator, '_session', return_value=Session()), \
                 patch.object(comparator, '_load_test_loader', return_value=data):
                result = comparator.compare_models(args)
            self.assertEqual(result['summary']['task'], 'classification')
            self.assertEqual(result['summary']['classification_predictions'], 2)
            self.assertEqual(result['summary']['fp32_accuracy'], 1.)

    def test_verification_cannot_accept_infinite_or_nan_tolerances(self):
        from validate_c import compare
        for value in (float('inf'), float('nan'), -1.):
            with self.assertRaises(ValueError): compare(np.array([1.]), np.array([2.]), value, 1e-4)

    def test_invalid_evaluation_does_not_overwrite_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)/'source.pt'
            previous = Path(directory)/'source_pruned.pt'
            torch.save(nn.Linear(2, 1).state_dict(), source)
            previous.write_bytes(b'previous valid artifact')
            args = baseline.cli_args('--model-file', 'model.py', '--dataset-file', 'data.py', '--train', 'false',
                '--weights-path', str(source), '--classification', 'false', '--prune', 'after',
                '--prune-amount', '.5', '--output-dir', directory)
            loader = [(torch.ones(2, 2), torch.ones(2, 2))]
            with patch.object(main, '_load_dataloaders', return_value=(loader, loader, None, 'fixture')), \
                 patch.object(main, '_load_model_and_dummy_input', return_value=(nn.Linear(2, 1), torch.ones(1, 2), 'model')):
                with self.assertRaises(ValueError): main.run_pipeline(args)
            self.assertEqual(previous.read_bytes(), b'previous valid artifact')

    def test_checkpoint_atomic_failure_and_nonfinite_parameters(self):
        from trainers.checkpoints import save_checkpoint
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'model.pt'
            path.write_bytes(b'previous')
            model = nn.Linear(2, 1)
            with patch('trainers.checkpoints.torch.save', side_effect=OSError('disk failure')):
                with self.assertRaises(OSError): save_checkpoint(model, str(path))
            self.assertEqual(path.read_bytes(), b'previous')
            with torch.no_grad(): model.weight.fill_(float('nan'))
            with self.assertRaises(ValueError): save_checkpoint(model, str(path))
            self.assertEqual(path.read_bytes(), b'previous')

    def test_native_validator_handles_exported_batch_size(self):
        from types import SimpleNamespace
        from validate_c import validate
        from converters import convert_to_c
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source, code = folder/'model.onnx', folder/'model.c'
            export_to_onnx(nn.Linear(2, 3), torch.ones(3, 2), str(source))
            convert_to_c(str(source), str(code), str(ROOT/'onnx2c/build/onnx2c'))
            data_file = folder/'data.py'
            data_file.write_text('import torch\nfrom torch.utils.data import DataLoader, TensorDataset\n'
                'def get_dataloaders(**kwargs):\n'
                '    ds=TensorDataset(torch.arange(12,dtype=torch.float32).reshape(6,2),torch.arange(6)%3)\n'
                '    loader=DataLoader(ds,batch_size=2)\n    return loader,loader\n')
            args = SimpleNamespace(onnx_model=str(source), c_source=str(code), dataset_file=str(data_file),
                data_path=str(folder), dataset_arg=[], seq_len=1, seed=0, num_samples=2, atol=2e-5, rtol=1e-4,
                output_dir=None, cc='gcc', model_file=None, weights_path=None)
            self.assertTrue(validate(args)['passed'])

    def test_mismatched_c_entry_is_rejected_before_execution(self):
        from converters import convert_to_c
        from validate_c import compile_runner
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            model = nn.Linear(2, 2)
            export_to_onnx(model, torch.ones(1, 2), str(folder/'batch1.onnx'))
            export_to_onnx(model, torch.ones(3, 2), str(folder/'batch3.onnx'))
            convert_to_c(str(folder/'batch3.onnx'), str(folder/'model.c'), str(ROOT/'onnx2c/build/onnx2c'))
            with self.assertRaisesRegex(ValueError, 'shape'):
                compile_runner(folder/'batch1.onnx', folder/'model.c', folder)

    def test_empty_converter_success_does_not_replace_c_source(self):
        from converters import convert_to_c
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'model.c'
            path.write_text('previous')
            with self.assertRaisesRegex(RuntimeError, 'entry function'):
                convert_to_c('model.onnx', str(path), '/bin/true')
            self.assertEqual(path.read_text(), 'previous')

    def test_experiment_entry_point_has_no_import_side_effects(self):
        import importlib
        with patch('subprocess.Popen', side_effect=AssertionError('unexpected process')):
            importlib.import_module('run_experiments')

    def test_resumed_sparsity_target_does_not_prune_twice(self):
        count = 0
        for method, finalized, target in itertools.product(
                ('l1_unstructured', 'random_unstructured', 'ln_structured', 'random_structured'),
                (False, True), (.3, .6)):
            with self.subTest(method=method, finalized=finalized, target=target):
                model = nn.Sequential(nn.Linear(10, 10))
                config = PruningConfig(mode='during', amount=target, method=method)
                apply_pruning(model, replace(config, amount=.3))
                if finalized: finalize_pruning(model, config)
                args = baseline.cli_args('--epochs', '3')
                targets = main._prepare_during_pruning(model, args, config)
                loader = [(torch.randn(4, 10), torch.randn(4, 10))]
                train_model(model, loader, nn.MSELoss(), torch.optim.Adam(model.parameters()),
                    epochs=3, device='cpu', log_interval=0,
                    epoch_end_callback=lambda current, epoch: apply_pruning_target(current,
                        replace(config, amount=targets[epoch]), seed=epoch))
                self.assertAlmostEqual(pruning_sparsity(model, config)[2], target, places=6)
                count += 1
        record('resumed_sparsity_schedule_combinations', count)

    def test_structured_dimension_boundaries(self):
        count = 0
        for method, layers, dim in itertools.product(('ln_structured', 'random_structured'),
                                                     ('conv', 'linear', 'both'), range(-5, 5)):
            model = small_model()
            config = PruningConfig(mode='after', method=method, layers=layers, amount=.3, structured_dim=dim)
            rank = 4 if layers == 'conv' else 2
            if not -rank <= dim < rank:
                with self.assertRaises(ValueError): apply_pruning(model, config)
            else:
                apply_pruning(model, config)
                state = model.state_dict()
                restored = small_model()
                load_model_state(restored, state)
                inputs = torch.randn(2, 1, 2, 2)
                torch.testing.assert_close(model(inputs), restored(inputs))
            count += 1
        record('structured_dimension_boundary_combinations', count)

    def test_local_targets_account_for_different_existing_masks(self):
        model = nn.Sequential(nn.Linear(10, 10), nn.Linear(10, 10))
        apply_pruning(model[0], PruningConfig(mode='after', amount=.1))
        apply_pruning(model[1], PruningConfig(mode='after', amount=.5))
        apply_pruning_target(model, PruningConfig(mode='after', amount=.3))
        self.assertEqual(int((model[0].weight_mask == 0).sum()), 30)
        self.assertEqual(int((model[1].weight_mask == 0).sum()), 50)


class CalibratedQuantizationTests(unittest.TestCase):
    def test_calibrated_quantization_cartesian_and_checkpoint(self):
        count = 0
        choices = itertools.product((2, 4, 8, 16), (1, 4, 8, 16), (False, True),
                                    (False, True), (False, True), (False, True), (torch.float32, torch.float64))
        inputs = torch.randn(2, 1, 2, 2)
        for wb, ab, per_channel, first, last, exclude_middle, dtype in choices:
            model = small_model().to(dtype)
            source = copy.deepcopy(model)
            excludes = ['3'] if exclude_middle else []
            data = inputs.to(dtype)
            quantized = add_calibrated_quantization(model, [(data, None)], weight_bits=wb, activation_bits=ab,
                per_channel_weights=per_channel, quantize_first_layer=first, quantize_last_layer=last,
                exclude_layers=excludes)
            self.assertEqual(isinstance(quantized[0], QuantConv2d), first)
            self.assertEqual(isinstance(quantized[3], QuantLinear), not exclude_middle)
            self.assertEqual(isinstance(quantized[5], QuantLinear), last)
            actual = quantized(data)
            self.assertTrue(torch.isfinite(actual).all())
            full_excludes = excludes + ([] if first else ['0']) + ([] if last else ['5'])
            restored = replace_layers_with_quantized(source, full_excludes, weight_bits=wb, activation_bits=ab,
                                                     per_channel_weights=per_channel)
            restored.load_state_dict(quantized.state_dict())
            torch.testing.assert_close(restored(data), actual)
            count += 1
        record('calibrated_quantization_combinations', count)

    def test_nested_exclusion_and_positive_only_ranges(self):
        model = nn.Sequential(nn.Sequential(nn.Linear(3, 3), nn.Linear(3, 3)), nn.Linear(3, 2))
        result = add_calibrated_quantization(model, [(torch.ones(2, 3), None)],
                        quantize_first_layer=False, quantize_last_layer=False, exclude_layers=['0.1'])
        self.assertFalse(any(isinstance(layer, QuantLinear) for layer in result.modules()))
        scale, zero = calc_scale_zero_point(torch.tensor(10.), torch.tensor(20.), 0, 255)
        self.assertEqual(zero.item(), 0.)
        self.assertAlmostEqual(scale.item(), 20/255, places=7)
        with self.assertRaises(ValueError):
            add_calibrated_quantization(nn.Linear(3, 2), [], quantize_first_layer=True)
        for kwargs in ({'weight_bits': 1}, {'activation_bits': 0}, {'num_calibration_batches': 0}):
            with self.assertRaises(ValueError): add_calibrated_quantization(nn.Linear(3, 2), [], **kwargs)


class NativeShapeConfigurationTests(unittest.TestCase):
    def helper(self):
        return baseline.NativeQuantizationTests('test_quantize_ties_and_saturation')

    def test_matmul_broadcast_ranks(self):
        shapes = [((4,), (4,)), ((4,), (2, 4, 3)), ((2, 3, 4), (4,)),
                  ((2, 1, 3, 4), (1, 5, 4, 2)), ((3, 4), (2, 4, 5)), ((1, 3, 4), (2, 4, 2))]
        with contextlib.redirect_stdout(io.StringIO()):
            for a_shape, b_shape in shapes:
                a = (np.arange(np.prod(a_shape)) % 7).reshape(a_shape).astype(np.float32)
                b = (np.arange(np.prod(b_shape)) % 5).reshape(b_shape).astype(np.float32)
                self.helper().native('MatMul', a, {'b': b}, [T.FLOAT], [np.matmul(a, b).shape])
        record('native_matmul_rank_combinations', len(shapes)*2)

    def test_gemm_batch_transpose_bias_combinations(self):
        count = 0
        with contextlib.redirect_stdout(io.StringIO()):
            for trans_a, trans_b, bias_shape in itertools.product((0, 1), (0, 1), ((), (1,), (3,), (1, 3), (3, 1), (3, 3))):
                a = np.arange(6, dtype=np.float32).reshape((2, 3) if trans_a else (3, 2))
                b = np.arange(6, dtype=np.float32).reshape((3, 2) if trans_b else (2, 3))
                bias = np.arange(max(1, int(np.prod(bias_shape))), dtype=np.float32).reshape(bias_shape)
                self.helper().native('Gemm', a, {'b': b, 'bias': bias}, [T.FLOAT], [[3, 3]],
                                     transA=trans_a, transB=trans_b, alpha=.5, beta=.75)
                count += 2
        record('native_gemm_transpose_bias_combinations', count)

    def test_quantization_scalar_and_vector_parameters(self):
        count = 0
        with contextlib.redirect_stdout(io.StringIO()):
            for shape, parameter_shape, signed in itertools.product(((), (1,), (2, 3)), ((), (1,)), (False, True)):
                x = np.full(shape, 1.5, np.float32)
                scale = np.full(parameter_shape, .5, np.float32)
                zp = np.zeros(parameter_shape, np.int8 if signed else np.uint8)
                self.helper().native('QuantizeLinear', x, {'scale': scale, 'zp': zp},
                                     [T.INT8 if signed else T.UINT8], [shape])
                count += 2
        record('native_quantize_parameter_combinations', count)

    def test_unused_dynamic_quantization_outputs(self):
        for selected, dtype, shape in ((0, T.UINT8, [1, 4]), (1, T.FLOAT, []), (2, T.UINT8, [])):
            outputs = ['q', 'scale', 'zero']
            graph = helper.make_graph([helper.make_node('DynamicQuantizeLinear', ['input'], outputs)],
                'unused_outputs', [helper.make_tensor_value_info('input', T.FLOAT, [1, 4])],
                [helper.make_tensor_value_info(outputs[selected], dtype, shape)])
            model = helper.make_model(graph, ir_version=10, opset_imports=[helper.make_opsetid('', 14)])
            self.helper().check_model(model, np.array([[-1, 0, 1, 2]], np.float32))

    def test_noop_cast_multiple_consumers(self):
        graph = helper.make_graph([
            helper.make_node('Mul', ['input', 'scale'], ['scaled']),
            helper.make_node('Cast', ['scaled'], ['cast'], to=T.FLOAT),
            helper.make_node('Add', ['cast', 'cast'], ['output'])], 'cast_twice',
            [helper.make_tensor_value_info('input', T.FLOAT, [1, 3])],
            [helper.make_tensor_value_info('output', T.FLOAT, [1, 3])],
            [numpy_helper.from_array(np.array(.5, np.float32), 'scale')])
        self.helper().check_model(helper.make_model(graph, ir_version=10, opset_imports=[helper.make_opsetid('', 14)]),
                                  np.array([[1., 2., 3.]], np.float32))


if __name__ == '__main__':
    unittest.main()
