"""Run fresh training, pruning, quantization, C generation and native parity checks.

Run this script with the torch-specific conda environment. Both ordinary C and
the portable fallback for --quant-c true are compiled for each quantized graph.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
MODELS = ('cifar_cnn', 'lstm', 'tinyllama')


def configuration(model, cifar_data):
    if model == 'cifar_cnn':
        return ['--dataset-file', 'datasets/cifar10.py', '--data-path', str(cifar_data),
                '--dataset-arg', 'download=false']
    if model == 'lstm':
        return ['--dataset-file', 'datasets/sine.py', '--dataset-arg', 'total_length=12000',
                '--dataset-arg', 'num_samples=128', '--dataset-arg', 'noise_std=0.05']
    return ['--dataset-file', 'datasets/tinyshakespeare_tinyllama.py',
            '--data-path', str(ROOT / 'data'), '--dataset-arg', 'download=false']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cifar-data', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=Path('build/e2e'))
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--num-samples', type=int, default=128)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--reuse-trained', action='store_true',
                        help='Reuse existing training checkpoints; rerun all subsequent stages.')
    args = parser.parse_args()
    if min(args.epochs, args.num_samples, args.threads) < 1:
        parser.error('Epochs, samples, and threads must be positive.')
    output_root = args.output_dir.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, OMP_NUM_THREADS=str(args.threads),
                       MKL_NUM_THREADS=str(args.threads), PYTHONUNBUFFERED='1')
    records, commands, training = [], [], {}
    started = time.monotonic()

    def run(script, options, logfile):
        command = [sys.executable, script, *map(str, options)]
        logfile.parent.mkdir(parents=True, exist_ok=True)
        before = time.monotonic()
        with logfile.open('w') as stream:
            result = subprocess.run(command, cwd=ROOT, env=environment,
                                    stdout=stream, stderr=subprocess.STDOUT)
        commands.append({'command': command, 'returncode': result.returncode,
                         'log': str(logfile), 'seconds': time.monotonic() - before})
        if result.returncode:
            print(f'FAIL: {script}; see {logfile}', flush=True)
        return result.returncode == 0

    def check(model, label, source, c_source, data_args, weights=None):
        directory = c_source.with_suffix('')
        directory = directory.with_name(directory.name + '_validation')
        options = ['--onnx-model', source, '--c-source', c_source, *data_args,
                   '--seq-len', 12, '--seed', args.seed, '--num-samples', args.num_samples,
                   '--atol', '2e-5', '--rtol', '1e-4', '--output-dir', directory]
        if weights:
            options += ['--model-file', f'models/{model}.py', '--weights-path', weights]
        # Calibration-only dataset options are filtered by validate_c.py.
        logfile = directory.parent / (directory.name + '.log')
        success = run('validate_c.py', options, logfile)
        result_path = directory / 'results.json'
        record = json.loads(result_path.read_text()) if result_path.exists() else {
            'passed': False, 'log': str(logfile)}
        record['passed'] = success and record['passed']
        record.update(model=model, variant=label)
        if result_path.exists():
            record['results_file'] = str(result_path)
        records.append(record)
        error = record.get('comparisons', {}).get('c_vs_onnx', {}).get('max_abs_error')
        print(f'{model:10s} {label:25s} {"PASS" if success else "FAIL"} max_error={error}', flush=True)

    for model in args.models:
        model_dir = output_root / model
        data_args = configuration(model, args.cifar_data.resolve())
        common = [*data_args, '--batch-size', 128, '--test-batch-size', 256,
                  '--seq-len', 12, '--seed', args.seed, '--device', 'cpu']
        model_args = ['--model-file', f'models/{model}.py', *common]
        if model == 'lstm':
            model_args += ['--classification', 'false']
        weights = model_dir / f'{model}.pt'
        if not args.reuse_trained or not weights.exists():
            print(f'Training {model} from scratch ({args.epochs} epoch(s))', flush=True)
            success = run('main.py', [*model_args, '--train', 'true', '--epochs', args.epochs,
                          '--export-c', '--quant-c', 'false', '--output-dir', model_dir], model_dir / 'train.log')
            if not success:
                records.append({'model': model, 'variant': 'training', 'passed': False})
                continue
        train_log = model_dir / 'train.log'
        training[model] = {'checkpoint': str(weights), 'reused': args.reuse_trained}
        if train_log.exists():
            matches = re.findall(r'Test (accuracy|mean squared error): ([\d.]+)(%?)', train_log.read_text())
            training[model]['metrics'] = matches
        pruned_dir = model_dir / 'pruned'
        success = run('main.py', [*model_args, '--train', 'false', '--weights-path', weights,
                      '--prune', 'after', '--prune-amount', '0.3', '--export-c', '--quant-c', 'false',
                      '--output-dir', pruned_dir], pruned_dir / 'pipeline.log')
        sources = [('fp32', model_dir / model, weights)]
        if success:
            sources.append(('pruned', pruned_dir / f'{model}_pruned', pruned_dir / f'{model}_pruned.pt'))
        else:
            records.append({'model': model, 'variant': 'pruning', 'passed': False})
        for source_label, stem, checkpoint in sources:
            check(model, source_label, stem.with_suffix('.onnx'), stem.with_suffix('.c'), data_args, checkpoint)
            for mode in ('static', 'dynamic'):
                destination = stem.parent / mode
                label = f'{source_label}_{mode}'
                quant_stem = destination / (stem.name + '_quant')
                success = run('main.py', ['--onnx-path', stem.with_suffix('.onnx'), *common,
                              '--quantize', mode, '--export-c', '--quant-c', 'false',
                              '--output-dir', destination], destination / 'pipeline.log')
                if not success:
                    records.append({'model': model, 'variant': label, 'passed': False})
                    continue
                check(model, label, quant_stem.with_suffix('.onnx'), quant_stem.with_suffix('.c'), data_args)
                helper_c = destination / (quant_stem.name + '_helpers.c')
                success = run('main.py', ['--onnx-path', quant_stem.with_suffix('.onnx'),
                              '--export-c', '--quant-c', 'true', '--c-output-path', helper_c,
                              '--output-dir', destination], destination / 'helpers.log')
                if success:
                    check(model, label + '_helpers', quant_stem.with_suffix('.onnx'), helper_c, data_args)
                else:
                    records.append({'model': model, 'variant': label + '_helpers', 'passed': False})

        # Persist partial results even if a subsequent model is interrupted.
        summary = {'passed': all(record['passed'] for record in records), 'training': training,
                   'checks': records, 'commands': commands, 'seconds': time.monotonic() - started}
        (output_root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    summary = {'passed': all(record['passed'] for record in records), 'training': training,
               'checks': records, 'commands': commands, 'seconds': time.monotonic() - started}
    (output_root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    passed = sum(record['passed'] for record in records)
    print(f'{passed}/{len(records)} native C checks passed. Report: {output_root / "summary.json"}')
    return 0 if summary['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
