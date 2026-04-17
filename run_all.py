#!/usr/bin/env python3
"""Run all CIFAR-100 experiments sequentially or in parallel."""

import argparse
import subprocess
import sys
import os
from itertools import product


# Experiment configuration
EPOCHS = 100
BATCH_SIZE = 128

# Define all experiments
EXPERIMENTS = [
    # 1. Baseline Models (3 experiments)
    {"model": "mlp", "lr": 0.001, "optimizer": "sgd", "name": "mlp_baseline"},
    {"model": "cnn", "lr": 0.001, "optimizer": "sgd", "name": "cnn_baseline"},
    {"model": "lstm", "lr": 0.001, "optimizer": "sgd", "rnn_mode": "row", "name": "lstm_baseline"},

    # 2. Learning Rate Ablation (6 more experiments, excluding baseline)
    {"model": "mlp", "lr": 0.0001, "optimizer": "sgd", "name": "mlp_sgd_lr0001"},
    {"model": "mlp", "lr": 0.01, "optimizer": "sgd", "name": "mlp_sgd_lr01"},
    {"model": "cnn", "lr": 0.0001, "optimizer": "sgd", "name": "cnn_sgd_lr0001"},
    {"model": "cnn", "lr": 0.01, "optimizer": "sgd", "name": "cnn_sgd_lr01"},
    {"model": "lstm", "lr": 0.0001, "optimizer": "sgd", "rnn_mode": "row", "name": "lstm_sgd_lr0001"},
    {"model": "lstm", "lr": 0.01, "optimizer": "sgd", "rnn_mode": "row", "name": "lstm_sgd_lr01"},

    # 3. Optimizer Comparison (3 experiments)
    {"model": "mlp", "lr": 0.001, "optimizer": "adam", "name": "mlp_adam"},
    {"model": "cnn", "lr": 0.001, "optimizer": "adam", "name": "cnn_adam"},
    {"model": "lstm", "lr": 0.001, "optimizer": "adam", "rnn_mode": "row", "name": "lstm_adam"},

    # 4. RNN Variants (3 experiments)
    {"model": "lstm", "lr": 0.001, "optimizer": "sgd", "rnn_mode": "col", "name": "lstm_col"},
    {"model": "gru", "lr": 0.001, "optimizer": "sgd", "rnn_mode": "row", "name": "gru_row"},
    {"model": "rnn", "lr": 0.001, "optimizer": "sgd", "rnn_mode": "row", "name": "rnn_row"},
]


def run_experiment(exp, epochs, batch_size, verbose=True):
    """Run a single experiment."""
    cmd = [
        "python", "main.py",
        "--model", exp["model"],
        "--lr", str(exp["lr"]),
        "--optimizer", exp["optimizer"],
        "--batch-size", str(batch_size),
        "--epochs", str(epochs),
        "--name", exp["name"]
    ]

    if "rnn_mode" in exp:
        cmd.extend(["--rnn-mode", exp["rnn_mode"]])

    if verbose:
        print(f"\n{'='*60}")
        print(f"Running: {exp['name']}")
        print(f"  Model: {exp['model']}, LR: {exp['lr']}, Optimizer: {exp['optimizer']}")
        if "rnn_mode" in exp:
            print(f"  RNN Mode: {exp['rnn_mode']}")
        print(f"{'='*60}")

    result = subprocess.run(cmd, check=False)

    if result.returncode != 0:
        print(f"✗ Failed: {exp['name']}")
        return False
    else:
        print(f"✓ Completed: {exp['name']}")
        return True


def run_all_experiments(experiments, epochs, batch_size, skip_existing=True):
    """Run all experiments sequentially."""
    total = len(experiments)
    print(f"\nTotal experiments: {total}")
    print(f"Epochs per experiment: {epochs}")
    print(f"Batch size: {batch_size}\n")

    completed = 0
    failed = 0
    skipped = 0

    for i, exp in enumerate(experiments, 1):
        # Check if already exists
        checkpoint_path = f"checkpoint/{exp['name']}.pth"
        if skip_existing and os.path.exists(checkpoint_path):
            print(f"[{i}/{total}] ⊘ Skipped (exists): {exp['name']}")
            skipped += 1
            continue

        success = run_experiment(exp, epochs, batch_size)
        if success:
            completed += 1
        else:
            failed += 1

    # Summary
    print(f"\n{'='*60}")
    print(f"Summary:")
    print(f"  Completed: {completed}/{total}")
    print(f"  Failed:    {failed}/{total}")
    print(f"  Skipped:   {skipped}/{total}")
    print(f"{'='*60}")

    return failed == 0


def main():
    parser = argparse.ArgumentParser(description='Run all CIFAR-100 experiments')
    parser.add_argument('--epochs', type=int, default=EPOCHS,
                        help=f'Number of epochs (default: {EPOCHS})')
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE,
                        help=f'Batch size (default: {BATCH_SIZE})')
    parser.add_argument('--model', type=str, choices=['mlp', 'cnn', 'lstm', 'gru', 'rnn', 'all'],
                        default='all', help='Run only specific model type')
    parser.add_argument('--optimizer', type=str, choices=['sgd', 'adam', 'all'],
                        default='all', help='Run only specific optimizer')
    parser.add_argument('--lr', type=float, action='append',
                        help='Run only specific learning rate(s)')
    parser.add_argument('--skip-existing', action='store_true', default=True,
                        help='Skip experiments that already have checkpoints')
    parser.add_argument('--no-skip-existing', action='store_false', dest='skip_existing',
                        help='Do not skip existing experiments')
    parser.add_argument('--only-visualize', action='store_true',
                        help='Only generate visualizations from existing results')

    args = parser.parse_args()

    # Filter experiments based on arguments
    filtered_experiments = []
    for exp in EXPERIMENTS:
        if args.model != 'all' and exp['model'] != args.model:
            continue
        if args.optimizer != 'all' and exp['optimizer'] != args.optimizer:
            continue
        if args.lr is not None and exp['lr'] not in args.lr:
            continue
        filtered_experiments.append(exp)

    # Only visualize
    if args.only_visualize:
        print("Generating visualizations...")
        subprocess.run([
            "python", "visualize.py", "--all", "--output", "figures"
        ])
        return 0

    # Run experiments
    success = run_all_experiments(
        filtered_experiments,
        args.epochs,
        args.batch_size,
        args.skip_existing
    )

    # Generate visualizations
    if success:
        print("\nGenerating comparison plots...")
        subprocess.run([
            "python", "visualize.py", "--all", "--output", "figures"
        ])

    return 0 if success else 1


if __name__ == '__main__':
    sys.exit(main())
