"""Visualization script for CIFAR-100 classification experiments.

Generates comparison plots for loss curves, accuracy curves, and model performance.
"""

import os
import argparse
import json
import glob

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


def load_history(run_dir):
    """Load training history from run directory."""
    history_path = os.path.join(run_dir, 'history.json')
    config_path = os.path.join(run_dir, 'config.json')

    if not os.path.isfile(history_path):
        return None, None

    with open(history_path, 'r') as f:
        history = json.load(f)

    config = None
    if os.path.isfile(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)

    return history, config


def load_histories(runs_dir, run_names):
    """Load multiple experiment histories."""
    histories = {}
    configs = {}

    for name in run_names:
        run_dir = os.path.join(runs_dir, name)
        if os.path.isdir(run_dir):
            history, config = load_history(run_dir)
            if history is not None:
                histories[name] = history
                configs[name] = config

    return histories, configs


def plot_loss_curves(histories, configs, save_path='figures/loss_comparison.png'):
    """Plot training and test loss curves for comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors = plt.cm.tab10(np.linspace(0, 1, len(histories)))

    for idx, (name, history) in enumerate(histories.items()):
        color = colors[idx]

        # Get label from config or name
        if configs.get(name):
            cfg = configs[name]
            label = f'{cfg.get("model", name)} lr={cfg.get("lr", "N/A")}'
        else:
            label = name

        # Train loss
        if 'train_loss' in history:
            axes[0].plot(history['train_loss'], label=label, color=color, linewidth=2)

        # Test loss
        if 'test_loss' in history:
            axes[1].plot(history['test_loss'], label=label, color=color, linewidth=2)

    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Training Loss', fontsize=12)
    axes[0].set_title('Training Loss', fontsize=14)
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Test Loss', fontsize=12)
    axes[1].set_title('Test Loss', fontsize=14)
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'Saved loss curves to: {save_path}')
    plt.close()


def plot_acc_curves(histories, configs, save_path='figures/acc_comparison.png'):
    """Plot training and test accuracy curves for comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors = plt.cm.tab10(np.linspace(0, 1, len(histories)))

    for idx, (name, history) in enumerate(histories.items()):
        color = colors[idx]

        # Get label from config or name
        if configs.get(name):
            cfg = configs[name]
            label = f'{cfg.get("model", name)} lr={cfg.get("lr", "N/A")}'
        else:
            label = name

        # Train acc
        if 'train_acc' in history:
            axes[0].plot(history['train_acc'], label=label, color=color, linewidth=2)

        # Test acc
        if 'test_acc' in history:
            axes[1].plot(history['test_acc'], label=label, color=color, linewidth=2)

    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Training Accuracy (%)', fontsize=12)
    axes[0].set_title('Training Accuracy', fontsize=14)
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Test Accuracy (%)', fontsize=12)
    axes[1].set_title('Test Accuracy', fontsize=14)
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'Saved accuracy curves to: {save_path}')
    plt.close()


def plot_model_comparison(histories, configs, save_path='figures/model_comparison.png'):
    """Plot bar chart comparing final test accuracies of different models."""
    # Group by model type
    model_accs = {}

    for name, history in histories.items():
        if not configs.get(name):
            continue

        cfg = configs[name]
        model = cfg.get('model', 'unknown')
        optimizer = cfg.get('optimizer', 'sgd')
        lr = cfg.get('lr', 0.001)

        if 'test_acc' in history and history['test_acc']:
            final_acc = max(history['test_acc'])
        else:
            continue

        label = f'{model.upper()}\n{optimizer}\nlr={lr}'
        model_accs[label] = final_acc

    if not model_accs:
        print('No data to plot')
        return

    # Sort by accuracy
    sorted_items = sorted(model_accs.items(), key=lambda x: x[1], reverse=True)
    labels, accs = zip(*sorted_items)

    fig, ax = plt.subplots(figsize=(10, 6))

    colors = ['green' if 'cnn' in label.lower() else 'orange' if 'mlp' in label.lower() else 'blue' for label in labels]
    bars = ax.bar(range(len(labels)), accs, color=colors, alpha=0.7)

    # Add value labels on bars
    for bar, acc in zip(bars, accs):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.2f}%', ha='center', va='bottom', fontsize=9)

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel('Test Accuracy (%)', fontsize=12)
    ax.set_title('Model Comparison - Final Test Accuracy', fontsize=14)
    ax.grid(True, axis='y', alpha=0.3)

    # Legend
    cnn_patch = mpatches.Patch(color='green', label='CNN')
    mlp_patch = mpatches.Patch(color='orange', label='MLP')
    rnn_patch = mpatches.Patch(color='blue', label='RNN')
    ax.legend(handles=[cnn_patch, mlp_patch, rnn_patch], fontsize=10)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'Saved model comparison to: {save_path}')
    plt.close()


def plot_lr_effect(histories, configs, model_type, save_path='figures/lr_effect.png'):
    """Plot effect of learning rate on model performance."""
    # Filter by model type
    lr_accs = {}
    lr_names = {}

    for name, history in histories.items():
        if not configs.get(name):
            continue

        cfg = configs[name]
        if cfg.get('model') != model_type:
            continue

        lr = cfg.get('lr', 0.001)

        if 'test_acc' in history and history['test_acc']:
            final_acc = max(history['test_acc'])
            best_epoch = history['test_acc'].index(final_acc)
        else:
            continue

        if lr not in lr_accs or final_acc > lr_accs[lr]:
            lr_accs[lr] = final_acc
            lr_names[lr] = name

    if not lr_accs:
        print(f'No data for model type: {model_type}')
        return

    # Sort by learning rate
    sorted_items = sorted(lr_accs.items())
    lrs, accs = zip(*sorted_items)

    fig, ax = plt.subplots(figsize=(8, 6))

    bars = ax.bar(range(len(lrs)), accs, color='steelblue', alpha=0.7)

    # Add value labels
    for bar, acc, lr in zip(bars, accs, lrs):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.2f}%', ha='center', va='bottom', fontsize=10)

    ax.set_xticks(range(len(lrs)))
    ax.set_xticklabels([f'{lr:.4f}' for lr in lrs], fontsize=11)
    ax.set_xlabel('Learning Rate', fontsize=12)
    ax.set_ylabel('Test Accuracy (%)', fontsize=12)
    ax.set_title(f'Effect of Learning Rate - {model_type.upper()}', fontsize=14)
    ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'Saved LR effect plot to: {save_path}')
    plt.close()


def plot_optimizer_effect(histories, configs, model_type, save_path='figures/optimizer_effect.png'):
    """Plot effect of optimizer on model performance."""
    # Filter by model type
    opt_accs = {}

    for name, history in histories.items():
        if not configs.get(name):
            continue

        cfg = configs[name]
        if cfg.get('model') != model_type:
            continue

        optimizer = cfg.get('optimizer', 'sgd')

        if 'test_acc' in history and history['test_acc']:
            final_acc = max(history['test_acc'])
        else:
            continue

        if optimizer not in opt_accs or final_acc > opt_accs[optimizer]:
            opt_accs[optimizer] = final_acc

    if not opt_accs:
        print(f'No data for model type: {model_type}')
        return

    opts, accs = zip(*sorted(opt_accs.items()))

    fig, ax = plt.subplots(figsize=(6, 6))

    colors = ['steelblue', 'coral']
    bars = ax.bar(range(len(opts)), accs, color=colors[:len(opts)], alpha=0.7)

    # Add value labels
    for bar, acc in zip(bars, accs):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.2f}%', ha='center', va='bottom', fontsize=11)

    ax.set_xticks(range(len(opts)))
    ax.set_xticklabels([opt.upper() for opt in opts], fontsize=12)
    ax.set_ylabel('Test Accuracy (%)', fontsize=12)
    ax.set_title(f'Effect of Optimizer - {model_type.upper()}', fontsize=14)
    ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'Saved optimizer effect plot to: {save_path}')
    plt.close()


def plot_comparison_table(histories, configs, save_path='figures/comparison_table.txt'):
    """Generate a comparison table of all experiments."""
    lines = []
    lines.append("=" * 80)
    lines.append("CIFAR-100 Classification - Experiment Results Comparison")
    lines.append("=" * 80)
    lines.append(f"{'Experiment':<25} {'Model':<8} {'LR':<10} {'Optimizer':<8} {'Best Acc':<10}")
    lines.append("-" * 80)

    for name in sorted(histories.keys()):
        history = histories[name]
        config = configs.get(name, {})

        model = config.get('model', 'N/A').upper()
        lr = config.get('lr', 'N/A')
        optimizer = config.get('optimizer', 'N/A').upper()

        if 'test_acc' in history and history['test_acc']:
            best_acc = max(history['test_acc'])
            best_epoch = history['test_acc'].index(best_acc)
            acc_str = f'{best_acc:.2f}% (ep {best_epoch})'
        else:
            acc_str = 'N/A'

        lines.append(f'{name:<25} {model:<8} {lr:<10} {optimizer:<8} {acc_str:<10}')

    lines.append("=" * 80)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w') as f:
        f.write('\n'.join(lines))

    print(f'Saved comparison table to: {save_path}')
    print('\n' + '\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description='Visualize CIFAR-100 experiment results')
    parser.add_argument('--runs-dir', type=str, default='runs',
                        help='Directory containing experiment runs')
    parser.add_argument('--runs', type=str, nargs='+',
                        help='List of experiment names to visualize')
    parser.add_argument('--output', type=str, default='figures',
                        help='Output directory for figures')
    parser.add_argument('--plot-loss', action='store_true',
                        help='Plot loss curves')
    parser.add_argument('--plot-acc', action='store_true',
                        help='Plot accuracy curves')
    parser.add_argument('--plot-model-comparison', action='store_true',
                        help='Plot model comparison bar chart')
    parser.add_argument('--plot-lr', type=str, choices=['mlp', 'cnn', 'lstm', 'gru', 'rnn'],
                        help='Plot learning rate effect for specified model')
    parser.add_argument('--plot-optimizer', type=str, choices=['mlp', 'cnn', 'lstm', 'gru', 'rnn'],
                        help='Plot optimizer effect for specified model')
    parser.add_argument('--all', action='store_true',
                        help='Generate all plots')
    parser.add_argument('--table', action='store_true',
                        help='Generate comparison table')

    args = parser.parse_args()

    # Load histories
    if args.runs:
        histories, configs = load_histories(args.runs_dir, args.runs)
    else:
        # Load all experiments from runs directory
        all_runs = []
        for run_dir in glob.glob(os.path.join(args.runs_dir, '*')):
            if os.path.isdir(run_dir):
                all_runs.append(os.path.basename(run_dir))
        histories, configs = load_histories(args.runs_dir, all_runs)

    if not histories:
        print('No experiment histories found')
        return

    print(f'Loaded {len(histories)} experiments')

    # Generate plots
    if args.all or args.plot_loss:
        plot_loss_curves(histories, configs,
                        os.path.join(args.output, 'loss_comparison.png'))

    if args.all or args.plot_acc:
        plot_acc_curves(histories, configs,
                       os.path.join(args.output, 'acc_comparison.png'))

    if args.all or args.plot_model_comparison:
        plot_model_comparison(histories, configs,
                             os.path.join(args.output, 'model_comparison.png'))

    if args.plot_lr:
        plot_lr_effect(histories, configs, args.plot_lr,
                      os.path.join(args.output, f'lr_effect_{args.plot_lr}.png'))

    if args.plot_optimizer:
        plot_optimizer_effect(histories, configs, args.plot_optimizer,
                             os.path.join(args.output, f'optimizer_effect_{args.plot_optimizer}.png'))

    if args.all or args.table:
        plot_comparison_table(histories, configs,
                             os.path.join(args.output, 'comparison_table.txt'))


if __name__ == '__main__':
    main()
