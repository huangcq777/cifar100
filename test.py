"""Test script for CIFAR-100 classification.

Evaluates a trained model and generates visualizations.
"""

import os
import argparse
import json

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

from config import (
    DEVICE, CIFAR100_MEAN, CIFAR100_STD, NUM_CLASSES,
    CHECKPOINT_DIR, CIFAR100_CLASSES
)
from models import MLP, CNN, ImageLSTM, ImageGRU, ImageRNN


parser = argparse.ArgumentParser(description='PyTorch CIFAR-100 Testing')
parser.add_argument('--checkpoint', type=str, required=True,
                    help='Path to checkpoint file')
parser.add_argument('--batch-size', type=int, default=100,
                    help='Batch size for testing')
parser.add_argument('--visualize', action='store_true',
                    help='Generate visualization of predictions')
parser.add_argument('--num-samples', type=int, default=50,
                    help='Number of samples to visualize')
parser.add_argument('--save-dir', type=str, default='figures',
                    help='Directory to save visualizations')
args = parser.parse_args()

# Device
device = torch.device(DEVICE if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')


def load_checkpoint(checkpoint_path):
    """Load model from checkpoint."""
    print(f'==> Loading checkpoint: {checkpoint_path}')

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')

    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Load configuration
    if 'args' in checkpoint:
        config = checkpoint['args']
    else:
        # Try to infer from checkpoint name
        name = os.path.basename(checkpoint_path).replace('.pth', '')
        parts = name.split('_')
        config = {'model': parts[0] if parts else 'mlp'}

    return checkpoint, config


def build_model(config):
    """Build model from configuration."""
    model_type = config.get('model', 'mlp').lower()

    if model_type == 'mlp':
        model = MLP(
            input_dim=3072,
            hidden_dims=[512, 256],
            num_classes=NUM_CLASSES,
            dropout=config.get('dropout', 0.0)
        )
    elif model_type == 'cnn':
        model = CNN(
            num_classes=NUM_CLASSES,
            base_channels=64,
            num_blocks=3,
            dropout=config.get('dropout', 0.0)
        )
    elif model_type == 'lstm':
        model = ImageLSTM(
            input_dim=96,
            hidden_dim=config.get('hidden_dim', 256),
            num_layers=config.get('num_layers', 2),
            num_classes=NUM_CLASSES,
            dropout=config.get('dropout', 0.0)
        )
    elif model_type == 'gru':
        model = ImageGRU(
            input_dim=96,
            hidden_dim=config.get('hidden_dim', 256),
            num_layers=config.get('num_layers', 2),
            num_classes=NUM_CLASSES,
            dropout=config.get('dropout', 0.0)
        )
    elif model_type == 'rnn':
        model = ImageRNN(
            input_dim=96,
            hidden_dim=config.get('hidden_dim', 256),
            num_layers=config.get('num_layers', 2),
            num_classes=NUM_CLASSES,
            dropout=config.get('dropout', 0.0)
        )
    else:
        raise ValueError(f'Unknown model: {model_type}')

    return model.to(device)


def prepare_data():
    """Prepare test dataset."""
    print('==> Preparing test data..')

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])

    testset = torchvision.datasets.CIFAR100(
        root='./data', train=False, download=True, transform=transform_test
    )
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=args.batch_size, shuffle=False, num_workers=2
    )

    return testset, testloader


def denormalize(tensor):
    """Denormalize image tensor for visualization."""
    mean = torch.tensor(CIFAR100_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR100_STD).view(3, 1, 1)
    return tensor * std + mean


def test(model, testloader, config):
    """Test the model."""
    print('\n==> Testing..')

    model.eval()
    rnn_mode = config.get('rnn_mode', 'row')

    test_loss = 0
    correct = 0
    total = 0

    criterion = nn.CrossEntropyLoss()

    class_correct = [0.] * NUM_CLASSES
    class_total = [0.] * NUM_CLASSES

    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(testloader):
            inputs, targets = inputs.to(device), targets.to(device)

            outputs = model(inputs, mode=rnn_mode) if config.get('model') in ['lstm', 'gru', 'rnn'] else model(inputs)
            loss = criterion(outputs, targets)

            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            # Per-class accuracy
            for i in range(targets.size(0)):
                label = targets[i].item()
                class_correct[label] += (predicted[i] == label).item()
                class_total[label] += 1

    # Print results
    test_loss = test_loss / len(testloader)
    acc = 100. * correct / total

    print(f'Test Loss: {test_loss:.4f}')
    print(f'Test Accuracy: {acc:.2f}% ({correct}/{total})')

    # Per-class accuracy
    print('\n==> Per-class accuracy (sample):')
    for i in range(min(10, NUM_CLASSES)):
        if class_total[i] > 0:
            acc_i = 100 * class_correct[i] / class_total[i]
            print(f'{CIFAR100_CLASSES[i]}: {acc_i:.2f}%')

    return acc, {
        'test_loss': test_loss,
        'test_acc': acc,
        'class_correct': class_correct,
        'class_total': class_total
    }


def visualize_predictions(model, testset, config, num_samples=50, save_dir='figures'):
    """Visualize model predictions on test samples."""
    print(f'\n==> Generating visualization ({num_samples} samples)..')

    os.makedirs(save_dir, exist_ok=True)

    model.eval()
    rnn_mode = config.get('rnn_mode', 'row')

    # Get random samples
    indices = torch.randperm(len(testset))[:num_samples]

    # Prepare figure
    cols = 10
    rows = (num_samples + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(20, 2 * rows))
    axes = axes.flatten() if num_samples > 1 else [axes]

    correct_count = 0

    with torch.no_grad():
        for idx, sample_idx in enumerate(indices):
            img, label = testset[sample_idx]
            img_input = img.unsqueeze(0).to(device)

            # Get prediction
            output = model(img_input, mode=rnn_mode) if config.get('model') in ['lstm', 'gru', 'rnn'] else model(img_input)
            _, predicted = output.max(1)
            predicted = predicted.item()

            # Denormalize for visualization
            img_np = denormalize(img).permute(1, 2, 0).numpy()
            img_np = np.clip(img_np, 0, 1)

            # Plot
            ax = axes[idx]
            ax.imshow(img_np)
            ax.axis('off')

            is_correct = predicted == label
            if is_correct:
                correct_count += 1
                color = 'green'
            else:
                color = 'red'

            true_label = CIFAR100_CLASSES[label]
            pred_label = CIFAR100_CLASSES[predicted]

            ax.set_title(
                f'T: {true_label[:10]}\nP: {pred_label[:10]}',
                fontsize=8, color=color
            )

    # Hide extra subplots
    for idx in range(num_samples, len(axes)):
        axes[idx].axis('off')

    plt.tight_layout()

    # Save figure
    model_name = config.get('model', 'model')
    save_path = os.path.join(save_dir, f'{model_name}_predictions.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'==> Saved visualization to: {save_path}')
    plt.close()

    return correct_count, num_samples


def plot_training_history(checkpoint, save_dir='figures'):
    """Plot training history from checkpoint."""
    if 'history' not in checkpoint:
        print('==> No training history in checkpoint')
        return

    history = checkpoint['history']
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Loss plot
    axes[0].plot(history.get('train_loss', []), label='Train Loss')
    axes[0].plot(history.get('test_loss', []), label='Test Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Test Loss')
    axes[0].legend()
    axes[0].grid(True)

    # Accuracy plot
    axes[1].plot(history.get('train_acc', []), label='Train Acc')
    axes[1].plot(history.get('test_acc', []), label='Test Acc')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Training and Test Accuracy')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()

    model_name = checkpoint.get('args', {}).get('model', 'model')
    save_path = os.path.join(save_dir, f'{model_name}_history.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'==> Saved training history to: {save_path}')
    plt.close()


def main():
    """Main function."""
    # Load checkpoint
    checkpoint, config = load_checkpoint(args.checkpoint)

    # Build and load model
    model = build_model(config)

    # Handle DataParallel state dict
    state_dict = checkpoint['net']
    if any(k.startswith('module.') for k in state_dict.keys()):
        new_state_dict = {}
        for k, v in state_dict.items():
            new_state_dict[k.replace('module.', '')] = v
        state_dict = new_state_dict

    model.load_state_dict(state_dict)

    if device.type == 'cuda':
        model = torch.nn.DataParallel(model)

    print(f'==> Loaded model (epoch {checkpoint.get("epoch", "N/A")}, acc {checkpoint.get("acc", "N/A"):.2f}%)')

    # Prepare data
    testset, testloader = prepare_data()

    # Test
    acc, results = test(model, testloader, config)

    # Plot training history
    plot_training_history(checkpoint, args.save_dir)

    # Visualize predictions
    if args.visualize:
        correct, total = visualize_predictions(
            model, testset, config,
            num_samples=args.num_samples,
            save_dir=args.save_dir
        )
        print(f'==> Visualization: {correct}/{total} correct ({100*correct/total:.1f}%)')

    # Save results
    results_path = os.path.join(args.save_dir, f'{config.get("model", "model")}_test_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'==> Saved test results to: {results_path}')


if __name__ == '__main__':
    main()
