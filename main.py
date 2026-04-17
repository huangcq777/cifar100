"""Training script for CIFAR-100 classification.

Supports MLP, CNN, and RNN (LSTM/GRU/RNN) models with various hyperparameters.
"""

import os
import json
import argparse
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

from config import (
    DEVICE, CIFAR100_MEAN, CIFAR100_STD, NUM_CLASSES,
    CHECKPOINT_DIR, RUNS_DIR, DEFAULT_LR, DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS, DEFAULT_MOMENTUM, DEFAULT_WEIGHT_DECAY
)
from models import MLP, CNN, ImageLSTM, ImageGRU, ImageRNN
from utils import progress_bar, save_checkpoint, AverageMeter, accuracy


# Parse arguments
parser = argparse.ArgumentParser(description='PyTorch CIFAR-100 Training')
parser.add_argument('--model', type=str, default='mlp',
                    choices=['mlp', 'cnn', 'lstm', 'gru', 'rnn'],
                    help='Model architecture')
parser.add_argument('--lr', type=float, default=DEFAULT_LR,
                    help='Learning rate')
parser.add_argument('--optimizer', type=str, default='sgd',
                    choices=['sgd', 'adam'],
                    help='Optimizer')
parser.add_argument('--batch-size', type=int, default=DEFAULT_BATCH_SIZE,
                    help='Batch size')
parser.add_argument('--epochs', type=int, default=DEFAULT_EPOCHS,
                    help='Number of epochs')
parser.add_argument('--momentum', type=float, default=DEFAULT_MOMENTUM,
                    help='SGD momentum')
parser.add_argument('--weight-decay', type=float, default=DEFAULT_WEIGHT_DECAY,
                    help='Weight decay')
parser.add_argument('--name', type=str, default=None,
                    help='Experiment name')
parser.add_argument('--rnn-mode', type=str, default='row',
                    choices=['row', 'col'],
                    help='RNN sequence mode (row or column)')
parser.add_argument('--hidden-dim', type=int, default=None,
                    help='Hidden dimension for RNN')
parser.add_argument('--num-layers', type=int, default=2,
                    help='Number of RNN layers')
parser.add_argument('--dropout', type=float, default=0.0,
                    help='Dropout rate')
parser.add_argument('--resume', '-r', action='store_true',
                    help='Resume from checkpoint')
args = parser.parse_args()

# Create experiment name if not provided
if args.name is None:
    args.name = f'{args.model}_{args.optimizer}_lr{args.lr}'
    if args.model in ['lstm', 'gru', 'rnn']:
        args.name += f'_{args.rnn_mode}'

# Create directories
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RUNS_DIR, exist_ok=True)
run_dir = os.path.join(RUNS_DIR, args.name)
os.makedirs(run_dir, exist_ok=True)

# Device configuration
device = torch.device(DEVICE if torch.cuda.is_available() else 'cpu')
print(f'==> Using device: {device}')

best_acc = 0
start_epoch = 0

# Training history
history = {
    'train_loss': [],
    'train_acc': [],
    'test_loss': [],
    'test_acc': [],
    'lr': []
}


def prepare_data():
    """Prepare CIFAR-100 dataset with train/test splits and transforms."""
    print('==> Preparing data..')

    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])

    trainset = torchvision.datasets.CIFAR100(
        root='./data', train=True, download=True, transform=transform_train
    )
    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=args.batch_size, shuffle=True, num_workers=2
    )

    testset = torchvision.datasets.CIFAR100(
        root='./data', train=False, download=True, transform=transform_test
    )
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=100, shuffle=False, num_workers=2
    )

    return trainloader, testloader


def build_model():
    """Build the specified model."""
    print(f'==> Building model: {args.model}')

    if args.model == 'mlp':
        model = MLP(
            input_dim=3072,
            hidden_dims=[512, 256],
            num_classes=NUM_CLASSES,
            dropout=args.dropout
        )
    elif args.model == 'cnn':
        model = CNN(
            num_classes=NUM_CLASSES,
            base_channels=64,
            num_blocks=3,
            dropout=args.dropout
        )
    elif args.model == 'lstm':
        hidden_dim = args.hidden_dim or 256
        model = ImageLSTM(
            input_dim=96,
            hidden_dim=hidden_dim,
            num_layers=args.num_layers,
            num_classes=NUM_CLASSES,
            dropout=args.dropout
        )
    elif args.model == 'gru':
        hidden_dim = args.hidden_dim or 256
        model = ImageGRU(
            input_dim=96,
            hidden_dim=hidden_dim,
            num_layers=args.num_layers,
            num_classes=NUM_CLASSES,
            dropout=args.dropout
        )
    elif args.model == 'rnn':
        hidden_dim = args.hidden_dim or 256
        model = ImageRNN(
            input_dim=96,
            hidden_dim=hidden_dim,
            num_layers=args.num_layers,
            num_classes=NUM_CLASSES,
            dropout=args.dropout
        )
    else:
        raise ValueError(f'Unknown model: {args.model}')

    model = model.to(device)

    # Use DataParallel if CUDA is available
    if device.type == 'cuda':
        model = torch.nn.DataParallel(model)
        torch.backends.cudnn.benchmark = True

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'==> Total parameters: {total_params:,}')
    print(f'==> Trainable parameters: {trainable_params:,}')

    return model


def build_optimizer(model):
    """Build optimizer and learning rate scheduler."""
    if args.optimizer == 'sgd':
        optimizer = optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay
        )
    else:  # adam
        optimizer = optim.Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay
        )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    return optimizer, scheduler


def train(epoch, net, trainloader, optimizer, criterion):
    """Train for one epoch."""
    print(f'\nEpoch: {epoch}')
    net.train()

    train_loss = AverageMeter()
    train_acc = AverageMeter()

    for batch_idx, (inputs, targets) in enumerate(trainloader):
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = net(inputs, mode=args.rnn_mode) if args.model in ['lstm', 'gru', 'rnn'] else net(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        # Measure accuracy and record loss
        acc = accuracy(outputs, targets, topk=(1,))[0]
        train_loss.update(loss.item(), inputs.size(0))
        train_acc.update(acc, inputs.size(0))

        progress_bar(
            batch_idx, len(trainloader),
            f'Loss: {train_loss.avg:.3f} | Acc: {train_acc.avg:.3f}%'
        )

    history['train_loss'].append(train_loss.avg)
    history['train_acc'].append(train_acc.avg)


def test(epoch, net, testloader, criterion):
    """Test the model."""
    global best_acc

    net.eval()

    test_loss = AverageMeter()
    test_acc = AverageMeter()

    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(testloader):
            inputs, targets = inputs.to(device), targets.to(device)

            outputs = net(inputs, mode=args.rnn_mode) if args.model in ['lstm', 'gru', 'rnn'] else net(inputs)
            loss = criterion(outputs, targets)

            # Measure accuracy and record loss
            acc = accuracy(outputs, targets, topk=(1,))[0]
            test_loss.update(loss.item(), inputs.size(0))
            test_acc.update(acc, inputs.size(0))

            progress_bar(
                batch_idx, len(testloader),
                f'Loss: {test_loss.avg:.3f} | Acc: {test_acc.avg:.3f}%'
            )

    # Save checkpoint
    acc = test_acc.avg
    history['test_loss'].append(test_loss.avg)
    history['test_acc'].append(acc)

    if acc > best_acc:
        print(f'Saving.. (Acc: {acc:.3f}%)')
        state = {
            'net': net.module.state_dict() if device.type == 'cuda' else net.state_dict(),
            'acc': acc,
            'epoch': epoch,
            'history': history,
            'args': vars(args)
        }
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f'{args.name}.pth')
        save_checkpoint(state, checkpoint_path, is_best=True)
        best_acc = acc


def save_history():
    """Save training history to JSON file."""
    history_path = os.path.join(run_dir, 'history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)


def main():
    """Main training function."""
    global start_epoch, best_acc

    # Resume from checkpoint if specified
    if args.resume:
        checkpoint_path = os.path.join(CHECKPOINT_DIR, f'{args.name}.pth')
        if os.path.isfile(checkpoint_path):
            print(f'==> Resuming from checkpoint: {checkpoint_path}')
            checkpoint = torch.load(checkpoint_path)
            start_epoch = checkpoint['epoch'] + 1
            best_acc = checkpoint['acc']
            if 'history' in checkpoint:
                history.update(checkpoint['history'])

    # Prepare data and model
    trainloader, testloader = prepare_data()
    net = build_model()
    criterion = nn.CrossEntropyLoss()
    optimizer, scheduler = build_optimizer(net)

    # Save configuration
    config_path = os.path.join(run_dir, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=2)

    print(f'\n==> Starting training: {args.name}')
    print(f'==> Learning rate: {args.lr}')
    print(f'==> Optimizer: {args.optimizer}')
    print(f'==> Batch size: {args.batch_size}')
    print(f'==> Epochs: {args.epochs}')

    # Training loop
    for epoch in range(start_epoch, args.epochs):
        train(epoch, net, trainloader, optimizer, criterion)
        test(epoch, net, testloader, criterion)
        scheduler.step()
        save_history()

    print(f'\n==> Training complete!')
    print(f'==> Best accuracy: {best_acc:.3f}%')

    # Final save
    final_state = {
        'net': net.module.state_dict() if device.type == 'cuda' else net.state_dict(),
        'acc': best_acc,
        'epoch': args.epochs - 1,
        'history': history,
        'args': vars(args)
    }
    checkpoint_path = os.path.join(CHECKPOINT_DIR, f'{args.name}.pth')
    torch.save(final_state, checkpoint_path)
    save_history()


if __name__ == '__main__':
    main()
