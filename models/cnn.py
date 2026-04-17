"""CNN model for CIFAR-100 classification."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Basic convolutional block: Conv2d -> BatchNorm -> ReLU -> MaxPool."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        padding: int = 1,
        pool: bool = True
    ):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(2, 2) if pool else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.pool(x)
        return x


class CNN(nn.Module):
    """Convolutional Neural Network for CIFAR-100 classification.

    Args:
        num_classes: Number of output classes (default: 100 for CIFAR-100)
        base_channels: Base number of channels (default: 64)
        num_blocks: Number of convolutional blocks (default: 3)
        dropout: Dropout probability (default: 0.0)
        use_bn: Whether to use batch normalization (default: True)
    """

    def __init__(
        self,
        num_classes: int = 100,
        base_channels: int = 64,
        num_blocks: int = 3,
        dropout: float = 0.0,
        use_bn: bool = True
    ):
        super().__init__()
        self.num_classes = num_classes
        self.base_channels = base_channels
        self.num_blocks = num_blocks
        self.dropout = dropout

        # Build convolutional blocks
        self.features = nn.ModuleList()
        in_channels = 3
        for i in range(num_blocks):
            out_channels = base_channels * (2 ** i)
            pool = (i < num_blocks - 1)  # Don't pool on last block
            self.features.append(ConvBlock(in_channels, out_channels, pool=pool))
            in_channels = out_channels

        # Calculate feature map size
        # Input: 32x32, after 2 pools with stride 2: 8x8
        # Adaptive pooling to ensure consistent size
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))

        # Fully connected layers
        fc_input_dim = base_channels * (2 ** (num_blocks - 1)) * 16  # 4x4 feature map
        self.classifier = nn.Sequential(
            nn.Linear(fc_input_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Convolutional features
        for block in self.features:
            x = block(x)

        # Global pooling
        x = self.adaptive_pool(x)

        # Flatten and classify
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


class CNN_Shallow(CNN):
    """Shallow CNN with 2 convolutional blocks."""

    def __init__(self, num_classes: int = 100, dropout: float = 0.0):
        super().__init__(
            num_classes=num_classes,
            base_channels=64,
            num_blocks=2,
            dropout=dropout
        )


class CNN_Deep(CNN):
    """Deep CNN with 4 convolutional blocks."""

    def __init__(self, num_classes: int = 100, dropout: float = 0.0):
        super().__init__(
            num_classes=num_classes,
            base_channels=64,
            num_blocks=4,
            dropout=dropout
        )
