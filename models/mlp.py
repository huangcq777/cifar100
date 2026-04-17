"""MLP model for CIFAR-100 classification."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """Multi-Layer Perceptron for CIFAR-100 classification.

    Args:
        input_dim: Input dimension (default: 3072 for 32x32x3 images)
        hidden_dims: List of hidden layer dimensions
        num_classes: Number of output classes (default: 100 for CIFAR-100)
        dropout: Dropout probability (default: 0.0)
        use_bn: Whether to use batch normalization (default: False)
    """

    def __init__(
        self,
        input_dim: int = 3072,
        hidden_dims: list = [512, 256],
        num_classes: int = 100,
        dropout: float = 0.0,
        use_bn: bool = False
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.num_classes = num_classes
        self.dropout = dropout
        self.use_bn = use_bn

        # Build layers
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if use_bn:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        # Output layer
        layers.append(nn.Linear(prev_dim, num_classes))

        self.network = nn.Sequential(*layers)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Flatten input: (N, C, H, W) -> (N, C*H*W)
        x = x.view(x.size(0), -1)
        return self.network(x)


class MLP_Shallow(MLP):
    """Shallow MLP with 2 hidden layers."""

    def __init__(self, num_classes: int = 100, dropout: float = 0.0):
        super().__init__(
            input_dim=3072,
            hidden_dims=[256],
            num_classes=num_classes,
            dropout=dropout
        )


class MLP_Deep(MLP):
    """Deep MLP with 4 hidden layers."""

    def __init__(self, num_classes: int = 100, dropout: float = 0.0):
        super().__init__(
            input_dim=3072,
            hidden_dims=[1024, 512, 256],
            num_classes=num_classes,
            dropout=dropout
        )
