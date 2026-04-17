"""RNN models for CIFAR-100 classification.

These models treat images as sequences:
- Row-wise: 32 rows, each row is 32x3 = 96 dimensions
- Column-wise: 32 columns, each column is 32x3 = 96 dimensions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ImageRNNBase(nn.Module):
    """Base class for image RNN models."""

    def __init__(
        self,
        rnn_type: str,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_classes: int,
        dropout: float = 0.0
    ):
        super().__init__()
        self.rnn_type = rnn_type.lower()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.dropout = dropout

        # Create RNN layer
        if self.rnn_type == 'lstm':
            self.rnn = nn.LSTM(
                input_dim, hidden_dim, num_layers,
                batch_first=True, dropout=dropout if num_layers > 1 else 0
            )
        elif self.rnn_type == 'gru':
            self.rnn = nn.GRU(
                input_dim, hidden_dim, num_layers,
                batch_first=True, dropout=dropout if num_layers > 1 else 0
            )
        else:  # vanilla RNN
            self.rnn = nn.RNN(
                input_dim, hidden_dim, num_layers,
                batch_first=True, dropout=dropout if num_layers > 1 else 0,
                nonlinearity='relu'
            )

        self.fc = nn.Linear(hidden_dim, num_classes)
        self._initialize_weights()

    def _initialize_weights(self):
        for name, param in self.rnn.named_parameters():
            if 'weight_ih' in name:
                nn.init.kaiming_normal_(param, mode='fan_in', nonlinearity='relu')
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0)
        nn.init.kaiming_normal_(self.fc.weight, mode='fan_in', nonlinearity='relu')
        nn.init.constant_(self.fc.bias, 0)

    def _prepare_sequence(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        """Prepare image as sequence.

        Args:
            x: Input tensor (N, C, H, W)
            mode: 'row' or 'col'

        Returns:
            Sequence tensor (N, seq_len, input_dim)
        """
        if mode == 'row':
            # Row-wise: (N, 3, 32, 32) -> (N, 32, 96)
            x = x.permute(0, 2, 3, 1)  # (N, H, W, C)
            x = x.view(x.size(0), x.size(1), -1)  # (N, H, W*C)
        elif mode == 'col':
            # Column-wise: (N, 3, 32, 32) -> (N, 32, 96)
            x = x.permute(0, 3, 2, 1)  # (N, W, H, C)
            x = x.view(x.size(0), x.size(1), -1)  # (N, W, H*C)
        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'row' or 'col'.")
        return x

    def forward(self, x: torch.Tensor, mode: str = 'row') -> torch.Tensor:
        # Prepare sequence
        x = self._prepare_sequence(x, mode)

        # RNN forward
        if self.rnn_type == 'lstm':
            _, (h_n, _) = self.rnn(x)
            output = h_n[-1]  # Take last layer's hidden state
        else:
            _, h_n = self.rnn(x)
            output = h_n[-1]  # Take last layer's hidden state

        # Classification
        output = self.fc(output)
        return output


class ImageLSTM(ImageRNNBase):
    """LSTM model for image classification.

    Treats image as sequence of rows or columns.
    """

    def __init__(
        self,
        input_dim: int = 96,  # 32 channels * 3 colors
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_classes: int = 100,
        dropout: float = 0.0
    ):
        super().__init__('lstm', input_dim, hidden_dim, num_layers, num_classes, dropout)


class ImageGRU(ImageRNNBase):
    """GRU model for image classification.

    Treats image as sequence of rows or columns.
    """

    def __init__(
        self,
        input_dim: int = 96,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_classes: int = 100,
        dropout: float = 0.0
    ):
        super().__init__('gru', input_dim, hidden_dim, num_layers, num_classes, dropout)


class ImageRNN(ImageRNNBase):
    """Simple RNN (vanilla RNN) model for image classification.

    Treats image as sequence of rows or columns.
    """

    def __init__(
        self,
        input_dim: int = 96,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_classes: int = 100,
        dropout: float = 0.0
    ):
        super().__init__('rnn', input_dim, hidden_dim, num_layers, num_classes, dropout)


class PixelRNN(nn.Module):
    """Pixel-wise RNN for image classification.

    Processes image pixels sequentially (row-major order).
    Uses a simplified approach with downsampled image to reduce sequence length.
    """

    def __init__(
        self,
        rnn_type: str = 'lstm',
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_classes: int = 100,
        downsample: int = 4  # Downsample 32x32 to 8x8
    ):
        super().__init__()
        self.rnn_type = rnn_type.lower()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.downsample = downsample

        # Downsample using average pooling
        self.pool = nn.AvgPool2d(downsample)

        # After downsampling: (32/4) x (32/4) = 8 x 8 = 64 pixels, each 3 channels
        seq_len = (32 // downsample) ** 2
        input_dim = 3

        if rnn_type == 'lstm':
            self.rnn = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        elif rnn_type == 'gru':
            self.rnn = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True)
        else:
            self.rnn = nn.RNN(input_dim, hidden_dim, num_layers, batch_first=True)

        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Downsample
        x = self.pool(x)  # (N, 3, 8, 8)

        # Convert to sequence: (N, 3, 8, 8) -> (N, 64, 3)
        N, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1)  # (N, H, W, C)
        x = x.view(N, H * W, C)  # (N, H*W, C)

        # RNN forward
        if self.rnn_type == 'lstm':
            _, (h_n, _) = self.rnn(x)
            output = h_n[-1]
        else:
            _, h_n = self.rnn(x)
            output = h_n[-1]

        return self.fc(output)
