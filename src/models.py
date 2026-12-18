"""Neural forecasters. Each maps an input window (batch, window, features) to 24 outputs.

All models predict the whole next day at once ("direct multi-output"), so errors do not
compound the way they would if each hour were fed back in as input.
"""
import torch
import torch.nn as nn

from config import HORIZON


class CNNForecaster(nn.Module):
    """1D CNN: two convolutions (kernel 5 = 5-hour patterns) -> pool to 24 steps -> linear head."""

    def __init__(self, n_features: int, hidden: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_features, hidden, kernel_size=5, padding=2), nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(24),          # summarise any window length into 24 slots
            nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(hidden * 24, HORIZON))

    def forward(self, x):
        return self.net(x.transpose(1, 2))     # Conv1d wants (batch, channels, time)


class RNNForecaster(nn.Module):
    """Stacked LSTM or GRU; the last hidden state summarises the window and feeds a linear head."""

    def __init__(self, cell: type[nn.Module], n_features: int, hidden: int, layers: int,
                 dropout: float):
        super().__init__()
        self.rnn = cell(n_features, hidden, layers, batch_first=True,
                        dropout=dropout if layers > 1 else 0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, HORIZON))

    def forward(self, x):
        outputs, _ = self.rnn(x)
        return self.head(outputs[:, -1])       # state after reading the most recent hour


class TransformerForecaster(nn.Module):
    """Transformer encoder: project features, add learned position embeddings, self-attend,
    then read the 24 outputs from the last time step."""

    def __init__(self, n_features: int, window: int, hidden: int, layers: int, dropout: float,
                 heads: int = 4):
        super().__init__()
        self.input_proj = nn.Linear(n_features, hidden)
        self.position = nn.Parameter(torch.randn(1, window, hidden) * 0.02)
        layer = nn.TransformerEncoderLayer(hidden, heads, hidden * 2, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.head = nn.Linear(hidden, HORIZON)

    def forward(self, x):
        z = self.encoder(self.input_proj(x) + self.position)
        return self.head(z[:, -1])


def build_model(name: str, n_features: int, window: int, hidden: int, layers: int,
                dropout: float) -> nn.Module:
    """Create a model by name: cnn, lstm, gru or transformer."""
    if name == "cnn":
        return CNNForecaster(n_features, hidden, dropout)
    if name == "lstm":
        return RNNForecaster(nn.LSTM, n_features, hidden, layers, dropout)
    if name == "gru":
        return RNNForecaster(nn.GRU, n_features, hidden, layers, dropout)
    if name == "transformer":
        return TransformerForecaster(n_features, window, hidden, layers, dropout)
    raise ValueError(f"Unknown model: {name}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
