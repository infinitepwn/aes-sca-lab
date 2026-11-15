"""Small ID-256 profiling CNN. Import this module only with the ``ml`` extra."""

try:
    from torch import nn
except ImportError as exc:
    raise ImportError("CNN training needs PyTorch: pip install -e '.[ml]'") from exc


class SmallCNN(nn.Module):
    """Input: power traces of shape (batch, 1, samples); output: 256 logits.

    Plaintexts, keys, batch IDs, and labels are never inputs to ``forward``.
    The target is the first-round AES S-box output identity for one byte.
    """

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(8),
            nn.Flatten(),
            nn.Linear(32 * 8, 256),
        )

    def forward(self, traces):
        return self.network(traces)
