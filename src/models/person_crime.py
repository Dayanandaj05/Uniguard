"""Paper 3 model: BiLSTM over one person's per-frame MobileNetV2 features."""
from __future__ import annotations

import torch


class PersonCrime(torch.nn.Module):
    """BiLSTM over 16 per-frame features of one person."""

    def __init__(self, classes: int = 6, dim: int = 1280, hidden: int = 128) -> None:
        super().__init__()
        self.drop = torch.nn.Dropout(0.5)
        self.lstm = torch.nn.LSTM(dim, hidden, batch_first=True, bidirectional=True)
        self.out = torch.nn.Linear(hidden * 2, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm(self.drop(x))
        return self.out(self.drop(h.mean(1)))
