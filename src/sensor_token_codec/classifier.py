"""Machining-condition classifier that reads token grids directly.

The digital twin never needs the waveform to know the machine state: it embeds
each received token id, runs a small CNN over the (F', T') token grid, and pools.

The twin already holds the codec's codebook, so by default each token is
embedded with its (frozen) codebook vector. Similar spectral patches then get
similar embeddings for free, instead of the classifier learning K separate
embeddings from a few hundred windows.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TokenClassifier(nn.Module):
    def __init__(self, codebook_size: int, n_classes: int, emb: int = 32, hidden: int = 64,
                 codebook: torch.Tensor | None = None):
        super().__init__()
        if codebook is not None:
            codebook = codebook.detach().clone()
            codebook = (codebook - codebook.mean(0)) / (codebook.std(0) + 1e-6)
            self.embed = nn.Embedding.from_pretrained(codebook, freeze=True)
            emb = codebook.shape[1]
        else:
            self.embed = nn.Embedding(codebook_size, emb)
        self.net = nn.Sequential(
            nn.Conv2d(emb, hidden, 3, padding=1), nn.BatchNorm2d(hidden), nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.BatchNorm2d(hidden), nn.GELU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.2), nn.Linear(hidden, n_classes),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """(B, H, W) int64 tokens -> (B, n_classes) logits."""
        x = self.embed(tokens).permute(0, 3, 1, 2)
        return self.net(x)
