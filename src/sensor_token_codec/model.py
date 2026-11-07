"""Fully convolutional VQ-VAE over spectrograms.

Encoder: (B, 1, F, T) -> (B, D, F/s, T/s) with s = 2**n_down.
Quantizer: nearest codebook vector per grid cell (EMA codebook updates,
straight-through gradients, dead-code restarts).
Decoder: mirror of the encoder back to (B, 1, F, T).

Because the network is fully convolutional, the token grid scales with the
window length, so the same model codes any signal duration.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CodecConfig


class ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.GELU(), nn.Conv2d(ch, ch, 3, padding=1),
            nn.GELU(), nn.Conv2d(ch, ch, 1),
        )

    def forward(self, x):
        return x + self.net(x)


class Encoder(nn.Module):
    def __init__(self, cfg: CodecConfig):
        super().__init__()
        layers: list[nn.Module] = [nn.Conv2d(1, cfg.hidden, 3, padding=1)]
        for _ in range(cfg.n_down):
            layers += [nn.GELU(), nn.Conv2d(cfg.hidden, cfg.hidden, 4, stride=2, padding=1)]
        layers += [ResBlock(cfg.hidden), ResBlock(cfg.hidden), nn.GELU(),
                   nn.Conv2d(cfg.hidden, cfg.embed_dim, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, cfg: CodecConfig):
        super().__init__()
        layers: list[nn.Module] = [nn.Conv2d(cfg.embed_dim, cfg.hidden, 3, padding=1),
                                   ResBlock(cfg.hidden), ResBlock(cfg.hidden)]
        for _ in range(cfg.n_down):
            layers += [nn.GELU(), nn.ConvTranspose2d(cfg.hidden, cfg.hidden, 4, stride=2, padding=1)]
        layers += [nn.GELU(), nn.Conv2d(cfg.hidden, 1, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)


class VectorQuantizerEMA(nn.Module):
    """Codebook with exponential-moving-average updates (van den Oord et al. 2017)."""

    def __init__(self, codebook_size: int, dim: int, decay: float = 0.99, eps: float = 1e-5,
                 dead_threshold: float = 1.0):
        super().__init__()
        self.K, self.dim, self.decay, self.eps = codebook_size, dim, decay, eps
        self.dead_threshold = dead_threshold
        embed = torch.randn(codebook_size, dim) * 0.1
        self.register_buffer("embed", embed)
        self.register_buffer("cluster_size", torch.ones(codebook_size))
        self.register_buffer("embed_sum", embed.clone())
        self.register_buffer("initialized", torch.tensor(False))

    def indices(self, z: torch.Tensor) -> torch.Tensor:
        """(B, D, H, W) -> (B, H, W) integer token grid."""
        flat = z.permute(0, 2, 3, 1).reshape(-1, self.dim)
        d = (flat.pow(2).sum(1, keepdim=True) - 2 * flat @ self.embed.t()
             + self.embed.pow(2).sum(1)[None, :])
        idx = d.argmin(1)
        return idx.view(z.shape[0], z.shape[2], z.shape[3])

    def lookup(self, idx: torch.Tensor) -> torch.Tensor:
        """(B, H, W) token grid -> (B, D, H, W) quantised latents."""
        return F.embedding(idx, self.embed).permute(0, 3, 1, 2).contiguous()

    def forward(self, z: torch.Tensor):
        if self.training and not bool(self.initialized):
            self._init_from_data(z)
        idx = self.indices(z)
        zq = self.lookup(idx)
        if self.training:
            self._ema_update(z, idx)
        commit = F.mse_loss(z, zq.detach())
        zq = z + (zq - z).detach()  # straight-through estimator
        return zq, idx, commit

    @torch.no_grad()
    def _random_vectors(self, flat: torch.Tensor, n: int) -> torch.Tensor:
        pick = flat[torch.randint(0, flat.shape[0], (n,), device=flat.device)]
        return pick + 0.01 * pick.std() * torch.randn_like(pick)

    @torch.no_grad()
    def _init_from_data(self, z: torch.Tensor):
        """Seed the codebook with encoder outputs from the first batch."""
        flat = z.permute(0, 2, 3, 1).reshape(-1, self.dim)
        self.embed.copy_(self._random_vectors(flat, self.K))
        self.embed_sum.copy_(self.embed)
        self.cluster_size.fill_(1.0)
        self.initialized.fill_(True)

    @torch.no_grad()
    def _ema_update(self, z: torch.Tensor, idx: torch.Tensor):
        flat = z.detach().permute(0, 2, 3, 1).reshape(-1, self.dim)
        onehot = F.one_hot(idx.reshape(-1), self.K).type(flat.dtype)
        self.cluster_size.mul_(self.decay).add_(onehot.sum(0), alpha=1 - self.decay)
        self.embed_sum.mul_(self.decay).add_(onehot.t() @ flat, alpha=1 - self.decay)
        n = self.cluster_size.sum()
        size = (self.cluster_size + self.eps) / (n + self.K * self.eps) * n
        self.embed.copy_(self.embed_sum / size.unsqueeze(1))
        # Restart codes whose EMA usage fell below the threshold at random encoder
        # outputs from this batch, so the codebook stays in use (Dhariwal et al. 2020).
        dead = self.cluster_size < self.dead_threshold
        if dead.any():
            pick = self._random_vectors(flat, int(dead.sum()))
            self.embed[dead] = pick
            self.embed_sum[dead] = pick
            self.cluster_size[dead] = 1.0


class FCVQVAE(nn.Module):
    def __init__(self, cfg: CodecConfig | None = None):
        super().__init__()
        self.cfg = cfg or CodecConfig()
        self.encoder = Encoder(self.cfg)
        self.quantizer = VectorQuantizerEMA(self.cfg.codebook_size, self.cfg.embed_dim,
                                            decay=self.cfg.ema_decay)
        self.decoder = Decoder(self.cfg)

    @property
    def downsample(self) -> int:
        return 2 ** self.cfg.n_down

    def forward(self, x: torch.Tensor):
        z = self.encoder(x)
        zq, idx, commit = self.quantizer(z)
        x_hat = self.decoder(zq)
        recon = F.mse_loss(x_hat, x)
        loss = recon + self.cfg.commitment * commit
        return x_hat, idx, loss, recon

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Spectrogram -> token grid (what the edge device transmits)."""
        return self.quantizer.indices(self.encoder(x))

    @torch.no_grad()
    def decode(self, idx: torch.Tensor) -> torch.Tensor:
        """Token grid -> reconstructed spectrogram (what the twin rebuilds)."""
        return self.decoder(self.quantizer.lookup(idx))
