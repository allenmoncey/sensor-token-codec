"""Explicit byte accounting and reconstruction metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .config import SensorConfig


def bits_per_token(codebook_size: int) -> int:
    """Fixed-length code: each token is sent as ceil(log2 K) bits."""
    if codebook_size < 2:
        raise ValueError("codebook_size must be >= 2")
    return math.ceil(math.log2(codebook_size))


@dataclass(frozen=True)
class CompressionReport:
    raw_bytes: float          # uncompressed PCM bytes for one window
    token_bytes: float        # transmitted token bytes for one window
    n_tokens: int
    bits_per_token: int
    ratio: float              # raw_bytes / token_bytes
    raw_kbps: float
    token_kbps: float


def compression_report(sensor: SensorConfig, token_grid_hw: tuple[int, int],
                       codebook_size: int, n_samples: int | None = None) -> CompressionReport:
    """Compression of one window: raw PCM at ``sensor.raw_bits`` vs fixed-length tokens.

    No entropy coding is applied to the tokens, so the ratio is a lower bound on
    what an entropy coder on top would give.
    """
    n = sensor.n_samples if n_samples is None else n_samples
    raw_bits = n * sensor.raw_bits
    n_tokens = token_grid_hw[0] * token_grid_hw[1]
    bpt = bits_per_token(codebook_size)
    tok_bits = n_tokens * bpt
    seconds = n / sensor.sample_rate
    return CompressionReport(
        raw_bytes=raw_bits / 8,
        token_bytes=tok_bits / 8,
        n_tokens=n_tokens,
        bits_per_token=bpt,
        ratio=raw_bits / tok_bits,
        raw_kbps=raw_bits / seconds / 1000,
        token_kbps=tok_bits / seconds / 1000,
    )


def token_entropy_bits(tokens: torch.Tensor, codebook_size: int) -> float:
    """Empirical entropy (bits/token) of the token stream: the entropy-coding limit."""
    counts = torch.bincount(tokens.reshape(-1), minlength=codebook_size).float()
    p = counts[counts > 0] / counts.sum()
    return float(-(p * p.log2()).sum())


def perplexity(tokens: torch.Tensor, codebook_size: int) -> float:
    """exp(entropy): effective number of codes in use."""
    return 2 ** token_entropy_bits(tokens, codebook_size)


def spectral_metrics(x: torch.Tensor, x_hat: torch.Tensor, mag: torch.Tensor,
                     mag_hat: torch.Tensor) -> dict[str, float]:
    """Reconstruction quality on the normalised log spectrogram and on linear magnitude.

    - ``logspec_mse``: MSE of the normalised log-magnitude input the codec is trained on.
    - ``spectral_convergence``: ||M - M_hat||_F / ||M||_F on linear magnitude (lower is better).
    - ``log_spectral_distance_db``: RMS dB difference per frame, averaged.
    - ``snr_db``: 10 log10(||M||^2 / ||M - M_hat||^2) on linear magnitude.
    """
    err = mag - mag_hat
    sc = (err.norm() / mag.norm()).item()
    db = 20 * torch.log10(mag.clamp_min(1e-5)) - 20 * torch.log10(mag_hat.clamp_min(1e-5))
    lsd = db.pow(2).mean(dim=-2).sqrt().mean().item()
    snr = 10 * math.log10(mag.pow(2).sum().item() / max(err.pow(2).sum().item(), 1e-12))
    return {
        "logspec_mse": torch.mean((x - x_hat) ** 2).item(),
        "spectral_convergence": sc,
        "log_spectral_distance_db": lsd,
        "snr_db": snr,
    }
