"""STFT front end: waveform -> normalised log-magnitude spectrogram, and back."""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import SensorConfig


class STFTFrontEnd(nn.Module):
    """Maps (B, N) waveforms to (B, 1, F, T) log-magnitude spectrograms.

    F = n_fft // 2 (Nyquist bin dropped so F is a power of two) and T is padded
    up to a multiple of ``time_multiple`` so the codec's stride-2 stages divide
    evenly. Log magnitudes are standardised with a fixed offset/scale so the
    codec sees roughly zero-mean, unit-variance inputs.
    """

    def __init__(self, cfg: SensorConfig, time_multiple: int = 4,
                 log_offset: float = -0.7, log_scale: float = 1.3):
        super().__init__()
        self.cfg = cfg
        self.time_multiple = time_multiple
        self.log_offset = log_offset
        self.log_scale = log_scale
        self.register_buffer("window", torch.hann_window(cfg.n_fft), persistent=False)

    def n_frames(self, n_samples: int | None = None) -> int:
        n = self.cfg.n_samples if n_samples is None else n_samples
        t = n // self.cfg.hop + 1  # center=True
        m = self.time_multiple
        return ((t + m - 1) // m) * m

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        spec = torch.stft(wave, self.cfg.n_fft, self.cfg.hop, window=self.window,
                          center=True, return_complex=True)
        mag = spec.abs()[:, : self.cfg.n_freq, :]
        logmag = torch.log(mag + 1e-5)
        x = (logmag - self.log_offset) / self.log_scale
        pad = self.n_frames(wave.shape[-1]) - x.shape[-1]
        if pad > 0:
            x = torch.nn.functional.pad(x, (0, pad), mode="replicate")
        return x.unsqueeze(1)

    def to_magnitude(self, x: torch.Tensor) -> torch.Tensor:
        """Inverse of the normalisation: (B, 1, F, T) -> linear magnitude (B, F, T)."""
        return torch.exp(x.squeeze(1) * self.log_scale + self.log_offset).clamp_min(0)

    def griffin_lim(self, x: torch.Tensor, n_iter: int = 32) -> torch.Tensor:
        """Approximate waveform from a (possibly reconstructed) spectrogram."""
        mag = self.to_magnitude(x)
        nyq = torch.zeros_like(mag[:, :1, :])
        mag = torch.cat([mag, nyq], dim=1)
        angles = torch.exp(2j * torch.pi * torch.rand_like(mag))
        wave = None
        for _ in range(n_iter):
            wave = torch.istft(mag * angles, self.cfg.n_fft, self.cfg.hop, window=self.window,
                               center=True)
            spec = torch.stft(wave, self.cfg.n_fft, self.cfg.hop, window=self.window,
                              center=True, return_complex=True)
            spec = spec[..., : mag.shape[-1]]
            if spec.shape[-1] < mag.shape[-1]:
                spec = torch.nn.functional.pad(spec, (0, mag.shape[-1] - spec.shape[-1]))
            angles = torch.exp(1j * spec.angle())
        return wave
