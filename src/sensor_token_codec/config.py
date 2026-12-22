"""Per-sensor front-end and codec settings."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SensorConfig:
    name: str
    sample_rate: int        # Hz
    n_fft: int              # STFT window; n_fft // 2 frequency bins are kept (Nyquist bin dropped)
    hop: int                # STFT hop in samples
    window_s: float         # length of one codec window in seconds
    raw_bits: int = 16      # bits per raw sample used as the uncompressed baseline

    @property
    def n_samples(self) -> int:
        return int(round(self.sample_rate * self.window_s))

    @property
    def n_freq(self) -> int:
        return self.n_fft // 2


# 22 kHz CNC audio (microphone) as in the paper, and 10 kHz accelerometer (an extension beyond it).
SENSORS: dict[str, SensorConfig] = {
    "audio": SensorConfig("audio", sample_rate=22050, n_fft=512, hop=256, window_s=1.0),
    "accel": SensorConfig("accel", sample_rate=10000, n_fft=256, hop=128, window_s=1.0),
}


@dataclass
class CodecConfig:
    hidden: int = 64            # conv channels
    embed_dim: int = 32         # codebook vector size
    codebook_size: int = 512    # K; each token costs ceil(log2 K) bits
    n_down: int = 2             # stride-2 stages per axis -> 2**n_down downsampling in F and T
    commitment: float = 0.25
    ema_decay: float = 0.99
