"""Datasets: a synthetic machining-signal generator and a generic WAV-folder loader.

The synthetic generator lets the whole pipeline run in minutes with no download.
It is a physics-flavoured stand-in, not the paper's CNC data: spindle and
tooth-passing harmonics, a structural resonance excited by each cutting impact,
broadband cutting noise, and a line-frequency motor tone. Four conditions
change those ingredients in the way they change on a real mill.

``WavFolder`` reads any ``root/<condition>/*.wav`` tree (your own lab
recordings, or public sets such as MIMII), resamples to the sensor rate and
cuts fixed-length windows.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import SensorConfig

CONDITIONS = ["normal", "tool_wear", "chatter", "imbalance"]


def _resonance_kernel(fs: int, f0: float, damping: float, length_s: float = 0.01) -> np.ndarray:
    t = np.arange(int(fs * length_s)) / fs
    return np.exp(-damping * 2 * np.pi * f0 * t) * np.sin(2 * np.pi * f0 * t)


def synth_machining(sensor: SensorConfig, condition: int, rng: np.random.Generator) -> np.ndarray:
    """One window of synthetic milling signal for ``sensor`` under ``condition``."""
    fs, n = sensor.sample_rate, sensor.n_samples
    t = np.arange(n) / fs
    nyq = fs / 2

    rpm = rng.uniform(6000, 12000)
    f_s = rpm / 60.0                       # spindle frequency
    teeth = int(rng.integers(2, 5))
    f_tp = f_s * teeth                     # tooth-passing frequency
    gain = rng.uniform(0.5, 1.5)

    harm_decay = 1.0 if condition != 1 else 0.45   # worn edges -> richer high harmonics
    x = np.zeros(n)
    for k in range(1, 30):
        f = k * f_tp
        if f >= nyq * 0.95:
            break
        x += (1.0 / k ** (1.0 / harm_decay)) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))

    # Each tooth impact rings a structural mode.
    f_mode = rng.uniform(0.25, 0.35) * nyq
    impulses = np.zeros(n)
    period = max(1, int(fs / f_tp))
    impulses[rng.integers(0, period)::period] = rng.uniform(0.6, 1.0)
    if condition == 1:  # wear: extra random micro-impacts
        impulses[rng.integers(0, n, size=int(f_tp * 0.6))] += rng.uniform(0.3, 0.8)
    x += 3.0 * np.convolve(impulses, _resonance_kernel(fs, f_mode, 0.03), mode="same")

    noise_level = 0.15 if condition != 1 else 0.45
    x += noise_level * rng.standard_normal(n)
    x += 0.2 * np.sin(2 * np.pi * 120.0 * t)  # motor / line tone

    if condition == 2:  # chatter: strong self-excited tone off the harmonic grid, growing
        f_c = rng.uniform(600, min(2500, 0.4 * nyq))
        f_c += 0.5 * f_tp if abs((f_c / f_tp) - round(f_c / f_tp)) < 0.1 else 0.0
        env = 0.6 + 0.8 * t / t[-1]
        x += 2.0 * env * np.sin(2 * np.pi * f_c * t) * (1 + 0.3 * np.sin(2 * np.pi * f_s * t))
    if condition == 3:  # imbalance: dominant 1x spindle and tooth-pass sidebands
        x += 2.5 * np.sin(2 * np.pi * f_s * t)
        x += 0.6 * np.sin(2 * np.pi * (f_tp - f_s) * t) + 0.6 * np.sin(2 * np.pi * (f_tp + f_s) * t)

    x *= gain
    return (x / (np.abs(x).max() + 1e-8) * 0.9).astype(np.float32)


class SyntheticMachining(Dataset):
    """Deterministic, balanced synthetic dataset of ``n`` windows."""

    def __init__(self, sensor: SensorConfig, n: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.labels = np.arange(n) % len(CONDITIONS)
        rng.shuffle(self.labels)
        self.waves = np.stack([synth_machining(sensor, int(c), rng) for c in self.labels])
        self.classes = list(CONDITIONS)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return torch.from_numpy(self.waves[i]), int(self.labels[i])


class WavFolder(Dataset):
    """Windows cut from ``root/<condition>/*.wav`` files (mono or first channel)."""

    def __init__(self, root: str | Path, sensor: SensorConfig, hop_s: float | None = None):
        from math import gcd

        from scipy.io import wavfile
        from scipy.signal import resample_poly

        root = Path(root)
        self.classes = sorted(p.name for p in root.iterdir() if p.is_dir())
        if not self.classes:
            raise FileNotFoundError(f"expected class sub-folders under {root}")
        win = sensor.n_samples
        hop = win if hop_s is None else int(hop_s * sensor.sample_rate)
        waves, labels = [], []
        for ci, cname in enumerate(self.classes):
            for f in sorted((root / cname).glob("*.wav")):
                sr, x = wavfile.read(f)
                if x.ndim > 1:
                    x = x[:, 0]
                if np.issubdtype(x.dtype, np.integer):
                    x = x.astype(np.float32) / np.iinfo(x.dtype).max
                x = x.astype(np.float32)
                if sr != sensor.sample_rate:
                    g = gcd(sr, sensor.sample_rate)
                    x = resample_poly(x, sensor.sample_rate // g, sr // g).astype(np.float32)
                for s in range(0, len(x) - win + 1, hop):
                    seg = x[s:s + win]
                    waves.append(seg / (np.abs(seg).max() + 1e-8) * 0.9)
                    labels.append(ci)
        if not waves:
            raise ValueError(f"no full {sensor.window_s}s windows found under {root}")
        self.waves = np.stack(waves).astype(np.float32)
        self.labels = np.array(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return torch.from_numpy(self.waves[i]), int(self.labels[i])


def make_dataset(source: str, sensor: SensorConfig, n: int, seed: int):
    """``source`` is ``"synthetic"`` or a path to a WAV-folder tree."""
    if source == "synthetic":
        return SyntheticMachining(sensor, n, seed)
    return WavFolder(source, sensor)
