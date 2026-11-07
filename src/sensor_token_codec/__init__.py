"""Discrete sensor-token codec for machining digital twins.

A fully convolutional VQ-VAE (FC-VQ-VAE) that turns STFT log-magnitude
spectrograms of high-rate machining signals into a small grid of codebook
indices, plus a classifier that reads machining condition from those tokens.
"""

from .config import SENSORS, SensorConfig
from .model import FCVQVAE, VectorQuantizerEMA
from .classifier import TokenClassifier
from .stft import STFTFrontEnd

__all__ = [
    "SENSORS",
    "SensorConfig",
    "FCVQVAE",
    "VectorQuantizerEMA",
    "TokenClassifier",
    "STFTFrontEnd",
]
__version__ = "0.1.0"
