import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sensor_token_codec import SENSORS, FCVQVAE, STFTFrontEnd, TokenClassifier  # noqa: E402
from sensor_token_codec.config import CodecConfig  # noqa: E402
from sensor_token_codec.data import CONDITIONS, SyntheticMachining  # noqa: E402
from sensor_token_codec.metrics import (  # noqa: E402
    bits_per_token, compression_report, perplexity, token_entropy_bits,
)

SMALL = CodecConfig(hidden=16, embed_dim=8, codebook_size=64, n_down=2)


@pytest.mark.parametrize("name", ["audio", "accel"])
def test_stft_shape(name):
    s = SENSORS[name]
    front = STFTFrontEnd(s)
    x = front(torch.randn(3, s.n_samples))
    assert x.shape == (3, 1, s.n_freq, front.n_frames())
    assert x.shape[-1] % 4 == 0 and x.shape[-2] % 4 == 0


@pytest.mark.parametrize("name", ["audio", "accel"])
def test_codec_round_trip_shapes(name):
    s = SENSORS[name]
    x = STFTFrontEnd(s)(torch.randn(2, s.n_samples))
    m = FCVQVAE(SMALL)
    x_hat, idx, loss, _ = m(x)
    d = m.downsample
    assert x_hat.shape == x.shape
    assert idx.shape == (2, x.shape[2] // d, x.shape[3] // d)
    assert idx.dtype == torch.long and idx.min() >= 0 and idx.max() < SMALL.codebook_size
    assert loss.ndim == 0 and torch.isfinite(loss)
    m.eval()
    tokens = m.encode(x)
    assert torch.equal(tokens, m.quantizer.indices(m.encoder(x)))
    assert m.decode(tokens).shape == x.shape


def test_fully_convolutional_any_length():
    m = FCVQVAE(SMALL).eval()
    for T in (16, 40, 96):
        assert m.encode(torch.randn(1, 1, 64, T)).shape == (1, 16, T // 4)


def test_gradients_reach_encoder():
    m = FCVQVAE(SMALL)
    x = torch.randn(2, 1, 32, 16)
    _, _, loss, _ = m(x)
    loss.backward()
    assert m.encoder.net[0].weight.grad is not None
    assert m.encoder.net[0].weight.grad.abs().sum() > 0


def test_classifier_shape():
    clf = TokenClassifier(SMALL.codebook_size, n_classes=4)
    logits = clf(torch.randint(0, SMALL.codebook_size, (5, 64, 22)))
    assert logits.shape == (5, 4)


@pytest.mark.parametrize("K,bits", [(2, 1), (256, 8), (257, 9), (512, 9), (1024, 10)])
def test_bits_per_token(K, bits):
    assert bits_per_token(K) == bits


def test_compression_ratio_audio_default():
    s = SENSORS["audio"]                       # 22050 Hz, 16-bit, 1 s
    grid = (s.n_freq // 4, STFTFrontEnd(s).n_frames() // 4)
    assert grid == (64, 22)
    r = compression_report(s, grid, 512)
    assert r.raw_bytes == 22050 * 2            # 44 100 B of PCM
    assert r.n_tokens == 64 * 22
    assert r.token_bytes == 64 * 22 * 9 / 8    # 1 584 B of tokens
    assert r.ratio == pytest.approx(22050 * 16 / (64 * 22 * 9))
    assert r.ratio == pytest.approx(27.84, abs=0.01)
    assert r.raw_kbps == pytest.approx(352.8)


def test_compression_ratio_scales_with_bits():
    s = SENSORS["accel"]
    a = compression_report(s, (32, 20), 256)
    b = compression_report(s, (32, 20), 65536)
    assert a.ratio == pytest.approx(2 * b.ratio)


def test_entropy_and_perplexity():
    uniform = torch.arange(8).repeat(10)
    assert token_entropy_bits(uniform, 8) == pytest.approx(3.0)
    assert perplexity(uniform, 8) == pytest.approx(8.0)
    assert token_entropy_bits(torch.zeros(50, dtype=torch.long), 8) == pytest.approx(0.0)


def test_synthetic_dataset():
    s = SENSORS["accel"]
    ds = SyntheticMachining(s, 8, seed=1)
    w, y = ds[0]
    assert w.shape == (s.n_samples,) and w.dtype == torch.float32
    assert w.abs().max() <= 1.0
    assert sorted(set(ds.labels.tolist())) == list(range(len(CONDITIONS)))
    again = SyntheticMachining(s, 8, seed=1)
    assert torch.equal(ds[3][0], again[3][0])
    assert math.isfinite(float(w.sum()))


def test_classifier_with_frozen_codebook():
    m = FCVQVAE(SMALL)
    clf = TokenClassifier(SMALL.codebook_size, n_classes=3, codebook=m.quantizer.embed)
    assert not clf.embed.weight.requires_grad
    assert clf.embed.weight.shape == (SMALL.codebook_size, SMALL.embed_dim)
    logits = clf(torch.randint(0, SMALL.codebook_size, (2, 16, 8)))
    assert logits.shape == (2, 3)
    logits.sum().backward()
    assert clf.embed.weight.grad is None
