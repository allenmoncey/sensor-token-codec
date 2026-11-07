"""Training and evaluation routines shared by the scripts."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .classifier import TokenClassifier
from .config import SENSORS, CodecConfig
from .data import make_dataset
from .metrics import compression_report, perplexity, spectral_metrics, token_entropy_bits
from .model import FCVQVAE
from .stft import STFTFrontEnd


def load_split(source: str, sensor_name: str, n_train: int, n_test: int, seed: int = 0):
    """Return (train_ds, test_ds, classes) as tensors of normalised spectrograms + labels."""
    sensor = SENSORS[sensor_name]
    front = STFTFrontEnd(sensor)
    if source == "synthetic":
        tr, te = make_dataset(source, sensor, n_train, seed), make_dataset(source, sensor, n_test, seed + 1)
        classes = tr.classes
        tr_w, tr_y, te_w, te_y = tr.waves, tr.labels, te.waves, te.labels
    else:
        ds = make_dataset(source, sensor, 0, seed)
        classes = ds.classes
        perm = np.random.default_rng(seed).permutation(len(ds))
        cut = int(0.8 * len(ds))
        tr_w, tr_y = ds.waves[perm[:cut]], ds.labels[perm[:cut]]
        te_w, te_y = ds.waves[perm[cut:]], ds.labels[perm[cut:]]

    def spec(w):
        with torch.no_grad():
            return torch.cat([front(torch.from_numpy(w[i:i + 64])) for i in range(0, len(w), 64)])

    train = TensorDataset(spec(tr_w), torch.as_tensor(tr_y, dtype=torch.long))
    test = TensorDataset(spec(te_w), torch.as_tensor(te_y, dtype=torch.long))
    return train, test, classes


def train_codec(train: TensorDataset, cfg: CodecConfig, epochs: int, batch: int = 16,
                lr: float = 1e-3, seed: int = 0, log=print) -> FCVQVAE:
    torch.manual_seed(seed)
    model = FCVQVAE(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loader = DataLoader(train, batch_size=batch, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    for ep in range(epochs):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, _ in loader:
            _, _, loss, recon = model(x)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += recon.item() * len(x)
            n += len(x)
        sched.step()
        log(f"  codec epoch {ep + 1:3d}/{epochs}  recon_mse {tot / n:.4f}  ({time.time() - t0:.1f}s)")
    return model.eval()


@torch.no_grad()
def tokenize(model: FCVQVAE, ds: TensorDataset, batch: int = 64) -> torch.Tensor:
    xs = ds.tensors[0]
    return torch.cat([model.encode(xs[i:i + batch]) for i in range(0, len(xs), batch)])


def train_classifier(tokens: torch.Tensor, labels: torch.Tensor, codebook_size: int,
                     n_classes: int, epochs: int, batch: int = 32, lr: float = 2e-3,
                     seed: int = 0, log=print, codebook: torch.Tensor | None = None) -> TokenClassifier:
    torch.manual_seed(seed)
    clf = TokenClassifier(codebook_size, n_classes, codebook=codebook)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(tokens, labels), batch_size=batch, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    for ep in range(epochs):
        clf.train()
        correct = n = 0
        for t, y in loader:
            logits = clf(t)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
        if (ep + 1) % max(1, epochs // 5) == 0 or ep == epochs - 1:
            log(f"  classifier epoch {ep + 1:3d}/{epochs}  train_acc {correct / n:.3f}")
    return clf.eval()


@torch.no_grad()
def evaluate(model: FCVQVAE, clf: TokenClassifier | None, test: TensorDataset,
             sensor_name: str, classes: list[str]) -> dict:
    sensor = SENSORS[sensor_name]
    front = STFTFrontEnd(sensor)
    x, y = test.tensors
    tokens = tokenize(model, test)
    x_hat = torch.cat([model.decode(tokens[i:i + 64]) for i in range(0, len(tokens), 64)])
    T_valid = sensor.n_samples // sensor.hop + 1  # ignore right-padding frames
    xv, xhv = x[..., :T_valid], x_hat[..., :T_valid]
    rec = spectral_metrics(xv, xhv, front.to_magnitude(xv), front.to_magnitude(xhv))
    comp = compression_report(sensor, tuple(tokens.shape[1:]), model.cfg.codebook_size)
    H = token_entropy_bits(tokens, model.cfg.codebook_size)
    out = {
        "sensor": asdict(sensor),
        "codec": asdict(model.cfg),
        "token_grid": list(tokens.shape[1:]),
        "compression": asdict(comp),
        "token_entropy_bits": H,
        "entropy_coded_ratio_bound": comp.raw_bytes * 8 / (comp.n_tokens * max(H, 1e-3)),
        "codebook_perplexity": perplexity(tokens, model.cfg.codebook_size),
        "codebook_used": int(torch.unique(tokens).numel()),
        "reconstruction": rec,
        "n_test": len(y),
        "classes": classes,
    }
    if clf is not None:
        pred = clf(tokens).argmax(1)
        cm = torch.zeros(len(classes), len(classes), dtype=torch.long)
        for a, b in zip(y.tolist(), pred.tolist()):
            cm[a, b] += 1
        out["classifier"] = {"accuracy": (pred == y).float().mean().item(),
                             "confusion_matrix": cm.tolist()}
    return out


def save_run(run_dir: Path, model: FCVQVAE, clf: TokenClassifier | None, metrics: dict):
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": asdict(model.cfg), "state": model.state_dict()}, run_dir / "codec.pt")
    if clf is not None:
        torch.save({"n_classes": len(metrics["classes"]), "state": clf.state_dict()},
                   run_dir / "classifier.pt")
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))


def load_run(run_dir: Path):
    ck = torch.load(run_dir / "codec.pt", map_location="cpu")
    model = FCVQVAE(CodecConfig(**ck["cfg"]))
    model.load_state_dict(ck["state"])
    model.eval()
    clf = None
    if (run_dir / "classifier.pt").exists():
        cc = torch.load(run_dir / "classifier.pt", map_location="cpu")
        clf = TokenClassifier(model.cfg.codebook_size, cc["n_classes"], codebook=model.quantizer.embed)
        clf.load_state_dict(cc["state"])
        clf.eval()
    return model, clf
