"""Figures for a trained run: spectrogram vs reconstruction, codebook usage, confusion matrix.

    python scripts/make_figures.py --run runs/audio --out figures
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sensor_token_codec.config import SENSORS  # noqa: E402
from sensor_token_codec.pipeline import load_run, load_split, tokenize  # noqa: E402

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("figures"))
    a = p.parse_args(argv)
    m = json.loads((a.run / "metrics.json").read_text())
    args = m["args"]
    sensor_name = args["sensor"]
    sensor = SENSORS[sensor_name]
    model, clf = load_run(a.run)
    _, test, classes = load_split(args["source"], sensor_name, 4, int(args["n_test"]), int(args["seed"]))
    a.out.mkdir(parents=True, exist_ok=True)
    tag = sensor_name

    x, y = test.tensors
    tokens = tokenize(model, test)
    T_valid = sensor.n_samples // sensor.hop + 1
    extent = [0, sensor.window_s, 0, sensor.sample_rate / 2000]

    # 1. Spectrogram vs reconstruction, one example per condition.
    picks = [int((y == c).nonzero()[0]) for c in range(len(classes)) if (y == c).any()]
    fig, ax = plt.subplots(3, len(picks), figsize=(2.6 * len(picks), 6.2), squeeze=False)
    for j, i in enumerate(picks):
        xi = x[i:i + 1]
        ti = tokens[i:i + 1]
        xh = model.decode(ti)
        orig = xi[0, 0, :, :T_valid].numpy()
        rec = xh[0, 0, :, :T_valid].numpy()
        vmin, vmax = orig.min(), orig.max()
        ax[0, j].imshow(orig, origin="lower", aspect="auto", extent=extent, vmin=vmin, vmax=vmax, cmap="magma")
        ax[1, j].imshow(rec, origin="lower", aspect="auto", extent=extent, vmin=vmin, vmax=vmax, cmap="magma")
        ax[2, j].imshow(ti[0].numpy(), origin="lower", aspect="auto", cmap="tab20", interpolation="nearest")
        ax[0, j].set_title(classes[int(y[i])])
        for r in range(3):
            ax[r, j].tick_params(labelsize=7)
            if j:
                ax[r, j].set_yticklabels([])
    ax[0, 0].set_ylabel("original\nfreq (kHz)")
    ax[1, 0].set_ylabel("from tokens\nfreq (kHz)")
    ax[2, 0].set_ylabel("token grid\n(freq cell)")
    for j in range(len(picks)):
        ax[1, j].set_xlabel("")
        ax[2, j].set_xlabel("time cell")
    c = m["compression"]
    fig.suptitle(f"{sensor_name}: {sensor.sample_rate / 1000:g} kHz window -> "
                 f"{c['n_tokens']} tokens x {c['bits_per_token']} bits ({c['ratio']:.1f}x smaller)")
    fig.tight_layout()
    fig.savefig(a.out / f"{tag}_reconstruction.png")
    plt.close(fig)

    # 2. Codebook usage, sorted.
    K = model.cfg.codebook_size
    counts = torch.bincount(tokens.reshape(-1), minlength=K).numpy()
    order = np.sort(counts)[::-1]
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.bar(np.arange(K), order / order.sum(), width=1.0, color="#3b6ea8")
    ax.set_yscale("log")
    ax.set_xlabel("codebook entry (sorted by frequency)")
    ax.set_ylabel("share of tokens")
    ax.set_title(f"{sensor_name}: {m['codebook_used']}/{K} codes used, "
                 f"perplexity {m['codebook_perplexity']:.0f}, entropy {m['token_entropy_bits']:.2f} bits")
    fig.tight_layout()
    fig.savefig(a.out / f"{tag}_codebook_usage.png")
    plt.close(fig)

    # 3. Confusion matrix of the token classifier.
    if "classifier" in m:
        cm = np.array(m["classifier"]["confusion_matrix"])
        cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
        fig, ax = plt.subplots(figsize=(4, 3.6))
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center",
                    color="white" if cmn[i, j] > 0.6 else "black")
        ax.set_xticks(range(len(classes)), classes, rotation=30, ha="right")
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{sensor_name}: classifier on tokens, acc {m['classifier']['accuracy']:.3f}")
        fig.tight_layout()
        fig.savefig(a.out / f"{tag}_confusion.png")
        plt.close(fig)
    print(f"figures written to {a.out}")


if __name__ == "__main__":
    main()
