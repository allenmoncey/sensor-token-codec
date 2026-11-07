"""Train the FC-VQ-VAE codec and the token classifier for one sensor, then evaluate.

    python scripts/train.py --sensor audio --source synthetic --out runs/audio
    python scripts/train.py --sensor accel --source D:/lab/accel_wavs --out runs/accel
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sensor_token_codec.config import SENSORS, CodecConfig  # noqa: E402
from sensor_token_codec.pipeline import (  # noqa: E402
    evaluate, load_split, save_run, tokenize, train_classifier, train_codec,
)


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sensor", choices=sorted(SENSORS), default="audio")
    p.add_argument("--source", default="synthetic",
                   help="'synthetic' or a folder laid out as <root>/<condition>/*.wav")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--n-train", type=int, default=600)
    p.add_argument("--n-test", type=int, default=200)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--clf-epochs", type=int, default=20)
    p.add_argument("--codebook-size", type=int, default=512)
    p.add_argument("--embed-dim", type=int, default=32)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--n-down", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    out = a.out or Path("runs") / a.sensor

    print(f"[{a.sensor}] loading data from {a.source} ...")
    train, test, classes = load_split(a.source, a.sensor, a.n_train, a.n_test, a.seed)
    print(f"[{a.sensor}] train {len(train)}  test {len(test)}  spectrogram {tuple(train.tensors[0].shape[1:])}")

    cfg = CodecConfig(hidden=a.hidden, embed_dim=a.embed_dim,
                      codebook_size=a.codebook_size, n_down=a.n_down)
    model = train_codec(train, cfg, a.epochs, seed=a.seed)

    tr_tokens = tokenize(model, train)
    clf = train_classifier(tr_tokens, train.tensors[1], cfg.codebook_size, len(classes),
                           a.clf_epochs, seed=a.seed, codebook=model.quantizer.embed)

    metrics = evaluate(model, clf, test, a.sensor, classes)
    metrics["args"] = {k: str(v) for k, v in vars(a).items()}
    save_run(out, model, clf, metrics)

    c, r = metrics["compression"], metrics["reconstruction"]
    print(f"[{a.sensor}] tokens {metrics['token_grid']} x {c['bits_per_token']} bits "
          f"-> {c['token_bytes']:.0f} B vs {c['raw_bytes']:.0f} B raw = {c['ratio']:.1f}x")
    print(f"[{a.sensor}] SNR {r['snr_db']:.2f} dB  LSD {r['log_spectral_distance_db']:.2f} dB  "
          f"perplexity {metrics['codebook_perplexity']:.0f}/{cfg.codebook_size}")
    if "classifier" in metrics:
        print(f"[{a.sensor}] token-classifier test accuracy {metrics['classifier']['accuracy']:.3f}")
    print(f"[{a.sensor}] saved to {out}")
    return metrics


if __name__ == "__main__":
    main()
