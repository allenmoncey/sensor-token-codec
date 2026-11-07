"""End-to-end demo: train + evaluate both sensors on synthetic data, write figures and a results table.

    python scripts/run_demo.py            # full demo (~10-20 min on a laptop CPU)
    python scripts/run_demo.py --quick    # smoke run (~1-2 min), numbers not meaningful
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import make_figures  # noqa: E402
import train  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--source", default="synthetic")
    a = p.parse_args()
    extra = (["--n-train", "64", "--n-test", "32", "--epochs", "2", "--clf-epochs", "3"]
             if a.quick else [])
    rows = []
    for sensor in ["audio", "accel"]:
        run = Path("runs") / sensor
        m = train.main(["--sensor", sensor, "--source", a.source, "--out", str(run), *extra])
        make_figures.main(["--run", str(run), "--out", "figures"])
        c, r = m["compression"], m["reconstruction"]
        acc = m.get("classifier", {}).get("accuracy", float("nan"))
        rows.append(
            f"| {sensor} | {m['sensor']['sample_rate'] / 1000:g} kHz | {c['raw_kbps']:.0f} | "
            f"{c['token_kbps']:.1f} | **{c['ratio']:.1f}x** | {m['entropy_coded_ratio_bound']:.1f}x | "
            f"{r['snr_db']:.1f} | {r['log_spectral_distance_db']:.2f} | "
            f"{m['codebook_perplexity']:.0f} | {acc:.3f} |")
    table = "\n".join([
        "| Sensor | Rate | Raw kbit/s | Token kbit/s | Ratio (fixed-length) | Ratio bound (entropy-coded) "
        "| Spectral SNR (dB) | LSD (dB) | Codebook perplexity | Token-classifier acc |",
        "|---|---|---|---|---|---|---|---|---|---|",
        *rows,
    ])
    Path("results").mkdir(exist_ok=True)
    Path("results/results_table.md").write_text(table + "\n")
    print("\n" + table)


if __name__ == "__main__":
    main()
