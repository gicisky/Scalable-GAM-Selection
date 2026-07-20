#!/usr/bin/env python3
"""Create the two-protocol extended operator-ablation figure."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary",
        type=Path,
        default=ROOT / "results" / "diagnostics" / "E2B_dense_operator_extended_summary.csv",
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=ROOT / "figures" / "generated" / "Figure_04_operator_ablation",
    )
    args = parser.parse_args()
    df = pd.read_csv(args.summary).set_index("dataset")
    order = ["arcene", "Ovarian", "CrohnDisease"]
    df = df.loc[order]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.0, 1.15]})
    orange = "#E6862A"
    blue = "#2F6FB0"
    teal = "#159A9C"
    grid = "#D8DEE6"

    # Panel A: historical end-to-end search diagnostic.
    ax = axes[0]
    datasets = ["colon", "DLBCL"]
    loop = np.array([63.0, 270.0])
    batched = np.array([7.6, 19.2])
    x = np.arange(len(datasets))
    width = 0.34
    bars1 = ax.bar(x - width / 2, loop, width, color=orange, edgecolor="none", label="Loop dense")
    bars2 = ax.bar(x + width / 2, batched, width, color=blue, edgecolor="none", label="Batched dense")
    ax.set_yscale("log")
    ax.set_ylabel("Operator time per fold (s, log scale)")
    ax.set_xticks(x, datasets)
    ax.grid(axis="y", color=grid, linewidth=0.6, alpha=0.9)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    ax.text(0, 80, "8.3×", ha="center", va="bottom", fontweight="bold")
    ax.text(1, 205, "14.1×", ha="center", va="bottom", fontweight="bold")
    ax.set_title("(a) Full-search operator diagnostic", loc="left", fontsize=9, fontweight="bold", pad=5)

    # Panel B: controlled fixed-query replay.
    ax = axes[1]
    speedup = df["speedup_mean"].to_numpy()
    speedup_sd = df["speedup_sd"].to_numpy()
    labels = ["arcene", "Ovarian", "CrohnDisease"]
    x = np.arange(len(labels))
    bars = ax.bar(
        x, speedup, yerr=speedup_sd, width=0.58,
        color=teal, edgecolor="none", capsize=3,
        error_kw={"elinewidth": 0.8, "capthick": 0.8, "ecolor": "#334155"},
    )
    ax.set_ylabel("Paired speedup (×)")
    ax.set_xticks(x, labels, rotation=12, ha="right")
    ax.set_ylim(0, max(speedup + speedup_sd) * 1.24)
    ax.grid(axis="y", color=grid, linewidth=0.6, alpha=0.9)
    ax.set_axisbelow(True)
    for bar, mean, sd in zip(bars, speedup, speedup_sd):
        ax.text(bar.get_x() + bar.get_width() / 2, mean + sd + 0.55, f"{mean:.1f}×", ha="center", va="bottom", fontweight="bold")
    max_error = float(df["max_abs_score_error"].max())
    min_agreement = float(df["min_argmax_agreement"].min())
    ax.text(
        0.5, 0.96,
        f"Argmax agreement: {100*min_agreement:.0f}%   |   max |Δscore| ≤ {max_error:.2e}",
        transform=ax.transAxes, ha="center", va="top", fontsize=7.7,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F3F7FA", "edgecolor": "#B8C5D1", "linewidth": 0.6},
    )
    ax.set_title("(b) Fixed 600-query replay", loc="left", fontsize=9, fontweight="bold", pad=5)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(length=3, width=0.7)

    fig.subplots_adjust(left=0.09, right=0.995, bottom=0.20, top=0.88, wspace=0.34)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_prefix.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(args.output_prefix.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(args.output_prefix.with_suffix(".png"))
    print(args.output_prefix.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
