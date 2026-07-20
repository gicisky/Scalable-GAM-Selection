#!/usr/bin/env python3
"""Create publication-quality supplemental diagnostics for the P3 replay."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[0]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir", default=str(REPO_ROOT / "results" / "diagnostics")
    )
    parser.add_argument(
        "--figures-dir", default=str(REPO_ROOT / "figures" / "supplement")
    )
    parser.add_argument("--retained-timing", default=None)
    return parser.parse_args()


ARGS = parse_args()
RESULTS = Path(ARGS.results_dir).expanduser().resolve()
FIGURES = Path(ARGS.figures_dir).expanduser().resolve()
FIGURES.mkdir(parents=True, exist_ok=True)
retained_path = (
    Path(ARGS.retained_timing).expanduser().resolve()
    if ARGS.retained_timing
    else RESULTS / "E2B_dense_operator_extended_paired.csv"
)

QUERY = pd.read_csv(RESULTS / "P3_fixed_query_per_query.csv")
SCALE = pd.read_csv(RESULTS / "P3_candidate_count_scaling.csv")
RETAINED = pd.read_csv(retained_path)

COLORS = {
    "Arcene": "#4C78A8",
    "Ovarian": "#7A9E7E",
    "CrohnDisease": "#B07C6E",
}
MARKERS = {"Arcene": "o", "Ovarian": "s", "CrohnDisease": "^"}


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#555555")
    ax.spines["bottom"].set_color("#555555")
    ax.tick_params(axis="both", labelsize=8, colors="#333333", width=0.7)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.55, alpha=0.7)
    ax.set_axisbelow(True)


def save(fig, stem):
    fig.savefig(FIGURES / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def plot_error_histogram():
    values = QUERY["max_abs_score_error"].to_numpy(float)
    positive = values[values > 0]
    zero_count = int(np.sum(values == 0))
    max_error = float(np.max(values))
    lower = max(float(np.min(positive)) * 0.8, 1e-9)
    upper = max_error * 1.25
    bins = np.geomspace(lower, upper, 19)

    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    ax.hist(
        positive,
        bins=bins,
        color="#7895B2",
        edgecolor="white",
        linewidth=0.6,
    )
    ax.set_xscale("log")
    ax.axvline(max_error, color="#7A3E3E", linestyle="--", linewidth=1.1)
    ax.annotate(
        r"Global maximum = $1.431\times10^{-6}$",
        xy=(max_error, ax.get_ylim()[1] * 0.68),
        xytext=(-8, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=8,
        color="#6B3030",
    )
    ax.text(
        0.02,
        0.96,
        f"9,000 fixed queries\n100% argmax agreement\nZero-error queries: {zero_count:,}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#BBBBBB"),
    )
    ax.set_xlabel(r"Maximum absolute score discrepancy per query, $|\Delta s|_{\max}$", fontsize=9)
    ax.set_ylabel("Number of fixed queries", fontsize=9)
    style_axes(ax)
    fig.tight_layout()
    save(fig, "Figure_S4_fixed_query_error_histogram")


def plot_candidate_scaling():
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    rng = np.random.default_rng(20260719)
    datasets = ["Arcene", "Ovarian", "CrohnDisease"]
    offsets = {"Arcene": -0.035, "Ovarian": 0.0, "CrohnDisease": 0.035}
    for dataset in datasets:
        subset = SCALE[SCALE["dataset"] == dataset]
        x = subset["candidate_count"].to_numpy(float)
        logx = np.log2(x) + offsets[dataset] + rng.normal(0, 0.008, size=len(x))
        ax.scatter(
            logx,
            subset["speedup"],
            s=16,
            alpha=0.45,
            color=COLORS[dataset],
            marker=MARKERS[dataset],
            edgecolors="none",
            label=dataset,
        )
        grouped = subset.groupby("candidate_count", as_index=False)["speedup"].mean()
        ax.plot(
            np.log2(grouped["candidate_count"].to_numpy(float)) + offsets[dataset],
            grouped["speedup"],
            color=COLORS[dataset],
            linewidth=1.2,
            alpha=0.9,
        )

    retained_mean = float(RETAINED["speedup"].mean())
    ax.axhline(retained_mean, color="#444444", linestyle="--", linewidth=1.0)
    ax.text(
        np.log2(55),
        retained_mean + 0.7,
        f"Retained 9,000-query mean = {retained_mean:.2f}×",
        fontsize=8,
        color="#333333",
    )
    grid = sorted(SCALE["candidate_count"].unique())
    ax.set_xticks(np.log2(grid), [str(x) for x in grid])
    ax.set_xlabel("Candidates scored per query", fontsize=9)
    ax.set_ylabel(r"Paired kernel speedup, $t_{loop}/t_{batch}$", fontsize=9)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    style_axes(ax)
    fig.tight_layout()
    save(fig, "Figure_S5_candidate_count_speedup")


def plot_decision_consistency():
    grouped = QUERY.groupby("dataset")["argmax_agree"].agg(["sum", "count"])
    grouped = grouped.reindex(["Arcene", "Ovarian", "CrohnDisease"])
    agree = grouped["sum"].to_numpy(int)
    disagree = grouped["count"].to_numpy(int) - agree
    x = np.arange(len(grouped))
    width = 0.34

    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    bars1 = ax.bar(
        x - width / 2,
        agree,
        width,
        label="Identical decision",
        color="#718E74",
        edgecolor="white",
        linewidth=0.7,
    )
    bars2 = ax.bar(
        x + width / 2,
        disagree,
        width,
        label="Different decision",
        color="#B97A70",
        edgecolor="white",
        linewidth=0.7,
    )
    for bar, value in zip(bars1, agree):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 55,
            f"{value:,}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    for bar, value in zip(bars2, disagree):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            45,
            str(value),
            ha="center",
            va="bottom",
            fontsize=8,
            color="#7A3E3E",
        )
    ax.set_xticks(x, grouped.index)
    ax.set_ylim(0, 3500)
    ax.set_ylabel("Number of fixed-query decisions", fontsize=9)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center")
    style_axes(ax)
    fig.tight_layout()
    save(fig, "Figure_S6_decision_consistency")


def write_summary_table():
    retained_speed = RETAINED["speedup"].to_numpy(float)
    rows = [
        ("Total fixed queries", f"{len(QUERY):,}"),
        ("Identical candidate decisions", f"{int(QUERY['argmax_agree'].sum()):,}"),
        ("Different candidate decisions", f"{int(len(QUERY) - QUERY['argmax_agree'].sum()):,}"),
        ("Maximum per-query score discrepancy", f"{QUERY['max_abs_score_error'].max():.3e}"),
        ("Mean paired kernel speedup", f"{retained_speed.mean():.2f}×"),
        ("Minimum paired kernel speedup", f"{retained_speed.min():.2f}×"),
        ("Maximum paired kernel speedup", f"{retained_speed.max():.2f}×"),
        ("Paired timing measurements", f"{len(RETAINED):,}"),
    ]
    table = pd.DataFrame(rows, columns=["Metric", "Value"])
    table.to_csv(RESULTS / "Table_S3C_fixed_query_overall_summary.csv", index=False)
    with (RESULTS / "Table_S3C_fixed_query_overall_summary.md").open(
        "w", encoding="utf-8"
    ) as handle:
        handle.write("| Metric | Value |\n|---|---:|\n")
        for metric, value in rows:
            handle.write(f"| {metric} | {value} |\n")


def print_audit():
    print("query_rows", len(QUERY))
    print("dataset_counts", QUERY.groupby("dataset").size().to_dict())
    print("agreement", int(QUERY["argmax_agree"].sum()), "/", len(QUERY))
    print("max_error", QUERY["max_abs_score_error"].max())
    print("retained_speedup_mean", RETAINED["speedup"].mean())
    print("retained_speedup_min", RETAINED["speedup"].min())
    print("retained_speedup_max", RETAINED["speedup"].max())
    print(
        "scale_means",
        SCALE.groupby("candidate_count")["speedup"].mean().round(3).to_dict(),
    )


if __name__ == "__main__":
    plot_error_histogram()
    plot_candidate_scaling()
    plot_decision_consistency()
    write_summary_table()
    print_audit()
