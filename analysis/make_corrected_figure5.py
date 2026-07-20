#!/usr/bin/env python3
"""Regenerate Figure 5 from a fixed four-dataset candidate-pool cohort.

The earlier aggregate grouped records by realized D_pool, so the colon records
clipped to 2,000 under the requested p=5,000 condition were pooled into the
p=2,000 point. This script groups by requested condition and uses only datasets
that reach all four requested candidate-pool sizes.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results" / "diagnostics"
OUT = ROOT / "figures" / "paper" if HERE.name == "analysis" else HERE / "revised_figures"
OUT.mkdir(parents=True, exist_ok=True)

POOLS = [500, 1000, 2000, 5000]
COHORT = {"DLBCL", "arcene", "Lung", "CrohnDisease"}
METHODS = {
    "MainGAM-Exact": "Exact-GAM",
    "DenseVector-MainGA": "Dense-GAM",
    "SparseVector-MainGA": "Sparse-GAM",
    "LSH-SparseVector-MainGA": "LSH-GAM",
}
COLORS = {
    "Exact-GAM": "#6B7280",
    "Dense-GAM": "#0072B2",
    "Sparse-GAM": "#E69F00",
    "LSH-GAM": "#7A5195",
}


plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    }
)


def rows(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def aggregate():
    data = {name: {"time": [], "memory": [], "accuracy": [], "graph": [], "score": []} for name in METHODS.values()}
    table_rows = []
    for pool in POOLS:
        base = rows(RESULTS / f"E3_pool{pool}.jsonl")
        lsh = rows(RESULTS / f"E3_LSH_t8b16_pool{pool}.jsonl")
        selected = []
        for record in base:
            if record["dataset"] not in COHORT or record["method"] == "LSH-SparseVector-MainGA":
                continue
            selected.append(record)
        for record in lsh:
            if record["dataset"] in COHORT and record["method"] == "LSH-SparseVector-MainGA":
                selected.append(record)

        for raw_method, display in METHODS.items():
            group = [r for r in selected if r["method"] == raw_method]
            if len(group) != 60:
                raise RuntimeError(f"Expected 60 records for {pool}/{raw_method}, found {len(group)}")
            values = {
                "time": float(np.mean([r["wall_time_s"] for r in group])),
                "memory": float(np.mean([r["peak_memory_mb"] for r in group])),
                "accuracy": float(np.mean([r["acc"] for r in group])),
                "graph": float(np.mean([r["graph_build_time_s"] for r in group])),
                "score": float(np.mean([r["score_time_s"] for r in group])),
            }
            for key, value in values.items():
                data[display][key].append(value)
            table_rows.append({"requested_pool": pool, "method": display, "n": len(group), **values})
    return data, table_rows


def main():
    data, table_rows = aggregate()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.2), constrained_layout=True)
    for method in ("Exact-GAM", "Dense-GAM", "Sparse-GAM", "LSH-GAM"):
        axes[0].plot(POOLS, data[method]["time"], "o-", color=COLORS[method], label=method, linewidth=1.7, markersize=4)
        axes[1].plot(POOLS, data[method]["memory"], "o-", color=COLORS[method], label=method, linewidth=1.7, markersize=4)
    for ax, ylabel, label in (
        (axes[0], "Time/fold (s, log scale)", "(a)"),
        (axes[1], "Peak memory (MB, log scale)", "(b)"),
    ):
        ax.set_yscale("log")
        ax.set_xlabel("Requested candidate-pool size $p$")
        ax.set_ylabel(ylabel)
        ax.set_xticks(POOLS)
        ax.grid(axis="y", color="#D9D9D9", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(width=0.7)
        ax.text(0.0, 1.03, label, transform=ax.transAxes, ha="left", va="bottom", fontweight="bold", fontsize=10)
    axes[1].legend(frameon=False, ncol=2, loc="upper left")
    fig.savefig(OUT / "Figure_05.png", dpi=600, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / "Figure_05.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    (OUT / "Figure_05_matched_cohort_audit.json").write_text(
        json.dumps(
            {
                "cohort": sorted(COHORT),
                "records_per_point": 60,
                "grouping": "requested candidate-pool condition",
                "lsh_configuration": "8 tables, 16 bits",
                "rows": table_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
