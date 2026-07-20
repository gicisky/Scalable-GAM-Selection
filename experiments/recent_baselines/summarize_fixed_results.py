#!/usr/bin/env python3
"""Create analysis-ready tables after all formal audits pass."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

METRICS = ["accuracy", "macro_f1", "balanced_accuracy"]


def bootstrap_mean_ci(values, seed=20260719, n_boot=20000):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for filename in args.inputs:
        rows.extend(json.loads(line) for line in Path(filename).open() if line.strip())
    if len(rows) != 375 or any(r.get("status") != "ok" for r in rows):
        raise SystemExit(f"Expected 375 audited successful rows; found {len(rows)}")
    frame = pd.DataFrame(rows)
    keep = [
        "dataset", "run", "fold", "method", "accuracy", "macro_f1",
        "balanced_accuracy", "selected_count", "prescreen_time_s",
        "selector_time_s", "outer_eval_time_s", "total_time_s",
        "rss_peak_mb", "candidate_pool_hash", "selected_hash",
    ]
    frame[keep].to_csv(out / "fixed_k20_fold_results.csv", index=False)

    dataset_summary = frame.groupby(["dataset", "method"], as_index=False).agg(
        n=("accuracy", "size"),
        accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        balanced_accuracy_std=("balanced_accuracy", "std"),
        selector_time_mean_s=("selector_time_s", "mean"),
        selector_time_std_s=("selector_time_s", "std"),
        rss_peak_mean_mb=("rss_peak_mb", "mean"),
    )
    dataset_summary.to_csv(out / "fixed_k20_dataset_method_summary.csv", index=False)

    overall = dataset_summary.groupby("method", as_index=False).agg(
        datasets=("dataset", "nunique"),
        accuracy_macro_mean=("accuracy_mean", "mean"),
        macro_f1_macro_mean=("macro_f1_mean", "mean"),
        balanced_accuracy_macro_mean=("balanced_accuracy_mean", "mean"),
        selector_time_mean_s=("selector_time_mean_s", "mean"),
    )
    overall.to_csv(out / "fixed_k20_overall_summary.csv", index=False)

    comparisons = {}
    for metric in METRICS:
        column = f"{metric}_mean"
        pivot = dataset_summary.pivot(index="dataset", columns="method", values=column)
        dense = pivot["Dense-GAM-K20"].to_numpy()
        graces = pivot["GRACES-K20"].to_numpy()
        diff = dense - graces
        wins = int(np.sum(diff > 1e-12)); losses = int(np.sum(diff < -1e-12))
        ties = int(len(diff) - wins - losses)
        try:
            w = wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
            pvalue = float(w.pvalue)
        except ValueError:
            pvalue = None
        comparisons[metric] = {
            "direction": "Dense-GAM minus GRACES",
            "dataset_differences": {k: float(v) for k, v in zip(pivot.index, diff)},
            "mean_difference": float(diff.mean()),
            "bootstrap_95_ci": bootstrap_mean_ci(diff),
            "wins_ties_losses": [wins, ties, losses],
            "cohen_dz": float(diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) > 0 else None,
            "wilcoxon_exploratory_p": pvalue,
            "caution": "Only five dataset-level pairs; do not overstate significance.",
        }
    (out / "dense_vs_graces_dataset_level.json").write_text(
        json.dumps(comparisons, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(overall.to_string(index=False))
    print(json.dumps(comparisons, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
