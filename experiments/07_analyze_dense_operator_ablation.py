#!/usr/bin/env python3
"""Summarize paired dense-operator ablation JSONL into publication tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_jsonl(path: Path) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"No records in {path}")
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--out-prefix", required=True)
    args = parser.parse_args()

    df = load_jsonl(Path(args.input))
    keys = ["dataset", "run", "fold", "repeat"]
    paired = df.pivot_table(index=keys, columns="method", values="time_s", aggfunc="first").reset_index()
    required = {"Loop-Dense", "Batched-Dense"}
    if not required.issubset(paired.columns):
        raise ValueError(f"Missing methods: {required - set(paired.columns)}")
    paired["speedup"] = paired["Loop-Dense"] / paired["Batched-Dense"]

    validation = df.groupby("dataset", as_index=False).agg(
        max_abs_score_error=("max_abs_score_error", "max"),
        min_argmax_agreement=("argmax_agreement", "min"),
        n_queries=("validated_queries", "max"),
        folds=("fold", "nunique"),
        runs=("run", "nunique"),
    )
    summary = paired.groupby("dataset", as_index=False).agg(
        loop_mean_s=("Loop-Dense", "mean"),
        loop_sd_s=("Loop-Dense", "std"),
        batched_mean_s=("Batched-Dense", "mean"),
        batched_sd_s=("Batched-Dense", "std"),
        speedup_mean=("speedup", "mean"),
        speedup_sd=("speedup", "std"),
        paired_measurements=("speedup", "size"),
    ).merge(validation, on="dataset", how="left")

    prefix = Path(args.out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    paired.to_csv(prefix.with_name(prefix.name + "_paired.csv"), index=False)
    summary.to_csv(prefix.with_name(prefix.name + "_summary.csv"), index=False)

    with prefix.with_name(prefix.name + "_table.md").open("w", encoding="utf-8") as handle:
        handle.write("| Dataset | Loop time (s) | Batched time (s) | Speedup | Max score error | Argmax agreement |\n")
        handle.write("|---|---:|---:|---:|---:|---:|\n")
        for row in summary.itertuples(index=False):
            handle.write(
                f"| {row.dataset} | {row.loop_mean_s:.4f} ± {row.loop_sd_s:.4f} "
                f"| {row.batched_mean_s:.4f} ± {row.batched_sd_s:.4f} "
                f"| {row.speedup_mean:.2f} ± {row.speedup_sd:.2f}× "
                f"| {row.max_abs_score_error:.3e} | {row.min_argmax_agreement:.6f} |\n"
            )

    print(summary.to_string(index=False, float_format=lambda x: f"{x:.6g}"))
    print(f"Wrote {prefix}_summary.csv, {prefix}_paired.csv, and {prefix}_table.md")


if __name__ == "__main__":
    main()
