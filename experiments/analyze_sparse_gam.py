#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analyze Sparse-GAM JSONL experiment outputs and generate tables/figures."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

try:
    from scipy.stats import wilcoxon
except Exception:
    wilcoxon = None

import matplotlib.pyplot as plt


def read_jsonl(paths: List[str]) -> pd.DataFrame:
    rows = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    return pd.DataFrame(rows)


def safe_mean(s):
    return pd.to_numeric(s, errors="coerce").mean()


def choose_baseline(methods, requested="auto"):
    methods = list(methods)
    if requested and requested != "auto":
        return requested if requested in methods else None
    for cand in ["MainGAM-Exact", "GAM-Original", "DenseLoop-GA", "DenseGAM"]:
        if cand in methods:
            return cand
    return methods[0] if methods else None


def summarize(df: pd.DataFrame, out_dir: str, baseline: str = "auto") -> None:
    os.makedirs(out_dir, exist_ok=True)
    df_ok = df[df.get("error").isna()] if "error" in df.columns else df.copy()
    df.to_csv(os.path.join(out_dir, "all_rows.csv"), index=False)
    df_ok.to_csv(os.path.join(out_dir, "ok_rows.csv"), index=False)

    metrics = [c for c in ["acc", "f1_macro", "auc", "pair_red_X", "graph_red", "module_dup", "module_coverage", "module_entropy", "wall_time_s", "peak_memory_mb", "effective_iterations"] if c in df_ok.columns]
    summary = df_ok.groupby("method")[metrics].agg(["mean", "std", "count"])
    summary.to_csv(os.path.join(out_dir, "method_summary.csv"))

    by_dataset = df_ok.groupby(["dataset", "method"])[metrics].mean().reset_index()
    by_dataset.to_csv(os.path.join(out_dir, "dataset_method_mean.csv"), index=False)

    # Baseline-vs-methods delta/speedup per dataset.
    pivot_acc = by_dataset.pivot(index="dataset", columns="method", values="acc") if "acc" in by_dataset else pd.DataFrame()
    pivot_time = by_dataset.pivot(index="dataset", columns="method", values="wall_time_s") if "wall_time_s" in by_dataset else pd.DataFrame()
    base = choose_baseline(pivot_acc.columns if not pivot_acc.empty else [], baseline)
    if base is not None and base in pivot_acc.columns:
        rows = []
        for m in pivot_acc.columns:
            if m == base:
                continue
            common = pivot_acc[[base, m]].dropna()
            common_t = pivot_time[[base, m]].dropna() if not pivot_time.empty and m in pivot_time.columns and base in pivot_time.columns else pd.DataFrame()
            row = {"baseline": base, "method": m, "n_datasets": len(common)}
            if len(common):
                row["delta_acc_mean"] = float((common[m] - common[base]).mean())
                row["delta_acc_std"] = float((common[m] - common[base]).std())
                if wilcoxon is not None and len(common) >= 3:
                    try:
                        row[f"wilcoxon_p_acc_vs_{base}"] = float(wilcoxon(common[m], common[base]).pvalue)
                    except Exception:
                        row[f"wilcoxon_p_acc_vs_{base}"] = np.nan
            if len(common_t):
                row["speedup_mean"] = float((common_t[base] / (common_t[m] + 1e-12)).mean())
                row["speedup_median"] = float((common_t[base] / (common_t[m] + 1e-12)).median())
            rows.append(row)
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, "baseline_delta_speedup.csv"), index=False)

    make_figures(by_dataset, out_dir, baseline=baseline)


def make_figures(by_dataset: pd.DataFrame, out_dir: str, baseline: str = "auto") -> None:
    if by_dataset.empty:
        return
    # Figure 1: speedup vs selected baseline.
    if {"dataset", "method", "wall_time_s"}.issubset(by_dataset.columns):
        piv = by_dataset.pivot(index="dataset", columns="method", values="wall_time_s")
        base = choose_baseline(piv.columns, baseline)
        if base is not None and base in piv.columns:
            speed = piv.apply(lambda col: piv[base] / (col + 1e-12))
            speed = speed.drop(columns=[base], errors="ignore")
            if not speed.empty:
                means = speed.mean().sort_values()
                plt.figure(figsize=(7.5, max(3, 0.35 * len(means))))
                plt.barh(means.index.astype(str), means.values)
                plt.xlabel(f"Mean speedup vs {base}")
                plt.title("Runtime speedup by method")
                plt.tight_layout()
                plt.savefig(os.path.join(out_dir, "fig_speedup_vs_baseline.png"), dpi=300)
                plt.close()

    # Figure 2: accuracy-speed tradeoff.
    if {"method", "acc", "wall_time_s"}.issubset(by_dataset.columns):
        g = by_dataset.groupby("method")[["acc", "wall_time_s", "pair_red_X"]].mean(numeric_only=True).reset_index()
        if not g.empty:
            plt.figure(figsize=(6.5, 4.8))
            plt.scatter(g["wall_time_s"], g["acc"])
            for _, r in g.iterrows():
                plt.annotate(str(r["method"]), (r["wall_time_s"], r["acc"]), fontsize=8, xytext=(4, 3), textcoords="offset points")
            plt.xlabel("Mean wall-time per fold (s)")
            plt.ylabel("Mean accuracy")
            plt.title("Accuracy-runtime trade-off")
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, "fig_accuracy_runtime_tradeoff.png"), dpi=300)
            plt.close()

    # Figure 3: pool-size scalability if present.
    if {"D_pool", "method", "wall_time_s"}.issubset(by_dataset.columns):
        g = by_dataset.groupby(["D_pool", "method"])["wall_time_s"].mean().reset_index()
        if g["D_pool"].nunique() > 1:
            plt.figure(figsize=(7, 4.6))
            for m, sub in g.groupby("method"):
                sub = sub.sort_values("D_pool")
                plt.plot(sub["D_pool"], sub["wall_time_s"], marker="o", label=m)
            plt.xlabel("Candidate-pool size")
            plt.ylabel("Mean wall-time per fold (s)")
            plt.title("Scalability with candidate-pool size")
            plt.legend(fontsize=8)
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, "fig_pool_scalability.png"), dpi=300)
            plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--baseline", default="auto", help="Baseline method for delta/speedup: auto, MainGAM-Exact, GAM-Original, DenseLoop-GA, ...")
    args = ap.parse_args()
    df = read_jsonl(args.inputs)
    summarize(df, args.out_dir, baseline=args.baseline)
    print(f"Saved analysis to {args.out_dir}")


if __name__ == "__main__":
    main()
