#!/usr/bin/env python3
"""Summarize audited MEL-Native runs without mixing them into fixed-K ranks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    rows = []
    for filename in args.inputs:
        rows.extend(json.loads(x) for x in Path(filename).open() if x.strip())
    if len(rows) != 75 or any(r.get("status") != "ok" for r in rows):
        raise SystemExit(f"Expected 75 audited MEL rows; found {len(rows)}")
    frame = pd.DataFrame(rows)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    keep = [
        "dataset", "run", "fold", "accuracy", "macro_f1", "balanced_accuracy",
        "selected_count", "selector_time_s", "outer_eval_time_s", "total_time_s",
        "rss_peak_mb", "selected_hash", "native_fitness",
    ]
    frame[keep].to_csv(out / "mel_native_fold_results.csv", index=False)
    summary = frame.groupby("dataset", as_index=False).agg(
        n=("accuracy", "size"),
        accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        balanced_accuracy_std=("balanced_accuracy", "std"),
        selected_features_mean=("selected_count", "mean"),
        selected_features_std=("selected_count", "std"),
        selector_time_mean_s=("selector_time_s", "mean"),
        selector_time_std_s=("selector_time_s", "std"),
        rss_peak_mean_mb=("rss_peak_mb", "mean"),
    )
    summary.to_csv(out / "mel_native_dataset_summary.csv", index=False)
    overall = {
        "protocol": "MEL-Native full feature space; variable-length subset",
        "datasets": int(summary.dataset.nunique()),
        "accuracy_macro_mean": float(summary.accuracy_mean.mean()),
        "macro_f1_macro_mean": float(summary.macro_f1_mean.mean()),
        "balanced_accuracy_macro_mean": float(summary.balanced_accuracy_mean.mean()),
        "selected_features_dataset_mean": float(summary.selected_features_mean.mean()),
        "selector_time_dataset_mean_s": float(summary.selector_time_mean_s.mean()),
        "ranking_note": "Not included in the fixed-K ranking.",
    }
    (out / "mel_native_overall_summary.json").write_text(
        json.dumps(overall, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print(json.dumps(overall, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
