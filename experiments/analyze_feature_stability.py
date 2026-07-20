#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analyze_feature_stability.py

Feature-selection stability analysis for Scalable-GAM / GAM-family JSONL outputs.

Input JSONL rows must contain:
  - dataset
  - method
  - selected_original_idx  (list of selected feature indices in original D space)
  - D_orig
Optional grouping fields include run, fold, baseline_scope, etc.

Outputs:
  <out_prefix>_stability_by_dataset_method.csv
  <out_prefix>_stability_macro_by_method.csv
  <out_prefix>_feature_frequency.csv
  <out_prefix>_stability_summary.json

Metrics:
  Jaccard(S_i,S_j) = |intersection| / |union|
  Kuncheva fixed-k = (r*D - k^2) / (k*(D-k))
  Generalized unequal-k variant = (r - k1*k2/D) / (min(k1,k2) - k1*k2/D)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Dict, Iterable, List, Sequence, Tuple


def read_jsonl(paths: Sequence[str]) -> List[dict]:
    rows: List[dict] = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {p}:{line_no}: {exc}") from exc
                if "error" in r:
                    continue
                if "selected_original_idx" not in r:
                    continue
                rows.append(r)
    return rows


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    u = len(a | b)
    return float(len(a & b) / u) if u else 0.0


def kuncheva(a: set, b: set, D: int) -> float:
    k1, k2 = len(a), len(b)
    if D <= 0 or k1 == 0 or k2 == 0:
        return 0.0
    r = len(a & b)
    if k1 == k2:
        k = k1
        denom = k * (D - k)
        if denom <= 0:
            return 0.0
        return float((r * D - k * k) / denom)
    expected = k1 * k2 / float(D)
    denom = min(k1, k2) - expected
    if abs(denom) < 1e-12:
        return 0.0
    return float((r - expected) / denom)


def summarize_values(vals: List[float]) -> Tuple[float, float, float, float]:
    if not vals:
        return (math.nan, math.nan, math.nan, math.nan)
    return (float(mean(vals)), float(pstdev(vals)) if len(vals) > 1 else 0.0,
            float(min(vals)), float(max(vals)))


def build_group_key(row: dict, fields: Sequence[str]) -> Tuple[str, ...]:
    return tuple(str(row.get(f, "")) for f in fields)


def write_csv(path: str, rows: List[dict], fieldnames: Sequence[str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", nargs="+", required=True, help="One or more JSONL result files.")
    ap.add_argument("--out-prefix", required=True, help="Output prefix, e.g. results/E7_stability")
    ap.add_argument("--group-fields", nargs="+", default=["dataset", "method"],
                    help="Grouping fields. Default: dataset method")
    ap.add_argument("--min-subsets", type=int, default=2)
    ap.add_argument("--top-features", type=int, default=30)
    args = ap.parse_args()

    rows = read_jsonl(args.input)
    groups: Dict[Tuple[str, ...], List[dict]] = defaultdict(list)
    for r in rows:
        groups[build_group_key(r, args.group_fields)].append(r)

    detail_rows: List[dict] = []
    freq_rows: List[dict] = []

    for key, items in sorted(groups.items()):
        subsets = [set(map(int, r["selected_original_idx"])) for r in items]
        if len(subsets) < args.min_subsets:
            continue
        D_vals = [int(r.get("D_orig", 0)) for r in items if r.get("D_orig") is not None]
        D = max(D_vals) if D_vals else 0
        pair_j, pair_k, pair_overlap = [], [], []
        for i in range(len(subsets)):
            for j in range(i + 1, len(subsets)):
                pair_j.append(jaccard(subsets[i], subsets[j]))
                pair_k.append(kuncheva(subsets[i], subsets[j], D))
                pair_overlap.append(float(len(subsets[i] & subsets[j])))
        jm, js, jmin, jmax = summarize_values(pair_j)
        km, ks, kmin, kmax = summarize_values(pair_k)
        om, os, omin, omax = summarize_values(pair_overlap)
        sizes = [len(s) for s in subsets]
        out = {f: v for f, v in zip(args.group_fields, key)}
        out.update({
            "n_subsets": len(subsets),
            "D_orig": D,
            "mean_size": float(mean(sizes)),
            "std_size": float(pstdev(sizes)) if len(sizes) > 1 else 0.0,
            "mean_jaccard": jm,
            "std_jaccard": js,
            "min_jaccard": jmin,
            "max_jaccard": jmax,
            "mean_kuncheva": km,
            "std_kuncheva": ks,
            "min_kuncheva": kmin,
            "max_kuncheva": kmax,
            "mean_overlap": om,
            "std_overlap": os,
            "min_overlap": omin,
            "max_overlap": omax,
        })
        detail_rows.append(out)

        counter: Counter = Counter()
        for s in subsets:
            counter.update(s)
        for rank, (feat, cnt) in enumerate(counter.most_common(args.top_features), 1):
            fr = {f: v for f, v in zip(args.group_fields, key)}
            fr.update({
                "rank": rank,
                "feature_idx": int(feat),
                "count": int(cnt),
                "frequency": float(cnt / len(subsets)),
            })
            freq_rows.append(fr)

    # Macro average by method when method exists in group fields.
    macro_rows: List[dict] = []
    if "method" in args.group_fields:
        method_idx = list(args.group_fields).index("method")
        by_method: Dict[str, List[dict]] = defaultdict(list)
        for r in detail_rows:
            by_method[str(r.get("method", ""))].append(r)
        for method, rs in sorted(by_method.items()):
            macro_rows.append({
                "method": method,
                "n_dataset_groups": len(rs),
                "macro_jaccard": float(mean([float(r["mean_jaccard"]) for r in rs])),
                "macro_kuncheva": float(mean([float(r["mean_kuncheva"]) for r in rs])),
                "macro_overlap": float(mean([float(r["mean_overlap"]) for r in rs])),
                "macro_size": float(mean([float(r["mean_size"]) for r in rs])),
            })

    out_prefix = args.out_prefix
    detail_path = f"{out_prefix}_stability_by_dataset_method.csv"
    macro_path = f"{out_prefix}_stability_macro_by_method.csv"
    freq_path = f"{out_prefix}_feature_frequency.csv"
    json_path = f"{out_prefix}_stability_summary.json"

    detail_fields = list(args.group_fields) + [
        "n_subsets", "D_orig", "mean_size", "std_size",
        "mean_jaccard", "std_jaccard", "min_jaccard", "max_jaccard",
        "mean_kuncheva", "std_kuncheva", "min_kuncheva", "max_kuncheva",
        "mean_overlap", "std_overlap", "min_overlap", "max_overlap",
    ]
    write_csv(detail_path, detail_rows, detail_fields)
    write_csv(macro_path, macro_rows, ["method", "n_dataset_groups", "macro_jaccard", "macro_kuncheva", "macro_overlap", "macro_size"])
    write_csv(freq_path, freq_rows, list(args.group_fields) + ["rank", "feature_idx", "count", "frequency"])
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "inputs": args.input,
            "group_fields": args.group_fields,
            "n_valid_rows": len(rows),
            "n_groups": len(detail_rows),
            "detail_csv": detail_path,
            "macro_csv": macro_path,
            "feature_frequency_csv": freq_path,
        }, f, ensure_ascii=False, indent=2)

    print(f"Valid rows: {len(rows)}")
    print(f"Groups: {len(detail_rows)}")
    print(f"Wrote: {detail_path}")
    print(f"Wrote: {macro_path}")
    print(f"Wrote: {freq_path}")
    print(f"Wrote: {json_path}")


if __name__ == "__main__":
    main()
