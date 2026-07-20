#!/usr/bin/env python3
"""Re-analyse packaged results for reviewer-facing evidence additions.

The script is intentionally read-only with respect to the publisher package. It
writes auditable CSV/JSON artefacts to submission_asset_update_work/evidence.
"""

from __future__ import annotations

import csv
import glob
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats


HERE = Path(__file__).resolve().parent
PACKAGED_REPO = (
    HERE.parent
    if HERE.name == "analysis" and (HERE.parent / "results" / "main_internal").exists()
    else None
)
if PACKAGED_REPO is not None:
    REPO = PACKAGED_REPO
    OUT = REPO / "results" / "reanalysis"
else:
    REPO = HERE.parent
    OUT = HERE / "evidence"
OUT.mkdir(parents=True, exist_ok=True)


def jsonl_rows(pattern: str):
    for filename in sorted(glob.glob(str(REPO / pattern))):
        with open(filename, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def write_csv(name: str, rows: list[dict], fields: list[str] | None = None):
    if not rows:
        return
    fields = fields or list(rows[0])
    with open(OUT / name, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def equivalence_analysis():
    rows = list(jsonl_rows("results/main_internal/*.jsonl"))
    method_map = {
        "MainGAM-Exact": "Exact-GAM",
        "DenseVector-MainGA": "Dense-GAM",
    }
    grouped = defaultdict(list)
    for row in rows:
        if row.get("method") in method_map:
            grouped[(row["dataset"], method_map[row["method"]])].append(float(row["acc"]))

    dataset_rows = []
    for dataset in sorted({key[0] for key in grouped}):
        exact = np.mean(grouped[(dataset, "Exact-GAM")])
        dense = np.mean(grouped[(dataset, "Dense-GAM")])
        dataset_rows.append(
            {
                "dataset": dataset,
                "exact_accuracy": exact,
                "dense_accuracy": dense,
                "dense_minus_exact": dense - exact,
                "n_exact_fold_runs": len(grouped[(dataset, "Exact-GAM")]),
                "n_dense_fold_runs": len(grouped[(dataset, "Dense-GAM")]),
            }
        )
    write_csv("EQUIV_dataset_differences.csv", dataset_rows)

    diffs = np.array([row["dense_minus_exact"] for row in dataset_rows], dtype=float)
    mean = float(diffs.mean())
    sd = float(diffs.std(ddof=1))
    se = sd / math.sqrt(len(diffs))
    rng = np.random.default_rng(20260719)
    bootstrap_means = rng.choice(diffs, size=(200_000, len(diffs)), replace=True).mean(axis=1)
    boot95 = np.quantile(bootstrap_means, [0.025, 0.975])
    t90 = stats.t.ppf(0.95, len(diffs) - 1)
    ci90 = (mean - t90 * se, mean + t90 * se)
    wilcoxon = stats.wilcoxon(diffs, alternative="two-sided", zero_method="wilcox")

    margins = []
    for margin in (0.005, 0.01):
        # TOST on 15 paired dataset-level mean differences.
        t_lower = (mean + margin) / se
        p_lower = 1.0 - stats.t.cdf(t_lower, len(diffs) - 1)
        t_upper = (mean - margin) / se
        p_upper = stats.t.cdf(t_upper, len(diffs) - 1)
        p_tost = max(float(p_lower), float(p_upper))
        margins.append(
            {
                "margin": margin,
                "p_lower": float(p_lower),
                "p_upper": float(p_upper),
                "p_tost": p_tost,
                "equivalent_at_alpha_0_05": p_tost < 0.05,
            }
        )

    result = {
        "unit_of_analysis": "paired dataset-level mean accuracy (15 datasets)",
        "difference_definition": "Dense-GAM minus Exact-GAM",
        "n_datasets": len(diffs),
        "mean_difference": mean,
        "sample_sd": sd,
        "bootstrap_95_ci": [float(x) for x in boot95],
        "t_90_ci": [float(x) for x in ci90],
        "wilcoxon_statistic": float(wilcoxon.statistic),
        "wilcoxon_p": float(wilcoxon.pvalue),
        "bootstrap_seed": 20260719,
        "bootstrap_resamples": 200_000,
        "tost_sensitivity": margins,
        "interpretation_note": (
            "The margins are post-hoc sensitivity thresholds, not prospectively "
            "registered margins. Algebraic equivalence remains a property of the "
            "matched operator inputs, whereas this analysis concerns observed accuracy."
        ),
    }
    (OUT / "EQUIV_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def jaccard(a, b):
    a, b = set(a), set(b)
    union = len(a | b)
    return len(a & b) / union if union else 1.0


def kuncheva(a, b, universe_size):
    a, b = set(a), set(b)
    k = min(len(a), len(b))
    if k == 0 or universe_size <= k:
        return float("nan")
    return (len(a & b) - k * k / universe_size) / (k - k * k / universe_size)


def stability_decomposition():
    rows = [r for r in jsonl_rows("results/strong_baselines/*.jsonl") if r.get("selected_original_idx")]
    by_key = {(r["dataset"], r["method"], int(r["run"]), int(r["fold"])): r for r in rows}
    datasets = sorted({r["dataset"] for r in rows})
    methods = sorted({r["method"] for r in rows})
    details = []

    # Same fold, different seeds/runs: isolates optimizer or selector randomness while
    # holding the outer split index fixed under the packaged repeated-CV protocol.
    for dataset in datasets:
        for method in methods:
            relevant = [r for r in rows if r["dataset"] == dataset and r["method"] == method]
            if not relevant:
                continue
            universe = int(relevant[0]["D_orig"])
            for fold in sorted({int(r["fold"]) for r in relevant}):
                fold_rows = sorted(
                    [r for r in relevant if int(r["fold"]) == fold], key=lambda r: int(r["run"])
                )
                for left, right in itertools.combinations(fold_rows, 2):
                    details.append(
                        {
                            "perturbation": "same_fold_different_seed",
                            "dataset": dataset,
                            "method": method,
                            "anchor": f"fold_{fold}",
                            "pair": f"run_{left['run']}_vs_{right['run']}",
                            "jaccard": jaccard(left["selected_original_idx"], right["selected_original_idx"]),
                            "kuncheva": kuncheva(
                                left["selected_original_idx"], right["selected_original_idx"], universe
                            ),
                        }
                    )

            # Different folds within the same run: isolates training-set perturbation
            # conditional on the run identifier/random seed.
            for run in sorted({int(r["run"]) for r in relevant}):
                run_rows = sorted(
                    [r for r in relevant if int(r["run"]) == run], key=lambda r: int(r["fold"])
                )
                for left, right in itertools.combinations(run_rows, 2):
                    details.append(
                        {
                            "perturbation": "same_seed_different_fold",
                            "dataset": dataset,
                            "method": method,
                            "anchor": f"run_{run}",
                            "pair": f"fold_{left['fold']}_vs_{right['fold']}",
                            "jaccard": jaccard(left["selected_original_idx"], right["selected_original_idx"]),
                            "kuncheva": kuncheva(
                                left["selected_original_idx"], right["selected_original_idx"], universe
                            ),
                        }
                    )
    write_csv("STABILITY_decomposed_pairs.csv", details)

    by_dsm = defaultdict(list)
    for row in details:
        by_dsm[(row["perturbation"], row["dataset"], row["method"])].append(row)
    dataset_summary = []
    for (perturbation, dataset, method), group in sorted(by_dsm.items()):
        dataset_summary.append(
            {
                "perturbation": perturbation,
                "dataset": dataset,
                "method": method,
                "n_pairs": len(group),
                "mean_jaccard": float(np.mean([g["jaccard"] for g in group])),
                "mean_kuncheva": float(np.nanmean([g["kuncheva"] for g in group])),
            }
        )
    write_csv("STABILITY_by_dataset_method.csv", dataset_summary)

    macro = []
    by_pm = defaultdict(list)
    for row in dataset_summary:
        by_pm[(row["perturbation"], row["method"])].append(row)
    for (perturbation, method), group in sorted(by_pm.items()):
        macro.append(
            {
                "perturbation": perturbation,
                "method": method,
                "n_datasets": len(group),
                "macro_jaccard": float(np.mean([g["mean_jaccard"] for g in group])),
                "macro_kuncheva": float(np.mean([g["mean_kuncheva"] for g in group])),
            }
        )
    write_csv("STABILITY_macro_by_method.csv", macro)
    return macro


def timing_audit():
    details = []
    fixed_cohort = {"DLBCL", "arcene", "Lung", "CrohnDisease"}
    files = [
        (path, "base")
        for path in sorted(glob.glob(str(REPO / "results/diagnostics/E3_pool*.jsonl")))
    ] + [
        (path, "lsh_t8b16")
        for path in sorted(glob.glob(str(REPO / "results/diagnostics/E3_LSH_t8b16_pool*.jsonl")))
    ]
    for filename, source in files:
        stem = Path(filename).stem
        requested_pool = int(stem.rsplit("pool", 1)[1])
        with open(filename, encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        for r in rows:
            if r["dataset"] not in fixed_cohort:
                continue
            is_lsh = r["method"] == "LSH-SparseVector-MainGA"
            if (source == "base" and is_lsh) or (source == "lsh_t8b16" and not is_lsh):
                continue
            details.append({
                "requested_pool": requested_pool,
                "dataset": r["dataset"],
                "method": r["method"],
                "run": r["run"],
                "fold": r["fold"],
                "D_raw": r.get("D_raw"),
                "D_pool": r.get("D_pool"),
                "graph_build_time_s": r.get("graph_build_time_s", float("nan")),
                "operator_time_s": r.get("operator_time_s", float("nan")),
                "inner_eval_time_s": r.get("inner_eval_time_s", float("nan")),
                "score_time_s": r.get("score_time_s", float("nan")),
                "wall_time_s": r.get("wall_time_s", float("nan")),
                "peak_memory_mb": r.get("peak_memory_mb", float("nan")),
                "graph_n_edges_directed": r.get("graph_n_edges_directed"),
                "graph_density": r.get("graph_density"),
            })
    write_csv("TIMING_E3_records.csv", details)
    grouped = defaultdict(list)
    for row in details:
        grouped[(int(row["requested_pool"]), row["method"])].append(row)
    summary = []
    for (pool, method), group in sorted(grouped.items()):
        out = {
            "requested_pool": pool,
            "mean_actual_D_pool": float(np.mean([g["D_pool"] for g in group])),
            "datasets": ";".join(sorted({g["dataset"] for g in group})),
            "method": method,
            "n_fold_runs": len(group),
        }
        for field in (
            "graph_build_time_s",
            "operator_time_s",
            "inner_eval_time_s",
            "score_time_s",
            "wall_time_s",
            "peak_memory_mb",
            "graph_n_edges_directed",
            "graph_density",
        ):
            vals = np.array([float(g[field]) for g in group if g[field] is not None], dtype=float)
            finite = vals[np.isfinite(vals)]
            out[f"mean_{field}"] = float(np.mean(finite)) if finite.size else None
            out[f"median_{field}"] = float(np.median(finite)) if finite.size else None
        summary.append(out)
    write_csv("TIMING_E3_summary.csv", summary)
    return summary


def main():
    equiv = equivalence_analysis()
    stability = stability_decomposition()
    timing = timing_audit()
    digest = {
        "equivalence": equiv,
        "dense_stability": [r for r in stability if r["method"] == "DenseVector-MainGA"],
        "timing_rows": timing,
    }
    (OUT / "REVIEW_EVIDENCE_DIGEST.json").write_text(
        json.dumps(digest, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(digest, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
