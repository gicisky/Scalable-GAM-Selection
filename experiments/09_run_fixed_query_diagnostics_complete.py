#!/usr/bin/env python3
"""Complete fixed-query diagnostics for the Scalable-GAM supplement.

This script extends the retained P3 replay without changing its scoring rule.
It exports:

1. one row per fixed query (9,000 rows for the paper configuration),
2. paired 600-query loop/batched timing records,
3. a separate candidate-count scaling replay.

The fixed-query experiment and the candidate-count scaling experiment are kept
separate so that the paper's 9,000-query fidelity claim is not conflated with
the additional timing-sensitivity diagnostic.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-root", default=str(repo_root))
    parser.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    parser.add_argument(
        "--out-dir", default=str(repo_root / "results" / "diagnostics")
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--queries", type=int, default=600)
    parser.add_argument("--candidate-count", type=int, default=400)
    parser.add_argument("--context-size", type=int, default=10)
    parser.add_argument("--pool-size", type=int, default=1000)
    parser.add_argument("--lambda-red", type=float, default=0.6)
    parser.add_argument("--timing-repeats", type=int, default=5)
    parser.add_argument("--scale-queries", type=int, default=120)
    parser.add_argument(
        "--candidate-grid", type=int, nargs="+", default=[50, 100, 200, 400, 800]
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mi-random-state", type=int, default=42)
    args = parser.parse_args()
    if not args.data_dir:
        parser.error("--data-dir is required unless DATA_DIR is set")
    return args


def append_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def loop_scores(graph, relevance, candidates, context, lambda_red):
    cand = np.unique(np.asarray(candidates, dtype=np.int32))
    ctx = np.asarray(context, dtype=np.int32)
    scores = np.empty(cand.size, dtype=np.float32)
    rel = np.asarray(relevance, dtype=np.float32)
    for i, feature in enumerate(cand):
        penalty = np.float32(0.0)
        for selected in ctx:
            penalty = np.float32(penalty + np.float32(graph[feature, selected]))
        scores[i] = np.float32(rel[feature] - np.float32(lambda_red) * penalty)
    return scores, cand


def make_trace(p: int, n_queries: int, candidate_count: int, context_size: int, seed: int):
    if candidate_count + context_size > p:
        raise ValueError("candidate_count + context_size exceeds the candidate pool")
    rng = np.random.default_rng(seed)
    trace = []
    for _ in range(n_queries):
        ids = rng.choice(p, size=candidate_count + context_size, replace=False)
        context = np.sort(ids[:context_size]).astype(np.int32)
        candidates = np.sort(ids[context_size:]).astype(np.int32)
        trace.append((candidates, context))
    return trace


def time_replay(fn, graph, relevance, trace, lambda_red):
    checksum = np.float64(0.0)
    start = time.perf_counter()
    for candidates, context in trace:
        scores, _ = fn(graph, relevance, candidates, context, lambda_red)
        checksum += np.float64(scores[int(np.argmax(scores))])
    return float(time.perf_counter() - start), float(checksum)


def main() -> None:
    args = parse_args()
    review_root = Path(args.review_root).expanduser().resolve()
    code_dir = review_root / "code"
    legacy_dir = code_dir / "legacy"
    sys.path.insert(0, str(code_dir))

    from run_sparse_gam import (  # pylint: disable=import-error,import-outside-toplevel
        compute_relevance,
        dense_abs_corr,
        load_csv_dataset,
        load_optional_relief,
        stable_int,
    )
    from vectorized_ops import score_candidates  # pylint: disable=import-error,import-outside-toplevel

    def batched_scores(graph, relevance, candidates, context, lambda_red):
        return score_candidates(
            graph,
            relevance,
            candidates,
            context,
            lambda_red=lambda_red,
            normalize_penalty=False,
            random_tie_break=False,
        )

    data_dir = Path(args.data_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    query_path = out_dir / "P3_fixed_query_per_query.csv"
    timing_path = out_dir / "P3_fixed_query_paired_timing.csv"
    scale_path = out_dir / "P3_candidate_count_scaling.csv"
    metadata_path = out_dir / "P3_complete_diagnostics_metadata.json"
    for path in (query_path, timing_path, scale_path, metadata_path):
        if path.exists():
            path.unlink()

    datasets = {
        "Arcene": "arcene(200,10000).csv",
        "Ovarian": "Ovarian(253,15154).csv",
        "CrohnDisease": "CrohnDisease(127,22283).csv",
    }
    relief_fn = load_optional_relief(str(legacy_dir))
    query_fields = [
        "dataset", "fold", "query_id", "fold_seed", "trace_seed", "D_raw", "D_pool",
        "candidate_count", "context_size", "lambda_red", "max_abs_score_error",
        "mean_abs_score_error", "argmax_agree", "loop_argmax_candidate",
        "batched_argmax_candidate",
    ]
    timing_fields = [
        "dataset", "fold", "repeat", "n_queries", "candidate_count", "context_size",
        "loop_time_s", "batched_time_s", "speedup", "loop_checksum", "batched_checksum",
    ]
    scale_fields = [
        "dataset", "fold", "candidate_count", "repeat", "n_queries", "context_size",
        "loop_time_s", "batched_time_s", "speedup", "max_abs_score_error",
        "argmax_agreement", "loop_checksum", "batched_checksum",
    ]

    total_queries = 0
    for dataset, filename in datasets.items():
        data_path = data_dir / filename
        X_raw, y = load_csv_dataset(str(data_path), label_col="last")
        outer_seed = args.seed + stable_int(dataset if dataset != "Arcene" else "arcene")
        outer = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=outer_seed)

        for fold, (train, _) in enumerate(outer.split(X_raw, y)):
            fold_seed = outer_seed + fold * 37
            scaler = MinMaxScaler()
            X_train = scaler.fit_transform(X_raw[train]).astype(np.float32)
            y_train = y[train]
            relevance_full = compute_relevance(
                X_train,
                y_train,
                "mi_relief",
                relief_fn,
                random_state=args.mi_random_state,
            )
            pool_size = min(args.pool_size, X_train.shape[1])
            pool = np.argsort(-relevance_full)[:pool_size]
            X_pool = X_train[:, pool]
            relevance = relevance_full[pool].astype(np.float32)
            graph = dense_abs_corr(X_pool).astype(np.float32, copy=False)

            trace = make_trace(
                pool_size,
                args.queries,
                args.candidate_count,
                args.context_size,
                fold_seed,
            )
            query_rows = []
            for query_id, (candidates, context) in enumerate(trace):
                loop, cand_l = loop_scores(
                    graph, relevance, candidates, context, args.lambda_red
                )
                batch, cand_b = batched_scores(
                    graph, relevance, candidates, context, args.lambda_red
                )
                if not np.array_equal(cand_l, cand_b):
                    raise AssertionError("Candidate alignment differs")
                delta = np.abs(loop.astype(np.float64) - batch.astype(np.float64))
                loop_i = int(np.argmax(loop))
                batch_i = int(np.argmax(batch))
                query_rows.append(
                    {
                        "dataset": dataset,
                        "fold": fold,
                        "query_id": query_id,
                        "fold_seed": fold_seed,
                        "trace_seed": fold_seed,
                        "D_raw": X_raw.shape[1],
                        "D_pool": pool_size,
                        "candidate_count": args.candidate_count,
                        "context_size": args.context_size,
                        "lambda_red": args.lambda_red,
                        "max_abs_score_error": float(np.max(delta)),
                        "mean_abs_score_error": float(np.mean(delta)),
                        "argmax_agree": int(loop_i == batch_i),
                        "loop_argmax_candidate": int(cand_l[loop_i]),
                        "batched_argmax_candidate": int(cand_b[batch_i]),
                    }
                )
            append_csv(query_path, query_rows, query_fields)
            total_queries += len(query_rows)

            # Warm both paths before paired, alternating whole-trace timing.
            warm = trace[:10]
            time_replay(loop_scores, graph, relevance, warm, args.lambda_red)
            time_replay(batched_scores, graph, relevance, warm, args.lambda_red)
            timing_rows = []
            for repeat in range(args.timing_repeats):
                order = ("loop", "batch") if repeat % 2 == 0 else ("batch", "loop")
                elapsed = {}
                checksums = {}
                for method in order:
                    fn = loop_scores if method == "loop" else batched_scores
                    elapsed[method], checksums[method] = time_replay(
                        fn, graph, relevance, trace, args.lambda_red
                    )
                if not np.isclose(
                    checksums["loop"], checksums["batch"], rtol=1e-6, atol=1e-6
                ):
                    raise AssertionError("Fixed-query timing checksums differ")
                timing_rows.append(
                    {
                        "dataset": dataset,
                        "fold": fold,
                        "repeat": repeat,
                        "n_queries": args.queries,
                        "candidate_count": args.candidate_count,
                        "context_size": args.context_size,
                        "loop_time_s": elapsed["loop"],
                        "batched_time_s": elapsed["batch"],
                        "speedup": elapsed["loop"] / elapsed["batch"],
                        "loop_checksum": checksums["loop"],
                        "batched_checksum": checksums["batch"],
                    }
                )
            append_csv(timing_path, timing_rows, timing_fields)

            scale_rows = []
            for candidate_count in args.candidate_grid:
                scale_trace = make_trace(
                    pool_size,
                    args.scale_queries,
                    candidate_count,
                    args.context_size,
                    fold_seed + candidate_count * 10007,
                )
                max_error = 0.0
                agreements = 0
                for candidates, context in scale_trace:
                    loop, cand_l = loop_scores(
                        graph, relevance, candidates, context, args.lambda_red
                    )
                    batch, cand_b = batched_scores(
                        graph, relevance, candidates, context, args.lambda_red
                    )
                    max_error = max(
                        max_error,
                        float(
                            np.max(
                                np.abs(
                                    loop.astype(np.float64) - batch.astype(np.float64)
                                )
                            )
                        ),
                    )
                    agreements += int(np.argmax(loop) == np.argmax(batch))

                warm_scale = scale_trace[:10]
                time_replay(loop_scores, graph, relevance, warm_scale, args.lambda_red)
                time_replay(batched_scores, graph, relevance, warm_scale, args.lambda_red)
                for repeat in range(args.timing_repeats):
                    order = ("loop", "batch") if repeat % 2 == 0 else ("batch", "loop")
                    elapsed = {}
                    checksums = {}
                    for method in order:
                        fn = loop_scores if method == "loop" else batched_scores
                        elapsed[method], checksums[method] = time_replay(
                            fn, graph, relevance, scale_trace, args.lambda_red
                        )
                    if not np.isclose(
                        checksums["loop"], checksums["batch"], rtol=1e-6, atol=1e-6
                    ):
                        raise AssertionError("Scale timing checksums differ")
                    scale_rows.append(
                        {
                            "dataset": dataset,
                            "fold": fold,
                            "candidate_count": candidate_count,
                            "repeat": repeat,
                            "n_queries": args.scale_queries,
                            "context_size": args.context_size,
                            "loop_time_s": elapsed["loop"],
                            "batched_time_s": elapsed["batch"],
                            "speedup": elapsed["loop"] / elapsed["batch"],
                            "max_abs_score_error": max_error,
                            "argmax_agreement": agreements / len(scale_trace),
                            "loop_checksum": checksums["loop"],
                            "batched_checksum": checksums["batch"],
                        }
                    )
            append_csv(scale_path, scale_rows, scale_fields)

            fold_speedup = np.mean([row["speedup"] for row in timing_rows])
            fold_error = max(row["max_abs_score_error"] for row in query_rows)
            fold_agreement = np.mean([row["argmax_agree"] for row in query_rows])
            print(
                f"{dataset} fold={fold}: queries={len(query_rows)} "
                f"speedup={fold_speedup:.2f}x max_error={fold_error:.3e} "
                f"agreement={fold_agreement:.6f}",
                flush=True,
            )

    metadata = {
        "experiment": "P3_complete_fixed_query_diagnostics_v1",
        "fixed_query_total": total_queries,
        "datasets": datasets,
        "folds": args.folds,
        "queries_per_fold": args.queries,
        "candidate_count": args.candidate_count,
        "context_size": args.context_size,
        "pool_size": args.pool_size,
        "lambda_red": args.lambda_red,
        "timing_repeats": args.timing_repeats,
        "candidate_grid": args.candidate_grid,
        "scale_queries_per_fold_and_size": args.scale_queries,
        "seed": args.seed,
        "mi_random_state": args.mi_random_state,
        "python": sys.version,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "blas_thread_environment": {
            key: os.environ.get(key)
            for key in [
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OMP_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            ]
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Wrote diagnostics to {out_dir}")


if __name__ == "__main__":
    main()
