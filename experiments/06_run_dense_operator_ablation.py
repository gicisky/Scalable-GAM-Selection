#!/usr/bin/env python3
"""Independent dense-operator ablation using a fixed query trace.

The experiment isolates one change only:

    candidate-wise Python loop  vs  batched dense score_candidates()

For every outer-training fold, the script constructs one fold-safe candidate
pool and one dense graph, generates a deterministic sequence of candidate and
context queries, and replays the identical sequence through both operators.
It reports timing, maximum score error, and selected-candidate agreement.

The timed region excludes CSV loading, preprocessing, relevance estimation,
candidate-pool construction, dense-graph construction, and trace generation.
BLAS thread counts should be fixed by the launcher for reproducible timing.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from run_sparse_gam import (
    compute_relevance,
    dense_abs_corr,
    load_csv_dataset,
    load_optional_relief,
    parse_dataset_specs,
    resolve_data_dir,
    resolve_dataset_path,
    stable_int,
)
from vectorized_ops import score_candidates


@dataclass(frozen=True)
class ScoreQuery:
    candidates: np.ndarray
    context: np.ndarray


def loop_scores(
    graph: np.ndarray,
    relevance: np.ndarray,
    candidates: Sequence[int],
    context: Sequence[int],
    lambda_red: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Candidate-wise reference matching score_candidates without tie jitter."""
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


def batched_scores(
    graph: np.ndarray,
    relevance: np.ndarray,
    candidates: Sequence[int],
    context: Sequence[int],
    lambda_red: float,
) -> Tuple[np.ndarray, np.ndarray]:
    return score_candidates(
        graph,
        relevance,
        candidates,
        context,
        lambda_red=lambda_red,
        normalize_penalty=False,
        random_tie_break=False,
    )


def make_trace(
    p: int,
    n_queries: int,
    candidate_count: int,
    context_size: int,
    seed: int,
) -> List[ScoreQuery]:
    if candidate_count + context_size > p:
        candidate_count = max(1, p - context_size)
    rng = np.random.default_rng(seed)
    trace: List[ScoreQuery] = []
    for _ in range(n_queries):
        ids = rng.choice(p, size=candidate_count + context_size, replace=False)
        context = np.sort(ids[:context_size]).astype(np.int32)
        candidates = np.sort(ids[context_size:]).astype(np.int32)
        trace.append(ScoreQuery(candidates=candidates, context=context))
    return trace


def validate_trace(
    graph: np.ndarray,
    relevance: np.ndarray,
    trace: Iterable[ScoreQuery],
    lambda_red: float,
) -> Tuple[float, float, int]:
    max_error = 0.0
    agreements = 0
    total = 0
    for query in trace:
        loop, cand_l = loop_scores(graph, relevance, query.candidates, query.context, lambda_red)
        batch, cand_b = batched_scores(graph, relevance, query.candidates, query.context, lambda_red)
        if not np.array_equal(cand_l, cand_b):
            raise AssertionError("Candidate alignment differs between operators")
        error = float(np.max(np.abs(loop.astype(np.float64) - batch.astype(np.float64))))
        max_error = max(max_error, error)
        agreements += int(np.argmax(loop) == np.argmax(batch))
        total += 1
    return max_error, agreements / max(total, 1), total


def time_replay(fn, graph, relevance, trace, lambda_red) -> Tuple[float, float]:
    checksum = np.float64(0.0)
    start = time.perf_counter()
    for query in trace:
        scores, _ = fn(graph, relevance, query.candidates, query.context, lambda_red)
        checksum += np.float64(scores[int(np.argmax(scores))])
    elapsed = time.perf_counter() - start
    return float(elapsed), float(checksum)


def write_jsonl(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="AUTO")
    parser.add_argument(
        "--datasets", nargs="+", required=True,
        help="Items such as arcene=arcene(200,10000).csv",
    )
    parser.add_argument("--filter-dir", default=os.environ.get("FILTER_DIR", "NONE"))
    parser.add_argument("--label-col", default="last", choices=["last", "first"])
    parser.add_argument("--scoring", default="mi_relief", choices=["mi", "mi_f", "mi_relief"])
    parser.add_argument("--pool-size", type=int, default=1000)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--runs", type=int, default=1, help="Independent outer-split repetitions")
    parser.add_argument("--run-offset", type=int, default=0)
    parser.add_argument("--N", type=int, default=20, help="Population-budget factor")
    parser.add_argument("--T", type=int, default=30, help="Generation-budget factor")
    parser.add_argument("--queries", type=int, default=None, help="Override N*T fixed operator calls")
    parser.add_argument("--candidate-count", type=int, default=400)
    parser.add_argument("--context-size", type=int, default=10)
    parser.add_argument("--lambda-red", type=float, default=0.6)
    parser.add_argument("--timing-repeats", type=int, default=5)
    parser.add_argument("--warmup-repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mi-random-state", type=int, default=42)
    parser.add_argument("--out", required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.data_dir = resolve_data_dir(args.data_dir)
    specs = parse_dataset_specs(args.datasets)
    relief_fn = load_optional_relief(args.filter_dir)
    out = Path(args.out).expanduser().resolve()
    if args.overwrite and out.exists():
        out.unlink()

    n_queries = args.queries if args.queries is not None else args.N * args.T
    print(
        f"Dense operator ablation | datasets={list(specs)} | folds={args.folds} "
        f"| runs={args.runs} | queries/fold={n_queries} | repeats={args.timing_repeats}",
        flush=True,
    )

    for run in range(args.run_offset, args.run_offset + args.runs):
        for dataset, filename in specs.items():
            data_path = resolve_dataset_path(args.data_dir, filename)
            X_raw, y = load_csv_dataset(data_path, label_col=args.label_col)
            outer_seed = args.seed + run * 1009 + stable_int(dataset)
            outer = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=outer_seed)

            for fold, (train, _) in enumerate(outer.split(X_raw, y)):
                fold_seed = outer_seed + fold * 37
                scaler = MinMaxScaler()
                X_train = scaler.fit_transform(X_raw[train]).astype(np.float32)
                y_train = y[train]
                relevance_full = compute_relevance(
                    X_train, y_train, args.scoring, relief_fn,
                    random_state=args.mi_random_state,
                )
                pool_size = min(args.pool_size, X_train.shape[1])
                pool = np.argsort(-relevance_full)[:pool_size]
                X_pool = X_train[:, pool]
                relevance = relevance_full[pool].astype(np.float32)
                graph = dense_abs_corr(X_pool).astype(np.float32, copy=False)
                trace = make_trace(
                    pool_size, n_queries, args.candidate_count,
                    args.context_size, fold_seed,
                )

                max_error, agreement, validated = validate_trace(
                    graph, relevance, trace, args.lambda_red,
                )

                # Warm both paths before alternating timed repeats.
                warm = trace[: min(len(trace), max(1, args.warmup_repeats * 10))]
                time_replay(loop_scores, graph, relevance, warm, args.lambda_red)
                time_replay(batched_scores, graph, relevance, warm, args.lambda_red)

                rows = []
                for repeat in range(args.timing_repeats):
                    order = ("loop", "batched") if repeat % 2 == 0 else ("batched", "loop")
                    timings = {}
                    checksums = {}
                    for method in order:
                        fn = loop_scores if method == "loop" else batched_scores
                        timings[method], checksums[method] = time_replay(
                            fn, graph, relevance, trace, args.lambda_red,
                        )
                    if not np.isclose(checksums["loop"], checksums["batched"], rtol=1e-6, atol=1e-6):
                        raise AssertionError("Timed replay checksums differ")
                    common = {
                        "experiment": "dense_operator_ablation_v1",
                        "dataset": dataset,
                        "data_path": data_path,
                        "run": run,
                        "fold": fold,
                        "repeat": repeat,
                        "n_samples": int(X_raw.shape[0]),
                        "D_raw": int(X_raw.shape[1]),
                        "D_pool": int(pool_size),
                        "N": int(args.N),
                        "T": int(args.T),
                        "n_queries": int(n_queries),
                        "candidate_count": int(len(trace[0].candidates)),
                        "context_size": int(len(trace[0].context)),
                        "lambda_red": float(args.lambda_red),
                        "scoring": args.scoring,
                        "fold_seed": int(fold_seed),
                        "max_abs_score_error": float(max_error),
                        "argmax_agreement": float(agreement),
                        "validated_queries": int(validated),
                        "early_stop_enabled": False,
                        "graph_kind": "dense_abs_pearson",
                        "graph_dtype": str(graph.dtype),
                        "python": sys.version.split()[0],
                        "numpy": np.__version__,
                        "platform": platform.platform(),
                    }
                    rows.extend([
                        {**common, "method": "Loop-Dense", "time_s": timings["loop"], "checksum": checksums["loop"]},
                        {**common, "method": "Batched-Dense", "time_s": timings["batched"], "checksum": checksums["batched"]},
                    ])
                write_jsonl(out, rows)
                loop_mean = np.mean([r["time_s"] for r in rows if r["method"] == "Loop-Dense"])
                batch_mean = np.mean([r["time_s"] for r in rows if r["method"] == "Batched-Dense"])
                print(
                    f"[{dataset} run={run} fold={fold}] loop={loop_mean:.4f}s "
                    f"batch={batch_mean:.4f}s speedup={loop_mean / batch_mean:.2f}x "
                    f"max_error={max_error:.3e} agreement={agreement:.6f}",
                    flush=True,
                )

    print(f"Wrote {out}", flush=True)


if __name__ == "__main__":
    main()
