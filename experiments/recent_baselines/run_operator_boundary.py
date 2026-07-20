#!/usr/bin/env python3
"""Measure pure graph-operator scale boundaries without optimizer/classifier work."""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT.parent
sys.path.insert(0, str(CODE))

import numpy as np
from scipy import sparse

from sparse_corr_graph import build_sparse_corr_graph, graph_summary, standardize_columns
from vectorized_ops import score_candidates


def storage_bytes(graph):
    if sparse.issparse(graph):
        graph = graph.tocsr()
        return int(graph.data.nbytes + graph.indices.nbytes + graph.indptr.nbytes)
    return int(np.asarray(graph).nbytes)


def make_queries(rng, p, n_queries, context_size, candidate_count):
    contexts, candidates = [], []
    draw = context_size + candidate_count
    for _ in range(n_queries):
        ids = rng.choice(p, size=draw, replace=False).astype(np.int32)
        contexts.append(ids[:context_size])
        candidates.append(ids[context_size:])
    return contexts, candidates


def loop_scores(graph, relevance, candidates, selected, lam):
    candidates = np.sort(np.asarray(candidates, dtype=np.int32))
    out = np.empty(len(candidates), dtype=np.float32)
    for i, c in enumerate(candidates):
        penalty = np.asarray(graph[c, selected]).sum(dtype=np.float32) / max(1, len(selected))
        out[i] = relevance[c] - lam * penalty
    return out


def batch_scores(graph, relevance, candidates, selected, lam):
    values, aligned = score_candidates(
        graph, relevance, candidates, selected,
        lambda_red=lam, normalize_penalty=True, random_tie_break=False,
    )
    if not np.array_equal(aligned, np.sort(candidates)):
        raise RuntimeError("candidate alignment changed unexpectedly")
    return values


def benchmark(score_fn, graph, relevance, contexts, candidates, lam, repeats, warmups):
    for _ in range(warmups):
        score_fn(graph, relevance, candidates[0], contexts[0], lam)
    elapsed, decisions, score_sets = [], None, None
    for rep in range(repeats):
        t0 = time.perf_counter()
        current_decisions, current_scores = [], []
        for sel, cand in zip(contexts, candidates):
            scores = score_fn(graph, relevance, cand, sel, lam)
            current_scores.append(scores)
            current_decisions.append(int(np.sort(cand)[int(np.argmax(scores))]))
        elapsed.append(time.perf_counter() - t0)
        if rep == 0:
            decisions = np.asarray(current_decisions, dtype=np.int32)
            score_sets = current_scores
    return float(np.median(elapsed)), decisions, score_sets, elapsed


def append_jsonl(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def row_for(path_name, p, n, q, cand_n, context_n, build_s, graph, query_result,
            exact_decisions, exact_scores, args, extra=None):
    query_s, decisions, score_sets, repeats = query_result
    total_candidates = q * cand_n
    if exact_decisions is None:
        agreement = 1.0
        max_error = 0.0
    else:
        agreement = float(np.mean(decisions == exact_decisions))
        max_error = float(max(
            np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))
            for a, b in zip(score_sets, exact_scores)
        ))
    row = {
        "status": "ok", "path": path_name, "p": int(p), "n_samples": int(n),
        "queries": int(q), "candidate_count": int(cand_n), "context_size": int(context_n),
        "dtype": "float32", "build_time_s": float(build_s),
        "query_time_median_s": float(query_s), "query_time_repeats_s": repeats,
        "queries_per_s": float(q / query_s),
        "candidate_scores_per_s": float(total_candidates / query_s),
        "graph_storage_bytes": storage_bytes(graph),
        "decision_agreement_vs_dense_batch": agreement,
        "max_abs_score_error_vs_dense_batch": max_error,
        "lambda_red": args.lambda_red, "penalty_aggregation": "mean_over_context",
        "seed": args.seed,
        "python": platform.python_version(), "numpy": np.__version__,
    }
    if sparse.issparse(graph):
        row.update({
            "nnz": int(graph.nnz),
            "density": float(graph.nnz / max(1, p * (p - 1))),
        })
    if extra:
        row.update(extra)
    return row


def run(args):
    out = Path(args.out).expanduser().resolve()
    for p in args.feature_sizes:
        dense_gb = p * p * np.dtype(np.float32).itemsize / 2**30
        if dense_gb > args.max_dense_gb:
            append_jsonl(out, {
                "status": "skipped_memory_gate", "p": p,
                "estimated_dense_gb": dense_gb, "max_dense_gb": args.max_dense_gb,
            })
            print(f"p={p}: skipped by dense-memory gate ({dense_gb:.2f} GiB)", flush=True)
            continue
        rng = np.random.default_rng(args.seed + p)
        X = rng.normal(size=(args.n_samples, p)).astype(np.float32)
        # Add reproducible correlated groups without changing the requested p.
        for start in range(0, min(p, args.correlated_features), args.group_size):
            stop = min(start + args.group_size, p)
            latent = rng.normal(size=(args.n_samples, 1)).astype(np.float32)
            X[:, start:stop] = latent + args.group_noise * rng.normal(
                size=(args.n_samples, stop - start)).astype(np.float32)
        relevance = rng.uniform(0, 1, size=p).astype(np.float32)
        candidate_count = min(
            p - args.context_size,
            args.candidate_cap,
            max(args.candidate_floor, int(math.ceil(p * args.candidate_fraction))),
        )
        contexts, candidates = make_queries(
            rng, p, args.queries, args.context_size, candidate_count,
        )

        t0 = time.perf_counter()
        Xz = standardize_columns(X)
        dense = np.abs(Xz.T @ Xz).astype(np.float32, copy=False)
        np.fill_diagonal(dense, 0.0)
        dense_build_s = time.perf_counter() - t0

        dense_batch = benchmark(
            batch_scores, dense, relevance, contexts, candidates,
            args.lambda_red, args.repeats, args.warmups,
        )
        exact_decisions, exact_scores = dense_batch[1], dense_batch[2]
        dense_row = row_for(
            "dense_batch", p, args.n_samples, args.queries, candidate_count,
            args.context_size, dense_build_s, dense, dense_batch, None, None, args,
            {"estimated_dense_gb": dense_gb},
        )
        append_jsonl(out, dense_row)

        dense_loop = benchmark(
            loop_scores, dense, relevance, contexts, candidates,
            args.lambda_red, args.repeats, args.warmups,
        )
        loop_row = row_for(
            "dense_candidate_loop", p, args.n_samples, args.queries, candidate_count,
            args.context_size, dense_build_s, dense, dense_loop,
            exact_decisions, exact_scores, args,
            {"dense_batch_speedup_vs_loop": float(dense_loop[0] / dense_batch[0])},
        )
        append_jsonl(out, loop_row)

        for method, name in (("exact_block", "sparse_exact_topr"), ("lsh", "sparse_lsh_topr")):
            t0 = time.perf_counter()
            result = build_sparse_corr_graph(
                X, top_k=args.top_k, method=method, sym_mode="max",
                block_size=args.block_size, n_tables=args.lsh_tables,
                n_bits=args.lsh_bits, max_bucket_size=args.max_bucket_size,
                random_state=args.seed + p,
            )
            build_s = time.perf_counter() - t0
            query_result = benchmark(
                batch_scores, result.adj, relevance, contexts, candidates,
                args.lambda_red, args.repeats, args.warmups,
            )
            summary = {f"graph_{k}": v for k, v in graph_summary(result).items()}
            summary.update({f"metadata_{k}": v for k, v in result.metadata.items()})
            row = row_for(
                name, p, args.n_samples, args.queries, candidate_count,
                args.context_size, build_s, result.adj, query_result,
                exact_decisions, exact_scores, args, summary,
            )
            append_jsonl(out, row)
        print(
            f"p={p}: dense={dense_build_s:.3f}s, loop/batch={dense_loop[0]/dense_batch[0]:.2f}x",
            flush=True,
        )


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--feature-sizes", nargs="+", type=int, default=[500, 1000, 2000, 5000, 10000])
    p.add_argument("--n-samples", type=int, default=128)
    p.add_argument("--queries", type=int, default=1000)
    p.add_argument("--context-size", type=int, default=16)
    p.add_argument("--candidate-fraction", type=float, default=0.1)
    p.add_argument("--candidate-floor", type=int, default=128)
    p.add_argument("--candidate-cap", type=int, default=1000)
    p.add_argument("--top-k", default="sqrt")
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--lsh-tables", type=int, default=8)
    p.add_argument("--lsh-bits", type=int, default=16)
    p.add_argument("--max-bucket-size", type=int, default=256)
    p.add_argument("--lambda-red", type=float, default=0.6)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--warmups", type=int, default=2)
    p.add_argument("--max-dense-gb", type=float, default=1.0)
    p.add_argument("--correlated-features", type=int, default=500)
    p.add_argument("--group-size", type=int, default=20)
    p.add_argument("--group-noise", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=20260719)
    p.add_argument("--out", required=True)
    return p.parse_args()


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    run(parse_args())
