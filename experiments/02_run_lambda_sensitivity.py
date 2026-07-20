#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fold-safe lambda sensitivity for Dense-GAM and Sparse-GAM.

Core design
-----------
* Candidate ranking, candidate-pool construction, scaling and graph construction
  are rebuilt independently inside every outer-training fold.
* Outer and inner splits are stratified whenever class counts permit.
* All lambda values in the same run/fold/method share the same candidate pool,
  graph, initialization/search seed and data split; only ``lambda_red`` changes.
* Outputs include outer-test accuracy, inner best fitness, convergence, redundancy,
  runtime boundaries, Python-tracked allocation and sampled process RSS.

Recommended paper setting
-------------------------
Datasets: colon, 9_Tumors, arcene
lambda: 0, 0.2, 0.4, 0.6, 0.8
Methods: Dense-GAM, Sparse-GAM
Candidate pool: 1000; N=50; T=30; runs=3; outer/inner folds=5
Classifier: 5-NN, Manhattan distance, fold-local standardization
Sparse neighbors: ceil(sqrt(p)); early stopping disabled.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import threading
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import f1_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import psutil  # optional but recommended
except ImportError:  # pragma: no cover
    psutil = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from run_sparse_gam import (
    resolve_data_dir, parse_dataset_specs, resolve_dataset_path,
    load_csv_dataset, compute_relevance, load_optional_relief,
    init_population, tournament_select, dense_abs_corr,
)
from sparse_corr_graph import build_sparse_corr_graph, graph_summary
from vectorized_ops import selected_indices, vectorized_crossover, vectorized_mutation_repair
from fs_metrics import subset_pair_redundancy_from_X


def stable_hash(values: np.ndarray) -> str:
    arr = np.ascontiguousarray(values)
    return hashlib.sha256(arr.view(np.uint8)).hexdigest()[:16]


def safe_n_splits(y: np.ndarray, requested: int) -> int:
    _, counts = np.unique(y, return_counts=True)
    if counts.size < 2:
        raise ValueError("At least two classes are required.")
    n = min(int(requested), int(counts.min()))
    if n < 2:
        raise ValueError(f"Insufficient samples in the smallest class for CV: counts={counts.tolist()}")
    return n


def make_cv(y: np.ndarray, requested: int, seed: int) -> StratifiedKFold:
    return StratifiedKFold(n_splits=safe_n_splits(y, requested), shuffle=True, random_state=seed)


def make_knn_pipeline() -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("clf", KNeighborsClassifier(n_neighbors=5, metric="manhattan")),
    ])


def evaluate_subset_cv_stratified(
    X: np.ndarray,
    y: np.ndarray,
    subset: Sequence[int],
    folds: int,
    seed: int,
    cache: Dict[Tuple[int, ...], float],
) -> float:
    key = tuple(sorted(int(i) for i in subset))
    if not key:
        return 0.0
    if key in cache:
        return cache[key]
    cv = make_cv(y, folds, seed)
    score = float(np.mean(cross_val_score(make_knn_pipeline(), X[:, key], y, cv=cv, scoring="accuracy")))
    cache[key] = score
    return score


class MemoryMonitor:
    """Sample process RSS while also tracking Python allocations."""
    def __init__(self, interval: float = 0.02):
        self.interval = interval
        self.process = psutil.Process(os.getpid()) if psutil else None
        self.stop_event = threading.Event()
        self.thread = None
        self.rss_start = None
        self.rss_peak = None
        self.py_peak = 0

    def __enter__(self):
        tracemalloc.start()
        if self.process:
            self.rss_start = self.process.memory_info().rss
            self.rss_peak = self.rss_start
            def sample():
                while not self.stop_event.wait(self.interval):
                    try:
                        self.rss_peak = max(self.rss_peak, self.process.memory_info().rss)
                    except Exception:
                        break
            self.thread = threading.Thread(target=sample, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.process:
            try:
                self.rss_peak = max(self.rss_peak, self.process.memory_info().rss)
            except Exception:
                pass
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=1.0)
        _, self.py_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    def metrics(self) -> Dict[str, float | None]:
        mib = 1024.0 * 1024.0
        return {
            "python_peak_allocation_mb": self.py_peak / mib,
            "rss_start_mb": None if self.rss_start is None else self.rss_start / mib,
            "rss_peak_mb": None if self.rss_peak is None else self.rss_peak / mib,
            "rss_delta_peak_mb": None if self.rss_start is None else max(0.0, self.rss_peak - self.rss_start) / mib,
        }


def graph_bytes(graph: Any) -> int:
    if hasattr(graph, "data") and hasattr(graph, "indices") and hasattr(graph, "indptr"):
        return int(graph.data.nbytes + graph.indices.nbytes + graph.indptr.nbytes)
    return int(np.asarray(graph).nbytes)


def run_ga_lambda(
    X: np.ndarray, y: np.ndarray, relevance: np.ndarray, graph: Any, *,
    k: int, N: int, T: int, inner_folds: int, lambda_red: float, seed: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    p = X.shape[1]
    pop = init_population(p, k, relevance, N, rng)
    cache: Dict[Tuple[int, ...], float] = {}
    fit = np.array([
        evaluate_subset_cv_stratified(X, y, selected_indices(ind), inner_folds, seed, cache)
        for ind in pop
    ], dtype=np.float32)
    best_i = int(np.argmax(fit))
    best = pop[best_i].copy()
    best_fit = float(fit[best_i])
    convergence = [best_fit]  # generation 0 = initialized population
    op_time = 0.0
    candidate_pool = np.arange(p, dtype=np.int32)

    for _gen in range(1, T + 1):
        new_pop = [best.copy()]
        t_op = time.perf_counter()
        while len(new_pop) < N:
            p1 = tournament_select(pop, fit, rng)
            p2 = tournament_select(pop, fit, rng)
            child = vectorized_crossover(
                p1, p2, k, relevance, graph, lambda_red=lambda_red,
                candidate_pool=candidate_pool, rng=rng,
            )
            child = vectorized_mutation_repair(
                child, k, relevance, graph, mutation_rate=0.05,
                candidate_pool=candidate_pool, lambda_red=lambda_red, rng=rng,
            )
            new_pop.append(child)
        op_time += time.perf_counter() - t_op
        pop = np.asarray(new_pop, dtype=bool)
        fit = np.array([
            evaluate_subset_cv_stratified(X, y, selected_indices(ind), inner_folds, seed, cache)
            for ind in pop
        ], dtype=np.float32)
        bi = int(np.argmax(fit))
        if float(fit[bi]) > best_fit:
            best = pop[bi].copy()
            best_fit = float(fit[bi])
        convergence.append(best_fit)

    selected = selected_indices(best)
    iter95 = next((i for i, v in enumerate(convergence) if v >= 0.95 * best_fit), T)
    iter_best = next((i for i, v in enumerate(convergence) if v >= best_fit - 1e-12), T)
    return selected, {
        "best_fitness": best_fit,
        "effective_generations": T,
        "iter95": int(iter95),
        "iter_best": int(iter_best),
        "convergence": [float(v) for v in convergence],
        "operator_time_s": float(op_time),
        "fitness_cache_size": len(cache),
    }


def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="AUTO")
    ap.add_argument("--datasets", nargs="+", required=True, help="Dataset specs accepted by parse_dataset_specs().")
    ap.add_argument("--filter-dir", default="NONE")
    ap.add_argument("--pool-size", type=int, default=1000)
    ap.add_argument("--lambdas", nargs="+", type=float, default=[0.0, 0.2, 0.4, 0.6, 0.8])
    ap.add_argument("--methods", nargs="+", default=["Dense-GAM", "Sparse-GAM"])
    ap.add_argument("--N", type=int, default=50)
    ap.add_argument("--T", type=int, default=30)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--run-offset", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--inner-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if Path(args.out).exists() and Path(args.out).stat().st_size > 10:
        ap.error(f"Output file {args.out} already exists and is non-empty. "
                  f"Delete it or use a different --out filename to avoid duplicate appending.")

    args.data_dir = resolve_data_dir(args.data_dir)
    relief_fn = load_optional_relief(args.filter_dir)
    specs = parse_dataset_specs(args.datasets)
    print(f"Lambda sensitivity | datasets={list(specs)} | lambdas={args.lambdas} | methods={args.methods}")

    for run_id in range(args.run_offset, args.run_offset + args.runs):
        for ds_name, ds_file in specs.items():
            X_all, y_all = load_csv_dataset(resolve_dataset_path(args.data_dir, ds_file))
            X_all = np.asarray(X_all)
            y_all = np.asarray(y_all)
            outer_seed = args.seed + run_id
            outer_cv = make_cv(y_all, args.folds, outer_seed)
            classes, counts = np.unique(y_all, return_counts=True)
            class_counts = {str(int(c)): int(n) for c, n in zip(classes, counts)}
            imbalance_ratio = float(counts.max() / counts.min()) if counts.min() > 0 else None
            print(f"\n[{ds_name} run={run_id}] X={X_all.shape}, outer_folds={outer_cv.n_splits}, class_counts={class_counts}")

            for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X_all, y_all)):
                fold_seed = args.seed + run_id * 1000 + fold
                X_train_raw, y_train = X_all[train_idx], y_all[train_idx]
                X_test_raw, y_test = X_all[test_idx], y_all[test_idx]

                # Fold-safe supervised ranking and candidate pool.
                relevance_full = compute_relevance(
                    X_train_raw, y_train, "mi_relief", relief_fn=relief_fn, random_state=fold_seed
                )
                pool_size = min(args.pool_size, X_train_raw.shape[1])
                top_idx = np.argsort(-relevance_full, kind="mergesort")[:pool_size]
                X_train = X_train_raw[:, top_idx]
                X_test = X_test_raw[:, top_idx]
                rel_pool = np.asarray(relevance_full)[top_idx]
                k = int(max(1, min(200, round(X_all.shape[1] * 0.05), pool_size)))
                top_r = max(2, min(int(np.ceil(np.sqrt(pool_size))), pool_size - 1))

                graph_specs: Dict[str, Tuple[Any, Dict[str, Any]]] = {}
                if "Dense-GAM" in args.methods:
                    t = time.perf_counter(); G = dense_abs_corr(X_train); build_t = time.perf_counter() - t
                    graph_specs["Dense-GAM"] = (G, {
                        "graph_kind": "dense",
                        "graph_nnz": int(np.count_nonzero(G)),
                        "graph_density": float(np.count_nonzero(G) / G.size),
                        "graph_storage_bytes": graph_bytes(G),
                        "graph_build_time_s": build_t,
                        "top_r": None, "lsh_tables": None, "lsh_bits": None,
                    })
                if "Sparse-GAM" in args.methods:
                    t = time.perf_counter()
                    sg = build_sparse_corr_graph(
                        X_train, top_k=top_r, method="exact_block", sym_mode="max", block_size=256
                    )
                    build_t = time.perf_counter() - t
                    summary = dict(graph_summary(sg))
                    summary.update({
                        "graph_kind": "deterministically_pruned_top_r",
                        "graph_nnz": int(sg.adj.nnz),
                        "graph_density": float(sg.adj.nnz / (sg.adj.shape[0] * sg.adj.shape[1])),
                        "graph_storage_bytes": graph_bytes(sg.adj),
                        "graph_build_time_s": build_t,
                        "top_r": top_r, "lsh_tables": None, "lsh_bits": None,
                    })
                    graph_specs["Sparse-GAM"] = (sg.adj, summary)

                fold_rows: List[Dict[str, Any]] = []
                for method_name in args.methods:
                    if method_name not in graph_specs:
                        continue
                    graph, ginfo = graph_specs[method_name]
                    for lam in args.lambdas:
                        status, error = "ok", None
                        t0 = time.perf_counter()
                        with MemoryMonitor() as mm:
                            try:
                                selected, info = run_ga_lambda(
                                    X_train, y_train, rel_pool, graph,
                                    k=k, N=args.N, T=args.T, inner_folds=args.inner_folds,
                                    lambda_red=float(lam), seed=fold_seed,
                                )
                                model = make_knn_pipeline()
                                model.fit(X_train[:, selected], y_train)
                                y_pred = model.predict(X_test[:, selected])
                                test_acc = float(model.score(X_test[:, selected], y_test))
                                test_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
                                test_balanced_acc = float(balanced_accuracy_score(y_test, y_pred))
                                pair_red = float(subset_pair_redundancy_from_X(X_train, selected))
                                sel_pool = [int(i) for i in selected]
                                sel_orig = [int(top_idx[i]) for i in selected]
                            except Exception as exc:
                                selected = np.array([], dtype=int); info = {}
                                test_acc = None; test_f1 = None; test_balanced_acc = None
                                pair_red = None; sel_pool = []; sel_orig = []
                                status, error = "failed", repr(exc)
                                print(f"[ERROR] {ds_name} run={run_id} fold={fold} {method_name} lambda={lam}: {exc}", file=sys.stderr)
                        search_test_time = time.perf_counter() - t0
                        gbt = float(ginfo.get("graph_build_time_s", 0.0))
                        row = {
                            "status": status, "error": error,
                            "dataset": ds_name, "method": method_name,
                            "lambda_red": float(lam),
                            "mutation_rate": 0.05,
                            "population_size": int(args.N),
                            "max_generations": int(args.T),
                            "outer_folds_requested": int(args.folds),
                            "inner_folds_requested": int(args.inner_folds),
                            "classifier": "KNN", "knn_neighbors": 5, "distance_metric": "manhattan",
                            "class_counts": class_counts,
                            "imbalance_ratio": imbalance_ratio,
                            "run": run_id, "fold": fold,
                            "outer_split_seed": outer_seed, "search_seed": fold_seed,
                            "train_index_hash": stable_hash(np.asarray(train_idx, dtype=np.int64)),
                            "test_index_hash": stable_hash(np.asarray(test_idx, dtype=np.int64)),
                            "candidate_pool_hash": stable_hash(np.asarray(top_idx, dtype=np.int64)),
                            "D_orig": int(X_all.shape[1]), "D_pool": int(pool_size), "k": int(k),
                            "N": args.N, "T": args.T,
                            "outer_folds_actual": outer_cv.n_splits,
                            "inner_folds_actual": safe_n_splits(y_train, args.inner_folds),
                            "acc": test_acc, "test_f1_macro": test_f1, "test_balanced_accuracy": test_balanced_acc,
                            "pair_red": pair_red, "n_selected": int(len(selected)),
                            "selected_pool_indices": sel_pool,
                            "selected_original_indices": sel_orig,
                            "best_fitness": info.get("best_fitness"),
                            "effective_generations": info.get("effective_generations"),
                            "iter95": info.get("iter95"), "iter_best": info.get("iter_best"),
                            "convergence": info.get("convergence"),
                            "operator_time_s": info.get("operator_time_s"),
                            "search_test_time_s": search_test_time,
                            "graph_build_time_s": gbt,
                            "estimated_standalone_total_time_s": search_test_time + gbt,
                            "graph_kind": ginfo.get("graph_kind"),
                            "graph_nnz": ginfo.get("graph_nnz"),
                            "graph_density": ginfo.get("graph_density"),
                            "graph_storage_bytes": ginfo.get("graph_storage_bytes"),
                            "top_r": ginfo.get("top_r"),
                            "lsh_tables": ginfo.get("lsh_tables"),
                            "lsh_bits": ginfo.get("lsh_bits"),
                            "graph_n_edges_directed": ginfo.get("n_edges_directed"),
                            "graph_n_edges_undirected": ginfo.get("n_edges_undirected"),
                            "graph_degree_mean": ginfo.get("degree_mean"),
                            "graph_degree_max": ginfo.get("degree_max"),
                            "graph_weight_mean": ginfo.get("weight_mean"),
                            "graph_weight_max": ginfo.get("weight_max"),
                            **mm.metrics(),
                        }
                        fold_rows.append(row)

                # Paired deltas against lambda=0 within the same fold and method.
                for method_name in args.methods:
                    method_rows = [r for r in fold_rows if r["method"] == method_name]
                    base = next((r for r in method_rows if abs(r["lambda_red"]) < 1e-15 and r["status"] == "ok"), None)
                    for row in method_rows:
                        if (
                            base is None
                            or row.get("status") != "ok"
                            or row.get("acc") is None
                            or row.get("pair_red") is None
                            or base.get("acc") is None
                            or base.get("pair_red") is None
                        ):
                            row["acc_delta_vs_lambda0"] = None
                            row["pair_red_delta_vs_lambda0"] = None
                        else:
                            row["acc_delta_vs_lambda0"] = row["acc"] - base["acc"]
                            row["pair_red_delta_vs_lambda0"] = row["pair_red"] - base["pair_red"]
                write_jsonl(args.out, fold_rows)

    print(f"\nDone. Output: {args.out}")


if __name__ == "__main__":
    main()
