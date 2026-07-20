#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_sparse_gam.py

Main/ablation/scalability runner for Sparse-GAM experiments.

Designed for the third GAM-series paper:
"Sparse-GAM: Sub-quadratic correlation graph and vectorized crossover for
 efficient high-dimensional feature selection".

This runner supports:
  - 15-dataset main experiment
  - operator ablation: dense/sparse graph, loop/vector ops, early stopping
  - LSH parameter sensitivity
  - candidate-pool scalability
  - filter/embedded baselines: MI, mRMR, LASSO

Outputs JSONL rows suitable for analyze_sparse_gam.py.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import importlib.util
import json
import os
import sys
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse import csgraph
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.svm import LinearSVC

from sparse_corr_graph import build_sparse_corr_graph, graph_summary, retained_correlation_mass
from vectorized_ops import (
    selected_indices,
    make_bool_solution,
    vectorized_crossover,
    vectorized_fill_repair,
    vectorized_mutation_repair,
    dense_loop_crossover_reference,
)
from early_stop import EarlyStopper
from fs_metrics import (
    subset_pair_redundancy_from_X,
    subset_graph_redundancy,
    module_duplication,
    module_coverage,
    module_entropy,
)


def stable_int(s: str, mod: int = 1000003) -> int:
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16) % mod


def import_module_from_path(module_name: str, path: str):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {module_name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_optional_bench_gam(bench_gam_path: str = "AUTO", code_dir: str = "AUTO", filter_dir: str = None):
    """Optionally load Paper-1 bench_gam.py for the GAM-Original bridge baseline.

    bench_gam.py internally imports Filter (load_csv, reliefFScore). The filter
    directory must be on sys.path before bench_gam is loaded.
    """
    # Ensure Filter is importable before loading bench_gam.
    if filter_dir and filter_dir.upper() != "NONE":
        fp = Path(filter_dir).expanduser().resolve()
        if fp.exists():
            sys.path.insert(0, str(fp))
    path = None
    if bench_gam_path and bench_gam_path != "AUTO":
        path = Path(bench_gam_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"bench_gam_path not found: {path}")
    elif code_dir and code_dir != "AUTO":
        d = Path(code_dir).expanduser().resolve()
        path = d / "bench_gam.py"
        if not path.exists():
            raise FileNotFoundError(f"CODE_DIR does not contain bench_gam.py: {d}")
    else:
        env = os.environ.get("BENCH_GAM_PATH")
        if env:
            path = Path(env).expanduser().resolve()
        elif os.environ.get("CODE_DIR"):
            path = Path(os.environ["CODE_DIR"]).expanduser().resolve() / "bench_gam.py"
    if path is None:
        return None, None
    mod = import_module_from_path("paper1_bench_gam", str(path))
    for req in ["GAM", "ga_gam_safe", "evaluate"]:
        if not hasattr(mod, req):
            raise AttributeError(f"{path} missing required Paper-1 symbol: {req}")
    return mod, str(path)


def run_paper1_gam_exact(bench_gam, X, y, relevance, k, N, T, inner_folds):
    """Run Paper-1 GAM exactly through bench_gam.GAM + bench_gam.ga_gam_safe."""
    gam = bench_gam.GAM(X, relevance)
    orig_eval = bench_gam.evaluate
    try:
        bench_gam.evaluate = lambda X_, y_, idx: (
            0.0 if len(idx) == 0 else float(np.mean(cross_val_score(
                KNeighborsClassifier(5, metric="manhattan", n_jobs=1),
                X[:, idx], y, cv=KFold(inner_folds, shuffle=True, random_state=42), n_jobs=1)))
        )
        sol = bench_gam.ga_gam_safe(X, y, min(k, X.shape[1]), gam, N=N, T=T)
        info = {
            "effective_iterations": int(T),
            "best_inner_fitness": None,
            "operator_time_s": None,
            "inner_eval_time_s": None,
            "paper1_bridge": True,
        }
        return np.asarray(sol, dtype=np.int32), gam.C, info
    finally:
        bench_gam.evaluate = orig_eval


def normalize_score(s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, dtype=np.float64)
    s = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
    mn, mx = float(np.min(s)), float(np.max(s))
    return ((s - mn) / (mx - mn + 1e-12)).astype(np.float32)


def load_optional_relief(filter_dir: Optional[str]):
    if not filter_dir or filter_dir.upper() == "NONE":
        return None
    p = Path(filter_dir).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"FILTER_DIR not found: {p}")
    sys.path.insert(0, str(p))
    try:
        from Filter import reliefFScore  # type: ignore
        return reliefFScore
    except Exception as exc:
        raise ImportError(f"Cannot import reliefFScore from {p}/Filter.py") from exc


def relief_like_score(X: np.ndarray, y: np.ndarray, n_neighbors: int = 5) -> np.ndarray:
    """Small self-contained ReliefF-like fallback for reproducibility.

    Prefer --filter-dir with the main experiment Filter.reliefFScore when exact
    consistency with previous GAM papers is required.
    """
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)
    n, p = X.shape
    if n < 3:
        return np.zeros(p, dtype=np.float32)
    # Pairwise sample distance; n is small in microarray benchmarks.
    D = ((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(D, np.inf)
    score = np.zeros(p, dtype=np.float64)
    classes = np.unique(y)
    for i in range(n):
        same = np.where(y == y[i])[0]
        diff = np.where(y != y[i])[0]
        same = same[same != i]
        if same.size:
            hit = same[np.argsort(D[i, same])[:min(n_neighbors, same.size)]]
            score -= np.mean(np.abs(X[i] - X[hit]), axis=0) / n
        if diff.size:
            # nearest misses across all other classes
            miss = diff[np.argsort(D[i, diff])[:min(n_neighbors, diff.size)]]
            score += np.mean(np.abs(X[i] - X[miss]), axis=0) / n
    return normalize_score(score)


def compute_relevance(X: np.ndarray, y: np.ndarray, scoring: str, relief_fn=None, random_state: int = 42) -> np.ndarray:
    scoring = scoring.lower()
    mi = mutual_info_classif(X, y, random_state=random_state)
    if scoring == "mi":
        return normalize_score(mi)
    if scoring == "mi_f":
        f, _ = f_classif(X, y)
        return 0.5 * normalize_score(mi) + 0.5 * normalize_score(f)
    if scoring == "mi_relief":
        rf = relief_fn(X, y) if relief_fn is not None else relief_like_score(X, y)
        return 0.5 * normalize_score(mi) + 0.5 * normalize_score(rf)
    raise ValueError(f"Unsupported scoring: {scoring}")


def resolve_data_dir(data_dir: str) -> str:
    if data_dir and data_dir != "AUTO":
        p = os.path.abspath(os.path.expanduser(data_dir))
        if not os.path.isdir(p):
            raise FileNotFoundError(f"DATA_DIR not found: {p}")
        return p
    env = os.environ.get("DATA_DIR")
    if env and os.path.isdir(os.path.expanduser(env)):
        return os.path.abspath(os.path.expanduser(env))
    for c in ["./dataCSV_high/all", "./dataCSV_high", "./data", "../dataCSV_high/all", "../dataCSV_high"]:
        if os.path.isdir(c):
            return os.path.abspath(c)
    raise FileNotFoundError("Set DATA_DIR or pass --data-dir /path/to/dataCSV_high/all")


def parse_dataset_specs(items: Sequence[str]) -> Dict[str, str]:
    out = {}
    for item in items:
        if "=" in item:
            name, fn = item.split("=", 1)
        else:
            fn = item
            name = Path(fn).stem.split("(")[0]
        out[name] = fn
    return out


def resolve_dataset_path(data_dir: str, spec_path: str) -> str:
    # exact path
    p = Path(spec_path).expanduser()
    if p.is_absolute() and p.exists():
        return str(p)
    cand = Path(data_dir) / spec_path
    if cand.exists():
        return str(cand)
    # prefix glob fallback: colon -> colon*.csv
    stem = Path(spec_path).stem
    prefix = stem.split("(")[0]
    hits = sorted(glob.glob(str(Path(data_dir) / f"{prefix}*.csv")))
    if hits:
        return hits[0]
    raise FileNotFoundError(f"Dataset not found for {spec_path}; checked {cand} and prefix {prefix}*.csv")


def load_csv_dataset(path: str, label_col: str = "last") -> Tuple[np.ndarray, np.ndarray]:
    # Try header=None first; if label cannot parse, pandas still handles strings.
    df = pd.read_csv(path, header=None)
    # If first row looks like a header, reload with header=0.
    maybe_num = pd.to_numeric(df.iloc[0, :-1], errors="coerce")
    if maybe_num.isna().mean() > 0.5:
        df = pd.read_csv(path, header=0)
    if label_col == "last":
        Xdf = df.iloc[:, :-1]
        y = df.iloc[:, -1].values
    elif label_col == "first":
        Xdf = df.iloc[:, 1:]
        y = df.iloc[:, 0].values
    else:
        col = int(label_col)
        y = df.iloc[:, col].values
        Xdf = df.drop(df.columns[col], axis=1)
    X = Xdf.apply(pd.to_numeric, errors="coerce").values.astype(np.float32)
    col_mean = np.nanmean(X, axis=0)
    col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0)
    bad = np.where(~np.isfinite(X))
    if bad[0].size:
        X[bad] = np.take(col_mean, bad[1])
    y = LabelEncoder().fit_transform(y)
    return X, y.astype(int)


@dataclass(frozen=True)
class MethodConfig:
    name: str
    graph_kind: str  # dense, exact_block, lsh, none
    op_kind: str     # loop, vector, filter, embedded
    early_stop: bool = False
    lambda_red: float = 0.6
    baseline: Optional[str] = None  # mi, mrmr, lasso, linear_svm


METHODS = {
    # Canonical local-loop names. DenseLoop-GA is a reimplementation baseline, not Paper-1 exact GAM.
    "GAM-Original": MethodConfig("GAM-Original", "paper1", "paper1", False, baseline="paper1"),
    "DenseLoop-GA": MethodConfig("DenseLoop-GA", "dense", "loop", False),
    "DenseLoop-GA-ES": MethodConfig("DenseLoop-GA-ES", "dense", "loop", True),
    "DenseVector-LocalGA": MethodConfig("DenseVector-LocalGA", "dense", "vector", False),
    "SparseGraph-LocalGA": MethodConfig("SparseGraph-LocalGA", "exact_block", "loop", False),
    "SparseVector-LocalGA": MethodConfig("SparseVector-LocalGA", "exact_block", "vector", False),
    "SparseVector-LocalGA-ES": MethodConfig("SparseVector-LocalGA-ES", "exact_block", "vector", True),
    "LSH-SparseVector-LocalGA": MethodConfig("LSH-SparseVector-LocalGA", "lsh", "vector", False),
    "Sparse-GAM-Full": MethodConfig("Sparse-GAM-Full", "lsh", "vector", True),
    "MI-TopK": MethodConfig("MI-TopK", "none", "filter", False, baseline="mi"),
    "mRMR": MethodConfig("mRMR", "none", "filter", False, baseline="mrmr"),
    "LASSO": MethodConfig("LASSO", "none", "embedded", False, baseline="lasso"),
    "LinearSVM-L1": MethodConfig("LinearSVM-L1", "none", "embedded", False, baseline="linear_svm"),
    "ElasticNet": MethodConfig("ElasticNet", "none", "embedded", False, baseline="elastic_net"),
    "LinearSVM-L1": MethodConfig("LinearSVM-L1", "none", "embedded", False, baseline="linear_svm"),
    # Backward-compatible input aliases; output method is canonical through MethodConfig.name.
    "DenseGAM": MethodConfig("DenseLoop-GA", "dense", "loop", False),
    "DenseGAM-ES": MethodConfig("DenseLoop-GA-ES", "dense", "loop", True),
    "DenseVector-GAM": MethodConfig("DenseVector-LocalGA", "dense", "vector", False),
    "SparseGraph-GAM": MethodConfig("SparseGraph-LocalGA", "exact_block", "loop", False),
    "SparseVector-GAM": MethodConfig("SparseVector-LocalGA", "exact_block", "vector", False),
    "SparseVector-GAM-ES": MethodConfig("SparseVector-LocalGA-ES", "exact_block", "vector", True),
    "LSH-SparseVector-GAM": MethodConfig("LSH-SparseVector-LocalGA", "lsh", "vector", False),
}


def dense_abs_corr(X: np.ndarray) -> np.ndarray:
    Xz = np.asarray(X, dtype=np.float32)
    Xz = Xz - np.nanmean(Xz, axis=0, keepdims=True)
    Xz[~np.isfinite(Xz)] = 0.0
    norm = np.linalg.norm(Xz, axis=0, keepdims=True)
    norm = np.where(norm > 1e-12, norm, 1.0)
    Xz = Xz / norm
    C = np.abs(Xz.T @ Xz).astype(np.float32)
    np.fill_diagonal(C, 0.0)
    return C


def dense_modules(C: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    A = sparse.csr_matrix(C >= float(threshold))
    A.setdiag(False)
    A.eliminate_zeros()
    _, labels = csgraph.connected_components(A, directed=False, return_labels=True)
    return labels.astype(np.int32)


def init_population(p: int, k: int, relevance: np.ndarray, N: int, rng: np.random.Generator) -> np.ndarray:
    pop = np.zeros((N, p), dtype=bool)
    top_pool = np.argsort(-relevance)[:min(p, max(k * 5, k))]
    for i in range(N):
        if i == 0:
            idx = np.argsort(-relevance)[:k]
        else:
            # mix relevance-biased and random exploration
            n_rel = int(np.ceil(0.7 * k))
            rel_idx = rng.choice(top_pool, size=min(n_rel, len(top_pool)), replace=False)
            rest_pool = np.setdiff1d(np.arange(p), rel_idx, assume_unique=False)
            rnd_idx = rng.choice(rest_pool, size=max(0, k - len(rel_idx)), replace=False)
            idx = np.unique(np.concatenate([rel_idx, rnd_idx]))[:k]
            if len(idx) < k:
                fill = np.setdiff1d(np.arange(p), idx)
                idx = np.concatenate([idx, rng.choice(fill, size=k-len(idx), replace=False)])
        pop[i, idx] = True
    return pop


def evaluate_subset_cv(X: np.ndarray, y: np.ndarray, idx: np.ndarray, inner_folds: int, cache: dict) -> float:
    idx = np.asarray(idx, dtype=np.int32)
    if idx.size == 0:
        return 0.0
    key = tuple(sorted(map(int, idx)))
    if key in cache:
        return cache[key]
    cv = KFold(n_splits=inner_folds, shuffle=True, random_state=42)
    clf = KNeighborsClassifier(n_neighbors=5, metric="manhattan")
    val = float(np.mean(cross_val_score(clf, X[:, idx], y, cv=cv, n_jobs=1)))
    cache[key] = val
    return val


def tournament_select(pop: np.ndarray, fit: np.ndarray, rng: np.random.Generator, size: int = 2) -> np.ndarray:
    ids = rng.integers(0, len(pop), size=size)
    return pop[ids[int(np.argmax(fit[ids]))]].copy()


def loop_graph_crossover(parent_a, parent_b, k, relevance, graph, rng, lambda_red=0.6, candidate_pool=None):
    # Uses dense reference for dense graph; for sparse graph convert only small parental union subscore by calling vector fallback if no dense.
    if sparse.issparse(graph):
        # Reference loop over candidates with sparse penalty; slower than vector but keeps graph sparse.
        p = len(relevance)
        union = np.unique(np.concatenate([selected_indices(parent_a), selected_indices(parent_b)])).astype(np.int32)
        if union.size == 0:
            union = np.arange(p, dtype=np.int32)
        selected = [int(union[int(np.argmax(relevance[union]))])]
        while len(selected) < min(k, p):
            best, best_score = None, -np.inf
            for f in union:
                if int(f) in selected:
                    continue
                pen = float(graph.tocsr()[int(f), selected].sum()) if selected else 0.0
                sc = float(relevance[int(f)]) - lambda_red * pen + float(rng.normal(0, 1e-9))
                if sc > best_score:
                    best, best_score = int(f), sc
            if best is None:
                break
            selected.append(best)
        return vectorized_fill_repair(selected, k, relevance, graph, candidate_pool=candidate_pool, lambda_red=lambda_red, rng=rng)
    return dense_loop_crossover_reference(parent_a, parent_b, k, relevance, graph, lambda_red=lambda_red, rng=rng)


def run_ga_search(
    X: np.ndarray,
    y: np.ndarray,
    relevance: np.ndarray,
    graph,
    cfg: MethodConfig,
    *,
    k: int,
    N: int,
    T: int,
    inner_folds: int,
    mutation_rate: float,
    patience: int,
    min_delta: float,
    seed: int,
) -> Tuple[np.ndarray, Dict[str, object]]:
    rng = np.random.default_rng(seed)
    p = X.shape[1]
    pop = init_population(p, k, relevance, N, rng)
    cache: Dict[tuple, float] = {}
    fit = np.array([evaluate_subset_cv(X, y, selected_indices(ind), inner_folds, cache) for ind in pop], dtype=np.float32)
    best_i = int(np.argmax(fit))
    best = pop[best_i].copy()
    best_fit = float(fit[best_i])
    stopper = EarlyStopper(patience=patience, min_delta=min_delta, min_generations=max(5, patience), enabled=cfg.early_stop)
    convergence = [best_fit]
    op_time = 0.0
    eval_time = 0.0

    candidate_pool = np.arange(p, dtype=np.int32)
    for gen in range(T):
        new_pop = [best.copy()]
        t_op0 = time.perf_counter()
        while len(new_pop) < N:
            p1 = tournament_select(pop, fit, rng)
            p2 = tournament_select(pop, fit, rng)
            if cfg.op_kind == "vector":
                child = vectorized_crossover(p1, p2, k, relevance, graph, lambda_red=cfg.lambda_red,
                                             candidate_pool=candidate_pool, rng=rng)
                child = vectorized_mutation_repair(child, k, relevance, graph, mutation_rate=mutation_rate,
                                                   candidate_pool=candidate_pool, lambda_red=cfg.lambda_red, rng=rng)
            else:
                child = loop_graph_crossover(p1, p2, k, relevance, graph, rng, lambda_red=cfg.lambda_red,
                                             candidate_pool=candidate_pool)
                # simple mutation with vector repair for feasibility
                child = vectorized_mutation_repair(child, k, relevance, graph, mutation_rate=mutation_rate,
                                                   candidate_pool=candidate_pool, lambda_red=cfg.lambda_red, rng=rng)
            new_pop.append(child)
        op_time += time.perf_counter() - t_op0
        pop = np.asarray(new_pop, dtype=bool)
        t_ev0 = time.perf_counter()
        fit = np.array([evaluate_subset_cv(X, y, selected_indices(ind), inner_folds, cache) for ind in pop], dtype=np.float32)
        eval_time += time.perf_counter() - t_ev0
        bi = int(np.argmax(fit))
        if float(fit[bi]) > best_fit:
            best_fit = float(fit[bi])
            best = pop[bi].copy()
        convergence.append(best_fit)
        if stopper.update(gen, best_fit):
            break

    info = {
        "best_inner_fitness": float(best_fit),
        "fitness_cache_size": int(len(cache)),
        "operator_time_s": float(op_time),
        "inner_eval_time_s": float(eval_time),
        "convergence": [float(v) for v in convergence],
        **stopper.summary(),
    }
    if not cfg.early_stop:
        info["effective_iterations"] = int(T)
        info["early_stopped"] = False
    return best, info


def mi_topk(relevance, k):
    return make_bool_solution(np.argsort(-relevance)[:k], len(relevance))


def mrmr_greedy(X, relevance, k):
    p = X.shape[1]
    C = dense_abs_corr(X)
    selected: List[int] = []
    remaining = set(range(p))
    first = int(np.argmax(relevance))
    selected.append(first); remaining.remove(first)
    while len(selected) < k and remaining:
        cand = np.fromiter(remaining, dtype=np.int32)
        red = C[np.ix_(cand, np.asarray(selected))].mean(axis=1) if selected else 0
        score = relevance[cand] - red
        best = int(cand[int(np.argmax(score))])
        selected.append(best); remaining.remove(best)
    return make_bool_solution(selected, p)


def embedded_select(X, y, k, method="lasso", seed=42):
    if method == "lasso":
        clf = LogisticRegression(penalty="l1", solver="liblinear", C=0.1, max_iter=3000, random_state=seed)
        clf.fit(X, y)
        coef = np.abs(clf.coef_).mean(axis=0)
    elif method == "linear_svm":
        clf = LinearSVC(penalty="l1", dual=False, C=0.1, max_iter=5000, random_state=seed)
        clf.fit(X, y)
        coef = np.abs(clf.coef_).mean(axis=0)
    else:
        raise ValueError(method)
    if np.all(coef == 0):
        coef = np.var(X, axis=0)
    return make_bool_solution(np.argsort(-coef)[:k], X.shape[1])


def eval_outer_classifier(Xtr, ytr, Xte, yte, idx, classifier="knn", seed=42) -> Dict[str, object]:
    idx = selected_indices(idx)
    if classifier == "knn":
        clf = KNeighborsClassifier(n_neighbors=5, metric="manhattan")
    elif classifier == "rf":
        clf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1, class_weight="balanced")
    else:
        raise ValueError(classifier)
    clf.fit(Xtr[:, idx], ytr)
    pred = clf.predict(Xte[:, idx])
    out = {
        "acc": float(accuracy_score(yte, pred)),
        "f1_macro": float(f1_score(yte, pred, average="macro", zero_division=0)),
    }
    try:
        if hasattr(clf, "predict_proba"):
            prob = clf.predict_proba(Xte[:, idx])
            if len(np.unique(yte)) == 2:
                out["auc"] = float(roc_auc_score(yte, prob[:, 1]))
            else:
                out["auc"] = float(roc_auc_score(yte, prob, multi_class="ovr", average="macro"))
        else:
            out["auc"] = None
    except Exception:
        out["auc"] = None
    return out


def build_graph_for_method(X_pool, cfg: MethodConfig, args, seed: int):
    if cfg.graph_kind == "dense":
        C = dense_abs_corr(X_pool)
        module_ids = dense_modules(C, threshold=args.threshold)
        summary = {
            "method": "dense", "n_features": int(C.shape[0]), "n_edges_directed": int(C.size - C.shape[0]),
            "density": 1.0, "top_k": int(C.shape[0] - 1), "threshold": float(args.threshold),
            "n_modules": int(len(np.unique(module_ids)))
        }
        return C, module_ids, summary
    if cfg.graph_kind in {"exact_block", "lsh"}:
        g = build_sparse_corr_graph(
            X_pool, top_k=args.top_k, threshold=args.threshold, method=cfg.graph_kind,
            sym_mode=args.sym_mode, block_size=args.block_size,
            n_tables=args.n_tables, n_bits=args.n_bits, max_bucket_size=args.max_bucket_size,
            random_state=seed, dtype=np.float32,
        )
        summ = graph_summary(g)
        summ.update({f"graph_meta_{k}": v for k, v in g.metadata.items() if isinstance(v, (int, float, str, bool))})
        return g.adj, g.module_ids, summ
    return sparse.csr_matrix((X_pool.shape[1], X_pool.shape[1])), np.arange(X_pool.shape[1]), {"method": "none"}


def run_one_dataset(args, ds_name: str, ds_file: str, methods: Sequence[MethodConfig], relief_fn=None, bench_gam=None, bench_gam_path=None) -> List[dict]:
    data_path = resolve_dataset_path(args.data_dir, ds_file)
    X_raw, y = load_csv_dataset(data_path, label_col=args.label_col)
    n, D = X_raw.shape
    k_raw = int(max(1, min(args.k_cap, round(D * args.k_ratio))))
    outer = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed + args.run * 31)
    rows: List[dict] = []

    for fold, (tr, te) in enumerate(outer.split(X_raw, y)):
        fold_seed = args.seed + args.run * 1009 + fold * 37 + stable_int(ds_name)
        scaler = MinMaxScaler()
        Xtr_full = scaler.fit_transform(X_raw[tr])
        Xte_full = scaler.transform(X_raw[te])
        ytr, yte = y[tr], y[te]

        t_score = time.perf_counter()
        relevance_full = compute_relevance(Xtr_full, ytr, args.scoring, relief_fn, random_state=args.mi_random_state)
        score_time = time.perf_counter() - t_score
        pool_size = min(args.pool_size, D)
        pool = np.argsort(-relevance_full)[:pool_size]
        Xtr = Xtr_full[:, pool]
        Xte = Xte_full[:, pool]
        relevance = relevance_full[pool]
        k = min(k_raw, pool_size)

        graph_cache = {}
        for cfg in methods:
            row_seed = fold_seed + stable_int(cfg.name)
            base = {
                "dataset": ds_name, "data_path": data_path, "run": int(args.run), "fold": int(fold),
                "method": cfg.name, "n_samples": int(n), "D_raw": int(D), "D_pool": int(pool_size), "k": int(k),
                "N": int(args.N), "T": int(args.T), "folds": int(args.folds), "inner_folds": int(args.inner_folds),
                "scoring": args.scoring, "classifier": args.classifier,
                "top_k": str(args.top_k), "threshold": float(args.threshold), "sym_mode": args.sym_mode,
                "n_tables": int(args.n_tables), "n_bits": int(args.n_bits), "max_bucket_size": int(args.max_bucket_size),
                "score_time_s": float(score_time),
            }
            try:
                tracemalloc.start()
                t0 = time.perf_counter()
                if cfg.baseline == "paper1":
                    if bench_gam is None:
                        raise RuntimeError("GAM-Original requested but no Paper-1 bench_gam.py was loaded. Pass --bench-gam-path or --code-dir.")
                    sol, denseC, search_info = run_paper1_gam_exact(bench_gam, Xtr, ytr, relevance, k, args.N, args.T, args.inner_folds)
                    graph = denseC
                    module_ids = dense_modules(denseC, threshold=0.75)
                    graph_info = {"method": "paper1_bench_gam.GAM", "bench_gam_path": bench_gam_path or ""}
                elif cfg.baseline == "mi":
                    graph, module_ids, graph_info = sparse.csr_matrix((pool_size, pool_size)), np.arange(pool_size), {"method": "none"}
                    sol = mi_topk(relevance, k)
                    search_info = {"effective_iterations": 0, "best_inner_fitness": None, "operator_time_s": 0.0, "inner_eval_time_s": 0.0}
                elif cfg.baseline == "mrmr":
                    graph, module_ids, graph_info = build_graph_for_method(Xtr, MethodConfig("tmp", "exact_block", "vector"), args, row_seed)
                    sol = mrmr_greedy(Xtr, relevance, k)
                    search_info = {"effective_iterations": 0, "best_inner_fitness": None, "operator_time_s": 0.0, "inner_eval_time_s": 0.0}
                elif cfg.baseline in {"lasso", "linear_svm"}:
                    graph, module_ids, graph_info = sparse.csr_matrix((pool_size, pool_size)), np.arange(pool_size), {"method": "none"}
                    sol = embedded_select(Xtr, ytr, k, method=cfg.baseline, seed=row_seed)
                    search_info = {"effective_iterations": 0, "best_inner_fitness": None, "operator_time_s": 0.0, "inner_eval_time_s": 0.0}
                else:
                    graph_key = cfg.graph_kind
                    if graph_key not in graph_cache:
                        graph_cache[graph_key] = build_graph_for_method(Xtr, cfg, args, row_seed)
                    graph, module_ids, graph_info = graph_cache[graph_key]
                    sol, search_info = run_ga_search(
                        Xtr, ytr, relevance, graph, cfg, k=k, N=args.N, T=args.T,
                        inner_folds=args.inner_folds, mutation_rate=args.mutation_rate,
                        patience=args.patience, min_delta=args.min_delta, seed=row_seed,
                    )
                wall = time.perf_counter() - t0
                current, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                idx_pool = selected_indices(sol)
                idx_orig = pool[idx_pool]
                perf = eval_outer_classifier(Xtr, ytr, Xte, yte, idx_pool, classifier=args.classifier, seed=row_seed)
                row = {
                    **base, **perf, **search_info,
                    "wall_time_s": float(wall), "peak_memory_mb": float(peak / (1024 ** 2)),
                    "n_selected": int(len(idx_pool)), "selected_pool_idx": idx_pool.astype(int).tolist(), "selected_orig_idx": idx_orig.astype(int).tolist(),
                    "pair_red_X": subset_pair_redundancy_from_X(Xtr, idx_pool),
                    "graph_red": subset_graph_redundancy(graph, idx_pool),
                    "module_dup": module_duplication(idx_pool, module_ids),
                    "module_coverage": module_coverage(idx_pool, module_ids),
                    "module_entropy": module_entropy(idx_pool, module_ids),
                    **{f"graph_{k}": v for k, v in graph_info.items()},
                }
                # Optional offline diagnostic, not part of build. Use only on feasible p.
                if args.diagnostic_mass and cfg.graph_kind in {"exact_block", "lsh"} and pool_size <= args.diagnostic_max_p:
                    try:
                        # Only for reporting graph approximation quality, not algorithm construction.
                        from sparse_corr_graph import SparseCorrGraph
                        dummy = SparseCorrGraph(graph.tocsr(), module_ids, int(graph_info.get("top_k", 0)), args.threshold, cfg.graph_kind, args.sym_mode, {})
                        mass = retained_correlation_mass(Xtr, dummy, sample_pairs=None, random_state=row_seed)
                        row.update({f"diag_{k}": v for k, v in mass.items()})
                    except Exception as exc:
                        row["diag_mass_error"] = repr(exc)
                rows.append(row)
            except Exception as exc:
                try:
                    tracemalloc.stop()
                except Exception:
                    pass
                rows.append({**base, "error": repr(exc)})
    return rows


def write_jsonl(path: str, rows: Sequence[dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="AUTO")
    p.add_argument("--datasets", nargs="+", required=True, help="items like colon=colon(62,2000).csv")
    p.add_argument("--methods", nargs="+", default=["GAM-Original", "DenseLoop-GA", "DenseVector-LocalGA", "SparseVector-LocalGA", "Sparse-GAM-Full", "MI-TopK", "mRMR", "LASSO"])
    p.add_argument("--label-col", default="last", choices=["last", "first"])
    p.add_argument("--filter-dir", default=os.environ.get("FILTER_DIR", "NONE"), help="Optional folder containing Filter.py reliefFScore")
    p.add_argument("--bench-gam-path", default=os.environ.get("BENCH_GAM_PATH", "AUTO"), help="Optional Paper-1 bench_gam.py path for GAM-Original")
    p.add_argument("--code-dir", default=os.environ.get("CODE_DIR", "AUTO"), help="Optional Paper-1 code dir containing bench_gam.py")
    p.add_argument("--scoring", default="mi_relief", choices=["mi", "mi_f", "mi_relief"])
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--run-offset", type=int, default=0)
    p.add_argument("--mi-random-state", type=int, default=42)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--inner-folds", type=int, default=5)
    p.add_argument("--N", type=int, default=30)
    p.add_argument("--T", type=int, default=100)
    p.add_argument("--k-ratio", type=float, default=0.05)
    p.add_argument("--k-cap", type=int, default=200)
    p.add_argument("--pool-size", type=int, default=1000)
    p.add_argument("--top-k", default="sqrt")
    p.add_argument("--threshold", type=float, default=0.0, help="Sparse edge threshold; keep 0 for top-r graph, 0.75 for module threshold-style graphs")
    p.add_argument("--sym-mode", default="max", choices=["max", "mean", "mutual", "directed"])
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--n-tables", type=int, default=8)
    p.add_argument("--n-bits", type=int, default=12)
    p.add_argument("--max-bucket-size", type=int, default=256)
    p.add_argument("--mutation-rate", type=float, default=0.05)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--min-delta", type=float, default=1e-4)
    p.add_argument("--classifier", default="knn", choices=["knn", "rf"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--diagnostic-mass", action="store_true")
    p.add_argument("--diagnostic-max-p", type=int, default=5000)
    p.add_argument("--out", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    args.data_dir = resolve_data_dir(args.data_dir)
    relief_fn = load_optional_relief(args.filter_dir)
    bench_gam, bench_gam_path = load_optional_bench_gam(args.bench_gam_path, args.code_dir, args.filter_dir)
    specs = parse_dataset_specs(args.datasets)
    methods = [METHODS[m] for m in args.methods]
    print(f"Sparse-GAM runner | data_dir={args.data_dir} | runs={args.runs} | methods={[m.name for m in methods]}")
    print(f"scoring={args.scoring}; relief={'main Filter.reliefFScore' if relief_fn else 'internal Relief-like fallback'}")
    print(f"Paper-1 bench_gam bridge: {bench_gam_path if bench_gam_path else 'not loaded'}")
    for run_id in range(args.run_offset, args.run_offset + args.runs):
        args.run = run_id  # attach to args for downstream use
        for ds_name, ds_file in specs.items():
            t0 = time.time()
            rows = run_one_dataset(args, ds_name, ds_file, methods, relief_fn=relief_fn, bench_gam=bench_gam, bench_gam_path=bench_gam_path)
            write_jsonl(args.out, rows)
            ok = [r for r in rows if "error" not in r]
            print(f"[{ds_name} run={run_id}] rows={len(rows)} ok={len(ok)} time={time.time()-t0:.1f}s")
            if ok:
                df = pd.DataFrame(ok)
                cols = [c for c in ["acc", "pair_red_X", "wall_time_s", "peak_memory_mb", "effective_iterations"] if c in df]
                print(df.groupby("method")[cols].mean().round(4).to_string())
            else:
                print(rows[:1])


if __name__ == "__main__":
    main()
