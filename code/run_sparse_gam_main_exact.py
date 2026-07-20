#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_sparse_gam_main_exact.py

Main-GAM-compatible runner for Sparse-GAM experiments.

Purpose
-------
The dense baseline must be the same implementation used in the first GAM paper,
not a reimplemented local GA. This runner therefore imports:
  - the original first-paper bench_gam.py (GAM, ga_gam_safe and evaluate)
  - the original bench_gam.py (ga_gam_safe and evaluate)
  - the original Filter.py (load_csv and reliefFScore)

For sparse/vectorized variants, it exposes a GAM-compatible adapter with the same
safe_init / safe_crossover / safe_mutate interface and calls the same
bench_gam.ga_gam_safe search loop. Thus the GA driver is identical; only the graph
representation and graph-guided candidate scoring branch are changed.

Default methods:
  MainGAM-Exact              : first-paper Pearson-GAM baseline, exact bench_gam.GAM + bench_gam.ga_gam_safe
  DenseVector-MainGA         : dense graph, vectorized graph-guided crossover, same bench_gam loop
  SparseVector-MainGA        : exact-block sparse graph, vectorized crossover, same bench_gam loop
  LSH-SparseVector-MainGA    : LSH sparse graph, vectorized crossover, same bench_gam loop
  MI-TopK / mRMR / LASSO     : filter/embedded baselines

Note: Early stopping is intentionally not enabled in this exact-GA runner because
bench_gam.ga_gam_safe from the first paper does not expose an early-stop hook. If
early stopping is studied, it must be compared against MainGAM-Exact under a clearly
labeled local-loop ablation, not presented as the exact first-paper baseline.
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
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC

from sparse_corr_graph import build_sparse_corr_graph, graph_summary, retained_correlation_mass
from vectorized_ops import make_bool_solution, selected_indices, score_candidates
from fs_metrics import subset_pair_redundancy_from_X, module_duplication, module_coverage, module_entropy


@dataclass(frozen=True)
class MethodConfig:
    name: str
    kind: str  # main_exact, dense_vector, sparse_exact, sparse_lsh, filter, embedded
    baseline: Optional[str] = None


METHODS = {
    "MainGAM-Exact": MethodConfig("MainGAM-Exact", "main_exact"),
    "DenseVector-MainGA": MethodConfig("DenseVector-MainGA", "dense_vector"),
    "SparseVector-MainGA": MethodConfig("SparseVector-MainGA", "sparse_exact"),
    "LSH-SparseVector-MainGA": MethodConfig("LSH-SparseVector-MainGA", "sparse_lsh"),
    "MI-TopK": MethodConfig("MI-TopK", "filter", "mi"),
    "mRMR": MethodConfig("mRMR", "filter", "mrmr"),
    "LASSO": MethodConfig("LASSO", "embedded", "lasso"),
    "LinearSVM-L1": MethodConfig("LinearSVM-L1", "embedded", "linear_svm"),
    "ElasticNet": MethodConfig("ElasticNet", "embedded", "elastic_net"),
    "ReliefF": MethodConfig("ReliefF", "filter", "relief"),
    "RandomForest": MethodConfig("RandomForest", "embedded", "rf"),
}

# Stable method-specific seed offsets. Do not use Python hash(), because it is
# randomized across processes unless PYTHONHASHSEED is fixed.
METHOD_SEED_OFFSET = {
    "MainGAM-Exact": 101,
    "DenseVector-MainGA": 211,
    "SparseVector-MainGA": 307,
    "LSH-SparseVector-MainGA": 401,
    "MI-TopK": 503,
    "mRMR": 601,
    "ReliefF": 701,
    "LASSO": 809,
    "ElasticNet": 907,
    "LinearSVM-L1": 1009,
    "RandomForest": 1103,
}

def stable_subset_hash(indices: Sequence[int]) -> str:
    arr = np.asarray(indices, dtype=np.int64)
    arr = np.sort(arr)
    return hashlib.sha1(arr.tobytes()).hexdigest()[:16]


def import_from_path(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {module_name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def resolve_dir(value: str, env: str, required_file: str) -> Path:
    if value and value != "AUTO":
        p = Path(value).expanduser().resolve()
    else:
        ev = os.environ.get(env)
        if ev:
            p = Path(ev).expanduser().resolve()
        else:
            p = Path.cwd().resolve()
    if not (p / required_file).exists():
        raise FileNotFoundError(f"{env}/{value} must contain {required_file}; got {p}")
    return p


def load_main_components(args):
    """Load the first-paper implementation from bench_gam.py and Filter.py.

    This user code does not require a separate mgam.py; the canonical first-paper
    GAM class is bench_gam.GAM. Use --bench-gam-path when the file is not named
    bench_gam.py, otherwise use --code-dir containing bench_gam.py.
    """
    filter_dir = resolve_dir(args.filter_dir, "FILTER_DIR", "Filter.py")
    sys.path.insert(0, str(filter_dir))

    if args.bench_gam_path and args.bench_gam_path != "AUTO":
        bench_path = Path(args.bench_gam_path).expanduser().resolve()
        if not bench_path.exists():
            raise FileNotFoundError(f"bench_gam file not found: {bench_path}")
        bench_gam = import_from_path("bench_gam", bench_path)
        code_dir = bench_path.parent
    else:
        code_dir = resolve_dir(args.code_dir, "CODE_DIR", "bench_gam.py")
        sys.path.insert(0, str(code_dir))
        import bench_gam  # type: ignore
        bench_path = code_dir / "bench_gam.py"

    from Filter import load_csv, reliefFScore  # type: ignore
    required = ["GAM", "ga_gam_safe", "evaluate", "hmrf_scores"]
    missing = [x for x in required if not hasattr(bench_gam, x)]
    if missing:
        raise AttributeError(f"bench_gam is missing required symbols: {missing}")
    return {
        "bench_gam": bench_gam,
        "load_csv": load_csv,
        "reliefFScore": reliefFScore,
        "code_dir": str(code_dir),
        "filter_dir": str(filter_dir),
        "bench_gam_path": str(bench_path),
    }

def normalize_score(s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, dtype=np.float64)
    s = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
    return ((s - s.min()) / (s.max() - s.min() + 1e-12)).astype(np.float32)


def compute_hmrf_main(X: np.ndarray, y: np.ndarray, reliefFScore, random_state: int = 42) -> np.ndarray:
    mi = mutual_info_classif(X, y, random_state=random_state)
    rf = reliefFScore(X, y)
    return 0.5 * normalize_score(mi) + 0.5 * normalize_score(rf)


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
    p = Path(spec_path).expanduser()
    if p.is_absolute() and p.exists():
        return str(p)
    cand = Path(data_dir) / spec_path
    if cand.exists():
        return str(cand)
    prefix = Path(spec_path).stem.split("(")[0]
    hits = sorted(glob.glob(str(Path(data_dir) / f"{prefix}*.csv")))
    if hits:
        return hits[0]
    raise FileNotFoundError(f"Dataset not found: {spec_path}; checked {cand} and {prefix}*.csv")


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


def labels_from_graph(graph, threshold: float = 0.75):
    if sparse.issparse(graph):
        A = graph.copy().tocsr()
        # Sparse graph already stores selected strong edges; threshold is applied during build.
        A = A > 0
    else:
        A = sparse.csr_matrix(np.asarray(graph) >= float(threshold))
    A.setdiag(False)
    A.eliminate_zeros()
    _, labels = csgraph.connected_components(A, directed=False, return_labels=True)
    return labels.astype(np.int32)


class SparseGAMAdapter:
    """GAM-compatible sparse/vectorized adapter for first-paper bench_gam.ga_gam_safe.

    It intentionally follows the non-module Pearson-GAM operator semantics from
    the first-paper MGAM implementation:
      - safe_init samples from top max(200, 3k) HMRF candidates;
      - safe_crossover uses the same random original branch with ratio 0.8 -> 0.3;
      - graph-guided branch scores candidates by HMRF minus lambda * mean correlation to recent selected features;
      - safe_mutate uses the original 5% random remove-insert mutation.
    """

    def __init__(self, X_pool, scores, *, graph_kind="dense", top_k="sqrt", module_threshold=0.75,
                 lambda_pair=0.6, block_size=512, lsh_tables=8, lsh_bits=12, random_state=42):
        self.X = X_pool
        self.p = X_pool.shape[1]
        self.scores = np.asarray(scores, dtype=np.float32)
        self.lambda_pair = float(lambda_pair)
        self.graph_kind = graph_kind
        self.top_k = top_k
        self.module_threshold = float(module_threshold)
        self.graph_build_time_s = 0.0
        self.graph_summary = {}
        t0 = time.perf_counter()
        if graph_kind == "dense":
            self.graph = dense_abs_corr(X_pool)
            self.graph_summary = {"graph_kind": "dense", "nnz": int(self.p * (self.p - 1)), "density": 1.0}
        elif graph_kind == "exact_block":
            g = build_sparse_corr_graph(X_pool, top_k=top_k, threshold=0.0, method="exact_block",
                                        sym_mode="max", block_size=block_size)
            self.graph = g.adj
            self.graph_summary = graph_summary(g)
            self.graph_summary.update({"graph_kind": "exact_block", "top_k": g.top_k})
        elif graph_kind == "lsh":
            g = build_sparse_corr_graph(X_pool, top_k=top_k, threshold=0.0, method="lsh",
                                        sym_mode="max", n_tables=lsh_tables, n_bits=lsh_bits, random_state=random_state)
            self.graph = g.adj
            self.graph_summary = graph_summary(g)
            self.graph_summary.update({"graph_kind": "lsh", "top_k": g.top_k,
                                       "n_tables": lsh_tables, "n_bits": lsh_bits,
                                       "candidate_pairs": g.metadata.get("compared_pairs_after_threshold")})
        else:
            raise ValueError(graph_kind)
        self.graph_build_time_s = time.perf_counter() - t0
        self.graph_csr = self.graph.tocsr() if sparse.issparse(self.graph) else None
        self.module_ids = labels_from_graph(self.graph, threshold=module_threshold)
        counts = np.bincount(self.module_ids)
        self.module_info = {
            "n_modules": int(len(counts)),
            "largest_module_size": int(counts.max()) if len(counts) else 0,
            "mean_module_size": float(np.mean(counts)) if len(counts) else 0.0,
        }

    def safe_init(self, N, k):
        k_eff = min(k, self.p)
        top = np.argsort(-self.scores)[:max(200, k_eff * 3)]
        pop = np.zeros((N, self.p), dtype=bool)
        for i in range(N):
            np.random.shuffle(top)
            pop[i, top[:k_eff]] = True
        return pop

    def _edge_values(self, feat: int, selected_feats: np.ndarray) -> np.ndarray:
        if selected_feats.size == 0:
            return np.zeros(0, dtype=np.float32)
        if sparse.issparse(self.graph):
            return np.asarray(self.graph.tocsr()[int(feat), selected_feats].toarray()).ravel().astype(np.float32)
        return np.asarray(self.graph[int(feat), selected_feats], dtype=np.float32)

    def _candidate_scores_vectorized(self, feats: np.ndarray, recent_feats: np.ndarray, penalty: float, rng=None) -> np.ndarray:
        """Vectorized candidate scoring for the Paper-1 graph branch.

        This preserves the first-paper rule by scoring candidates against only
        the recent selected window (selected[-10:]), but the score for all
        candidates is computed in one dense/sparse matrix operation via
        vectorized_ops.score_candidates.
        """
        if feats.size == 0:
            return np.zeros(0, dtype=np.float32)
        if recent_feats.size == 0:
            return self.scores[feats].astype(np.float32)
        graph = self.graph_csr if self.graph_csr is not None else self.graph
        scores, aligned = score_candidates(
            graph, self.scores, feats, recent_feats,
            lambda_red=float(penalty), normalize_penalty=True, random_tie_break=False, rng=rng
        )
        # score_candidates preserves the order after safety filtering; feats are already valid.
        if aligned.shape[0] == feats.shape[0] and np.all(aligned == feats):
            return scores.astype(np.float32)
        out = np.full(feats.shape[0], -np.inf, dtype=np.float32)
        pos = {int(v): i for i, v in enumerate(feats)}
        for a, sc in zip(aligned, scores):
            out[pos[int(a)]] = float(sc)
        return out

    def safe_crossover(self, p1, p2, k, gen=0, max_gen=100, penalty=0.6):
        progress = gen / max(1, max_gen)
        ratio_original = 0.8 - 0.5 * progress
        if np.random.rand() < ratio_original:
            child = np.zeros(self.p, dtype=bool)
            mask = np.random.rand(self.p) < 0.5
            child[mask] = p1[mask]
            child[~mask] = p2[~mask]
            cnt = int(np.sum(child))
            if cnt > k:
                pos = np.where(child)[0]
                np.random.shuffle(pos)
                child[pos[k:]] = False
            while int(np.sum(child)) < k:
                pos = np.where(~child)[0]
                child[np.random.choice(pos)] = True
            return child

        u = np.unique(np.concatenate([np.where(p1)[0], np.where(p2)[0]])).astype(np.int32)
        if len(u) <= k:
            child = np.zeros(self.p, dtype=bool)
            child[u] = True
            while int(np.sum(child)) < k:
                child[np.random.choice(np.where(~child)[0])] = True
            return child

        rel = self.scores[u]
        selected: List[int] = []  # positions in u
        candidates: List[int] = list(range(len(u)))
        while len(selected) < k and candidates:
            cand_arr = np.asarray(candidates, dtype=np.int32)
            if not selected:
                best_pos = int(cand_arr[int(np.argmax(rel[cand_arr]))])
            else:
                recent = np.asarray(selected[-10:], dtype=np.int32)
                recent_feats = u[recent]
                cand_feats = u[cand_arr]
                score = self._candidate_scores_vectorized(cand_feats, recent_feats, penalty=penalty)
                best_pos = int(cand_arr[int(np.argmax(score))])
            selected.append(best_pos)
            candidates.remove(best_pos)
        child = np.zeros(self.p, dtype=bool)
        child[u[np.asarray(selected, dtype=np.int32)]] = True
        return child

    def safe_mutate(self, sol, k):
        if np.random.rand() < 0.95:
            return sol.copy()
        new = sol.copy()
        ones = np.where(new)[0]
        zeros = np.where(~new)[0]
        if len(ones) == 0 or len(zeros) == 0:
            return new
        out_idx = np.random.choice(ones)
        in_idx = np.random.choice(zeros)
        new[out_idx] = False
        new[in_idx] = True
        return new


def run_with_bench_gam(bench_gam, X, y, k, gam_obj, N, T, inner_folds):
    orig_eval = bench_gam.evaluate
    try:
        bench_gam.evaluate = lambda X_, y_, idx: (
            0.0 if len(idx) == 0 else float(np.mean(cross_val_score(
                KNeighborsClassifier(5, metric="manhattan", n_jobs=1),
                X[:, idx], y, cv=KFold(inner_folds, shuffle=True, random_state=1), n_jobs=1)))
        )
        sol = bench_gam.ga_gam_safe(X, y, min(k, X.shape[1]), gam_obj, N=N, T=T)
        return np.asarray(sol, dtype=np.int32)
    finally:
        bench_gam.evaluate = orig_eval


def mi_topk(relevance, k):
    return np.argsort(-relevance)[:k].astype(np.int32)


def mrmr_greedy(X, relevance, k):
    C = dense_abs_corr(X)
    p = X.shape[1]
    selected = [int(np.argmax(relevance))]
    remaining = set(range(p)); remaining.remove(selected[0])
    while len(selected) < k and remaining:
        cand = np.fromiter(remaining, dtype=np.int32)
        red = C[np.ix_(cand, np.asarray(selected, dtype=np.int32))].mean(axis=1)
        score = relevance[cand] - red
        best = int(cand[int(np.argmax(score))])
        selected.append(best); remaining.remove(best)
    return np.asarray(selected, dtype=np.int32)


def embedded_select(X, y, k, method="lasso", seed=42):
    n_classes = len(np.unique(y))
    if method == "lasso":
        if n_classes > 2:
            clf = LogisticRegression(penalty="l1", solver="saga", C=0.1, max_iter=3000, random_state=seed)
        else:
            clf = LogisticRegression(penalty="l1", solver="liblinear", C=0.1, max_iter=3000, random_state=seed)
    elif method == "linear_svm":
        clf = LinearSVC(penalty="l1", dual=False, C=0.1, max_iter=5000, random_state=seed)
    elif method == "elastic_net":
        clf = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=0.1, max_iter=3000, random_state=seed)
    else:
        raise ValueError(method)
    clf.fit(X, y)
    coef = np.abs(clf.coef_).mean(axis=0)
    if np.all(coef == 0):
        coef = np.var(X, axis=0)
    return np.argsort(-coef)[:k].astype(np.int32)


def relief_topk(X: np.ndarray, y: np.ndarray, relief_fn, k: int) -> np.ndarray:
    """Standalone ReliefF filter: score all features, return top-k indices."""
    scores = np.asarray(relief_fn(X, y), dtype=np.float64)
    scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    return np.argsort(-scores)[:k].astype(np.int32)


def rf_topk(X: np.ndarray, y: np.ndarray, k: int, seed: int = 42, n_estimators: int = 300,
            class_weight: Optional[str] = "balanced") -> np.ndarray:
    """RandomForest feature-importance baseline: fit RF, return top-k indices."""
    clf = RandomForestClassifier(
        n_estimators=int(n_estimators),
        max_features="sqrt",
        class_weight=class_weight,
        random_state=seed,
        n_jobs=1,
    )
    clf.fit(X, y)
    importances = np.asarray(clf.feature_importances_, dtype=np.float64)
    importances = np.nan_to_num(importances, nan=0.0, posinf=0.0, neginf=0.0)
    if np.all(importances == 0):
        importances = np.var(X, axis=0)
    return np.argsort(-importances)[:k].astype(np.int32)


def evaluate_outer(Xtr, ytr, Xte, yte, idx, seed=42):
    clf = KNeighborsClassifier(n_neighbors=5, metric="manhattan")
    clf.fit(Xtr[:, idx], ytr)
    pred = clf.predict(Xte[:, idx])
    out = {"acc": float(accuracy_score(yte, pred)),
           "f1_macro": float(f1_score(yte, pred, average="macro", zero_division=0))}
    try:
        prob = clf.predict_proba(Xte[:, idx])
        if len(np.unique(yte)) == 2:
            out["auc"] = float(roc_auc_score(yte, prob[:, 1]))
        else:
            out["auc"] = float(roc_auc_score(yte, prob, average="macro", multi_class="ovr"))
    except Exception:
        out["auc"] = None
    return out


def run_one_dataset(args, components, ds_name, ds_file, method_names, run_id) -> List[Dict[str, object]]:
    path = resolve_dataset_path(args.data_dir, ds_file)
    X_raw, y_raw = components["load_csv"](path)
    if getattr(y_raw, "dtype", None) is not None and y_raw.dtype.kind in ("U", "S", "O"):
        y_raw = LabelEncoder().fit_transform(y_raw)
    y_raw = np.asarray(y_raw).astype(int)
    X_raw = np.asarray(X_raw, dtype=np.float32)
    D = X_raw.shape[1]
    k_orig = min(args.k_cap, max(1, int(D * args.k_ratio)))
    outer = StratifiedKFold(args.folds, shuffle=True, random_state=args.seed + 17 * run_id)
    rows = []
    for fold, (tr, te) in enumerate(outer.split(X_raw, y_raw)):
        scaler = MinMaxScaler()
        Xtr_full = scaler.fit_transform(X_raw[tr].copy())
        Xte_full = scaler.transform(X_raw[te])
        ytr, yte = y_raw[tr], y_raw[te]
        t_score = time.perf_counter()
        # Compute independent filter scores on the training fold only.
        # HMRF is used only for the GAM candidate pool; MI/mRMR/ReliefF baselines
        # use their own scoring sources so their names match their implementation.
        mi_scores_full_raw = mutual_info_classif(Xtr_full, ytr, random_state=args.mi_random_state)
        relief_scores_full_raw = np.asarray(components["reliefFScore"](Xtr_full, ytr), dtype=np.float64)
        mi_scores_full_raw = np.nan_to_num(mi_scores_full_raw, nan=0.0, posinf=0.0, neginf=0.0)
        relief_scores_full_raw = np.nan_to_num(relief_scores_full_raw, nan=0.0, posinf=0.0, neginf=0.0)
        mi_scores_full = normalize_score(mi_scores_full_raw)
        relief_scores_full = normalize_score(relief_scores_full_raw)
        scores_full = 0.5 * mi_scores_full + 0.5 * relief_scores_full
        score_time = time.perf_counter() - t_score

        pool_size = min(args.pool_size, D)
        pool = np.argsort(-scores_full)[:pool_size]
        Xtr = Xtr_full[:, pool]
        Xte = Xte_full[:, pool]
        scores = scores_full[pool]
        mi_scores = mi_scores_full[pool]
        relief_scores = relief_scores_full[pool]
        k = min(k_orig, pool_size)
        for method_name in method_names:
            cfg = METHODS[method_name]
            seed = args.seed + run_id * 1000 + fold * 37 + METHOD_SEED_OFFSET.get(method_name, 9999)
            try:
                np.random.seed(seed)
                tracemalloc.start()
                t0 = time.perf_counter()
                graph_info = {}
                module_ids = np.arange(pool_size, dtype=np.int32)
                module_info = {"n_modules": None, "largest_module_size": None, "mean_module_size": None}
                graph_build_time = 0.0
                if cfg.kind == "main_exact":
                    # Exact first-paper GAM baseline: use bench_gam.GAM and bench_gam.ga_gam_safe.
                    t_g = time.perf_counter()
                    gam = components["bench_gam"].GAM(Xtr, scores)
                    graph_build_time = time.perf_counter() - t_g
                    module_ids = labels_from_graph(gam.C, threshold=args.module_threshold)
                    counts = np.bincount(module_ids)
                    module_info = {
                        "n_modules": int(len(counts)),
                        "largest_module_size": int(counts.max()) if len(counts) else 0,
                        "mean_module_size": float(np.mean(counts)) if len(counts) else 0.0,
                    }
                    sol = run_with_bench_gam(components["bench_gam"], Xtr, ytr, k, gam, args.N, args.T, args.inner_folds)
                    graph_info = {"graph_kind": "main_exact_dense", "source": "bench_gam.GAM"}
                elif cfg.kind in ("dense_vector", "sparse_exact", "sparse_lsh"):
                    graph_kind = {"dense_vector": "dense", "sparse_exact": "exact_block", "sparse_lsh": "lsh"}[cfg.kind]
                    gam = SparseGAMAdapter(
                        Xtr, scores, graph_kind=graph_kind, top_k=args.top_k,
                        module_threshold=args.module_threshold, lambda_pair=args.lambda_red,
                        block_size=args.block_size, lsh_tables=args.lsh_tables, lsh_bits=args.lsh_bits,
                        random_state=seed,
                    )
                    graph_build_time = gam.graph_build_time_s
                    module_ids = gam.module_ids
                    module_info = gam.module_info
                    graph_info = gam.graph_summary
                    sol = run_with_bench_gam(components["bench_gam"], Xtr, ytr, k, gam, args.N, args.T, args.inner_folds)
                elif cfg.kind == "filter":
                    if args.baseline_scope == "full":
                        X_base_tr, X_base_te = Xtr_full, Xte_full
                        k_base = min(k_orig, D)
                        mi_base, relief_base = mi_scores_full, relief_scores_full
                    else:
                        X_base_tr, X_base_te = Xtr, Xte
                        k_base = k
                        mi_base, relief_base = mi_scores, relief_scores
                    if cfg.baseline == "mi":
                        sol = mi_topk(mi_base, k_base)
                    elif cfg.baseline == "mrmr":
                        sol = mrmr_greedy(X_base_tr, mi_base, k_base)
                    elif cfg.baseline == "relief":
                        sol = mi_topk(relief_base, k_base)
                    else:
                        raise ValueError(cfg.baseline)
                elif cfg.kind == "embedded":
                    if args.baseline_scope == "full":
                        X_base_tr, X_base_te = Xtr_full, Xte_full
                        k_base = min(k_orig, D)
                    else:
                        X_base_tr, X_base_te = Xtr, Xte
                        k_base = k
                    if cfg.baseline == "rf":
                        sol = rf_topk(X_base_tr, ytr, k_base, seed=seed,
                                      n_estimators=args.rf_estimators, class_weight=args.rf_class_weight)
                    else:
                        sol = embedded_select(X_base_tr, ytr, k_base, method=cfg.baseline, seed=seed)
                else:
                    raise ValueError(cfg.kind)

                if cfg.kind in ("filter", "embedded"):
                    eval_Xtr, eval_Xte = X_base_tr, X_base_te
                    selected_original = np.asarray(sol, dtype=np.int32) if args.baseline_scope == "full" else pool[np.asarray(sol, dtype=np.int32)]
                    metric_X = X_base_tr
                    metric_module_ids = np.arange(eval_Xtr.shape[1], dtype=np.int32)
                    k_report = int(len(sol))
                    D_effective = int(eval_Xtr.shape[1])
                    baseline_scope = args.baseline_scope
                else:
                    eval_Xtr, eval_Xte = Xtr, Xte
                    selected_original = pool[np.asarray(sol, dtype=np.int32)]
                    metric_X = Xtr
                    metric_module_ids = module_ids
                    k_report = int(k)
                    D_effective = int(pool_size)
                    baseline_scope = "pool"

                current, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
                wall = time.perf_counter() - t0
                ev = evaluate_outer(eval_Xtr, ytr, eval_Xte, yte, sol, seed=seed)
                row = {
                    "dataset": ds_name, "method": method_name, "method_kind": cfg.kind,
                    "run": int(run_id), "fold": int(fold), "data_path": path,
                    "D_orig": int(D), "D_pool": int(pool_size), "D_effective": int(D_effective), "k": int(k_report),
                    "N": int(args.N), "T": int(args.T), "folds": int(args.folds), "inner_folds": int(args.inner_folds),
                    "scoring": "hmrf_pool_mi_reliefF; baselines_use_independent_mi_or_relief",
                    "baseline_scope": baseline_scope, "mi_random_state": int(args.mi_random_state),
                    "lambda_red": float(args.lambda_red), "module_threshold": float(args.module_threshold),
                    "graph_build_time_s": float(graph_build_time), "score_time_s": float(score_time),
                    "wall_time_s": float(wall), "peak_memory_mb": float(peak / 1024 / 1024),
                    "n_sel": int(len(sol)), "pair_red": subset_pair_redundancy_from_X(metric_X, sol),
                    "module_dup": module_duplication(sol, metric_module_ids),
                    "module_coverage": module_coverage(sol, metric_module_ids),
                    "module_entropy": module_entropy(sol, metric_module_ids),
                    "selected_original_idx": [int(x) for x in np.asarray(selected_original, dtype=np.int32)],
                    "selected_original_hash": stable_subset_hash(selected_original),
                    **ev,
                    **{f"graph_{k0}": v for k0, v in graph_info.items()},
                    "n_modules": module_info.get("n_modules"),
                    "largest_module_size": module_info.get("largest_module_size"),
                    "mean_module_size": module_info.get("mean_module_size"),
                    "main_bench_gam_path": components["bench_gam_path"],
                    "main_code_dir": components["code_dir"],
                    "main_filter_dir": components["filter_dir"],
                }
                if args.diagnostic_mass and cfg.kind in ("sparse_exact", "sparse_lsh"):
                    try:
                        from sparse_corr_graph import SparseCorrGraph
                        dummy = SparseCorrGraph(gam.graph.tocsr(), module_ids, int(gam.graph_summary.get("top_k", 0)), 0.0, cfg.kind, "max", {})
                        mass = retained_correlation_mass(Xtr, dummy, sample_pairs=None if Xtr.shape[1] <= args.diagnostic_max_p else 200000, random_state=seed)
                        row.update({f"diagnostic_{k0}": v for k0, v in mass.items()})
                        row["diagnostic_note"] = "offline dense diagnostic only; not used in graph build"
                    except Exception as exc:
                        row["diagnostic_retained_correlation_mass_error"] = repr(exc)
                rows.append(row)
            except Exception as exc:
                tracemalloc.stop()
                rows.append({
                    "dataset": ds_name, "method": method_name, "method_kind": cfg.kind,
                    "run": int(run_id), "fold": int(fold), "data_path": path,
                    "D_orig": int(D), "D_pool": int(pool_size), "k": int(k),
                    "error": repr(exc),
                })
    return rows


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "AUTO"))
    p.add_argument("--code-dir", default=os.environ.get("CODE_DIR", "AUTO"), help="directory containing first-paper bench_gam.py")
    p.add_argument("--bench-gam-path", default=os.environ.get("BENCH_GAM_PATH", "AUTO"), help="optional direct path to first-paper bench_gam.py")
    p.add_argument("--filter-dir", default=os.environ.get("FILTER_DIR", "AUTO"), help="directory containing first-paper Filter.py")
    p.add_argument("--datasets", nargs="+", required=True)
    p.add_argument("--methods", nargs="+", default=["MainGAM-Exact", "DenseVector-MainGA", "SparseVector-MainGA", "LSH-SparseVector-MainGA", "MI-TopK", "mRMR", "ReliefF", "LASSO", "LinearSVM-L1", "ElasticNet", "RandomForest"])
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--run-offset", type=int, default=0)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--inner-folds", type=int, default=5)
    p.add_argument("--N", type=int, default=20)
    p.add_argument("--T", type=int, default=30)
    p.add_argument("--pool-size", type=int, default=1000)
    p.add_argument("--k-ratio", type=float, default=0.05)
    p.add_argument("--k-cap", type=int, default=200)
    p.add_argument("--lambda-red", type=float, default=0.6)
    p.add_argument("--module-threshold", type=float, default=0.75)
    p.add_argument("--top-k", default="sqrt")
    p.add_argument("--block-size", type=int, default=512)
    p.add_argument("--lsh-tables", type=int, default=8)
    p.add_argument("--lsh-bits", type=int, default=12)
    p.add_argument("--mi-random-state", type=int, default=42)
    p.add_argument("--baseline-scope", choices=["pool", "full"], default="pool",
                   help="Scope for filter/embedded baselines: pool compares inside the GAM candidate pool; full ranks original D features fold-safely.")
    p.add_argument("--rf-estimators", type=int, default=300)
    p.add_argument("--rf-class-weight", default="balanced", choices=["balanced", "balanced_subsample", "none"],
                   help="RandomForest class_weight; use 'none' to disable.")
    p.add_argument("--diagnostic-mass", action="store_true")
    p.add_argument("--diagnostic-max-p", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    if args.rf_class_weight == "none":
        args.rf_class_weight = None
    if args.data_dir == "AUTO":
        env = os.environ.get("DATA_DIR")
        if not env:
            raise FileNotFoundError("Set DATA_DIR or pass --data-dir")
        args.data_dir = env
    components = load_main_components(args)
    specs = parse_dataset_specs(args.datasets)
    for m in args.methods:
        if m not in METHODS:
            raise ValueError(f"Unknown method {m}. Available: {list(METHODS)}")
    print("Sparse-GAM main-exact runner", flush=True)
    print(f"Using MainGAM bench_gam.py: {components['bench_gam_path']}", flush=True)
    print(f"Using bench_gam.py from: {components['code_dir']}", flush=True)
    print(f"Using Filter.py from: {components['filter_dir']}", flush=True)
    print(f"Output: {args.out}", flush=True)
    for run_id in range(args.run_offset, args.run_offset + args.runs):
        for ds_name, ds_file in specs.items():
            t0 = time.time()
            try:
                rows = run_one_dataset(args, components, ds_name, ds_file, args.methods, run_id)
            except Exception as exc:
                rows = [{"dataset": ds_name, "run": run_id, "error": repr(exc)}]
            write_jsonl(args.out, rows)
            print(f"[{ds_name} run={run_id}] {len(rows)} rows, {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
