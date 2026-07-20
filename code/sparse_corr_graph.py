#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sparse_corr_graph.py

Sparse correlation graph construction for Sparse-GAM / efficient graph-augmented
metaheuristic feature selection.

Main use case
-------------
Given a fold-specific candidate matrix X_pool with shape (n_samples, p_features),
construct a sparse Pearson-correlation graph without storing the full p x p dense
matrix. The graph stores, for each feature, only its strongest top-r absolute
correlation neighbors, where r can be sqrt(p), log2(p), an integer, or a custom
ratio.

Two construction modes are provided:

1) method="exact_block"
   Exact top-r Pearson neighbors using block-wise correlations.
   - Does NOT store the full p x p matrix.
   - Memory: O(block_size * p + p * r).
   - Arithmetic time is still O(n * p^2), because exact Pearson top-r neighbors
     require comparing each feature against all others.
   - This mode is the safest replacement for dense GAM when you want identical
     top-r neighbors without quadratic memory.

2) method="lsh"
   Approximate top-r Pearson neighbors using random-hyperplane LSH buckets.
   - Does not compare all feature pairs.
   - Expected cost depends on bucket sizes and can be substantially below p^2
     when buckets remain small.
   - Use this mode when the paper claims sub-quadratic graph approximation.
   - Because it is approximate, always report neighbor recall / retained
     correlation mass on small datasets where exact_block is feasible.

Important paper-writing note
----------------------------
If you use method="exact_block", claim "quadratic-memory avoidance" or
"memory-efficient sparse representation", not strict sub-quadratic time.
If you use method="lsh", you may describe it as approximate sub-quadratic
candidate-pair generation, subject to empirical validation.

Part of the anonymous Scalable-GAM reproducibility package.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np

try:
    from scipy import sparse
    from scipy.sparse import csgraph
except Exception as exc:  # pragma: no cover
    raise ImportError(
        "sparse_corr_graph.py requires scipy. Install with: pip install scipy"
    ) from exc

TopKSpec = Union[str, int, float]
SymMode = Literal["max", "mean", "mutual", "directed"]
BuildMethod = Literal["exact_block", "lsh"]


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class SparseCorrGraph:
    """Sparse feature-correlation graph.

    Attributes
    ----------
    adj : scipy.sparse.csr_matrix
        Sparse adjacency matrix with absolute Pearson correlations as weights.
        By default the graph is symmetric, unless sym_mode="directed" is used.
    module_ids : np.ndarray
        Connected-component module label for each feature.
    top_k : int
        Number of top neighbors requested per feature before symmetrization.
    threshold : float
        Minimum absolute correlation retained in the graph.
    method : str
        Construction method, e.g., "exact_block" or "lsh".
    sym_mode : str
        Symmetrization rule.
    metadata : dict
        Extra construction diagnostics.
    """

    adj: sparse.csr_matrix
    module_ids: np.ndarray
    top_k: int
    threshold: float
    method: str
    sym_mode: str
    metadata: Dict[str, Union[int, float, str, bool]]

    @property
    def n_features(self) -> int:
        return int(self.adj.shape[0])

    @property
    def n_edges_directed(self) -> int:
        return int(self.adj.nnz)

    @property
    def n_edges_undirected(self) -> int:
        if self.sym_mode == "directed":
            return int(self.adj.nnz)
        return int(self.adj.nnz // 2)

    @property
    def n_modules(self) -> int:
        return int(len(np.unique(self.module_ids)))

    @property
    def density(self) -> float:
        p = self.n_features
        if p <= 1:
            return 0.0
        return float(self.adj.nnz / (p * (p - 1)))

    def to_npz(self, path: str) -> None:
        """Save graph to .npz plus JSON metadata sidecar."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        sparse.save_npz(path, self.adj)
        meta_path = path + ".meta.json"
        payload = {
            "top_k": self.top_k,
            "threshold": self.threshold,
            "method": self.method,
            "sym_mode": self.sym_mode,
            "metadata": self.metadata,
            "module_ids": self.module_ids.tolist(),
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    @staticmethod
    def from_npz(path: str) -> "SparseCorrGraph":
        adj = sparse.load_npz(path).tocsr()
        with open(path + ".meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        return SparseCorrGraph(
            adj=adj,
            module_ids=np.asarray(meta["module_ids"], dtype=np.int32),
            top_k=int(meta["top_k"]),
            threshold=float(meta["threshold"]),
            method=str(meta["method"]),
            sym_mode=str(meta["sym_mode"]),
            metadata=dict(meta.get("metadata", {})),
        )


# ---------------------------------------------------------------------------
# Basic utilities
# ---------------------------------------------------------------------------

def resolve_top_k(p: int, top_k: TopKSpec = "sqrt", *, min_k: int = 1, max_k: Optional[int] = None) -> int:
    """Resolve top_k specification.

    Supported values
    ----------------
    - "sqrt": ceil(sqrt(p))
    - "log2": ceil(log2(p + 1))
    - int >= 1: exact value
    - float in (0, 1): ratio of p
    - float >= 1: rounded integer
    """
    if p <= 1:
        return 0
    if isinstance(top_k, str):
        key = top_k.lower()
        if key == "sqrt":
            k = int(math.ceil(math.sqrt(p)))
        elif key == "log2":
            k = int(math.ceil(math.log2(p + 1)))
        else:
            raise ValueError(f"Unsupported top_k string: {top_k!r}")
    elif isinstance(top_k, float):
        if 0 < top_k < 1:
            k = int(math.ceil(top_k * p))
        else:
            k = int(round(top_k))
    else:
        k = int(top_k)
    k = max(min_k, k)
    if max_k is not None:
        k = min(k, int(max_k))
    k = min(k, p - 1)
    return int(k)


def standardize_columns(X: np.ndarray, dtype: np.dtype = np.float32) -> np.ndarray:
    """Column-standardize feature matrix for Pearson correlation.

    Returns Xz with approximately zero mean and unit L2 norm per feature.
    Then Xz.T @ Xz equals Pearson correlation up to the sample convention.
    Constant columns become zeros.
    """
    X = np.asarray(X, dtype=dtype)
    if X.ndim != 2:
        raise ValueError("X must be a 2D array with shape (n_samples, n_features).")
    X = X.copy()
    col_mean = np.nanmean(X, axis=0, keepdims=True)
    X -= col_mean
    X[~np.isfinite(X)] = 0.0
    norm = np.linalg.norm(X, axis=0, keepdims=True)
    norm = np.where(norm > 1e-12, norm, 1.0)
    X /= norm
    return X.astype(dtype, copy=False)


def _merge_topk(
    old_idx: np.ndarray,
    old_val: np.ndarray,
    new_idx: np.ndarray,
    new_val: np.ndarray,
    top_k: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Merge row-wise old/new candidates and keep top_k by value."""
    if new_idx.size == 0:
        return old_idx, old_val
    idx = np.concatenate([old_idx, new_idx], axis=1)
    val = np.concatenate([old_val, new_val], axis=1)

    # Remove invalid and duplicate self placeholders. Duplicate neighbor indices
    # are allowed temporarily; the final CSR sum/max handles them after row build.
    if idx.shape[1] <= top_k:
        order = np.argsort(-val, axis=1)
        row = np.arange(idx.shape[0])[:, None]
        return idx[row, order], val[row, order]

    part = np.argpartition(-val, kth=top_k - 1, axis=1)[:, :top_k]
    row = np.arange(idx.shape[0])[:, None]
    idx_k = idx[row, part]
    val_k = val[row, part]
    order = np.argsort(-val_k, axis=1)
    return idx_k[row, order], val_k[row, order]


def _symmetrize(adj: sparse.csr_matrix, sym_mode: SymMode) -> sparse.csr_matrix:
    """Symmetrize sparse top-k graph."""
    adj = adj.tocsr()
    adj.setdiag(0.0)
    adj.eliminate_zeros()

    if sym_mode == "directed":
        return adj
    if sym_mode == "max":
        out = adj.maximum(adj.T)
    elif sym_mode == "mean":
        out = (adj + adj.T) * 0.5
    elif sym_mode == "mutual":
        # Keep only edges that appear in both directions, with max weight.
        mask = adj.multiply(adj.T)
        mask.data = np.ones_like(mask.data)
        out = adj.maximum(adj.T).multiply(mask)
    else:
        raise ValueError(f"Unsupported sym_mode: {sym_mode}")
    out.setdiag(0.0)
    out.eliminate_zeros()
    return out.tocsr()


def connected_modules(adj: sparse.csr_matrix) -> np.ndarray:
    """Return connected-component labels for a sparse graph."""
    if adj.shape[0] == 0:
        return np.array([], dtype=np.int32)
    _, labels = csgraph.connected_components(adj, directed=False, return_labels=True)
    return labels.astype(np.int32)


# ---------------------------------------------------------------------------
# Exact block-wise sparse top-r graph
# ---------------------------------------------------------------------------

def build_exact_block_topk_graph(
    X: np.ndarray,
    *,
    top_k: TopKSpec = "sqrt",
    threshold: float = 0.0,
    block_size: int = 256,
    sym_mode: SymMode = "max",
    dtype: np.dtype = np.float32,
) -> SparseCorrGraph:
    """Build exact top-k absolute Pearson graph without storing dense p x p matrix.

    Parameters
    ----------
    X : ndarray, shape (n_samples, p_features)
        Fold-specific candidate-pool matrix.
    top_k : {"sqrt", "log2", int, float}
        Number of strongest neighbors to keep per feature before symmetrization.
    threshold : float, default=0.0
        Drop edges with abs(correlation) < threshold after top-k selection.
    block_size : int, default=256
        Number of feature rows processed per matrix block.
    sym_mode : {"max", "mean", "mutual", "directed"}
        How to symmetrize directed top-k neighbors.

    Notes
    -----
    This function avoids O(p^2) memory, but still performs exact all-pairs
    comparisons in blocks, so arithmetic time remains O(n p^2).
    """
    Xz = standardize_columns(X, dtype=dtype)
    n, p = Xz.shape
    k = resolve_top_k(p, top_k)
    if p <= 1 or k == 0:
        adj = sparse.csr_matrix((p, p), dtype=dtype)
        return SparseCorrGraph(adj, np.arange(p, dtype=np.int32), k, threshold, "exact_block", sym_mode, {})

    block_size = max(1, int(block_size))
    rows_all: List[np.ndarray] = []
    cols_all: List[np.ndarray] = []
    data_all: List[np.ndarray] = []

    for start in range(0, p, block_size):
        end = min(start + block_size, p)
        b = end - start
        # Running top-k for the b query features.
        top_idx = np.full((b, 0), -1, dtype=np.int32)
        top_val = np.full((b, 0), -np.inf, dtype=dtype)

        for j0 in range(0, p, block_size):
            j1 = min(j0 + block_size, p)
            corr = np.abs(Xz[:, start:end].T @ Xz[:, j0:j1]).astype(dtype, copy=False)
            # Exclude self-correlations inside diagonal block.
            if j0 < end and j1 > start:
                a = max(start, j0)
                c = min(end, j1)
                local_rows = np.arange(a - start, c - start)
                local_cols = np.arange(a - j0, c - j0)
                corr[local_rows, local_cols] = -np.inf

            cand_cols = np.arange(j0, j1, dtype=np.int32)
            cand_idx = np.broadcast_to(cand_cols[None, :], corr.shape)
            top_idx, top_val = _merge_topk(top_idx, top_val, cand_idx, corr, k)

        valid = np.isfinite(top_val) & (top_val >= float(threshold)) & (top_idx >= 0)
        if np.any(valid):
            rr = np.repeat(np.arange(start, end, dtype=np.int32)[:, None], k, axis=1)[valid]
            cc = top_idx[valid].astype(np.int32)
            vv = top_val[valid].astype(dtype)
            rows_all.append(rr)
            cols_all.append(cc)
            data_all.append(vv)

    if rows_all:
        rows = np.concatenate(rows_all)
        cols = np.concatenate(cols_all)
        data = np.concatenate(data_all)
    else:
        rows = cols = np.array([], dtype=np.int32)
        data = np.array([], dtype=dtype)

    adj = sparse.coo_matrix((data, (rows, cols)), shape=(p, p), dtype=dtype).tocsr()
    adj = _symmetrize(adj, sym_mode)
    module_ids = connected_modules(adj)
    meta = {
        "n_samples": int(n),
        "n_features": int(p),
        "block_size": int(block_size),
        "dtype": str(np.dtype(dtype)),
        "exact_neighbors": True,
    }
    return SparseCorrGraph(adj, module_ids, k, float(threshold), "exact_block", sym_mode, meta)


# ---------------------------------------------------------------------------
# Approximate LSH sparse graph
# ---------------------------------------------------------------------------

def _pack_bits(bits: np.ndarray) -> np.ndarray:
    """Pack boolean signature rows into hashable byte strings."""
    packed = np.packbits(bits.astype(np.uint8), axis=1)
    # Convert each row to Python bytes for dictionary bucket keys.
    return np.asarray([row.tobytes() for row in packed], dtype=object)


def _update_pair_topk_maps(
    heaps: List[Dict[int, float]],
    i: int,
    j: int,
    val: float,
    top_k: int,
) -> None:
    """Dictionary-based top-k update for approximate LSH candidate pairs.

    This avoids list.index() scans. For each row feature, duplicate candidate
    updates are O(1) average time. The occasional minimum lookup is O(top_k),
    but it is triggered only when a row already has top_k neighbors. With the
    default top_k=sqrt(p), this remains lightweight and removes the main
    duplicate-search overhead of the earlier small-list implementation.
    """
    if i == j:
        return
    for a, b in ((i, j), (j, i)):
        row = heaps[a]
        old = row.get(b)
        if old is not None:
            if val > old:
                row[b] = float(val)
            continue
        if len(row) < top_k:
            row[b] = float(val)
        else:
            min_key = min(row, key=row.get)
            if val > row[min_key]:
                del row[min_key]
                row[b] = float(val)


def build_lsh_topk_graph(
    X: np.ndarray,
    *,
    top_k: TopKSpec = "sqrt",
    threshold: float = 0.0,
    n_tables: int = 8,
    n_bits: int = 12,
    max_bucket_size: int = 256,
    sym_mode: SymMode = "max",
    random_state: int = 42,
    dtype: np.dtype = np.float32,
) -> SparseCorrGraph:
    """Build approximate sparse correlation graph using random-hyperplane LSH.

    This mode avoids all-pairs comparison. Features are normalized columns. Each
    LSH table hashes features into buckets by signs of random projections over
    the sample dimension. Exact correlations are computed only for features that
    collide in at least one bucket. Large buckets are truncated to avoid worst-case
    quadratic behavior.

    Parameters
    ----------
    X : ndarray, shape (n_samples, p_features)
    top_k : {"sqrt", "log2", int, float}
    threshold : float
    n_tables : int
        Number of independent LSH tables.
    n_bits : int
        Number of random hyperplanes per table. Larger values create smaller
        buckets and faster but lower-recall graphs.
    max_bucket_size : int
        Skip or subsample buckets larger than this size.
    sym_mode : {"max", "mean", "mutual", "directed"}
    random_state : int

    Returns
    -------
    SparseCorrGraph

    Notes
    -----
    This is an approximate sub-quadratic candidate-pair generator. Always validate
    graph quality against exact_block on feasible datasets.
    """
    Xz = standardize_columns(X, dtype=dtype)
    n, p = Xz.shape
    k = resolve_top_k(p, top_k)
    rng = np.random.default_rng(random_state)

    if p <= 1 or k == 0:
        adj = sparse.csr_matrix((p, p), dtype=dtype)
        return SparseCorrGraph(adj, np.arange(p, dtype=np.int32), k, threshold, "lsh", sym_mode, {})

    heaps: List[Dict[int, float]] = [dict() for _ in range(p)]
    compared_pairs = 0
    skipped_large_buckets = 0

    for _ in range(int(n_tables)):
        planes = rng.standard_normal(size=(n, int(n_bits))).astype(dtype)
        signs = (Xz.T @ planes) >= 0  # shape: (p, n_bits)
        keys = _pack_bits(signs)

        buckets: Dict[bytes, List[int]] = {}
        for idx, key in enumerate(keys):
            buckets.setdefault(key, []).append(idx)

        for feats in buckets.values():
            m = len(feats)
            if m <= 1:
                continue
            if m > max_bucket_size:
                skipped_large_buckets += 1
                # Subsample to preserve speed and reduce giant-bucket domination.
                feats = rng.choice(feats, size=max_bucket_size, replace=False).tolist()
                m = len(feats)
            F = np.asarray(feats, dtype=np.int32)
            C = np.abs(Xz[:, F].T @ Xz[:, F]).astype(dtype, copy=False)
            np.fill_diagonal(C, -np.inf)
            tri_i, tri_j = np.triu_indices(m, k=1)
            vals = C[tri_i, tri_j]
            keep = np.isfinite(vals) & (vals >= float(threshold))
            tri_i = tri_i[keep]
            tri_j = tri_j[keep]
            vals = vals[keep]
            compared_pairs += int(len(vals))
            for a, b, val in zip(tri_i, tri_j, vals):
                _update_pair_topk_maps(heaps, int(F[a]), int(F[b]), float(val), k)

    rows: List[int] = []
    cols: List[int] = []
    data: List[float] = []
    for i in range(p):
        if not heaps[i]:
            continue
        idxs = np.fromiter(heaps[i].keys(), dtype=np.int32)
        vals = np.fromiter(heaps[i].values(), dtype=dtype)
        order = np.argsort(-vals)[:k]
        vals = vals[order]
        idxs = idxs[order]
        mask = vals >= float(threshold)
        rows.extend([i] * int(mask.sum()))
        cols.extend(idxs[mask].tolist())
        data.extend(vals[mask].astype(float).tolist())

    adj = sparse.coo_matrix((np.asarray(data, dtype=dtype), (rows, cols)), shape=(p, p), dtype=dtype).tocsr()
    adj = _symmetrize(adj, sym_mode)
    module_ids = connected_modules(adj)
    meta = {
        "n_samples": int(n),
        "n_features": int(p),
        "n_tables": int(n_tables),
        "n_bits": int(n_bits),
        "max_bucket_size": int(max_bucket_size),
        "random_state": int(random_state),
        "compared_pairs_after_threshold": int(compared_pairs),
        "skipped_or_subsampled_large_buckets": int(skipped_large_buckets),
        "exact_neighbors": False,
    }
    return SparseCorrGraph(adj, module_ids, k, float(threshold), "lsh", sym_mode, meta)


# ---------------------------------------------------------------------------
# Public build API and diagnostics
# ---------------------------------------------------------------------------

def build_sparse_corr_graph(
    X: np.ndarray,
    *,
    top_k: TopKSpec = "sqrt",
    threshold: float = 0.0,
    method: BuildMethod = "exact_block",
    sym_mode: SymMode = "max",
    block_size: int = 256,
    n_tables: int = 8,
    n_bits: int = 12,
    max_bucket_size: int = 256,
    random_state: int = 42,
    dtype: np.dtype = np.float32,
) -> SparseCorrGraph:
    """Build a sparse absolute-Pearson correlation graph.

    Use this as the main entry point in Sparse-GAM.
    """
    if method == "exact_block":
        return build_exact_block_topk_graph(
            X,
            top_k=top_k,
            threshold=threshold,
            block_size=block_size,
            sym_mode=sym_mode,
            dtype=dtype,
        )
    if method == "lsh":
        return build_lsh_topk_graph(
            X,
            top_k=top_k,
            threshold=threshold,
            n_tables=n_tables,
            n_bits=n_bits,
            max_bucket_size=max_bucket_size,
            sym_mode=sym_mode,
            random_state=random_state,
            dtype=dtype,
        )
    raise ValueError(f"Unsupported method: {method}")


def graph_summary(graph: SparseCorrGraph) -> Dict[str, Union[int, float, str]]:
    """Return compact graph diagnostics for JSONL experiment logs."""
    degrees = np.diff(graph.adj.indptr)
    weights = graph.adj.data
    return {
        "method": graph.method,
        "sym_mode": graph.sym_mode,
        "n_features": graph.n_features,
        "top_k": graph.top_k,
        "threshold": graph.threshold,
        "n_edges_directed": graph.n_edges_directed,
        "n_edges_undirected": graph.n_edges_undirected,
        "density": graph.density,
        "n_modules": graph.n_modules,
        "degree_mean": float(degrees.mean()) if len(degrees) else 0.0,
        "degree_max": int(degrees.max()) if len(degrees) else 0,
        "weight_mean": float(weights.mean()) if len(weights) else 0.0,
        "weight_max": float(weights.max()) if len(weights) else 0.0,
    }


def retained_correlation_mass(
    X: np.ndarray,
    graph: SparseCorrGraph,
    *,
    sample_pairs: Optional[int] = None,
    random_state: int = 42,
) -> Dict[str, float]:
    """Estimate how much absolute-correlation mass the sparse graph retains.

    For small p and sample_pairs=None, computes the exact dense upper-triangle
    correlation mass. For larger p, set sample_pairs to estimate using sampled
    pairs.
    """
    Xz = standardize_columns(X)
    p = Xz.shape[1]
    rng = np.random.default_rng(random_state)

    sparse_mass = float(graph.adj.sum() / (1 if graph.sym_mode == "directed" else 2))

    if sample_pairs is None and p <= 5000:
        C = np.abs(Xz.T @ Xz)
        iu = np.triu_indices(p, k=1)
        total = float(C[iu].sum())
        possible_pairs = int(len(iu[0]))
        return {
            "sparse_abs_corr_mass": sparse_mass,
            "total_abs_corr_mass": total,
            "retained_mass_ratio": sparse_mass / (total + 1e-12),
            "pairs_evaluated_for_total": possible_pairs,
        }

    if sample_pairs is None:
        sample_pairs = min(1_000_000, p * max(1, graph.top_k) * 20)
    i = rng.integers(0, p, size=sample_pairs)
    j = rng.integers(0, p, size=sample_pairs)
    mask = i != j
    i, j = i[mask], j[mask]
    vals = np.abs(np.sum(Xz[:, i] * Xz[:, j], axis=0))
    mean_pair_mass = float(vals.mean()) if len(vals) else 0.0
    estimated_total = mean_pair_mass * (p * (p - 1) / 2)
    return {
        "sparse_abs_corr_mass": sparse_mass,
        "estimated_total_abs_corr_mass": float(estimated_total),
        "retained_mass_ratio_estimated": sparse_mass / (estimated_total + 1e-12),
        "pairs_sampled_for_total": int(len(vals)),
    }


def neighbor_recall_against_exact(
    approx: SparseCorrGraph,
    exact: SparseCorrGraph,
    *,
    average: Literal["macro", "micro"] = "macro",
) -> float:
    """Compute top-neighbor recall of an approximate graph against exact graph.

    Both graphs should use the same number of nodes and comparable top_k.
    """
    if approx.n_features != exact.n_features:
        raise ValueError("approx and exact graphs must have the same number of features.")
    recalls = []
    hits = 0
    total = 0
    for i in range(exact.n_features):
        e = set(exact.adj.indices[exact.adj.indptr[i] : exact.adj.indptr[i + 1]])
        a = set(approx.adj.indices[approx.adj.indptr[i] : approx.adj.indptr[i + 1]])
        if not e:
            continue
        h = len(e & a)
        if average == "macro":
            recalls.append(h / len(e))
        else:
            hits += h
            total += len(e)
    if average == "macro":
        return float(np.mean(recalls)) if recalls else 0.0
    return float(hits / max(1, total))


# ---------------------------------------------------------------------------
# Sparse-GAM operator helper: vectorized penalty scoring
# ---------------------------------------------------------------------------

def sparse_candidate_scores(
    graph: SparseCorrGraph,
    relevance: np.ndarray,
    candidates: Sequence[int],
    selected: Sequence[int],
    *,
    lambda_red: float = 0.6,
    normalize_penalty: bool = True,
) -> np.ndarray:
    """Vectorized sparse graph-aware candidate scoring.

    Computes:
        score(c | S) = relevance[c] - lambda_red * sum_{s in S} A[c, s]

    This replaces Python-loop candidate scoring in graph-aware crossover.
    """
    cand = np.asarray(candidates, dtype=np.int32)
    sel = np.asarray(selected, dtype=np.int32)
    if cand.size == 0:
        return np.array([], dtype=np.float32)
    rel = np.asarray(relevance, dtype=np.float32)[cand]
    if sel.size == 0:
        return rel
    penalty = np.asarray(graph.adj[cand][:, sel].sum(axis=1)).ravel().astype(np.float32)
    if normalize_penalty:
        penalty = penalty / max(1, len(sel))
    return rel - float(lambda_red) * penalty


def choose_best_sparse_candidate(
    graph: SparseCorrGraph,
    relevance: np.ndarray,
    candidates: Sequence[int],
    selected: Sequence[int],
    *,
    lambda_red: float = 0.6,
    rng: Optional[np.random.Generator] = None,
    jitter: float = 0.0,
) -> int:
    """Return best candidate under vectorized sparse graph-aware scoring."""
    cand = np.asarray(candidates, dtype=np.int32)
    if cand.size == 0:
        raise ValueError("candidates must not be empty")
    scores = sparse_candidate_scores(graph, relevance, cand, selected, lambda_red=lambda_red)
    if jitter > 0:
        if rng is None:
            rng = np.random.default_rng()
        scores = scores + rng.normal(0.0, jitter, size=scores.shape)
    return int(cand[int(np.argmax(scores))])


# ---------------------------------------------------------------------------
# CLI smoke test / graph builder
# ---------------------------------------------------------------------------

def _load_csv_matrix(path: str, label_col: str = "last") -> Tuple[np.ndarray, Optional[np.ndarray]]:
    import pandas as pd

    df = pd.read_csv(path)
    if label_col == "none":
        return df.values.astype(np.float32), None
    if label_col == "last":
        X = df.iloc[:, :-1].values.astype(np.float32)
        y = df.iloc[:, -1].values
    elif label_col == "first":
        X = df.iloc[:, 1:].values.astype(np.float32)
        y = df.iloc[:, 0].values
    else:
        y = df[label_col].values
        X = df.drop(columns=[label_col]).values.astype(np.float32)
    return X, y


def main() -> None:
    ap = argparse.ArgumentParser(description="Build sparse top-r Pearson correlation graph for Sparse-GAM.")
    ap.add_argument("--csv", type=str, default=None, help="Optional CSV input. Last column is label by default.")
    ap.add_argument("--label-col", default="last", help="last, first, none, or column name.")
    ap.add_argument("--method", choices=["exact_block", "lsh"], default="exact_block")
    ap.add_argument("--top-k", default="sqrt", help="sqrt, log2, int, or ratio float.")
    ap.add_argument("--threshold", type=float, default=0.0)
    ap.add_argument("--block-size", type=int, default=256)
    ap.add_argument("--n-tables", type=int, default=8)
    ap.add_argument("--n-bits", type=int, default=12)
    ap.add_argument("--max-bucket-size", type=int, default=256)
    ap.add_argument("--sym-mode", choices=["max", "mean", "mutual", "directed"], default="max")
    ap.add_argument("--out", type=str, default=None, help="Optional output .npz path.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--demo", action="store_true", help="Run a synthetic smoke test.")
    args = ap.parse_args()

    def parse_topk(x: str) -> TopKSpec:
        if x in {"sqrt", "log2"}:
            return x
        try:
            if "." in x:
                return float(x)
            return int(x)
        except ValueError:
            raise ValueError(f"Cannot parse --top-k={x!r}")

    if args.demo:
        rng = np.random.default_rng(args.seed)
        X = rng.normal(size=(80, 1000)).astype(np.float32)
        # Inject correlated feature groups.
        for g in range(10):
            base = rng.normal(size=(80, 1)).astype(np.float32)
            X[:, g * 20 : g * 20 + 20] = base + 0.15 * rng.normal(size=(80, 20)).astype(np.float32)
    elif args.csv:
        X, _ = _load_csv_matrix(args.csv, args.label_col)
    else:
        raise SystemExit("Provide --csv PATH or use --demo.")

    graph = build_sparse_corr_graph(
        X,
        top_k=parse_topk(args.top_k),
        threshold=args.threshold,
        method=args.method,
        sym_mode=args.sym_mode,
        block_size=args.block_size,
        n_tables=args.n_tables,
        n_bits=args.n_bits,
        max_bucket_size=args.max_bucket_size,
        random_state=args.seed,
    )
    print(json.dumps(graph_summary(graph), indent=2, ensure_ascii=False))
    if args.out:
        graph.to_npz(args.out)
        print(f"Saved graph: {args.out}")


if __name__ == "__main__":
    main()
