#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Metrics for feature-selection experiments."""
from __future__ import annotations

import numpy as np
from scipy import sparse


def selected_indices(sol):
    arr = np.asarray(sol)
    if arr.dtype == bool:
        return np.flatnonzero(arr).astype(np.int32)
    return arr.astype(np.int32)


def subset_pair_redundancy_from_X(X, idx) -> float:
    idx = selected_indices(idx)
    if idx.size <= 1:
        return 0.0
    Xs = np.asarray(X)[:, idx]
    Xs = Xs - np.nanmean(Xs, axis=0, keepdims=True)
    Xs[~np.isfinite(Xs)] = 0.0
    norm = np.linalg.norm(Xs, axis=0, keepdims=True)
    norm = np.where(norm > 1e-12, norm, 1.0)
    Xs = Xs / norm
    C = np.abs(Xs.T @ Xs)
    iu = np.triu_indices_from(C, k=1)
    return float(C[iu].mean()) if iu[0].size else 0.0


def subset_graph_redundancy(adj, idx) -> float:
    idx = selected_indices(idx)
    if idx.size <= 1:
        return 0.0
    if sparse.issparse(adj):
        sub = adj.tocsr()[idx][:, idx]
        # undirected mean over upper non-zero edges; absent edges count as zero for sparse graph score.
        dense = sub.toarray()
    else:
        dense = np.asarray(adj)[np.ix_(idx, idx)]
    iu = np.triu_indices_from(dense, k=1)
    return float(dense[iu].mean()) if iu[0].size else 0.0


def module_duplication(idx, module_ids) -> float:
    idx = selected_indices(idx)
    if idx.size == 0:
        return 0.0
    mids = np.asarray(module_ids)[idx]
    _, counts = np.unique(mids, return_counts=True)
    dup = np.maximum(counts - 1, 0).sum()
    return float(dup / idx.size)


def module_coverage(idx, module_ids) -> float:
    idx = selected_indices(idx)
    if idx.size == 0:
        return 0.0
    mids = np.asarray(module_ids)[idx]
    return float(len(np.unique(mids)) / idx.size)


def module_entropy(idx, module_ids) -> float:
    idx = selected_indices(idx)
    if idx.size == 0:
        return 0.0
    mids = np.asarray(module_ids)[idx]
    _, counts = np.unique(mids, return_counts=True)
    probs = counts / counts.sum()
    H = -np.sum(probs * np.log(probs + 1e-12))
    Hmax = np.log(len(counts)) if len(counts) > 1 else 1.0
    return float(H / (Hmax + 1e-12)) if len(counts) > 1 else 0.0
