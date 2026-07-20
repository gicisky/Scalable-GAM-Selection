#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
vectorized_ops.py

Vectorized graph-aware operators for Sparse-GAM.

The key candidate-scoring rule is unchanged from graph-aware GAM:

    score(c | S) = relevance[c] - lambda_red * sum_{s in S} A[c, s]

where A is either a dense Pearson-correlation matrix or a sparse CSR graph.
This module implements the rule in batch form, so crossover/repair can avoid
Python-level candidate-by-candidate loops.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple, Union, Dict

import numpy as np

try:
    from scipy import sparse
except Exception as exc:  # pragma: no cover
    raise ImportError("vectorized_ops.py requires scipy. Install with: pip install scipy") from exc

GraphLike = Union[np.ndarray, sparse.spmatrix]


@dataclass
class OperatorTiming:
    """Small container used by callers if they want to log operator timing."""
    n_candidates_scored: int = 0
    n_fill_steps: int = 0


def as_rng(rng: Optional[Union[int, np.random.Generator]] = None) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


def selected_indices(solution: Union[np.ndarray, Sequence[int]]) -> np.ndarray:
    """Return selected feature indices from a boolean mask or index list."""
    arr = np.asarray(solution)
    if arr.dtype == bool:
        return np.flatnonzero(arr).astype(np.int32)
    return arr.astype(np.int32, copy=False)


def make_bool_solution(indices: Sequence[int], p: int) -> np.ndarray:
    sol = np.zeros(int(p), dtype=bool)
    idx = np.asarray(indices, dtype=np.int32)
    idx = idx[(idx >= 0) & (idx < p)]
    sol[np.unique(idx)] = True
    return sol


def _safe_candidates(candidates: Sequence[int], p: int, forbidden: Optional[Sequence[int]] = None) -> np.ndarray:
    cand = np.asarray(candidates, dtype=np.int32)
    if cand.size == 0:
        return cand
    cand = cand[(cand >= 0) & (cand < p)]
    if forbidden is not None and len(forbidden) > 0:
        mask = np.ones(p, dtype=bool)
        mask[np.asarray(forbidden, dtype=np.int32)] = False
        cand = cand[mask[cand]]
    return np.unique(cand).astype(np.int32)


def redundancy_penalty(
    graph: GraphLike,
    candidates: Sequence[int],
    selected: Sequence[int],
    *,
    normalize: bool = False,
) -> np.ndarray:
    """Batch compute sum of graph weights between candidates and selected.

    Parameters
    ----------
    graph : ndarray or scipy sparse matrix
        Dense correlation matrix or sparse adjacency matrix.
    candidates : index sequence
    selected : index sequence
    normalize : bool
        If True, return average penalty over |selected| rather than sum.

    Returns
    -------
    penalties : ndarray, shape (len(candidates),)
    """
    cand = np.asarray(candidates, dtype=np.int32)
    sel = np.asarray(selected, dtype=np.int32)
    if cand.size == 0 or sel.size == 0:
        return np.zeros(cand.size, dtype=np.float32)
    if sparse.issparse(graph):
        vals = graph.tocsr()[cand][:, sel].sum(axis=1)
        out = np.asarray(vals).reshape(-1).astype(np.float32)
    else:
        A = np.asarray(graph)
        out = A[np.ix_(cand, sel)].sum(axis=1).astype(np.float32)
    if normalize and sel.size > 0:
        out = out / float(sel.size)
    return out


def score_candidates(
    graph: GraphLike,
    relevance: np.ndarray,
    candidates: Sequence[int],
    selected: Sequence[int],
    *,
    lambda_red: float = 0.6,
    normalize_penalty: bool = False,
    random_tie_break: bool = True,
    rng: Optional[Union[int, np.random.Generator]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return candidate scores and aligned candidate ids."""
    p = len(relevance)
    cand = _safe_candidates(candidates, p, forbidden=None)
    if cand.size == 0:
        return np.array([], dtype=np.float32), cand
    rel = np.asarray(relevance, dtype=np.float32)[cand]
    pen = redundancy_penalty(graph, cand, selected, normalize=normalize_penalty)
    scores = rel - float(lambda_red) * pen
    if random_tie_break:
        rg = as_rng(rng)
        scores = scores + rg.normal(0.0, 1e-9, size=scores.shape).astype(np.float32)
    return scores.astype(np.float32), cand


def select_next_feature(
    graph: GraphLike,
    relevance: np.ndarray,
    candidates: Sequence[int],
    selected: Sequence[int],
    *,
    lambda_red: float = 0.6,
    normalize_penalty: bool = False,
    rng: Optional[Union[int, np.random.Generator]] = None,
) -> Optional[int]:
    """Select one feature using the vectorized graph-aware score."""
    cand = _safe_candidates(candidates, len(relevance), forbidden=selected)
    if cand.size == 0:
        return None
    scores, aligned = score_candidates(
        graph, relevance, cand, selected,
        lambda_red=lambda_red,
        normalize_penalty=normalize_penalty,
        rng=rng,
    )
    if aligned.size == 0:
        return None
    return int(aligned[int(np.argmax(scores))])


def vectorized_fill_repair(
    solution: Union[np.ndarray, Sequence[int]],
    k: int,
    relevance: np.ndarray,
    graph: GraphLike,
    *,
    candidate_pool: Optional[Sequence[int]] = None,
    lambda_red: float = 0.6,
    normalize_penalty: bool = False,
    rng: Optional[Union[int, np.random.Generator]] = None,
) -> np.ndarray:
    """Repair a subset to exactly k selected features.

    If the subset is oversized, remove lower-relevance features first.
    If undersized, iteratively add graph-aware best candidates using the
    vectorized score rule. The output is a boolean vector.
    """
    rg = as_rng(rng)
    p = len(relevance)
    k = int(max(1, min(k, p)))
    sel = selected_indices(solution)
    sel = np.unique(sel[(sel >= 0) & (sel < p)]).astype(np.int32)

    if sel.size > k:
        rel = np.asarray(relevance)[sel]
        # keep top-k relevance among already selected; ties random.
        jitter = rg.normal(0.0, 1e-9, size=rel.shape)
        keep = np.argsort(-(rel + jitter))[:k]
        sel = sel[keep]

    if candidate_pool is None:
        pool = np.arange(p, dtype=np.int32)
    else:
        pool = _safe_candidates(candidate_pool, p)
        if pool.size == 0:
            pool = np.arange(p, dtype=np.int32)

    while sel.size < k:
        cand = _safe_candidates(pool, p, forbidden=sel)
        if cand.size == 0:
            # Fallback over all features.
            cand = _safe_candidates(np.arange(p), p, forbidden=sel)
        if cand.size == 0:
            break
        nxt = select_next_feature(
            graph, relevance, cand, sel,
            lambda_red=lambda_red,
            normalize_penalty=normalize_penalty,
            rng=rg,
        )
        if nxt is None:
            break
        sel = np.append(sel, nxt).astype(np.int32)

    return make_bool_solution(sel, p)


def vectorized_crossover(
    parent_a: Union[np.ndarray, Sequence[int]],
    parent_b: Union[np.ndarray, Sequence[int]],
    k: int,
    relevance: np.ndarray,
    graph: GraphLike,
    *,
    lambda_red: float = 0.6,
    candidate_pool: Optional[Sequence[int]] = None,
    seed_top: int = 1,
    normalize_penalty: bool = False,
    rng: Optional[Union[int, np.random.Generator]] = None,
) -> np.ndarray:
    """Graph-aware crossover with batched candidate scoring.

    The child is built from the union of both parents whenever possible. If the
    union is smaller than k, the repair/fill step draws from candidate_pool.
    """
    rg = as_rng(rng)
    p = len(relevance)
    k = int(max(1, min(k, p)))
    a = selected_indices(parent_a)
    b = selected_indices(parent_b)
    union = np.unique(np.concatenate([a, b])).astype(np.int32)
    union = union[(union >= 0) & (union < p)]

    if union.size == 0:
        return vectorized_fill_repair([], k, relevance, graph, candidate_pool=candidate_pool,
                                      lambda_red=lambda_red, normalize_penalty=normalize_penalty, rng=rg)

    # Seed with a few high-relevance features from the parental union to avoid
    # starting from an empty subset. Then fill with graph-aware scores.
    seed_top = int(max(1, min(seed_top, k, union.size)))
    rel_u = np.asarray(relevance)[union]
    jitter = rg.normal(0.0, 1e-9, size=rel_u.shape)
    selected = union[np.argsort(-(rel_u + jitter))[:seed_top]].astype(np.int32)

    # Prefer parental union first; if exhausted, fill from global candidate pool.
    while selected.size < k:
        cand = _safe_candidates(union, p, forbidden=selected)
        if cand.size == 0:
            break
        nxt = select_next_feature(graph, relevance, cand, selected,
                                  lambda_red=lambda_red,
                                  normalize_penalty=normalize_penalty,
                                  rng=rg)
        if nxt is None:
            break
        selected = np.append(selected, nxt).astype(np.int32)

    child = make_bool_solution(selected, p)
    if selected.size < k:
        child = vectorized_fill_repair(child, k, relevance, graph, candidate_pool=candidate_pool,
                                       lambda_red=lambda_red, normalize_penalty=normalize_penalty, rng=rg)
    return child


def vectorized_mutation_repair(
    solution: Union[np.ndarray, Sequence[int]],
    k: int,
    relevance: np.ndarray,
    graph: GraphLike,
    *,
    mutation_rate: float = 0.05,
    candidate_pool: Optional[Sequence[int]] = None,
    lambda_red: float = 0.6,
    normalize_penalty: bool = False,
    rng: Optional[Union[int, np.random.Generator]] = None,
) -> np.ndarray:
    """k-preserving mutation followed by vectorized repair."""
    rg = as_rng(rng)
    p = len(relevance)
    sol = vectorized_fill_repair(solution, k, relevance, graph, candidate_pool=candidate_pool,
                                 lambda_red=lambda_red, normalize_penalty=normalize_penalty, rng=rg)
    if rg.random() >= float(mutation_rate):
        return sol
    sel = np.flatnonzero(sol)
    if sel.size == 0:
        return sol
    # Remove one lower-relevance selected feature with probability biased by rank.
    rel = np.asarray(relevance)[sel]
    order = np.argsort(rel)  # low relevance first
    n_low = max(1, int(np.ceil(sel.size * 0.35)))
    out = int(rg.choice(sel[order[:n_low]]))
    sol[out] = False
    return vectorized_fill_repair(sol, k, relevance, graph, candidate_pool=candidate_pool,
                                  lambda_red=lambda_red, normalize_penalty=normalize_penalty, rng=rg)


def dense_loop_crossover_reference(
    parent_a: Union[np.ndarray, Sequence[int]],
    parent_b: Union[np.ndarray, Sequence[int]],
    k: int,
    relevance: np.ndarray,
    dense_corr: np.ndarray,
    *,
    lambda_red: float = 0.6,
    rng: Optional[Union[int, np.random.Generator]] = None,
) -> np.ndarray:
    """Reference loop implementation for ablation/unit tests.

    This is intentionally slower. It uses the same score formula as the vectorized
    implementation but evaluates candidates one by one in Python.
    """
    rg = as_rng(rng)
    p = len(relevance)
    a = selected_indices(parent_a)
    b = selected_indices(parent_b)
    union = np.unique(np.concatenate([a, b])).astype(np.int32)
    union = union[(union >= 0) & (union < p)]
    if union.size == 0:
        union = np.arange(p, dtype=np.int32)
    selected = []
    # seed best relevance
    selected.append(int(union[int(np.argmax(np.asarray(relevance)[union]))]))
    while len(selected) < min(k, p):
        best_f = None
        best_score = -np.inf
        for f in union:
            if int(f) in selected:
                continue
            penalty = float(np.asarray(dense_corr)[int(f), selected].sum()) if selected else 0.0
            score = float(relevance[int(f)]) - float(lambda_red) * penalty + float(rg.normal(0, 1e-9))
            if score > best_score:
                best_score = score
                best_f = int(f)
        if best_f is None:
            remaining = [i for i in range(p) if i not in selected]
            if not remaining:
                break
            best_f = int(remaining[int(np.argmax(np.asarray(relevance)[remaining]))])
        selected.append(best_f)
    return make_bool_solution(selected, p)


if __name__ == "__main__":  # simple smoke test
    from scipy import sparse as _sp
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 200)).astype(np.float32)
    rel = rng.random(200).astype(np.float32)
    A = np.abs(np.corrcoef(X, rowvar=False)).astype(np.float32)
    np.fill_diagonal(A, 0.0)
    Asp = _sp.csr_matrix(A * (A > 0.3))
    p1 = rng.choice(200, size=20, replace=False)
    p2 = rng.choice(200, size=20, replace=False)
    child = vectorized_crossover(p1, p2, 20, rel, Asp, rng=0)
    print({"selected": int(child.sum()), "ok": bool(child.sum() == 20)})
