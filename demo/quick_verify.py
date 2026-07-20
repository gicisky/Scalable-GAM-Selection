#!/usr/bin/env python3
"""Dataset-free reviewer verification for Scalable-GAM.

This is a mechanism check, not a reproduction of the manuscript's benchmark
tables. It validates the central dense-score equivalence, common graph backend,
finite-budget stopping, and a tiny downstream classification path.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from sklearn.datasets import make_classification
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from early_stop import EarlyStopper  # noqa: E402
from sparse_corr_graph import build_sparse_corr_graph, graph_summary  # noqa: E402
from vectorized_ops import score_candidates  # noqa: E402


def loop_scores(graph, relevance, candidates, selected, lambda_red):
    return np.asarray(
        [
            relevance[c] - lambda_red * np.sum(graph[c, selected])
            for c in candidates
        ],
        dtype=np.float32,
    )


def build_subset(graph, relevance, size, lambda_red, mode):
    selected = [int(np.argmax(relevance))]
    all_features = np.arange(len(relevance), dtype=np.int32)
    while len(selected) < size:
        candidates = np.setdiff1d(all_features, selected, assume_unique=False)
        if mode == "loop":
            values = loop_scores(graph, relevance, candidates, selected, lambda_red)
            chosen = int(candidates[int(np.argmax(values))])
        else:
            values, aligned = score_candidates(
                graph,
                relevance,
                candidates,
                selected,
                lambda_red=lambda_red,
                random_tie_break=False,
            )
            chosen = int(aligned[int(np.argmax(values))])
        selected.append(chosen)
    return np.asarray(selected, dtype=np.int32)


def graph_bytes(adjacency):
    return int(adjacency.data.nbytes + adjacency.indices.nbytes + adjacency.indptr.nbytes)


def verify() -> dict:
    seed = 42
    lambda_red = 0.6
    x, y = make_classification(
        n_samples=180,
        n_features=120,
        n_informative=18,
        n_redundant=18,
        n_classes=3,
        class_sep=1.2,
        random_state=seed,
    )
    order = np.random.default_rng(seed).permutation(len(y))
    train_idx, test_idx = order[:135], order[135:]
    scaler = StandardScaler().fit(x[train_idx])
    x_train = scaler.transform(x[train_idx]).astype(np.float32)
    x_test = scaler.transform(x[test_idx]).astype(np.float32)

    relevance = mutual_info_classif(x_train, y[train_idx], random_state=seed).astype(np.float32)
    pool = np.argsort(-relevance)[:80]
    x_pool = x_train[:, pool]
    q = relevance[pool]

    dense = np.abs(np.corrcoef(x_pool, rowvar=False)).astype(np.float32)
    dense = np.nan_to_num(dense, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(dense, 0.0)

    selected = np.argsort(-q)[:8].astype(np.int32)
    candidates = np.setdiff1d(np.arange(len(pool), dtype=np.int32), selected)[:50]

    t0 = perf_counter()
    reference = loop_scores(dense, q, candidates, selected, lambda_red)
    loop_seconds = perf_counter() - t0
    t0 = perf_counter()
    batched, aligned = score_candidates(
        dense,
        q,
        candidates,
        selected,
        lambda_red=lambda_red,
        random_tie_break=False,
    )
    batch_seconds = perf_counter() - t0

    max_error = float(np.max(np.abs(reference - batched)))
    loop_argmax = int(candidates[int(np.argmax(reference))])
    batch_argmax = int(aligned[int(np.argmax(batched))])
    assert np.array_equal(aligned, candidates)
    assert max_error <= 2e-6
    assert loop_argmax == batch_argmax

    subset_loop = build_subset(dense, q, size=12, lambda_red=lambda_red, mode="loop")
    subset_batch = build_subset(dense, q, size=12, lambda_red=lambda_red, mode="batch")
    assert np.array_equal(subset_loop, subset_batch)

    sparse_exact = build_sparse_corr_graph(
        x_pool, top_k="sqrt", method="exact_block", random_state=seed
    )
    sparse_lsh = build_sparse_corr_graph(
        x_pool,
        top_k="sqrt",
        method="lsh",
        n_tables=8,
        n_bits=12,
        random_state=seed,
    )
    assert sparse_exact.adj.shape == dense.shape
    assert sparse_lsh.adj.shape == dense.shape

    stopper = EarlyStopper(patience=3, min_delta=1e-4, min_generations=4)
    trace = [0.55, 0.61, 0.64, 0.64004, 0.64005, 0.64005, 0.64005]
    stopped = False
    for generation, value in enumerate(trace):
        if stopper.update(generation, value):
            stopped = True
            break
    assert stopped

    model = KNeighborsClassifier(n_neighbors=5, metric="manhattan")
    model.fit(x_pool[:, subset_batch], y[train_idx])
    prediction = model.predict(x_test[:, pool][:, subset_batch])
    accuracy = float(accuracy_score(y[test_idx], prediction))

    return {
        "status": "PASS",
        "seed": seed,
        "synthetic_shape": [int(x.shape[0]), int(x.shape[1])],
        "candidate_pool": int(len(pool)),
        "selected_features": int(len(subset_batch)),
        "dense_score_max_abs_error": max_error,
        "dense_argmax_agreement": bool(loop_argmax == batch_argmax),
        "dense_subset_agreement": bool(np.array_equal(subset_loop, subset_batch)),
        "illustrative_loop_seconds": loop_seconds,
        "illustrative_batch_seconds": batch_seconds,
        "note_on_timing": "Tiny-demo timings are a smoke check, not a manuscript speedup reproduction.",
        "exact_sparse": {**graph_summary(sparse_exact), "storage_bytes": graph_bytes(sparse_exact.adj)},
        "lsh_sparse": {**graph_summary(sparse_lsh), "storage_bytes": graph_bytes(sparse_lsh.adj)},
        "early_stop": stopper.summary(),
        "held_out_5nn_accuracy": accuracy,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    report = verify()
    rendered = json.dumps(report, indent=2, sort_keys=True)
    print(rendered)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
