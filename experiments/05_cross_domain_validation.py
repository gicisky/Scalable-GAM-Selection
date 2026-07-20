#!/usr/bin/env python3
"""Cross-domain engineering validation for Scalable-GAM.

Datasets
--------
SECOM        — semiconductor manufacturing QC (binary; 1,567 samples, 590 raw variables)
Gas Sensor   — electronic-nose sensor drift (6 classes; 13,910 samples, 128 variables)
Steel Plates — industrial surface-defect classification (7 classes; 1,941 samples, 27 variables)

Methods
-------
Dense-GAM, Sparse-GAM, Full-GAM, MI-TopK, mRMR, LASSO-L1, RandomForest

Protocol
--------
* Every supervised operation is reconstructed inside the outer-training fold.
* Missing-value filtering and zero-variance filtering use outer-training data only.
* Candidate ranking and graph construction use an outer-fold representation fitted on
  the outer-training data only.
* Inner-CV classifier preprocessing (median imputation and standardisation) is fitted
  separately inside each inner-training split through an sklearn Pipeline.
* Optional predefined split JSON files support batch-aware Gas Sensor evaluation.
  Without them, repeated stratified CV is used.
* Fixed defaults: N=50, T=30, lambda=0.6, mutation=0.05,
  patience=5, epsilon=1e-4.

Expected split JSON format
--------------------------
Either a dictionary with keys ``fold_0``, ``fold_1``, ... or a list. Each item must be
``{"train": [row indices], "test": [row indices]}``, where indices refer to the rows
of the loaded labelled CSV file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from run_sparse_gam import (  # noqa: E402
    compute_relevance,
    dense_abs_corr,
    init_population,
    load_csv_dataset,
    load_optional_relief,
    resolve_data_dir,
    resolve_dataset_path,
    tournament_select,
)
from sparse_corr_graph import build_sparse_corr_graph  # noqa: E402
from vectorized_ops import (  # noqa: E402
    selected_indices,
    vectorized_crossover,
    vectorized_mutation_repair,
)
from fs_metrics import subset_pair_redundancy_from_X  # noqa: E402


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def stable_hash(a: np.ndarray) -> str:
    arr = np.ascontiguousarray(a)
    return hashlib.sha256(arr.view(np.uint8)).hexdigest()[:16]


def safe_n_splits(y: np.ndarray, requested: int) -> int:
    _, counts = np.unique(y, return_counts=True)
    if counts.size < 2:
        raise ValueError(f"At least two classes are required; counts={counts.tolist()}")
    n_splits = min(int(requested), int(counts.min()))
    if n_splits < 2:
        raise ValueError(f"Cannot stratify with requested={requested}; counts={counts.tolist()}")
    return n_splits


def make_cv(y: np.ndarray, folds: int, seed: int) -> StratifiedKFold:
    return StratifiedKFold(
        n_splits=safe_n_splits(y, folds), shuffle=True, random_state=int(seed)
    )


def model_knn() -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=5, metric="manhattan")),
        ]
    )


def graph_storage_bytes(graph: Any) -> int:
    if isinstance(graph, np.ndarray):
        return int(graph.nbytes)
    total = 0
    for attr in ("data", "indices", "indptr"):
        value = getattr(graph, attr, None)
        if value is not None:
            total += int(value.nbytes)
    return total


def graph_nnz(graph: Any) -> int:
    if isinstance(graph, np.ndarray):
        return int(np.count_nonzero(graph))
    return int(getattr(graph, "nnz", 0))


def graph_density(graph: Any) -> float:
    shape = getattr(graph, "shape", None)
    if not shape or shape[0] == 0 or shape[1] == 0:
        return 0.0
    return float(graph_nnz(graph) / (shape[0] * shape[1]))


def class_count_dict(y: np.ndarray) -> Dict[str, int]:
    classes, counts = np.unique(y, return_counts=True)
    return {str(c): int(n) for c, n in zip(classes, counts)}


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    file: str
    p: int
    k: int
    top_r: int
    split_json: Optional[str] = None
    split_protocol: str = "repeated_stratified_cv"
    relevance_method: str = "mi_relief"


# ---------------------------------------------------------------------------
# Fold-safe feature-space preparation
# ---------------------------------------------------------------------------

def prepare_fold_feature_space(
    X_train: np.ndarray,
    X_test: np.ndarray,
    *,
    max_missing_fraction: float = 0.5,
    variance_threshold: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Prepare a fold-specific feature space without using outer-test information.

    Returns
    -------
    Xtr_model, Xte_model
        Restricted matrices that may still contain NaNs. These are passed to sklearn
        pipelines so imputation/scaling is re-fitted inside inner CV.
    Xtr_repr, Xte_repr
        Outer-training-fitted median-imputed and standardised representation used for
        relevance scoring and graph construction only.
    original_columns
        Original feature indices retained after missingness and zero-variance filters.
    """
    Xtr = np.asarray(X_train, dtype=np.float64)
    Xte = np.asarray(X_test, dtype=np.float64)

    missing_fraction = np.mean(~np.isfinite(Xtr), axis=0)
    keep_missing = missing_fraction <= float(max_missing_fraction)
    if not np.any(keep_missing):
        raise ValueError("All features were removed by the missing-value filter")

    original_columns = np.flatnonzero(keep_missing)
    Xtr = Xtr[:, keep_missing]
    Xte = Xte[:, keep_missing]

    # Training-only median is used to determine whether a feature has non-zero variance
    # and to create the graph/relevance representation. The classifier pipeline receives
    # the un-imputed restricted matrices and fits its own imputer inside inner CV.
    medians = np.nanmedian(np.where(np.isfinite(Xtr), Xtr, np.nan), axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    Xtr_imputed = np.where(np.isfinite(Xtr), Xtr, medians)
    variances = np.var(Xtr_imputed, axis=0)
    keep_variance = np.isfinite(variances) & (variances > float(variance_threshold))
    if not np.any(keep_variance):
        raise ValueError("All features were removed by the zero-variance filter")

    original_columns = original_columns[keep_variance]
    Xtr_model = Xtr[:, keep_variance].astype(np.float32)
    Xte_model = Xte[:, keep_variance].astype(np.float32)

    medians = medians[keep_variance]
    Xtr_imputed = Xtr_imputed[:, keep_variance]
    Xte_imputed = np.where(np.isfinite(Xte[:, keep_variance]), Xte[:, keep_variance], medians)

    scaler = StandardScaler()
    Xtr_repr = scaler.fit_transform(Xtr_imputed).astype(np.float32)
    Xte_repr = scaler.transform(Xte_imputed).astype(np.float32)
    return Xtr_model, Xte_model, Xtr_repr, Xte_repr, original_columns.astype(np.int64)


# ---------------------------------------------------------------------------
# GA-based methods
# ---------------------------------------------------------------------------
class SimpleEarlyStopper:
    def __init__(self, enabled: bool, patience: int, min_delta: float, min_generations: int):
        self.enabled = bool(enabled)
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.min_generations = int(min_generations)
        self.best: Optional[float] = None  # seeded on first update
        self.bad = 0

    def update(self, generation: int, best_value: float) -> bool:
        if self.best is None or best_value > self.best + self.min_delta:
            self.best = float(best_value)
            self.bad = 0
        else:
            self.bad += 1
        return bool(
            self.enabled
            and generation >= self.min_generations
            and self.bad >= self.patience
        )


def eval_cv_inner(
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
    if key not in cache:
        cv = make_cv(y, folds, seed)
        cache[key] = float(
            np.mean(
                cross_val_score(
                    model_knn(), X[:, key], y, cv=cv, scoring="balanced_accuracy",
                    error_score="raise",
                )
            )
        )
    return cache[key]


def run_ga(
    X_model: np.ndarray,
    y: np.ndarray,
    relevance: np.ndarray,
    graph: Any,
    *,
    k: int,
    N: int,
    T: int,
    inner_folds: int,
    seed: int,
    lambda_red: float = 0.6,
    mutation_rate: float = 0.05,
    early_stop: bool = True,
    patience: int = 5,
    min_delta: float = 1e-4,
    min_generations: int = 5,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    p = X_model.shape[1]
    pop = init_population(p, k, relevance, N, rng)
    cache: Dict[Tuple[int, ...], float] = {}
    fit = np.array(
        [
            eval_cv_inner(
                X_model, y, selected_indices(ind), inner_folds, seed, cache
            )
            for ind in pop
        ],
        dtype=np.float32,
    )
    best_index = int(np.argmax(fit))
    best = pop[best_index].copy()
    best_fitness = float(fit[best_index])
    convergence = [best_fitness]
    operator_time = 0.0
    candidates = np.arange(p, dtype=np.int32)

    stopper = SimpleEarlyStopper(
        early_stop, patience, min_delta, max(min_generations, patience)
    )
    stopper.update(0, best_fitness)

    stopped = False
    stop_generation = None
    executed_generations = 0
    for generation in range(1, T + 1):
        new_population = [best.copy()]
        operator_start = time.perf_counter()
        while len(new_population) < N:
            parent_a = tournament_select(pop, fit, rng)
            parent_b = tournament_select(pop, fit, rng)
            child = vectorized_crossover(
                parent_a,
                parent_b,
                k,
                relevance,
                graph,
                lambda_red=lambda_red,
                candidate_pool=candidates,
                rng=rng,
            )
            child = vectorized_mutation_repair(
                child,
                k,
                relevance,
                graph,
                mutation_rate=mutation_rate,
                candidate_pool=candidates,
                lambda_red=lambda_red,
                rng=rng,
            )
            new_population.append(child)
        operator_time += time.perf_counter() - operator_start

        pop = np.asarray(new_population, dtype=bool)
        fit = np.array(
            [
                eval_cv_inner(
                    X_model, y, selected_indices(ind), inner_folds, seed, cache
                )
                for ind in pop
            ],
            dtype=np.float32,
        )
        best_index = int(np.argmax(fit))
        if float(fit[best_index]) > best_fitness:
            best = pop[best_index].copy()
            best_fitness = float(fit[best_index])
        convergence.append(best_fitness)
        executed_generations = generation
        if stopper.update(generation, best_fitness):
            stopped = True
            stop_generation = generation
            break

    selected = selected_indices(best)
    return selected, {
        "best_fitness": best_fitness,
        "effective_generations": executed_generations,
        "early_stopped": stopped,
        "stop_generation": stop_generation,
        "convergence": [float(v) for v in convergence],
        "operator_time_s": operator_time,
        "fitness_metric": "inner_cv_balanced_accuracy",
    }


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------
def method_mi_topk(k: int, relevance: np.ndarray) -> np.ndarray:
    return np.argsort(-np.asarray(relevance), kind="mergesort")[:k].astype(np.int32)


def method_mrmr(
    X_repr: np.ndarray, k: int, relevance: np.ndarray, redundancy_weight: float = 0.6
) -> np.ndarray:
    """Greedy mRMR using one fold-specific absolute-correlation matrix."""
    p = X_repr.shape[1]
    k = min(int(k), p)
    rel = np.asarray(relevance, dtype=np.float64)
    corr = np.asarray(dense_abs_corr(X_repr), dtype=np.float64)
    np.fill_diagonal(corr, 0.0)

    selected: List[int] = [int(np.argmax(rel))]
    available = np.ones(p, dtype=bool)
    available[selected[0]] = False
    while len(selected) < k:
        candidates = np.flatnonzero(available)
        if candidates.size == 0:
            break
        redundancy = np.mean(corr[np.ix_(candidates, selected)], axis=1)
        scores = rel[candidates] - float(redundancy_weight) * redundancy
        chosen = int(candidates[int(np.argmax(scores))])
        selected.append(chosen)
        available[chosen] = False
    return np.asarray(selected, dtype=np.int32)


def _logistic_pipeline(C: float, seed: int) -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    penalty="l1",
                    solver="saga",
                    C=float(C),
                    max_iter=5000,
                    random_state=int(seed),
                    n_jobs=None,
                ),
            ),
        ]
    )


def method_lasso(
    X_model: np.ndarray,
    y: np.ndarray,
    k: int,
    relevance: np.ndarray,
    seed: int,
) -> np.ndarray:
    """L1 logistic selection; multiclass coefficients are aggregated per feature."""
    C_values = np.logspace(-3, 1, 10)
    cv = make_cv(y, min(3, safe_n_splits(y, 3)), seed)
    best_score = -np.inf
    best_C: Optional[float] = None
    for C in C_values:
        try:
            score = float(
                np.mean(
                    cross_val_score(
                        _logistic_pipeline(C, seed),
                        X_model,
                        y,
                        cv=cv,
                        scoring="balanced_accuracy",
                        error_score="raise",
                    )
                )
            )
            if score > best_score:
                best_score = score
                best_C = float(C)
        except Exception:
            continue

    if best_C is None:
        return method_mi_topk(k, relevance)

    fitted = _logistic_pipeline(best_C, seed)
    fitted.fit(X_model, y)
    coef = np.asarray(fitted.named_steps["clf"].coef_, dtype=np.float64)
    importance = np.max(np.abs(coef), axis=0)
    if not np.any(importance > 0):
        return method_mi_topk(k, relevance)
    return np.argsort(-importance, kind="mergesort")[:k].astype(np.int32)


def method_rf(X_model: np.ndarray, y: np.ndarray, k: int, seed: int) -> np.ndarray:
    n_estimators = min(300, max(100, X_model.shape[1]))
    pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    random_state=int(seed),
                    n_jobs=None,
                    class_weight="balanced_subsample",
                ),
            ),
        ]
    )
    pipe.fit(X_model, y)
    importance = pipe.named_steps["clf"].feature_importances_
    return np.argsort(-importance, kind="mergesort")[:k].astype(np.int32)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate_selection(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    selected_idx: Sequence[int],
) -> Dict[str, Optional[float]]:
    selected_idx = np.asarray(selected_idx, dtype=np.int64)
    if selected_idx.size == 0:
        return {
            "acc": None,
            "balanced_acc": None,
            "f1_macro": None,
            "mcc": None,
            "cohen_kappa": None,
            "auc": None,
            "pr_auc": None,
        }

    clf = model_knn()
    clf.fit(X_train[:, selected_idx], y_train)
    y_pred = clf.predict(X_test[:, selected_idx])
    try:
        kappa = float(cohen_kappa_score(y_test, y_pred))
        if not np.isfinite(kappa):
            kappa = None
    except Exception:
        kappa = None
    try:
        mcc = float(matthews_corrcoef(y_test, y_pred))
        if not np.isfinite(mcc):
            mcc = None
    except Exception:
        mcc = None

    metrics: Dict[str, Optional[float]] = {
        "acc": float(accuracy_score(y_test, y_pred)),
        "balanced_acc": float(balanced_accuracy_score(y_test, y_pred)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "mcc": mcc,
        "cohen_kappa": kappa,
        "auc": None,
        "pr_auc": None,
    }

    try:
        probabilities = clf.predict_proba(X_test[:, selected_idx])
        classes = clf.classes_
        if len(classes) == 2 and len(np.unique(y_test)) == 2:
            positive_class = classes[1]
            y_binary = (y_test == positive_class).astype(int)
            metrics["auc"] = float(roc_auc_score(y_binary, probabilities[:, 1]))
            metrics["pr_auc"] = float(
                average_precision_score(y_binary, probabilities[:, 1])
            )
        elif len(classes) > 2 and set(np.unique(y_test)).issubset(set(classes)):
            metrics["auc"] = float(
                roc_auc_score(
                    y_test,
                    probabilities,
                    labels=classes,
                    multi_class="ovr",
                    average="macro",
                )
            )
    except Exception:
        # AUC can be undefined when an outer test fold lacks one or more classes.
        pass
    return metrics


# ---------------------------------------------------------------------------
# Memory monitor
# ---------------------------------------------------------------------------
class MemoryMonitor:
    def __init__(self, interval: float = 0.02):
        self.interval = float(interval)
        self.proc = psutil.Process(os.getpid()) if psutil else None
        self.stop_event = threading.Event()
        self.thread = None
        self.start_rss = None
        self.peak_rss = None
        self.python_peak = 0

    def __enter__(self):
        tracemalloc.start()
        if self.proc:
            self.start_rss = self.proc.memory_info().rss
            self.peak_rss = self.start_rss

            def sample() -> None:
                while not self.stop_event.wait(self.interval):
                    try:
                        self.peak_rss = max(self.peak_rss, self.proc.memory_info().rss)
                    except Exception:
                        break

            self.thread = threading.Thread(target=sample, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *_):
        if self.proc:
            try:
                self.peak_rss = max(self.peak_rss, self.proc.memory_info().rss)
            except Exception:
                pass
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=1)
        _, self.python_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    def metrics(self) -> Dict[str, Optional[float]]:
        mib = 1024**2
        return {
            "python_peak_alloc_mb": self.python_peak / mib,
            "rss_start_mb": None if self.start_rss is None else self.start_rss / mib,
            "rss_peak_mb": None if self.peak_rss is None else self.peak_rss / mib,
            "rss_delta_mb": (
                None
                if self.start_rss is None
                else max(0, self.peak_rss - self.start_rss) / mib
            ),
        }


# ---------------------------------------------------------------------------
# Split handling
# ---------------------------------------------------------------------------
def load_predefined_splits(path: str, n_samples: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict):
        fold_keys = [k for k in payload if str(k).startswith("fold_")]
        if not fold_keys:
            fold_keys = [k for k in payload if "train" in payload[k] and "test" in payload[k]]
        keys = sorted(
            fold_keys,
            key=lambda key: int(str(key).split("_")[-1])
            if str(key).split("_")[-1].isdigit()
            else 0,
        )
        items = [payload[key] for key in keys]
    elif isinstance(payload, list):
        items = payload
    else:
        raise ValueError("Split JSON must be a list or a dictionary")

    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for split_id, item in enumerate(items):
        train = np.asarray(item["train"], dtype=np.int64)
        test = np.asarray(item["test"], dtype=np.int64)
        if train.size == 0 or test.size == 0:
            raise ValueError(f"Split {split_id} has an empty train or test set")
        if train.min() < 0 or test.min() < 0 or train.max() >= n_samples or test.max() >= n_samples:
            raise IndexError(f"Split {split_id} contains out-of-range row indices")
        if np.intersect1d(train, test).size:
            raise ValueError(f"Split {split_id} contains train/test overlap")
        splits.append((train, test))
    return splits


def build_outer_splits(
    y: np.ndarray, args: argparse.Namespace, spec: DatasetSpec, run_seed: int
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], str]:
    if spec.split_json:
        if not os.path.exists(spec.split_json):
            raise FileNotFoundError(f"Predefined split file not found: {spec.split_json}")
        return load_predefined_splits(spec.split_json, len(y)), spec.split_protocol
    cv = make_cv(y, args.folds, run_seed)
    return list(cv.split(np.zeros(len(y)), y)), "repeated_stratified_cv"


# ---------------------------------------------------------------------------
# One dataset runner
# ---------------------------------------------------------------------------
def _sanitize_float(v: Any) -> Any:
    """Replace inf/nan with None so allow_nan=False serialisation succeeds."""
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def _sanitize_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively sanitise a row so every float is JSON-compliant."""
    result: Dict[str, Any] = {}
    for k, v in row.items():
        if isinstance(v, float):
            result[k] = _sanitize_float(v)
        elif isinstance(v, list):
            result[k] = [_sanitize_float(x) if isinstance(x, float) else x for x in v]
        elif isinstance(v, dict):
            result[k] = _sanitize_row(v)
        else:
            result[k] = v
    return result


def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    row = _sanitize_row(row)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False, default=str) + "\n")
        handle.flush()


def run_cross_domain(
    spec: DatasetSpec,
    args: argparse.Namespace,
    data_dir: str,
    out_path: Path,
    relief_fn=None,
) -> Tuple[int, int]:
    data_path = resolve_dataset_path(data_dir, spec.file)
    X_raw, y_raw = load_csv_dataset(data_path, label_col="first")
    X_raw = np.asarray(X_raw)
    y_raw = np.asarray(y_raw)

    classes, counts = np.unique(y_raw, return_counts=True)
    n_classes = int(len(classes))
    counts_dict = class_count_dict(y_raw)
    imbalance_ratio = float(counts.max() / counts.min()) if counts.min() > 0 else None

    ok_rows = 0
    failed_rows = 0
    for run_id in range(args.run_offset, args.run_offset + args.runs):
        outer_seed = args.seed + run_id
        splits, split_protocol = build_outer_splits(y_raw, args, spec, outer_seed)

        for fold, (train_idx, test_idx) in enumerate(splits):
            fold_seed = args.seed + run_id * 1000 + fold
            train_classes = set(np.unique(y_raw[train_idx]).tolist())
            test_classes = set(np.unique(y_raw[test_idx]).tolist())
            if len(train_classes) < 2:
                raise ValueError(
                    f"{spec.name} run={run_id} fold={fold}: training split has fewer than 2 classes"
                )
            if not test_classes.issubset(train_classes):
                raise ValueError(
                    f"{spec.name} run={run_id} fold={fold}: test classes {test_classes - train_classes} "
                    "are absent from training"
                )

            Xtr_raw = X_raw[train_idx]
            Xte_raw = X_raw[test_idx]
            ytr = y_raw[train_idx]
            yte = y_raw[test_idx]

            (
                Xtr_model_full,
                Xte_model_full,
                Xtr_repr_full,
                Xte_repr_full,
                retained_original_columns,
            ) = prepare_fold_feature_space(Xtr_raw, Xte_raw)

            n_features = Xtr_repr_full.shape[1]
            pool_size = min(int(spec.p), int(n_features))
            relevance = compute_relevance(
                Xtr_repr_full,
                ytr,
                spec.relevance_method,
                relief_fn=relief_fn,
                random_state=fold_seed,
            )
            top_idx = np.argsort(-np.asarray(relevance), kind="mergesort")[:pool_size]
            candidate_original_columns = retained_original_columns[top_idx]

            Xtr_model = Xtr_model_full[:, top_idx]
            Xte_model = Xte_model_full[:, top_idx]
            Xtr_repr = Xtr_repr_full[:, top_idx]
            rel_pool = np.asarray(relevance)[top_idx]
            k_actual = min(int(spec.k), pool_size)
            top_r_actual = max(1, min(int(spec.top_r), max(1, pool_size - 1)))

            need_dense = "Dense-GAM" in args.methods
            need_sparse = any(name in args.methods for name in ("Sparse-GAM", "Full-GAM"))
            dense_graph = None
            sparse_graph = None
            dense_build_time = None
            sparse_build_time = None

            if need_dense:
                start = time.perf_counter()
                dense_graph = dense_abs_corr(Xtr_repr)
                dense_build_time = time.perf_counter() - start
            if need_sparse:
                start = time.perf_counter()
                sparse_result = build_sparse_corr_graph(
                    Xtr_repr,
                    top_k=top_r_actual,
                    method="exact_block",
                    sym_mode="max",
                    block_size=256,
                )
                sparse_build_time = time.perf_counter() - start
                sparse_graph = sparse_result.adj

            for method_name in args.methods:
                status = "ok"
                error = None
                selected_pool: List[int] = []
                selected_original: List[int] = []
                info: Dict[str, Any] = {}
                metrics: Dict[str, Optional[float]] = {
                    "acc": None,
                    "balanced_acc": None,
                    "f1_macro": None,
                    "mcc": None,
                    "cohen_kappa": None,
                    "auc": None,
                    "pr_auc": None,
                }
                pair_redundancy = None
                graph_kind = None
                graph_build_time = None
                graph_obj = None
                monitor = MemoryMonitor()
                method_start = time.perf_counter()
                try:
                    with monitor:
                        if method_name == "Dense-GAM":
                            graph_kind = "dense"
                            graph_obj = dense_graph
                            graph_build_time = dense_build_time
                            selected, info = run_ga(
                                Xtr_model,
                                ytr,
                                rel_pool,
                                graph_obj,
                                k=k_actual,
                                N=args.N,
                                T=args.T,
                                inner_folds=args.inner_folds,
                                seed=fold_seed,
                                lambda_red=args.lambda_red,
                                mutation_rate=args.mutation_rate,
                                early_stop=False,
                            )
                        elif method_name == "Sparse-GAM":
                            graph_kind = "deterministic_top_r_sparse"
                            graph_obj = sparse_graph
                            graph_build_time = sparse_build_time
                            selected, info = run_ga(
                                Xtr_model,
                                ytr,
                                rel_pool,
                                graph_obj,
                                k=k_actual,
                                N=args.N,
                                T=args.T,
                                inner_folds=args.inner_folds,
                                seed=fold_seed,
                                lambda_red=args.lambda_red,
                                mutation_rate=args.mutation_rate,
                                early_stop=False,
                            )
                        elif method_name == "Full-GAM":
                            graph_kind = "deterministic_top_r_sparse"
                            graph_obj = sparse_graph
                            graph_build_time = sparse_build_time
                            selected, info = run_ga(
                                Xtr_model,
                                ytr,
                                rel_pool,
                                graph_obj,
                                k=k_actual,
                                N=args.N,
                                T=args.T,
                                inner_folds=args.inner_folds,
                                seed=fold_seed,
                                lambda_red=args.lambda_red,
                                mutation_rate=args.mutation_rate,
                                early_stop=True,
                                patience=args.patience,
                                min_delta=args.min_delta,
                            )
                        elif method_name == "MI-TopK":
                            selected = method_mi_topk(k_actual, rel_pool)
                        elif method_name == "mRMR":
                            selected = method_mrmr(
                                Xtr_repr, k_actual, rel_pool, args.lambda_red
                            )
                        elif method_name == "LASSO-L1":
                            selected = method_lasso(
                                Xtr_model, ytr, k_actual, rel_pool, fold_seed
                            )
                        elif method_name == "RandomForest":
                            selected = method_rf(Xtr_model, ytr, k_actual, fold_seed)
                        else:
                            raise ValueError(f"Unknown method: {method_name}")

                        selected = np.asarray(selected, dtype=np.int64)
                        metrics = evaluate_selection(
                            Xtr_model, ytr, Xte_model, yte, selected
                        )
                        pair_redundancy = float(
                            subset_pair_redundancy_from_X(Xtr_repr, selected)
                        )
                        selected_pool = [int(i) for i in selected]
                        selected_original = [
                            int(candidate_original_columns[i]) for i in selected
                        ]
                except Exception as exc:
                    status = "failed"
                    error = repr(exc)
                    print(
                        f"[ERROR] {spec.name} run={run_id} fold={fold} "
                        f"method={method_name}: {exc}",
                        file=sys.stderr,
                    )

                search_test_time = time.perf_counter() - method_start
                memory_metrics = monitor.metrics()
                row: Dict[str, Any] = {
                    "status": status,
                    "error": error,
                    "dataset": spec.name,
                    "dataset_file": spec.file,
                    "method": method_name,
                    "split_protocol": split_protocol,
                    "split_file": spec.split_json,
                    "n_classes": n_classes,
                    "class_counts_full": counts_dict,
                    "class_counts_train": class_count_dict(ytr),
                    "class_counts_test": class_count_dict(yte),
                    "imbalance_ratio_full": imbalance_ratio,
                    "run": run_id,
                    "fold": fold,
                    "outer_split_seed": outer_seed,
                    "search_seed": fold_seed,
                    "train_index_hash": stable_hash(np.asarray(train_idx, dtype=np.int64)),
                    "test_index_hash": stable_hash(np.asarray(test_idx, dtype=np.int64)),
                    "candidate_pool_hash": stable_hash(
                        np.asarray(candidate_original_columns, dtype=np.int64)
                    ),
                    "D_orig": int(X_raw.shape[1]),
                    "D_after_preproc": int(Xtr_model_full.shape[1]),
                    "D_pool": pool_size,
                    "k_target": int(spec.k),
                    "k_actual": k_actual,
                    "top_r": top_r_actual if graph_kind else None,
                    "N": int(args.N),
                    "T": int(args.T),
                    "inner_folds_requested": int(args.inner_folds),
                    "lambda_red": float(args.lambda_red),
                    "mutation_rate": float(args.mutation_rate),
                    "patience": args.patience if method_name == "Full-GAM" else None,
                    "min_delta": args.min_delta if method_name == "Full-GAM" else None,
                    **metrics,
                    "pair_red": pair_redundancy,
                    "n_selected": len(selected_pool),
                    "selected_pool_indices": selected_pool,
                    "selected_original_indices": selected_original,
                    "best_fitness": info.get("best_fitness"),
                    "fitness_metric": info.get("fitness_metric"),
                    "effective_generations": info.get("effective_generations"),
                    "early_stopped": info.get("early_stopped"),
                    "stop_generation": info.get("stop_generation"),
                    "convergence": info.get("convergence"),
                    "operator_time_s": info.get("operator_time_s"),
                    "graph_kind": graph_kind,
                    "graph_nnz": None if graph_obj is None else graph_nnz(graph_obj),
                    "graph_density": None if graph_obj is None else graph_density(graph_obj),
                    "graph_storage_bytes": (
                        None if graph_obj is None else graph_storage_bytes(graph_obj)
                    ),
                    "graph_build_time_s": graph_build_time,
                    "search_test_time_s": float(search_test_time),
                    "estimated_standalone_total_time_s": (
                        float(search_test_time + graph_build_time)
                        if graph_build_time is not None
                        else float(search_test_time)
                    ),
                    **memory_metrics,
                }
                append_jsonl(out_path, row)
                if status == "ok":
                    ok_rows += 1
                else:
                    failed_rows += 1

    return ok_rows, failed_rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cross-domain engineering validation for Scalable-GAM"
    )
    parser.add_argument("--data-dir", default="AUTO")
    parser.add_argument("--filter-dir", default="NONE")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["SECOM", "GasSensor", "SteelPlates"],
        choices=["SECOM", "GasSensor", "SteelPlates"],
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=[
            "Dense-GAM",
            "Sparse-GAM",
            "Full-GAM",
            "MI-TopK",
            "mRMR",
            "RandomForest",
        ],
        choices=[
            "Dense-GAM",
            "Sparse-GAM",
            "Full-GAM",
            "MI-TopK",
            "mRMR",
            "LASSO-L1",
            "RandomForest",
        ],
    )
    parser.add_argument("--N", type=int, default=50)
    parser.add_argument("--T", type=int, default=30)
    parser.add_argument("--lambda-red", type=float, default=0.6, dest="lambda_red")
    parser.add_argument("--mutation-rate", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--run-offset", type=int, default=0)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--gas-splits",
        default=None,
        help="Optional JSON file for batch-aware Gas Sensor splits",
    )
    args = parser.parse_args()

    out_path = Path(args.out)
    if out_path.exists() and out_path.stat().st_size > 0:
        parser.error(f"Output file already exists and is not empty: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    args.data_dir = resolve_data_dir(args.data_dir)
    relief_fn = load_optional_relief(args.filter_dir)

    specs = {
        "SECOM": DatasetSpec(
            name="SECOM",
            file="SECOM(1567,590).csv",
            p=500,
            k=60,
            top_r=23,
        ),
        "GasSensor": DatasetSpec(
            name="GasSensor",
            file="GasSensorDrift(13910,128).csv",
            p=128,
            k=32,
            top_r=12,
            split_json=args.gas_splits,
            split_protocol=("batch_aware_predefined" if args.gas_splits else "repeated_stratified_cv"),
            relevance_method="mi",
        ),
        "SteelPlates": DatasetSpec(
            name="SteelPlates",
            file="SteelPlatesFaults(1941,27).csv",
            p=27,
            k=10,
            top_r=6,
        ),
    }

    total_ok = 0
    total_failed = 0
    for dataset_name in args.datasets:
        spec = specs[dataset_name]
        print(
            f"\n{'=' * 72}\n{spec.name}: pool={spec.p}, k={spec.k}, "
            f"top-r={spec.top_r}, split={spec.split_protocol}\n"
            f"methods={args.methods}, runs={args.runs}, folds={args.folds}"
        )
        ok, failed = run_cross_domain(
            spec, args, args.data_dir, out_path, relief_fn=relief_fn
        )
        total_ok += ok
        total_failed += failed
        print(f"{spec.name}: {ok} successful rows, {failed} failed rows")

    print(
        f"\nDone. Output: {out_path}\n"
        f"Total successful rows: {total_ok}; total failed rows: {total_failed}"
    )


if __name__ == "__main__":
    main()
