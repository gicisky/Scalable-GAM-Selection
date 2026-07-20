#!/usr/bin/env python3
"""Run the pre-registered MEL-native and shared-pool K=20 protocols.

The script keeps outer-test data isolated from imputation, scaling, candidate
prescreening, and feature selection. Results are appended as JSON Lines so an
interrupted long run can be resumed without losing completed folds.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import sys
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

EXT = Path(__file__).resolve().parent
REPO_ROOT = EXT.parents[1]
SCALABLE_CODE = REPO_ROOT / "code"
LEGACY_CODE = SCALABLE_CODE / "legacy"
THIRD_PARTY = REPO_ROOT / "third_party"
VENDOR = REPO_ROOT / "vendor_python"
for path in (VENDOR, SCALABLE_CODE, LEGACY_CODE):
    sys.path.insert(0, str(path))

import numpy as np
import pandas as pd
import psutil
import sklearn
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

import run_sparse_gam_main_exact as sg
from Filter import reliefFScore


DATASETS = {
    "colon": "colon(62,2000).csv",
    "DLBCL": "DLBCL(77,5469).csv",
    "Leukemia": "Leukemia(72,7129).csv",
    "Arcene": "arcene(200,10000).csv",
    "Prostate": "Prostate(102,12600).csv",
}
METHOD_OFFSETS = {
    "Dense-GAM-K20": 211,
    "GRACES-K20": 313,
    "MI-K20": 503,
    "mRMR-K20": 601,
    "ReliefF-K20": 701,
    "MEL-Native": 1201,
}


def import_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha16(values) -> str:
    arr = np.sort(np.asarray(values, dtype=np.int64))
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_headerless_csv(path: Path):
    frame = pd.read_csv(path, header=None)
    values = frame.to_numpy()
    X = values[:, :-1].astype(np.float32)
    y = LabelEncoder().fit_transform(values[:, -1])
    return X, y.astype(np.int64)


def normalize(values):
    x = np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return ((x - x.min()) / (x.max() - x.min() + 1e-12)).astype(np.float32)


class PeakRSS:
    def __init__(self, interval=0.05):
        self.interval = interval
        self.process = psutil.Process(os.getpid())
        self.start_mb = self.process.memory_info().rss / 2**20
        self.peak_mb = self.start_mb
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self.stop_event.wait(self.interval):
            self.peak_mb = max(self.peak_mb, self.process.memory_info().rss / 2**20)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop_event.set()
        self.thread.join(timeout=1)
        self.peak_mb = max(self.peak_mb, self.process.memory_info().rss / 2**20)


def evaluate(Xtr, ytr, Xte, yte, selected):
    selected = np.asarray(selected, dtype=np.int32)
    if selected.size == 0:
        raise ValueError("selector returned an empty subset")
    clf = KNeighborsClassifier(n_neighbors=5, metric="manhattan", n_jobs=1)
    clf.fit(Xtr[:, selected], ytr)
    pred = clf.predict(Xte[:, selected])
    return {
        "accuracy": float(accuracy_score(yte, pred)),
        "macro_f1": float(f1_score(yte, pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(yte, pred)),
    }


def select_method(method, Xtr_full, ytr, Xtr_pool, pool, scores, args, seed, components):
    np.random.seed(seed)
    if method == "Dense-GAM-K20":
        gam = sg.SparseGAMAdapter(
            Xtr_pool,
            scores["hmrf_pool"],
            graph_kind="dense",
            lambda_pair=args.lambda_red,
            module_threshold=args.module_threshold,
            random_state=seed,
        )
        selected = sg.run_with_bench_gam(
            components["bench_gam"], Xtr_pool, ytr, args.k,
            gam, args.gam_N, args.gam_T, args.inner_folds,
        )
        meta = {
            "graph_build_time_s": float(gam.graph_build_time_s),
            "graph_storage_bytes": int(gam.graph.nbytes),
            "selector_parameters": {"N": args.gam_N, "T": args.gam_T, "lambda_red": args.lambda_red},
        }
        return selected, "shared_pool_fixed_k", meta

    if method == "GRACES-K20":
        import torch
        torch.manual_seed(seed)
        torch.set_num_threads(args.torch_threads)
        graces_mod = import_file("graces_official", THIRD_PARTY / "graces_official/GRACES.py")
        selector = graces_mod.GRACES(
            n_features=args.k,
            hidden_size=[64, 32],
            n_dropouts=args.graces_dropouts,
            dropout_prob=args.graces_dropout_prob,
            learning_rate=0.001,
            epochs=args.graces_epochs,
            alpha=0.95,
            sigma=0,
            f_correct=args.graces_f_correct,
        )
        selected = np.asarray(selector.select(Xtr_pool, ytr), dtype=np.int32)
        return selected, "shared_pool_fixed_k", {
            "selector_parameters": {
                "K": args.k, "hidden": [64, 32], "epochs": args.graces_epochs,
                "dropouts": args.graces_dropouts, "dropout_prob": args.graces_dropout_prob,
                "alpha": 0.95, "sigma": 0, "f_correct": args.graces_f_correct,
            }
        }

    if method == "MI-K20":
        return np.argsort(-scores["mi_pool"])[:args.k], "shared_pool_fixed_k", {}
    if method == "ReliefF-K20":
        return np.argsort(-scores["relief_pool"])[:args.k], "shared_pool_fixed_k", {}
    if method == "mRMR-K20":
        return sg.mrmr_greedy(Xtr_pool, scores["mi_pool"], args.k), "shared_pool_fixed_k", {}

    if method == "MEL-Native":
        mel_path = THIRD_PARTY / "MEL_official/MEL_Python/MEL.py"
        if not mel_path.exists():
            raise FileNotFoundError(
                "MEL.py is not redistributed because the upstream repository did not expose an explicit license. "
                "Follow third_party/MEL_official/README.md and place the verified file at " + str(mel_path)
            )
        mel = import_file("mel_official", mel_path)
        old_err = np.seterr(all="ignore")
        try:
            result = mel.jMultiTaskPSO(
                Xtr_full, ytr,
                {"k": 3, "N": args.mel_N, "T": args.mel_T, "thres": args.mel_threshold},
            )
        finally:
            np.seterr(**old_err)
        return np.asarray(result["sf"], dtype=np.int32), "native_full_space_variable_k", {
            "native_fitness": float(result["fitG"]),
            "native_curve": np.asarray(result["curve"], dtype=float).tolist(),
            "native_fnum": np.asarray(result["fnum"], dtype=float).tolist(),
            "selector_parameters": {"k_nn": 3, "N": args.mel_N, "T": args.mel_T, "threshold": args.mel_threshold},
        }
    raise ValueError(method)


def append_jsonl(path: Path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def run(args):
    main_args = SimpleNamespace(
        filter_dir=str(LEGACY_CODE), code_dir=str(LEGACY_CODE),
        bench_gam_path="AUTO",
    )
    components = sg.load_main_components(main_args)
    out = Path(args.out).expanduser().resolve()
    source_hashes = {
        "run_direct_baselines.py": file_sha256(Path(__file__).resolve()),
        "run_sparse_gam_main_exact.py": file_sha256(SCALABLE_CODE / "run_sparse_gam_main_exact.py"),
        "bench_gam.py": file_sha256(LEGACY_CODE / "bench_gam.py"),
        "GRACES.py": file_sha256(THIRD_PARTY / "graces_official/GRACES.py"),
        "MEL.py": (
            file_sha256(THIRD_PARTY / "MEL_official/MEL_Python/MEL.py")
            if (THIRD_PARTY / "MEL_official/MEL_Python/MEL.py").exists()
            else "not-redistributed-see-third_party/MEL_official/README.md"
        ),
    }
    config_snapshot = {
        "datasets": list(args.datasets), "methods": list(args.methods),
        "folds": args.folds, "pool_size": args.pool_size, "K": args.k,
        "prescreener": "0.5*normalized_MI + 0.5*normalized_ReliefF",
        "imputer": "training-fold median", "scaler": "training-fold min-max",
        "outer_classifier": "5-NN Manhattan", "gam_N": args.gam_N,
        "gam_T": args.gam_T, "inner_folds": args.inner_folds,
        "graces_epochs": args.graces_epochs, "graces_dropouts": args.graces_dropouts,
        "graces_dropout_prob": args.graces_dropout_prob,
        "graces_f_correct": args.graces_f_correct,
        "mel_N": args.mel_N, "mel_T": args.mel_T,
        "mel_threshold": args.mel_threshold,
        "outer_split_seed_formula": "seed + 17*run_id",
        "selector_seed_formula": "seed + 1000*run_id + 37*fold + method_offset",
    }
    for run_id in range(args.run_offset, args.run_offset + args.runs):
        for dataset in args.datasets:
            data_path = Path(args.data_dir) / DATASETS[dataset]
            X, y = load_headerless_csv(data_path)
            counts = {str(int(c)): int(n) for c, n in zip(*np.unique(y, return_counts=True))}
            outer_seed = args.seed + 17 * run_id
            outer = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=outer_seed)
            for fold, (tr, te) in enumerate(outer.split(X, y)):
                if args.only_fold is not None and fold != args.only_fold:
                    continue
                imputer = SimpleImputer(strategy="median")
                scaler = MinMaxScaler()
                Xtr = scaler.fit_transform(imputer.fit_transform(X[tr])).astype(np.float32)
                Xte = scaler.transform(imputer.transform(X[te])).astype(np.float32)

                needs_shared_pool = any(method != "MEL-Native" for method in args.methods)
                if needs_shared_pool:
                    pool_t0 = time.perf_counter()
                    mi = normalize(mutual_info_classif(Xtr, y[tr], random_state=args.mi_seed))
                    relief = normalize(reliefFScore(Xtr, y[tr]))
                    hmrf = 0.5 * mi + 0.5 * relief
                    pool = np.argsort(-hmrf)[: min(args.pool_size, X.shape[1])].astype(np.int32)
                    prescreen_time = time.perf_counter() - pool_t0
                    Xtr_pool, Xte_pool = Xtr[:, pool], Xte[:, pool]
                    score_map = {
                        "hmrf_pool": hmrf[pool], "mi_pool": mi[pool], "relief_pool": relief[pool],
                    }
                    pool_hash = sha16(pool)
                    pool_cache_key = f"{dataset}|run={run_id}|fold={fold}|hmrf-mi-relieff|p={len(pool)}"
                else:
                    pool = np.array([], dtype=np.int32)
                    Xtr_pool = Xtr[:, :0]
                    Xte_pool = Xte[:, :0]
                    score_map = {}
                    prescreen_time = 0.0
                    pool_hash = None
                    pool_cache_key = None
                split_hash = sha16(np.concatenate([tr, te + len(X)]))

                for method in args.methods:
                    seed = args.seed + run_id * 1000 + fold * 37 + METHOD_OFFSETS[method]
                    base = {
                        "status": "ok", "dataset": dataset, "dataset_file": DATASETS[dataset],
                        "data_path": str(data_path), "n_samples": int(X.shape[0]),
                        "n_features": int(X.shape[1]), "n_classes": int(len(counts)),
                        "class_counts": counts, "run": run_id, "fold": fold,
                        "run_type": args.run_type,
                        "eligible_for_final_analysis": bool(args.run_type == "formal"),
                        "outer_seed": outer_seed, "outer_split_seed": outer_seed,
                        "selector_seed": seed,
                        "split_hash": split_hash,
                        "pool_size": int(len(pool)) if needs_shared_pool else None,
                        "pool_hash": pool_hash, "candidate_pool_hash": pool_hash,
                        "candidate_pool_cache_key": pool_cache_key,
                        "requested_k": args.k,
                        "prescreen_time_s": float(prescreen_time),
                        "shared_prescreen_time_s": float(prescreen_time),
                        "shared_prescreen_applied": bool(needs_shared_pool),
                        "loader": "pandas.read_csv(header=None)",
                        "python": platform.python_version(), "numpy": np.__version__,
                        "sklearn": sklearn.__version__,
                        "config_snapshot": config_snapshot,
                        "source_hashes": source_hashes,
                    }
                    try:
                        t0 = time.perf_counter()
                        with PeakRSS() as mem:
                            selected, protocol, meta = select_method(
                                method, Xtr, y[tr], Xtr_pool, pool, score_map, args, seed, components,
                            )
                        selector_time = time.perf_counter() - t0
                        selected = np.asarray(selected, dtype=np.int32)
                        if len(np.unique(selected)) != len(selected):
                            raise ValueError("selector returned duplicate indices")
                        if protocol == "shared_pool_fixed_k":
                            if np.any((selected < 0) | (selected >= len(pool))):
                                raise IndexError("shared-pool selector returned out-of-range index")
                            eval_t0 = time.perf_counter()
                            metrics = evaluate(Xtr_pool, y[tr], Xte_pool, y[te], selected)
                            outer_eval_time = time.perf_counter() - eval_t0
                            original = pool[selected]
                            effective_D = len(pool)
                        else:
                            if np.any((selected < 0) | (selected >= X.shape[1])):
                                raise IndexError("native selector returned out-of-range index")
                            eval_t0 = time.perf_counter()
                            metrics = evaluate(Xtr, y[tr], Xte, y[te], selected)
                            outer_eval_time = time.perf_counter() - eval_t0
                            original = selected
                            effective_D = X.shape[1]
                        row = {
                            **base, "method": method, "protocol": protocol,
                            "effective_search_features": int(effective_D),
                            "selected_count": int(len(selected)),
                            "selected_indices": selected.tolist(),
                            "selected_original_indices": original.tolist(),
                            "selected_hash": sha16(original),
                            "selector_time_s": float(selector_time),
                            "outer_eval_time_s": float(outer_eval_time),
                            "total_time_s": float(prescreen_time + selector_time + outer_eval_time),
                            "total_time_definition": "shared_prescreen + selector + outer_evaluation; preprocessing excluded",
                            "rss_start_mb": float(mem.start_mb), "rss_peak_mb": float(mem.peak_mb),
                            "rss_delta_mb": float(max(0.0, mem.peak_mb - mem.start_mb)),
                            **metrics, **meta,
                        }
                    except Exception as exc:
                        row = {
                            **base, "status": "error", "method": method,
                            "error": repr(exc), "traceback": traceback.format_exc(),
                        }
                    append_jsonl(out, row)
                    print(json.dumps({k: row.get(k) for k in (
                        "status", "dataset", "run", "fold", "method", "selected_count",
                        "accuracy", "selector_time_s", "error")}, ensure_ascii=False), flush=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "datasets"))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--methods", nargs="+", choices=METHOD_OFFSETS, default=list(METHOD_OFFSETS))
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--run-offset", type=int, default=0)
    parser.add_argument("--run-type", choices=["formal", "pilot", "smoke"], default="formal")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--only-fold", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mi-seed", type=int, default=42)
    parser.add_argument("--pool-size", type=int, default=1000)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--inner-folds", type=int, default=5)
    parser.add_argument("--gam-N", type=int, default=20)
    parser.add_argument("--gam-T", type=int, default=30)
    parser.add_argument("--lambda-red", type=float, default=0.6)
    parser.add_argument("--module-threshold", type=float, default=0.75)
    parser.add_argument("--graces-epochs", type=int, default=50)
    parser.add_argument("--graces-dropouts", type=int, default=10)
    parser.add_argument("--graces-dropout-prob", type=float, default=0.5)
    parser.add_argument("--graces-f-correct", type=float, default=0.0)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--mel-N", type=int, default=20)
    parser.add_argument("--mel-T", type=int, default=100)
    parser.add_argument("--mel-threshold", type=float, default=0.6)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
