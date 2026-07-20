#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fold-safe Sparse-GAM top-r sensitivity.

Recommended design
------------------
Datasets: arcene, Brain_Tumor_2, CrohnDisease (at least arcene and CrohnDisease)
Pools: 2000, 5000
r = ceil(multiplier * sqrt(p)), multiplier in {0.5, 1.0, 2.0}
Reference: Dense-GAM, early stopping disabled
N=50, T=30, runs=3 (or 5), outer/inner folds=5, lambda=0.6
Classifier: fold-local StandardScaler + 5-NN Manhattan.

Every outer fold independently reconstructs relevance, candidate pool and graph.
"""
from __future__ import annotations

import argparse, hashlib, json, os, sys, threading, time, tracemalloc
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import f1_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from run_sparse_gam import (
    resolve_data_dir, parse_dataset_specs, resolve_dataset_path, load_csv_dataset,
    compute_relevance, load_optional_relief, init_population, tournament_select, dense_abs_corr,
)
from sparse_corr_graph import build_sparse_corr_graph, graph_summary
from vectorized_ops import selected_indices, vectorized_crossover, vectorized_mutation_repair
from fs_metrics import subset_pair_redundancy_from_X


def stable_hash(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    return hashlib.sha256(a.view(np.uint8)).hexdigest()[:16]


def safe_n_splits(y: np.ndarray, requested: int) -> int:
    _, counts = np.unique(y, return_counts=True)
    n = min(int(requested), int(counts.min()))
    if counts.size < 2 or n < 2:
        raise ValueError(f"Insufficient class counts for stratified CV: {counts.tolist()}")
    return n


def make_cv(y: np.ndarray, folds: int, seed: int) -> StratifiedKFold:
    return StratifiedKFold(n_splits=safe_n_splits(y, folds), shuffle=True, random_state=seed)


def model() -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("clf", KNeighborsClassifier(5, metric="manhattan"))])


def eval_cv(X, y, subset: Sequence[int], folds: int, seed: int, cache: Dict[Tuple[int, ...], float]) -> float:
    key = tuple(sorted(int(i) for i in subset))
    if not key: return 0.0
    if key not in cache:
        cache[key] = float(np.mean(cross_val_score(model(), X[:, key], y, cv=make_cv(y, folds, seed))))
    return cache[key]


class MemoryMonitor:
    def __init__(self, interval=0.02):
        self.interval=interval; self.process=psutil.Process(os.getpid()) if psutil else None
        self.stop=threading.Event(); self.thread=None; self.start=None; self.peak=None; self.py_peak=0
    def __enter__(self):
        tracemalloc.start()
        if self.process:
            self.start=self.process.memory_info().rss; self.peak=self.start
            def sample():
                while not self.stop.wait(self.interval):
                    try: self.peak=max(self.peak, self.process.memory_info().rss)
                    except Exception: break
            self.thread=threading.Thread(target=sample, daemon=True); self.thread.start()
        return self
    def __exit__(self,*_):
        if self.process:
            try: self.peak=max(self.peak,self.process.memory_info().rss)
            except Exception: pass
        self.stop.set()
        if self.thread: self.thread.join(timeout=1)
        _,self.py_peak=tracemalloc.get_traced_memory(); tracemalloc.stop()
    def metrics(self):
        m=1024**2
        return {"python_peak_allocation_mb":self.py_peak/m,
                "rss_start_mb":None if self.start is None else self.start/m,
                "rss_peak_mb":None if self.peak is None else self.peak/m,
                "rss_delta_peak_mb":None if self.start is None else max(0,self.peak-self.start)/m}


def graph_bytes(G: Any) -> int:
    if hasattr(G,"data") and hasattr(G,"indices") and hasattr(G,"indptr"):
        return int(G.data.nbytes+G.indices.nbytes+G.indptr.nbytes)
    return int(np.asarray(G).nbytes)


def run_ga(X,y,relevance,graph,*,k,N,T,inner_folds,seed,lambda_red=0.6):
    rng=np.random.default_rng(seed); p=X.shape[1]
    pop=init_population(p,k,relevance,N,rng); cache={}
    fit=np.array([eval_cv(X,y,selected_indices(ind),inner_folds,seed,cache) for ind in pop],dtype=np.float32)
    bi=int(np.argmax(fit)); best=pop[bi].copy(); best_fit=float(fit[bi]); conv=[best_fit]; op=0.0
    candidates=np.arange(p,dtype=np.int32)
    for _ in range(1,T+1):
        new=[best.copy()]; t=time.perf_counter()
        while len(new)<N:
            a=tournament_select(pop,fit,rng); b=tournament_select(pop,fit,rng)
            c=vectorized_crossover(a,b,k,relevance,graph,lambda_red=lambda_red,candidate_pool=candidates,rng=rng)
            c=vectorized_mutation_repair(c,k,relevance,graph,mutation_rate=0.05,candidate_pool=candidates,lambda_red=lambda_red,rng=rng)
            new.append(c)
        op+=time.perf_counter()-t; pop=np.asarray(new,dtype=bool)
        fit=np.array([eval_cv(X,y,selected_indices(ind),inner_folds,seed,cache) for ind in pop],dtype=np.float32)
        bi=int(np.argmax(fit))
        if float(fit[bi])>best_fit: best=pop[bi].copy(); best_fit=float(fit[bi])
        conv.append(best_fit)
    sel=selected_indices(best)
    iter95=next((i for i,v in enumerate(conv) if v>=0.95*best_fit),T)
    iterbest=next((i for i,v in enumerate(conv) if v>=best_fit-1e-12),T)
    return sel,{"best_fitness":best_fit,"effective_generations":T,"iter95":iter95,"iter_best":iterbest,
                "convergence":[float(v) for v in conv],"operator_time_s":op,"fitness_cache_size":len(cache)}


def write_jsonl(path,rows:Iterable[Dict[str,Any]]):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    with open(path,"a",encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False,default=str)+"\n")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data-dir",default="AUTO"); ap.add_argument("--datasets",nargs="+",required=True)
    ap.add_argument("--filter-dir",default="NONE"); ap.add_argument("--pools",nargs="+",type=int,default=[2000,5000])
    ap.add_argument("--r-multipliers",nargs="+",type=float,default=[0.5,1.0,2.0])
    ap.add_argument("--N",type=int,default=50); ap.add_argument("--T",type=int,default=30)
    ap.add_argument("--runs",type=int,default=3); ap.add_argument("--run-offset",type=int,default=0)
    ap.add_argument("--folds",type=int,default=5); ap.add_argument("--inner-folds",type=int,default=5)
    ap.add_argument("--seed",type=int,default=42); ap.add_argument("--out",required=True)
    args=ap.parse_args()
    if Path(args.out).exists() and Path(args.out).stat().st_size > 10:
        ap.error(f"Output file {args.out} already exists and is non-empty. "
                  f"Delete it or use a different --out filename to avoid duplicate appending.")
    args.data_dir=resolve_data_dir(args.data_dir)
    relief=load_optional_relief(args.filter_dir); specs=parse_dataset_specs(args.datasets)
    print(f"Sparse top-r sensitivity | datasets={list(specs)} | pools={args.pools} | multipliers={args.r_multipliers}")

    for run in range(args.run_offset,args.run_offset+args.runs):
        for ds,dsfile in specs.items():
            Xall,yall=load_csv_dataset(resolve_dataset_path(args.data_dir,dsfile)); Xall=np.asarray(Xall); yall=np.asarray(yall)
            classes, counts = np.unique(yall, return_counts=True)
            class_counts = {str(int(c)): int(n) for c, n in zip(classes, counts)}
            imbalance_ratio = float(counts.max() / counts.min()) if counts.min() > 0 else None
            outer_seed=args.seed+run; outer=make_cv(yall,args.folds,outer_seed)
            for fold,(tr,te) in enumerate(outer.split(Xall,yall)):
                seed=args.seed+run*1000+fold; Xtr0,ytr=Xall[tr],yall[tr]; Xte0,yte=Xall[te],yall[te]
                relfull=compute_relevance(Xtr0,ytr,"mi_relief",relief_fn=relief,random_state=seed)
                for requested_pool in args.pools:
                    p=min(int(requested_pool),Xtr0.shape[1]); idx=np.argsort(-relfull,kind="mergesort")[:p]
                    Xtr,Xte=Xtr0[:,idx],Xte0[:,idx]; rel=np.asarray(relfull)[idx]
                    k=int(max(1,min(200,round(Xall.shape[1]*0.05),p))); root=int(np.ceil(np.sqrt(p)))

                    graph_variants=[]
                    t=time.perf_counter(); Gd=dense_abs_corr(Xtr); bt=time.perf_counter()-t
                    graph_variants.append(("Dense-GAM",None,Gd,{"graph_kind":"dense",
                        "graph_nnz":int(np.count_nonzero(Gd)),"graph_density":float(np.count_nonzero(Gd)/Gd.size),
                        "graph_storage_bytes":graph_bytes(Gd),"graph_build_time_s":bt,
                        "top_r":None,"lsh_tables":None,"lsh_bits":None}))
                    seen=set()
                    for mult in args.r_multipliers:
                        r=max(2,min(int(np.ceil(float(mult)*root)),p-1))
                        if r in seen: continue
                        seen.add(r); t=time.perf_counter()
                        sg=build_sparse_corr_graph(Xtr,top_k=r,method="exact_block",sym_mode="max",block_size=256)
                        bt=time.perf_counter()-t; gi=dict(graph_summary(sg)); gi.update({"graph_kind":"deterministically_pruned_top_r",
                            "graph_nnz":int(sg.adj.nnz),"graph_density":float(sg.adj.nnz/(sg.adj.shape[0]*sg.adj.shape[1])),
                            "graph_storage_bytes":graph_bytes(sg.adj),"graph_build_time_s":bt,
                            "top_r":r,"r_multiplier":float(mult),"lsh_tables":None,"lsh_bits":None})
                        graph_variants.append((f"Sparse-r{r}",r,sg.adj,gi))

                    rows=[]
                    for name,r,G,gi in graph_variants:
                        status="ok"; error=None; t0=time.perf_counter()
                        with MemoryMonitor() as mm:
                            try:
                                sel,info=run_ga(Xtr,ytr,rel,G,k=k,N=args.N,T=args.T,inner_folds=args.inner_folds,seed=seed)
                                clf=model(); clf.fit(Xtr[:,sel],ytr); y_pred=clf.predict(Xte[:,sel])
                                acc=float(clf.score(Xte[:,sel],yte))
                                f1_macro=float(f1_score(yte,y_pred,average="macro",zero_division=0))
                                balanced_acc=float(balanced_accuracy_score(yte,y_pred))
                                red=float(subset_pair_redundancy_from_X(Xtr, sel))
                                sel_pool=[int(i) for i in sel]; sel_orig=[int(idx[i]) for i in sel]
                            except Exception as exc:
                                sel=np.array([],dtype=int); info={}; acc=None; f1_macro=None; balanced_acc=None
                                red=None; sel_pool=[]; sel_orig=[]; status="failed"; error=repr(exc)
                                print(f"[ERROR] {ds} run={run} fold={fold} pool={p} {name}: {exc}",file=sys.stderr)
                        st=time.perf_counter()-t0; gbt=float(gi.get("graph_build_time_s",0.0))
                        rows.append({"status":status,"error":error,"dataset":ds,"method":name,
                            "lambda_red":0.6,"mutation_rate":0.05,
                            "population_size":int(args.N),"max_generations":int(args.T),
                            "outer_folds_requested":int(args.folds),"inner_folds_requested":int(args.inner_folds),
                            "classifier":"KNN","knn_neighbors":5,"distance_metric":"manhattan",
                            "class_counts":class_counts,"imbalance_ratio":imbalance_ratio,
                            "run":run,"fold":fold,"outer_split_seed":outer_seed,"search_seed":seed,
                            "train_index_hash":stable_hash(np.asarray(tr,dtype=np.int64)),"test_index_hash":stable_hash(np.asarray(te,dtype=np.int64)),
                            "candidate_pool_hash":stable_hash(np.asarray(idx,dtype=np.int64)),"D_orig":int(Xall.shape[1]),"D_pool":p,
                            "k":k,"N":args.N,"T":args.T,"outer_folds_actual":outer.n_splits,
                            "inner_folds_actual":safe_n_splits(ytr,args.inner_folds),
                            "acc":acc,"test_f1_macro":f1_macro,"test_balanced_accuracy":balanced_acc,
                            "pair_red":red,"n_selected":int(len(sel)),
                            "selected_pool_indices":sel_pool,"selected_original_indices":sel_orig,
                            "best_fitness":info.get("best_fitness"),
                            "effective_generations":info.get("effective_generations"),"iter95":info.get("iter95"),
                            "iter_best":info.get("iter_best"),"convergence":info.get("convergence"),
                            "operator_time_s":info.get("operator_time_s"),"search_test_time_s":st,
                            "graph_build_time_s":gbt,"estimated_standalone_total_time_s":st+gbt,
                            "graph_kind":gi.get("graph_kind"),"graph_nnz":gi.get("graph_nnz"),
                            "graph_density":gi.get("graph_density"),"graph_storage_bytes":gi.get("graph_storage_bytes"),
                            "top_r":gi.get("top_r"),"lsh_tables":gi.get("lsh_tables"),"lsh_bits":gi.get("lsh_bits"),
                            "graph_n_edges_directed":gi.get("n_edges_directed"),"graph_n_edges_undirected":gi.get("n_edges_undirected"),
                            "graph_degree_mean":gi.get("degree_mean"),"graph_degree_max":gi.get("degree_max"),
                            "graph_weight_mean":gi.get("weight_mean"),"graph_weight_max":gi.get("weight_max"),
                            **mm.metrics()})
                    base=next((r for r in rows if r["method"]=="Dense-GAM" and r["status"]=="ok"),None)
                    for row in rows:
                        if (
                            base is None
                            or row.get("status") != "ok"
                            or row.get("acc") is None
                            or base.get("acc") is None
                        ):
                            row["acc_delta_vs_dense"] = None
                        else:
                            row["acc_delta_vs_dense"] = row["acc"] - base["acc"]
                        row["memory_ratio_vs_dense_graph"] = (
                            None
                            if base is None or row.get("graph_storage_bytes") is None
                            else row["graph_storage_bytes"] / max(base.get("graph_storage_bytes") or 1, 1)
                        )
                    write_jsonl(args.out,rows)
    print(f"Done. Output: {args.out}")

if __name__=="__main__": main()
