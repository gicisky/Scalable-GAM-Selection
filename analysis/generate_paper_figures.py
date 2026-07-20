#!/usr/bin/env python3
"""Rebuild all manuscript figures in a unified, data-audited publication style."""

from __future__ import annotations

import json
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results" / "diagnostics"
OUT = ROOT / "figures" / "generated"
OUT.mkdir(parents=True, exist_ok=True)

COLORS = {
    "Exact-GAM": "#6B7280",
    "Dense-GAM": "#0072B2",
    "Sparse-GAM": "#E69F00",
    "LSH-GAM": "#7A5195",
    "Full-GAM": "#009E73",
    "MI-TopK": "#56B4E9",
    "mRMR": "#2A9D8F",
    "ReliefF": "#9CA3AF",
    "LASSO": "#8D6E63",
    "ElasticNet": "#CC79A7",
    "Linear SVM-L1": "#D55E00",
    "Random Forest": "#264653",
}

METHOD_MAP = {
    "MainGAM-Exact": "Exact-GAM",
    "DenseVector-MainGA": "Dense-GAM",
    "SparseVector-MainGA": "Sparse-GAM",
    "LSH-SparseVector-MainGA": "LSH-GAM",
    "DenseVector-LocalGA": "Dense-GAM",
    "SparseVector-LocalGA": "Sparse-GAM",
    "Sparse-GAM-Full": "Full-GAM",
    "RandomForest": "Random Forest",
}

AUDIT: dict[str, object] = {}


plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    }
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def save(fig, number: int) -> None:
    stem = f"Figure_{number:02d}"
    fig.savefig(OUT / f"{stem}.png", dpi=600, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def clean_axis(ax, grid="y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(axis=grid, color="#D9D9D9", linewidth=0.6)
        ax.set_axisbelow(True)
    ax.tick_params(width=0.7)


def panel(ax, label: str) -> None:
    ax.text(0.0, 1.03, label, transform=ax.transAxes, ha="left", va="bottom", fontweight="bold", fontsize=10)


def figure1() -> None:
    # Figure 1 is an author-approved curated diagram rather than a data plot.
    # Copy the synchronized publication assets so the all-figure script cannot
    # accidentally regenerate the superseded diagram.
    source = ROOT / "figures" / "paper"
    for suffix in (".png", ".pdf"):
        shutil.copy2(source / f"Figure_01{suffix}", OUT / f"Figure_01{suffix}")
    AUDIT["Figure_01"] = {
        "source": "figures/paper/Figure_01.{png,pdf}",
        "status": "author-approved curated diagram",
    }


def figure2() -> None:
    methods = ["Exact-GAM", "Dense-GAM", "Sparse-GAM", "LSH-GAM"]
    accuracy = [0.8466, 0.8463, 0.8394, 0.8389]
    speedup = [1.00, 16.13, 8.58, 8.76]
    memory = [15.6040, 8.1116, 6.5163, 2.7357]
    values = [(accuracy, "Macro accuracy", (0.835, 0.850), ".4f"), (speedup, "Speedup vs Exact-GAM (×)", (0, 18), ".2f"), (memory, "Peak memory (MB)", (0, 17), ".2f")]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.0), constrained_layout=True)
    y = np.arange(len(methods))
    for k, (ax, (vals, xlabel, limits, fmt)) in enumerate(zip(axes, values)):
        bars = ax.barh(y, vals, color=[COLORS[m] for m in methods], height=0.58)
        ax.set_yticks(y, methods if k == 0 else [])
        ax.set_xlabel(xlabel)
        ax.set_xlim(*limits)
        ax.invert_yaxis()
        clean_axis(ax, "x")
        panel(ax, f"({chr(97+k)})")
        for bar, val in zip(bars, vals):
            offset = (limits[1] - limits[0]) * 0.015
            ax.text(val + offset, bar.get_y() + bar.get_height()/2, format(val, fmt), va="center", fontsize=8)
    axes[0].text(0.02, 0.04, "Dense-GAM vs Exact-GAM: $p=0.683$", transform=axes[0].transAxes, fontsize=8)
    AUDIT["Figure_02"] = {"methods": methods, "accuracy": accuracy, "speedup": speedup, "memory_mb": memory}
    save(fig, 2)


def figure3() -> None:
    methods = ["MI-TopK", "mRMR", "ReliefF", "LASSO", "ElasticNet", "Linear SVM-L1", "Random Forest", "Dense-GAM"]
    accuracy = [0.8372, 0.8506, 0.8091, 0.7577, 0.7947, 0.8009, 0.8486, 0.8489]
    ranks = [3.8667, 2.6667, 5.0000, 6.8667, 6.1333, 5.5333, 2.8000, 3.1333]
    order_acc = np.argsort(accuracy)[::-1]
    order_rank = np.argsort(ranks)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), constrained_layout=True)
    for ax, order, vals, xlabel, label in [
        (axes[0], order_acc, accuracy, "Macro accuracy", "(a)"),
        (axes[1], order_rank, ranks, "Average rank (lower is better)", "(b)"),
    ]:
        names = [methods[i] for i in order]
        data = [vals[i] for i in order]
        bars = ax.barh(np.arange(len(names)), data, color=[COLORS.get(n, "#9CA3AF") for n in names], height=0.62)
        ax.set_yticks(np.arange(len(names)), names)
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        clean_axis(ax, "x")
        panel(ax, label)
        for bar, val in zip(bars, data):
            ax.text(val + (0.002 if ax is axes[0] else 0.08), bar.get_y()+bar.get_height()/2, f"{val:.4f}" if ax is axes[0] else f"{val:.2f}", va="center", fontsize=7.5)
    axes[0].set_xlim(0.74, 0.86)
    axes[1].set_xlim(0, 7.4)
    AUDIT["Figure_03"] = {"methods": methods, "accuracy": accuracy, "average_rank": ranks}
    save(fig, 3)


def figure4() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.2), constrained_layout=True)
    datasets = ["colon", "DLBCL"]
    loop = np.array([63.0, 270.0])
    batch = np.array([7.6, 19.2])
    x = np.arange(2)
    width = 0.34
    axes[0].bar(x-width/2, loop, width, label="Candidate-wise exact", color=COLORS["Exact-GAM"])
    axes[0].bar(x+width/2, batch, width, label="Dense-GAM", color=COLORS["Dense-GAM"])
    axes[0].set_yscale("log")
    axes[0].set_xticks(x, datasets)
    axes[0].set_ylabel("Graph-guided scoring time/fold (s)")
    axes[0].legend(frameon=False, loc="upper left")
    clean_axis(axes[0], "y")
    panel(axes[0], "(a) Full-search attribution")
    for i, value in enumerate(loop / batch):
        axes[0].text(i, loop[i]*1.12, f"{value:.1f}×", ha="center", fontsize=8, fontweight="bold")

    names = ["Arcene", "Ovarian", "CrohnDisease"]
    speeds = np.array([29.98, 30.52, 30.08])
    errors = np.array([0.73, 0.76, 0.42])
    bars = axes[1].bar(names, speeds, yerr=errors, color=COLORS["Dense-GAM"], capsize=3, width=0.58)
    axes[1].set_ylim(0, 34)
    axes[1].set_ylabel("Paired operator speedup (×)")
    clean_axis(axes[1], "y")
    panel(axes[1], "(b) Fixed 600-query replay")
    for bar, value in zip(bars, speeds):
        axes[1].text(bar.get_x()+bar.get_width()/2, value+1.2, f"{value:.1f}×", ha="center", fontsize=8)
    axes[1].text(
        0.5,
        -0.20,
        "Argmax agreement: 100%; max |score error|: $1.43\\times10^{-6}$",
        transform=axes[1].transAxes,
        ha="center",
        va="top",
        fontsize=7.5,
        clip_on=False,
    )
    AUDIT["Figure_04"] = {"full_search_seconds": {"loop": loop.tolist(), "dense": batch.tolist()}, "replay_speedup": speeds.tolist(), "replay_sd": errors.tolist()}
    save(fig, 4)


def figure5() -> None:
    pools = np.array([500, 1000, 2000, 5000])
    data = {
        "Exact-GAM": ([98.10, 109.4, 87.06, 122.6], [4.0196, 15.67, 61.78, 383.8]),
        "Dense-GAM": ([6.3463, 6.3059, 6.0941, 6.8886], [2.1147, 8.0429, 31.27, 193.1]),
        "Sparse-GAM": ([12.01, 12.13, 11.77, 14.74], [5.9435, 6.5825, 8.6599, 30.80]),
        "LSH-GAM": ([14.96, 15.03, 14.78, 19.70], [1.1228, 3.0033, 9.0082, 35.02]),
    }
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.2), constrained_layout=True)
    for method, (times, memories) in data.items():
        axes[0].plot(pools, times, "o-", color=COLORS[method], label=method, linewidth=1.7, markersize=4)
        axes[1].plot(pools, memories, "o-", color=COLORS[method], label=method, linewidth=1.7, markersize=4)
    for ax, ylabel, label in [(axes[0], "Time/fold (s, log scale)", "(a)"), (axes[1], "Peak memory (MB, log scale)", "(b)")]:
        ax.set_yscale("log")
        ax.set_xlabel("Candidate-pool size $p$")
        ax.set_ylabel(ylabel)
        ax.set_xticks(pools)
        clean_axis(ax, "y")
        panel(ax, label)
    axes[1].legend(frameon=False, ncol=2, loc="upper left")
    AUDIT["Figure_05"] = {m: {"time": t, "memory": mem} for m, (t, mem) in data.items()}
    save(fig, 5)


def figure6() -> None:
    files = [RESULTS / f"E2C_pool{pool}.jsonl" for pool in (1000, 2000, 5000)]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.0), constrained_layout=True, sharey=True)
    audit = {}
    for ax, path, pool, label in zip(axes, files, (1000, 2000, 5000), ("(a)", "(b)", "(c)")):
        rows = read_jsonl(path)
        grouped = defaultdict(list)
        for row in rows:
            method = METHOD_MAP[row["method"]]
            curve = np.asarray(row["convergence"], dtype=float)
            if len(curve) < 31:
                curve = np.pad(curve, (0, 31-len(curve)), mode="edge")
            grouped[method].append(curve[:31])
        audit[str(pool)] = {}
        for method in ("Dense-GAM", "Sparse-GAM", "Full-GAM"):
            arr = np.vstack(grouped[method])
            mean = arr.mean(axis=0)
            ci = 1.96 * arr.std(axis=0, ddof=1) / np.sqrt(arr.shape[0])
            x = np.arange(31)
            ax.plot(x, mean, color=COLORS[method], linewidth=1.6, label=method)
            ax.fill_between(x, mean-ci, mean+ci, color=COLORS[method], alpha=0.13, linewidth=0)
            audit[str(pool)][method] = {"n": int(arr.shape[0]), "terminal_mean": float(mean[-1])}
        ax.set_xlabel("Generation")
        ax.set_xlim(0, 30)
        clean_axis(ax, "y")
        panel(ax, f"{label} $p={pool}$")
    axes[0].set_ylabel("Mean best-so-far fitness")
    axes[2].legend(frameon=False, loc="lower right")
    AUDIT["Figure_06"] = audit
    save(fig, 6)


def figure7() -> None:
    rows = []
    core = {"Dense-NoStop", "Dense-Stop", "Sparse-NoStop", "Sparse-Stop"}
    for suffix in "abc":
        rows.extend(r for r in read_jsonl(RESULTS / f"P0{suffix}_factorial_v2.jsonl") if r.get("method") in core)
    by = defaultdict(list)
    for row in rows:
        by[row["method"]].append(row)
    mean = lambda method, key: float(np.mean([float(r[key]) for r in by[method]]))
    matrix = np.array([[mean("Dense-NoStop", "acc"), mean("Dense-Stop", "acc")], [mean("Sparse-NoStop", "acc"), mean("Sparse-Stop", "acc")]])
    speed = [mean("Dense-Stop", "speedup_vs_matching_no_stop"), mean("Sparse-Stop", "speedup_vs_matching_no_stop")]
    gens = [mean(m, "effective_generations") for m in ["Dense-NoStop", "Dense-Stop", "Sparse-NoStop", "Sparse-Stop"]]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.0), constrained_layout=True)
    im = axes[0].imshow(matrix, cmap="Blues", vmin=0.80, vmax=0.84, aspect="auto")
    axes[0].set_xticks([0,1], ["No stop", "Early stop"])
    axes[0].set_yticks([0,1], ["Dense-GAM", "Sparse-GAM"])
    for i in range(2):
        for j in range(2): axes[0].text(j, i, f"{matrix[i,j]:.3f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=axes[0], fraction=0.045, pad=0.03)
    panel(axes[0], "(a) Mean test accuracy")
    bars = axes[1].barh(["Dense-GAM", "Sparse-GAM"], speed, color=[COLORS["Dense-GAM"], COLORS["Sparse-GAM"]], height=0.55)
    axes[1].set_xlim(0,3.25); axes[1].set_xlabel("Mean paired search-time speedup (×)"); clean_axis(axes[1], "x"); panel(axes[1], "(b) Early-stopping acceleration")
    for b,v in zip(bars,speed): axes[1].text(v+0.05,b.get_y()+b.get_height()/2,f"{v:.2f}×",va="center",fontsize=8)
    labels=["Dense\nno stop","Dense\nearly stop","Sparse\nno stop","Sparse\nearly stop"]
    cols=[COLORS["Dense-GAM"],"#7FB8DA",COLORS["Sparse-GAM"],"#F3C677"]
    bars=axes[2].bar(np.arange(4),gens,color=cols,width=0.62); axes[2].set_xticks(np.arange(4),labels); axes[2].set_ylim(0,34); axes[2].set_ylabel("Mean effective generations"); clean_axis(axes[2],"y"); panel(axes[2],"(c) Search budget used")
    for b,v in zip(bars,gens): axes[2].text(b.get_x()+b.get_width()/2,v+0.7,f"{v:.1f}" if v%1 else f"{v:.0f}",ha="center",fontsize=8)
    AUDIT["Figure_07"]={"n_core_records":len(rows),"accuracy":matrix.tolist(),"paired_speedup":speed,"effective_generations":gens}
    save(fig,7)


def figure8() -> None:
    rows = read_jsonl(RESULTS / "P1_sparse_topr_v2.jsonl")
    ratios = [0.5, 1.0, 2.0]
    datasets = [("Arcene",2000),("Arcene",5000),("CrohnDisease",2000),("CrohnDisease",5000)]
    acc = np.zeros((4,3)); retained = defaultdict(dict)
    for i,(dataset,pool) in enumerate(datasets):
        subset=[r for r in rows if r["dataset"].lower()==dataset.lower() and int(r["D_pool"])==pool and r["method"].startswith("Sparse-")]
        for j,ratio in enumerate(ratios):
            target=int(round(ratio*np.sqrt(pool)))
            chosen=min(subset,key=lambda r:abs(int(r["top_r"])-target))
            matched=[r for r in subset if int(r["top_r"])==int(chosen["top_r"])]
            acc[i,j]=np.mean([r["acc_delta_vs_dense"] for r in matched])
            retained[pool][ratio]=float(np.mean([r["memory_ratio_vs_dense_graph"] for r in matched])*100)
    fig,axes=plt.subplots(1,2,figsize=(10.0,3.3),constrained_layout=True)
    lim=float(np.max(np.abs(acc))); im=axes[0].imshow(acc,cmap="RdBu_r",vmin=-lim,vmax=lim,aspect="auto")
    axes[0].set_xticks(range(3),["0.5√p","√p","2√p"]); axes[0].set_yticks(range(4),[f"{d}\n$p={p}$" for d,p in datasets])
    for i in range(4):
        for j in range(3): axes[0].text(j,i,f"{acc[i,j]:+.3f}",ha="center",va="center",fontsize=8,fontweight="bold")
    fig.colorbar(im,ax=axes[0],fraction=0.045,pad=0.03,label="Accuracy change vs Dense-GAM")
    panel(axes[0],"(a) Predictive change")
    x=np.arange(2); w=0.22
    for j,ratio in enumerate(ratios): axes[1].bar(x+(j-1)*w,[retained[p][ratio] for p in (2000,5000)],w,label=["0.5√p","√p","2√p"][j],color=["#56B4E9",COLORS["Sparse-GAM"],"#009E73"][j])
    axes[1].set_xticks(x,["$p=2000$","$p=5000$"]); axes[1].set_ylabel("Sparse graph storage retained (%)"); axes[1].legend(frameon=False); clean_axis(axes[1],"y"); panel(axes[1],"(b) Storage retained")
    AUDIT["Figure_08"]={"accuracy_delta":acc.tolist(),"storage_retained_percent":{str(k):v for k,v in retained.items()}}
    save(fig,8)


def figure9() -> None:
    records=[
        (1000,"Dense-GAM",0.8644,19.35,31.47),(1000,"Full-GAM",0.8628,8.6879,3.1673),(1000,"Sparse-GAM",0.8722,35.47,3.1996),
        (2000,"Dense-GAM",0.8634,19.98,125.9),(2000,"Full-GAM",0.8709,9.4866,9.1559),(2000,"Sparse-GAM",0.8605,36.22,8.1244),
        (5000,"Dense-GAM",0.8569,21.77,786.7),(5000,"Full-GAM",0.8692,13.19,36.28),(5000,"Sparse-GAM",0.8516,39.22,30.03),
    ]
    fig,ax=plt.subplots(figsize=(7.4,4.0),constrained_layout=True)
    markers={"Dense-GAM":"o","Sparse-GAM":"^","Full-GAM":"s"}
    for pool,method,acc,time,mem in records:
        ax.scatter(time,acc,s=45+np.sqrt(mem)*12,color=COLORS[method],marker=markers[method],edgecolor="white",linewidth=0.7,alpha=0.9)
        if pool==5000: ax.annotate(f"{method}\n$p=5000$",(time,acc),xytext=(5,0),textcoords="offset points",fontsize=8,va="center")
    for method in markers: ax.scatter([],[],s=60,color=COLORS[method],marker=markers[method],label=method)
    ax.set_xscale("log"); ax.set_xlabel("Time/fold (s, log scale)"); ax.set_ylabel("Accuracy"); ax.set_ylim(0.848,0.875); ax.legend(frameon=False,ncol=3,loc="upper center"); clean_axis(ax,"y")
    ax.text(0.02,0.04,"Marker area encodes peak memory",transform=ax.transAxes,fontsize=8,color="#4B5563")
    AUDIT["Figure_09"]={"records":records}
    save(fig,9)


def figure10() -> None:
    tables=[4,8,12]; bits=[8,12,16]
    accuracy=np.array([[0.8843,0.8728,0.8750],[0.8774,0.8631,0.8792],[0.8813,0.8650,0.8765]])
    memory=np.array([[20.85,11.55,6.9309],[23.59,15.59,9.5590],[24.38,17.61,11.04]])
    density=np.array([[0.0300,0.0149,0.0075],[0.0340,0.0217,0.0119],[0.0348,0.0251,0.0143]])
    fig,axes=plt.subplots(1,3,figsize=(10.8,3.1),constrained_layout=True)
    for ax,mat,cmap,title,fmt in zip(axes,[accuracy,memory,density],["Blues","Oranges","Purples"],["(a) Accuracy","(b) Memory (MB)","(c) Graph density"],[".3f",".1f",".3f"]):
        im=ax.imshow(mat,cmap=cmap,aspect="auto"); ax.set_xticks(range(3),bits); ax.set_yticks(range(3),tables); ax.set_xlabel("Hash bits $b_h$"); ax.set_ylabel("Hash tables $t_h$")
        for i in range(3):
            for j in range(3): ax.text(j,i,format(mat[i,j],fmt),ha="center",va="center",fontsize=8)
        fig.colorbar(im,ax=ax,fraction=0.045,pad=0.03); panel(ax,title)
    AUDIT["Figure_10"]={"accuracy":accuracy.tolist(),"memory_mb":memory.tolist(),"graph_density":density.tolist()}
    save(fig,10)


def figure11() -> None:
    rows=[]
    for suffix in "abc": rows.extend(read_jsonl(RESULTS/f"P2{suffix}_lambda_v2.jsonl"))
    lambdas=[0.0,0.2,0.4,0.6,0.8]
    fig,axes=plt.subplots(1,2,figsize=(9.4,3.2),constrained_layout=True)
    audit={}
    for method in ("Dense-GAM","Sparse-GAM"):
        acc=[]; red=[]
        for value in lambdas:
            subset=[r for r in rows if r["method"]==method and float(r["lambda_red"])==value]
            acc.append(float(np.mean([r["acc"] for r in subset]))); red.append(float(np.mean([r["pair_red"] for r in subset])))
        axes[0].plot(lambdas,acc,"o-",color=COLORS[method],label=method,linewidth=1.7,markersize=4)
        axes[1].plot(lambdas,red,"o-",color=COLORS[method],label=method,linewidth=1.7,markersize=4)
        audit[method]={"accuracy":acc,"pair_redundancy":red}
    for ax,ylabel,label in [(axes[0],"Mean accuracy","(a) Predictive accuracy"),(axes[1],"Mean selected-subset redundancy","(b) Pairwise redundancy")]:
        ax.set_xlabel(r"Redundancy coefficient $\lambda$"); ax.set_ylabel(ylabel); ax.set_xticks(lambdas); clean_axis(ax,"y"); panel(ax,label)
    axes[1].legend(frameon=False)
    AUDIT["Figure_11"]={"n_records":len(rows),"lambda":lambdas,"series":audit}
    save(fig,11)


def figure12() -> None:
    records=[("Dense-GAM",0.8489,0.1570),("ElasticNet",0.7947,0.6702),("LASSO",0.7577,0.4111),("Linear SVM-L1",0.8009,0.7764),("MI-TopK",0.8372,0.3407),("Random Forest",0.8486,0.2076),("ReliefF",0.8091,0.3921),("mRMR",0.8506,0.2613)]
    fig,ax=plt.subplots(figsize=(7.2,4.2),constrained_layout=True)
    offsets={"Dense-GAM":(5,4),"Random Forest":(5,-8),"mRMR":(5,8),"MI-TopK":(5,2),"ReliefF":(5,2),"ElasticNet":(5,2),"Linear SVM-L1":(5,2),"LASSO":(5,2)}
    for method,acc,jac in records:
        ax.scatter(jac,acc,s=65,color=COLORS[method],edgecolor="white",linewidth=0.7)
        ax.annotate(method,(jac,acc),xytext=offsets[method],textcoords="offset points",fontsize=8)
    ax.set_xlabel("Jaccard stability"); ax.set_ylabel("Macro accuracy"); ax.set_xlim(0.10,0.83); ax.set_ylim(0.745,0.858); clean_axis(ax,"both")
    ax.axhspan(0.842,0.854,color=COLORS["Dense-GAM"],alpha=0.07); ax.text(0.12,0.852,"Top accuracy tier",fontsize=8,color=COLORS["Dense-GAM"])
    AUDIT["Figure_12"]={"records":records}
    save(fig,12)


def figure13() -> None:
    records=[
        ("Exact-GAM",0.8466,651.53,15.6040),("Dense-GAM",0.8489,41.10,8.1109),("Sparse-GAM",0.8394,75.97,6.5163),("LSH-GAM",0.8389,74.37,2.7357),
        ("MI-TopK",0.8372,0.0005,0.1125),("mRMR",0.8506,2.0651,832.0),("ReliefF",0.8091,0.0005,0.1125),("LASSO",0.7577,2.8768,2.4929),
        ("ElasticNet",0.7947,10.79,0.6770),("Linear SVM-L1",0.8009,0.0491,7.1991),("Random Forest",0.8486,1.2348,42.10),
    ]
    fig,ax=plt.subplots(figsize=(7.5,4.3),constrained_layout=True)
    offsets={"Exact-GAM":(5,2),"Dense-GAM":(5,8),"Sparse-GAM":(5,-9),"LSH-GAM":(5,-18),"mRMR":(5,8),"Random Forest":(5,-8)}
    for method,acc,time,mem in records:
        ax.scatter(time,acc,s=38+np.sqrt(mem)*8,color=COLORS[method],edgecolor="white",linewidth=0.7,alpha=0.9)
        ax.annotate(method,(time,acc),xytext=offsets.get(method,(4,2)),textcoords="offset points",fontsize=7.5)
    ax.set_xscale("log"); ax.set_xlabel("Time/fold (s, log scale)"); ax.set_ylabel("Macro accuracy"); ax.set_ylim(0.745,0.858); clean_axis(ax,"both")
    ax.axhspan(0.842,0.854,color=COLORS["Dense-GAM"],alpha=0.07); ax.text(0.0008,0.852,"Top statistical accuracy region",fontsize=8,color=COLORS["Dense-GAM"])
    ax.text(0.02,0.04,"Marker area encodes peak memory",transform=ax.transAxes,fontsize=8,color="#4B5563")
    AUDIT["Figure_13"]={"records":records}
    save(fig,13)


def figure14() -> None:
    datasets=["SECOM","Steel Plates","Gas Sensor"]
    methods=["Dense-GAM","Sparse-GAM","Full-GAM","MI-TopK","mRMR","Random Forest"]
    bal={
        "SECOM":[0.5088,0.5174,0.5174,0.5080,0.5096,0.5094],
        "Steel Plates":[0.7855,0.7844,0.7844,0.7553,0.7442,0.7464],
        "Gas Sensor":[0.6210,0.6449,0.6455,0.4481,0.4978,0.6463],
    }
    f1={
        "SECOM":[0.5012,0.5165,0.5165,0.5019,0.5045,0.5039],
        "Steel Plates":[0.7549,0.7581,0.7581,0.7268,0.7035,0.7123],
        "Gas Sensor":[0.6118,0.6336,0.6343,0.4188,0.4776,0.6355],
    }
    times={"Dense-GAM":[23.84,10.91,99.34],"Sparse-GAM":[35.64,12.74,112.38],"Full-GAM":[20.72,10.73,97.61]}
    storage=[85.9,28.9,74.0]; retained=[7.47/30*100,5.80/30*100,5.53/30*100]
    fig,axes=plt.subplots(2,2,figsize=(10.8,6.2),constrained_layout=True)
    x=np.arange(3); w=0.12
    for j,method in enumerate(methods):
        axes[0,0].bar(x+(j-2.5)*w,[bal[d][j] for d in datasets],w,label=method,color=COLORS[method])
        axes[0,1].bar(x+(j-2.5)*w,[f1[d][j] for d in datasets],w,label=method,color=COLORS[method])
    for ax,ylabel,label in [(axes[0,0],"Balanced accuracy","(a) Balanced accuracy"),(axes[0,1],"Macro-F1","(b) Macro-F1")]:
        ax.set_xticks(x,datasets); ax.set_ylabel(ylabel); ax.set_ylim(0.4,0.82); clean_axis(ax,"y"); panel(ax,label)
    axes[0,1].legend(frameon=False,ncol=3,loc="upper center",bbox_to_anchor=(0.5,1.0))
    for method,vals in times.items(): axes[1,0].plot(x,vals,"o-",color=COLORS[method],label=method,linewidth=1.7)
    axes[1,0].set_xticks(x,datasets); axes[1,0].set_yscale("log"); axes[1,0].set_ylabel("Time/fold (s, log scale)"); clean_axis(axes[1,0],"y"); panel(axes[1,0],"(c) Graph-guided runtime"); axes[1,0].legend(frameon=False)
    axes[1,1].bar(x-0.18,storage,0.36,color=COLORS["Sparse-GAM"],label="Sparse storage reduction")
    axes[1,1].bar(x+0.18,retained,0.36,color=COLORS["Full-GAM"],label="Full-GAM budget retained")
    axes[1,1].set_xticks(x,datasets); axes[1,1].set_ylabel("Percent of dense storage / full budget"); axes[1,1].set_ylim(0,100); clean_axis(axes[1,1],"y"); panel(axes[1,1],"(d) Resource retention"); axes[1,1].legend(frameon=False)
    AUDIT["Figure_14"]={"balanced_accuracy":bal,"macro_f1":f1,"runtime":times,"storage_reduction_percent":storage,"full_budget_retained_percent":retained}
    save(fig,14)


def main() -> None:
    for function in [figure1,figure2,figure3,figure4,figure5,figure6,figure7,figure8,figure9,figure10,figure11,figure12,figure13,figure14]:
        function()
    (HERE/"figure_source_audit_v37.json").write_text(json.dumps(AUDIT,indent=2,ensure_ascii=False),encoding="utf-8")
    print(OUT)
    print(HERE/"figure_source_audit_v37.json")


if __name__ == "__main__":
    main()
