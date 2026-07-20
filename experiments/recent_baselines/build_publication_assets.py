#!/usr/bin/env python3
"""Build main-text and supplementary tables/figures from audited results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import LogLocator

METHOD_ORDER = ["Dense-GAM-K20", "GRACES-K20", "MI-K20", "mRMR-K20", "ReliefF-K20"]
DISPLAY = {
    "Dense-GAM-K20": "Dense-GAM", "GRACES-K20": "GRACES", "MI-K20": "MI",
    "mRMR-K20": "mRMR", "ReliefF-K20": "ReliefF",
}
COLORS = {
    "Dense-GAM-K20": "#0072B2", "GRACES-K20": "#D55E00", "MI-K20": "#999999",
    "mRMR-K20": "#009E73", "ReliefF-K20": "#CC79A7",
}
MARKERS = {"Dense-GAM-K20": "o", "GRACES-K20": "s", "MI-K20": "^", "mRMR-K20": "D", "ReliefF-K20": "v"}


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5,
        "axes.labelsize": 9, "axes.titlesize": 9.5, "legend.fontsize": 7.7,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.linewidth": 0.8, "lines.linewidth": 1.4,
        "figure.dpi": 120, "savefig.dpi": 400,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save(fig, base: Path):
    fig.savefig(base.with_suffix(".png"), dpi=400, bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fmt_pm(mean, sd, digits=4):
    return f"{mean:.{digits}f} $\\pm$ {sd:.{digits}f}"


def tex_escape(text):
    return str(text).replace("_", "\\_")


def write_booktabs(path, columns, rows, align=None, notes=None):
    align = align or ("l" + "r" * (len(columns) - 1))
    lines = ["\\begin{tabular}{" + align + "}", "\\toprule", " & ".join(columns) + " \\\\", "\\midrule"]
    lines.extend(" & ".join(map(str, row)) + " \\\\" for row in rows)
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    if notes:
        lines.append("")
        lines.extend("% " + note for note in notes)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def pareto_frontier(frame):
    points = frame.sort_values("selector_time_mean_s")
    best = -np.inf; keep = []
    for _, row in points.iterrows():
        if row.accuracy_macro_mean > best + 1e-12:
            keep.append(row)
            best = row.accuracy_macro_mean
    return pd.DataFrame(keep)


def build_main_table(overall, mel_overall, out):
    fixed = overall.set_index("method").loc[METHOD_ORDER]
    csv_rows = []
    tex_rows = []
    for method, row in fixed.iterrows():
        csv_rows.append({
            "Panel": "A: shared pool, fixed K=20", "Method": DISPLAY[method],
            "Accuracy": row.accuracy_macro_mean, "Macro-F1": row.macro_f1_macro_mean,
            "BAcc": row.balanced_accuracy_macro_mean, "Selected features": 20,
            "Selector time (s)": row.selector_time_mean_s,
        })
        tex_rows.append([
            DISPLAY[method], f"{row.accuracy_macro_mean:.4f}", f"{row.macro_f1_macro_mean:.4f}",
            f"{row.balanced_accuracy_macro_mean:.4f}", f"{row.selector_time_mean_s:.4f}",
        ])
    csv_rows.append({
        "Panel": "B: native variable-length", "Method": "MEL-Native",
        "Accuracy": mel_overall["accuracy_macro_mean"],
        "Macro-F1": mel_overall["macro_f1_macro_mean"],
        "BAcc": mel_overall["balanced_accuracy_macro_mean"],
        "Selected features": mel_overall["selected_features_dataset_mean"],
        "Selector time (s)": mel_overall["selector_time_dataset_mean_s"],
    })
    pd.DataFrame(csv_rows).to_csv(out / "Table_08_recent_direct_baselines.csv", index=False)
    tex = [
        "\\textit{Panel A: shared fold-safe fixed-$K$ protocol}\\\\[2pt]",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "Method & Accuracy & Macro-F1 & BAcc & Selector time (s) \\\\",
        "\\midrule",
    ]
    tex.extend(" & ".join(row) + " \\\\" for row in tex_rows)
    tex.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "",
        "\\vspace{0.6em}",
        "\\textit{Panel B: native variable-length wrapper}\\\\[2pt]",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "Method & Accuracy & Macro-F1 & Selected features & Selector time (s) \\\\",
        "\\midrule",
        "MEL-Native & "
        f"{mel_overall['accuracy_macro_mean']:.4f} & "
        f"{mel_overall['macro_f1_macro_mean']:.4f} & "
        f"{mel_overall['selected_features_dataset_mean']:.1f} & "
        f"{mel_overall['selector_time_dataset_mean_s']:.2f} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "",
        "% Panel A uses the shared fold-safe p=1000, K=20 protocol.",
        "% Dense-GAM vs GRACES: wins/ties/losses=4/0/1; exploratory Wilcoxon p=0.125.",
        "% MEL-Native is not included in the fixed-K ranking.",
    ])
    (out / "Table_08_recent_direct_baselines_booktabs.tex").write_text(
        "\n".join(tex) + "\n", encoding="utf-8"
    )


def figure_11(overall, out):
    data = overall.set_index("method").loc[METHOD_ORDER].reset_index()
    fig, ax = plt.subplots(figsize=(6.7, 4.25))
    frontier = pareto_frontier(data)
    ax.plot(
        frontier.selector_time_mean_s, frontier.accuracy_macro_mean,
        color="#777777", linestyle="--", linewidth=1.1, zorder=1, label="Observed Pareto frontier",
    )
    offsets = {
        "Dense-GAM-K20": (6, 7), "GRACES-K20": (6, -13), "MI-K20": (6, -13),
        "mRMR-K20": (6, 7), "ReliefF-K20": (6, 7),
    }
    for _, r in data.iterrows():
        method = r.method
        ax.scatter(
            r.selector_time_mean_s, r.accuracy_macro_mean, s=52,
            color=COLORS[method], marker=MARKERS[method], edgecolor="white", linewidth=0.6, zorder=3,
        )
        ax.annotate(
            DISPLAY[method], (r.selector_time_mean_s, r.accuracy_macro_mean),
            xytext=offsets[method], textcoords="offset points", color=COLORS[method],
            fontsize=8.2, fontweight="semibold",
        )
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10))
    ax.set_xlabel("Selector-only time (s, log scale)")
    ax.set_ylabel("Macro-average accuracy")
    ax.set_ylim(min(0.80, data.accuracy_macro_mean.min() - 0.01), data.accuracy_macro_mean.max() + 0.015)
    ax.grid(True, which="major", color="#D9D9D9", linewidth=0.7)
    ax.grid(True, which="minor", axis="x", color="#EEEEEE", linewidth=0.45)
    ax.legend(loc="lower left", frameon=False)
    ax.text(
        0.985, 0.035, "Shared prescreen excluded from method timings",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.2, color="#555555",
    )
    fig.tight_layout()
    save(fig, out / "Figure_11_accuracy_selector_time_tradeoff")


def supplement_tables(fold, ds, mel_ds, operator_rows, out):
    # S1 accuracy mean +/- SD.
    acc = ds.pivot(index="dataset", columns="method", values=["accuracy_mean", "accuracy_std"])
    s1_rows = []
    for dataset in acc.index:
        s1_rows.append([tex_escape(dataset)] + [
            fmt_pm(acc.loc[dataset, ("accuracy_mean", m)], acc.loc[dataset, ("accuracy_std", m)])
            for m in METHOD_ORDER
        ])
    write_booktabs(out / "Table_S1_accuracy_booktabs.tex", ["Dataset"] + [DISPLAY[m] for m in METHOD_ORDER], s1_rows)
    pd.DataFrame(s1_rows, columns=["Dataset"] + [DISPLAY[m] for m in METHOD_ORDER]).to_csv(out / "Table_S1_accuracy.csv", index=False)

    # S2 F1 and BAcc in long, analysis-friendly form plus booktabs rows.
    s2 = ds[[
        "dataset", "method", "macro_f1_mean", "macro_f1_std",
        "balanced_accuracy_mean", "balanced_accuracy_std",
    ]].copy()
    s2["method"] = s2.method.map(DISPLAY)
    s2.to_csv(out / "Table_S2_f1_bacc.csv", index=False)
    s2_rows = [[
        tex_escape(r.dataset), r.method,
        fmt_pm(r.macro_f1_mean, r.macro_f1_std),
        fmt_pm(r.balanced_accuracy_mean, r.balanced_accuracy_std),
    ] for r in s2.itertuples()]
    write_booktabs(out / "Table_S2_f1_bacc_booktabs.tex", ["Dataset", "Method", "Macro-F1", "BAcc"], s2_rows)

    # S3 runtime components. Prescreen is common within dataset-fold, so summarize once per dataset.
    method_times = fold.groupby(["dataset", "method"], as_index=False).agg(
        selector_mean_s=("selector_time_s", "mean"), selector_std_s=("selector_time_s", "std"),
        evaluation_mean_s=("outer_eval_time_s", "mean"), evaluation_std_s=("outer_eval_time_s", "std"),
    )
    common = fold.drop_duplicates(["dataset", "run", "fold"]).groupby("dataset", as_index=False).agg(
        shared_prescreen_mean_s=("prescreen_time_s", "mean"),
        shared_prescreen_std_s=("prescreen_time_s", "std"),
    )
    s3 = method_times.merge(common, on="dataset", how="left")
    s3["method"] = s3.method.map(DISPLAY)
    s3.to_csv(out / "Table_S3_runtime_components.csv", index=False)
    s3_rows = [[
        tex_escape(r.dataset), r.method,
        fmt_pm(r.selector_mean_s, r.selector_std_s, 3),
        fmt_pm(r.shared_prescreen_mean_s, r.shared_prescreen_std_s, 3),
        fmt_pm(r.evaluation_mean_s, r.evaluation_std_s, 3),
    ] for r in s3.itertuples()]
    write_booktabs(
        out / "Table_S3_runtime_components_booktabs.tex",
        ["Dataset", "Method", "Selector (s)", "Shared prescreen (s)", "Evaluation (s)"], s3_rows,
    )

    # S4 MEL-native.
    mel_ds.to_csv(out / "Table_S4_MEL_native.csv", index=False)
    s4_rows = [[
        tex_escape(r.dataset), fmt_pm(r.accuracy_mean, r.accuracy_std),
        fmt_pm(r.macro_f1_mean, r.macro_f1_std),
        fmt_pm(r.balanced_accuracy_mean, r.balanced_accuracy_std),
        fmt_pm(r.selected_features_mean, r.selected_features_std, 1),
        fmt_pm(r.selector_time_mean_s, r.selector_time_std_s, 2),
    ] for r in mel_ds.itertuples()]
    write_booktabs(
        out / "Table_S4_MEL_native_booktabs.tex",
        ["Dataset", "Accuracy", "Macro-F1", "BAcc", "Selected features", "Time (s)"], s4_rows,
    )

    # S5 operator boundary, preserving path-level diagnostics.
    op = pd.DataFrame(operator_rows)
    columns = [
        "p", "path", "build_time_s", "query_time_median_s", "queries_per_s",
        "graph_storage_bytes", "decision_agreement_vs_dense_batch",
        "max_abs_score_error_vs_dense_batch",
    ]
    op[columns].to_csv(out / "Table_S5_operator_boundary.csv", index=False)
    s5_rows = [[
        str(int(r.p)), tex_escape(r.path), f"{r.build_time_s:.4f}", f"{r.query_time_median_s:.4f}",
        f"{r.queries_per_s:.1f}", f"{r.graph_storage_bytes / 2**20:.3f}",
        f"{100*r.decision_agreement_vs_dense_batch:.1f}\\%", f"{r.max_abs_score_error_vs_dense_batch:.2e}",
    ] for r in op.itertuples()]
    write_booktabs(
        out / "Table_S5_operator_boundary_booktabs.tex",
        ["p", "Path", "Build (s)", "Query (s)", "Queries/s", "Storage (MiB)", "Agreement", "Max error"],
        s5_rows,
    )


def figure_s1(ds, out):
    datasets = ["colon", "DLBCL", "Leukemia", "Arcene", "Prostate"]
    x = np.arange(len(datasets)); width = 0.14
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for j, method in enumerate(METHOD_ORDER):
        part = ds[ds.method == method].set_index("dataset").loc[datasets]
        xpos = x + (j - 2) * width
        ax.errorbar(
            xpos, part.accuracy_mean, yerr=part.accuracy_std,
            fmt=MARKERS[method], markersize=4.6, capsize=2.2, linewidth=1,
            color=COLORS[method], label=DISPLAY[method],
        )
    ax.set_xticks(x, datasets)
    ax.set_ylabel("Accuracy (mean $\\pm$ SD)")
    ax.set_ylim(0.55, 1.08)
    ax.grid(axis="y", color="#E0E0E0", linewidth=0.7)
    ax.legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout()
    save(fig, out / "Figure_S1_per_dataset_accuracy")


def figure_s2(operator_rows, out):
    op = pd.DataFrame(operator_rows)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.75))
    names = {
        "dense_batch": "Dense", "sparse_exact_topr": "Sparse", "sparse_lsh_topr": "LSH",
    }
    colors = {"dense_batch": "#0072B2", "sparse_exact_topr": "#E69F00", "sparse_lsh_topr": "#CC79A7"}
    for path in names:
        part = op[op.path == path].sort_values("p")
        axes[0].plot(part.p, part.graph_storage_bytes / 2**20, marker="o", label=names[path], color=colors[path])
    loop = op[op.path == "dense_candidate_loop"].sort_values("p")
    axes[1].plot(loop.p, loop.dense_batch_speedup_vs_loop, marker="o", color="#0072B2")
    for path in ["dense_candidate_loop", "sparse_exact_topr", "sparse_lsh_topr"]:
        part = op[op.path == path].sort_values("p")
        label = {"dense_candidate_loop": "Dense loop", "sparse_exact_topr": "Sparse", "sparse_lsh_topr": "LSH"}[path]
        color = {"dense_candidate_loop": "#777777", "sparse_exact_topr": "#E69F00", "sparse_lsh_topr": "#CC79A7"}[path]
        axes[2].plot(part.p, 100 * part.decision_agreement_vs_dense_batch, marker="o", label=label, color=color)
    axes[0].set(xlabel="Features, p", ylabel="Graph storage (MiB)")
    axes[0].set_xscale("log"); axes[0].set_yscale("log"); axes[0].legend(frameon=False)
    axes[1].set(xlabel="Features, p", ylabel="Dense batch speedup (x)"); axes[1].set_xscale("log")
    axes[2].set(xlabel="Features, p", ylabel="Decision agreement (%)"); axes[2].set_xscale("log"); axes[2].set_ylim(0, 103)
    axes[2].legend(frameon=False)
    for label, ax in zip(["(a)", "(b)", "(c)"], axes):
        ax.text(-0.12, 1.04, label, transform=ax.transAxes, va="bottom", fontweight="bold", clip_on=False)
        ax.grid(True, which="major", color="#E5E5E5", linewidth=0.65)
    fig.tight_layout(w_pad=1.4)
    save(fig, out / "Figure_S2_operator_boundary")


def figure_s3(mel_fold, out):
    datasets = ["colon", "DLBCL", "Leukemia", "Arcene", "Prostate"]
    y = np.arange(len(datasets))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    rng = np.random.default_rng(20260719)
    for ax, column, color in [
        (axes[0], "selected_count", "#56B4E9"),
        (axes[1], "selector_time_s", "#E69F00"),
    ]:
        values = [mel_fold.loc[mel_fold.dataset == dataset, column].to_numpy() for dataset in datasets]
        bp = ax.boxplot(
            values, vert=False, positions=y, widths=0.52, patch_artist=True, showfliers=False,
            medianprops={"color": "#222222", "linewidth": 1.1},
            whiskerprops={"color": "#555555", "linewidth": 0.9},
            capprops={"color": "#555555", "linewidth": 0.9},
        )
        for box in bp["boxes"]:
            box.set(facecolor=color, edgecolor="#555555", alpha=0.55, linewidth=0.8)
        for pos, vals in zip(y, values):
            jitter = rng.uniform(-0.13, 0.13, size=len(vals))
            ax.scatter(vals, pos + jitter, s=9, color=color, alpha=0.65, edgecolor="none", zorder=3)
    axes[0].set_xscale("log"); axes[0].set_xlabel("Selected features (log scale)")
    axes[0].set_yticks(y, datasets)
    axes[0].invert_yaxis()
    axes[1].set_xlabel("Selector time (s)")
    for label, ax in zip(["(a)", "(b)"], axes):
        ax.text(0.02, 0.97, label, transform=ax.transAxes, va="top", fontweight="bold")
        ax.grid(axis="x", color="#E5E5E5", linewidth=0.65)
    fig.tight_layout(w_pad=1.6)
    save(fig, out / "Figure_S3_MEL_native_resource_profile")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fixed-summary-dir", required=True)
    p.add_argument("--mel-summary-dir", required=True)
    p.add_argument("--operator-jsonl", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    style()
    fixed_dir = Path(args.fixed_summary_dir); mel_dir = Path(args.mel_summary_dir)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    overall = pd.read_csv(fixed_dir / "fixed_k20_overall_summary.csv")
    ds = pd.read_csv(fixed_dir / "fixed_k20_dataset_method_summary.csv")
    fold = pd.read_csv(fixed_dir / "fixed_k20_fold_results.csv")
    mel_ds = pd.read_csv(mel_dir / "mel_native_dataset_summary.csv")
    mel_fold = pd.read_csv(mel_dir / "mel_native_fold_results.csv")
    mel_overall = json.loads((mel_dir / "mel_native_overall_summary.json").read_text())
    operator_rows = [json.loads(x) for x in Path(args.operator_jsonl).open() if x.strip()]

    build_main_table(overall, mel_overall, out)
    supplement_tables(fold, ds, mel_ds, operator_rows, out)
    figure_11(overall, out)
    figure_s1(ds, out)
    figure_s2(operator_rows, out)
    figure_s3(mel_fold, out)
    captions = "# Captions\n\n"
    captions += "**Figure 11.** Accuracy–selector-time trade-off under the shared fold-safe fixed-K protocol. The horizontal axis reports selector-only time (log scale). The shared fold-safe prescreening stage was executed once per dataset-fold and is therefore excluded from individual method timings. The dashed line connects the observed non-dominated points. MEL-Native is omitted because it follows a native variable-length protocol and is not directly comparable with fixed-K methods.\n\n"
    captions += "**Figure S1.** Per-dataset accuracy under the shared fold-safe fixed-K protocol. Points and error bars report the mean and standard deviation over three runs and five outer folds.\n\n"
    captions += "**Figure S2.** Pure graph-operator scale boundaries from p=500 to p=10,000: (a) graph storage; (b) batched-dense speedup over candidate-wise dense scoring; and (c) candidate-decision agreement relative to batched dense scoring. Timings exclude optimizer and classifier work.\n\n"
    captions += "**Figure S3.** MEL-Native resource profile under its full-space variable-length protocol: (a) selected-feature count and (b) selector time. Boxplots and overlaid points summarize the 15 formal outer-fold observations per dataset (three runs by five folds).\n"
    (out / "CAPTIONS.md").write_text(captions, encoding="utf-8")
    print(f"Wrote publication assets to {out}")


if __name__ == "__main__":
    main()
