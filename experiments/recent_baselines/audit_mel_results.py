#!/usr/bin/env python3
"""Audit a formal MEL-Native run without imposing a fixed subset size."""
from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import Counter
from pathlib import Path

DATASETS = ["colon", "DLBCL", "Leukemia", "Arcene", "Prostate"]


def nonfinite(value):
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, list):
        return any(nonfinite(v) for v in value)
    if isinstance(value, dict):
        return any(nonfinite(v) for v in value.values())
    return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--run-id", type=int, required=True)
    p.add_argument("--json-out", required=True)
    args = p.parse_args()
    rows = [json.loads(x) for x in Path(args.input).open() if x.strip()]
    expected = set(itertools.product(DATASETS, [args.run_id], range(5), ["MEL-Native"]))
    keys = [(r.get("dataset"), r.get("run"), r.get("fold"), r.get("method")) for r in rows]
    actual = set(keys)
    problems = {
        "failed": [i + 1 for i, r in enumerate(rows) if r.get("status") != "ok"],
        "duplicates": [list(k) for k, n in Counter(keys).items() if n != 1],
        "missing": [list(k) for k in sorted(expected - actual)],
        "unexpected": [list(k) for k in sorted(actual - expected)],
        "invalid_subsets": [], "index_errors": [], "metadata_errors": [],
        "nonfinite_rows": [],
    }
    required = {"config_snapshot", "source_hashes", "selector_time_s", "outer_eval_time_s", "total_time_s"}
    for i, r in enumerate(rows, start=1):
        selected = r.get("selected_indices", [])
        if r.get("selected_count", 0) <= 0 or len(selected) != r.get("selected_count") or len(set(selected)) != len(selected):
            problems["invalid_subsets"].append(i)
        if any(not isinstance(x, int) or x < 0 or x >= r.get("n_features", 0) for x in selected):
            problems["index_errors"].append(i)
        if (required - set(r) or r.get("run_type") != "formal"
                or not r.get("eligible_for_final_analysis")
                or r.get("shared_prescreen_applied") is not False
                or r.get("prescreen_time_s") != 0.0
                or r.get("candidate_pool_hash") is not None):
            problems["metadata_errors"].append(i)
        if nonfinite(r):
            problems["nonfinite_rows"].append(i)
    passed = len(rows) == 25 and all(not value for value in problems.values())
    summary = {
        "expected_formal_units": 25, "successful": sum(r.get("status") == "ok" for r in rows),
        "failed": len(problems["failed"]), "duplicate_units": len(problems["duplicates"]),
        "missing_units": len(problems["missing"]), "unexpected_units": len(problems["unexpected"]),
        "invalid_subsets": len(problems["invalid_subsets"]),
        "index_errors": len(problems["index_errors"]),
        "metadata_errors": len(problems["metadata_errors"]),
        "nonfinite_rows": len(problems["nonfinite_rows"]), "audit_passed": passed,
    }
    Path(args.json_out).write_text(json.dumps({"summary": summary, "details": problems}, indent=2), encoding="utf-8")
    for key, value in summary.items():
        print(f"{key + ':':28s} {value}")
    raise SystemExit(0 if passed else 2)


if __name__ == "__main__":
    main()
