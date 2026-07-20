#!/usr/bin/env python3
"""Audit completeness and protocol invariants before looking at performance."""
from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

DATASETS = ["colon", "DLBCL", "Leukemia", "Arcene", "Prostate"]
METHODS = ["Dense-GAM-K20", "GRACES-K20", "MI-K20", "mRMR-K20", "ReliefF-K20"]
REQUIRED = {
    "run_type", "eligible_for_final_analysis", "candidate_pool_hash",
    "config_snapshot", "source_hashes", "prescreen_time_s", "selector_time_s",
    "outer_eval_time_s", "total_time_s", "selected_indices",
    "selected_original_indices", "selected_count",
}


def has_nonfinite(value):
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, dict):
        return any(has_nonfinite(v) for v in value.values())
    if isinstance(value, list):
        return any(has_nonfinite(v) for v in value)
    return False


def audit(rows, run_id, folds):
    expected_keys = set(itertools.product(DATASETS, [run_id], range(folds), METHODS))
    key_rows = defaultdict(list)
    for row in rows:
        key_rows[(row.get("dataset"), row.get("run"), row.get("fold"), row.get("method"))].append(row)
    actual_keys = set(key_rows)
    duplicates = sorted(k for k, values in key_rows.items() if len(values) != 1)
    missing = sorted(expected_keys - actual_keys)
    unexpected = sorted(actual_keys - expected_keys)
    failed = [r for r in rows if r.get("status") != "ok"]

    pool_mismatches = []
    grouped = defaultdict(set)
    for r in rows:
        grouped[(r.get("dataset"), r.get("run"), r.get("fold"))].add(r.get("candidate_pool_hash"))
    for key, hashes in grouped.items():
        if len(hashes) != 1 or None in hashes:
            pool_mismatches.append((key, sorted(str(x) for x in hashes)))

    invalid_sizes, index_errors, metadata_errors, nonfinite_rows = [], [], [], []
    for i, r in enumerate(rows, start=1):
        missing_fields = sorted(REQUIRED - set(r))
        if missing_fields or r.get("run_type") != "formal" or not r.get("eligible_for_final_analysis"):
            metadata_errors.append({"line": i, "missing": missing_fields})
        selected = r.get("selected_indices", [])
        original = r.get("selected_original_indices", [])
        if r.get("selected_count") != 20 or len(selected) != 20 or len(set(selected)) != 20:
            invalid_sizes.append(i)
        if (any(not isinstance(x, int) or x < 0 or x >= r.get("pool_size", 0) for x in selected)
                or len(original) != len(selected)
                or any(not isinstance(x, int) or x < 0 or x >= r.get("n_features", 0) for x in original)):
            index_errors.append(i)
        if has_nonfinite(r):
            nonfinite_rows.append(i)

    forbidden = sorted({r.get("dataset") for r in rows} & {"CrohnDisease", "Leukemia1"})
    summary = {
        "expected_formal_units": len(expected_keys),
        "successful": sum(r.get("status") == "ok" for r in rows),
        "failed": len(failed),
        "duplicate_units": len(duplicates),
        "missing_units": len(missing),
        "unexpected_units": len(unexpected),
        "pool_hash_mismatches": len(pool_mismatches),
        "invalid_subset_sizes": len(invalid_sizes),
        "index_map_errors": len(index_errors),
        "metadata_errors": len(metadata_errors),
        "nonfinite_rows": len(nonfinite_rows),
        "forbidden_datasets": forbidden,
        "status_counts": dict(Counter(r.get("status") for r in rows)),
    }
    details = {
        "summary": summary, "missing": missing, "duplicates": duplicates,
        "unexpected": unexpected, "pool_mismatches": pool_mismatches,
        "invalid_size_lines": invalid_sizes, "index_error_lines": index_errors,
        "metadata_errors_detail": metadata_errors, "nonfinite_lines": nonfinite_rows,
    }
    summary["audit_passed"] = all([
        len(rows) == len(expected_keys), not failed, not duplicates, not missing,
        not unexpected, not pool_mismatches, not invalid_sizes, not index_errors,
        not metadata_errors, not nonfinite_rows, not forbidden,
    ])
    return details


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--run-id", type=int, default=0)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--json-out", required=True)
    args = p.parse_args()
    rows = [json.loads(line) for line in Path(args.input).open() if line.strip()]
    details = audit(rows, args.run_id, args.folds)
    Path(args.json_out).write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8")
    s = details["summary"]
    labels = [
        ("Expected formal units", s["expected_formal_units"]),
        ("Successful", s["successful"]), ("Failed", s["failed"]),
        ("Duplicate units", s["duplicate_units"]), ("Missing units", s["missing_units"]),
        ("Pool-hash mismatches", s["pool_hash_mismatches"]),
        ("Invalid subset sizes", s["invalid_subset_sizes"]),
        ("Index-map errors", s["index_map_errors"]),
        ("Metadata errors", s["metadata_errors"]), ("Nonfinite rows", s["nonfinite_rows"]),
    ]
    for label, value in labels:
        print(f"{label + ':':28s} {value}")
    print(f"Audit passed:                {s['audit_passed']}")
    raise SystemExit(0 if s["audit_passed"] else 2)


if __name__ == "__main__":
    main()
