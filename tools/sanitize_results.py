#!/usr/bin/env python3
"""Remove machine-specific fields from JSONL result copies in place."""

import argparse
import json
from pathlib import Path


PRIVATE_KEYS = {
    "data_path",
    "main_bench_gam_path",
    "main_code_dir",
    "main_filter_dir",
}


def sanitize(path: Path) -> int:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            for key in PRIVATE_KEYS:
                record.pop(key, None)
            records.append(record)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")
    return len(records)


def sanitize_summary(path: Path) -> None:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    for key in ("detail_csv", "macro_csv", "feature_frequency_csv"):
        if key in payload:
            payload[key] = Path(payload[key]).name
    for key in ("inputs", "input_files"):
        if key in payload:
            payload[key] = [Path(value).name for value in payload[key]]
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="repository or result directory")
    args = parser.parse_args()
    files = sorted(args.root.rglob("*.jsonl"))
    total = sum(sanitize(path) for path in files)
    summaries = sorted(args.root.rglob("*_summary.json"))
    for path in summaries:
        sanitize_summary(path)
    print(
        f"Sanitized {total} records across {len(files)} JSONL files and "
        f"{len(summaries)} summary files."
    )


if __name__ == "__main__":
    main()
