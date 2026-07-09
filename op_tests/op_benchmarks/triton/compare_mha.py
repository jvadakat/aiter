#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Main-vs-branch A/B for MHA bench CSVs written by bench_mha.py -o.

Diffs two wide-table CSVs (one metric column, the rest the join key) and prints a
per-shape regression table. The metric column is the unit header bench_mha writes
(TFLOPS / GB/s / ms / us); the REGRESS/WARN/OK verdict accounts for its direction
(TFLOPS/GB/s higher=faster, ms/us lower=faster), flagging a slowdown past the
thresholds. Stdlib only, no GPU: runs on a plain CPU runner or locally.

Report-only by default (exit 0); pass --fail-on-regress to exit 1 on a regression.

Usage: compare_mha.py BASELINE_CSV CURRENT_CSV [--warn 1.10] [--fail 1.15]
"""

from __future__ import annotations

import argparse
import csv
import sys
from typing import Dict, NamedTuple, Tuple

# The metric column is the unit header bench_mha's _CsvWriter writes as the last
# column; every other column is part of the join key.
_METRIC_UNITS = ("TFLOPS", "GB/s", "ms", "us")
# Units where a LOWER value is faster; TFLOPS / GB/s are higher=faster.
_LOWER_IS_BETTER = frozenset({"ms", "us"})

Key = Tuple[str, ...]


class BenchTable(NamedTuple):
    """A parsed bench CSV: the metric column plus rows keyed by their shape columns."""

    metric: str  # metric (unit) column name: TFLOPS / GB/s / ms / us
    key_cols: Tuple[str, ...]  # join-key columns (every column except the metric)
    values: Dict[Key, float]  # shape key -> metric value (None if missing/invalid)


def _detect_metric_col(fieldnames: list[str]) -> str:
    """The metric column is the unit header (TFLOPS/GB/s/ms/us); everything else keys."""
    found = [c for c in fieldnames if c in _METRIC_UNITS]
    if len(found) != 1:
        raise SystemExit(
            f"expected exactly one metric column from {_METRIC_UNITS}, "
            f"found {found} in columns {fieldnames}"
        )
    return found[0]


def _parse_metric(raw: str) -> float | None:
    """Metric cell -> positive float, or None for missing/invalid (skip in compare)."""
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None


def parse_csv(path: str) -> BenchTable:
    """Read a bench CSV into a keyed table (csv.DictReader), metric parsed to float."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = list(reader.fieldnames or [])
    metric = _detect_metric_col(fields)
    key_cols = tuple(c for c in fields if c != metric)
    values = {
        tuple(r.get(c, "") for c in key_cols): _parse_metric(r.get(metric, ""))
        for r in rows
    }
    return BenchTable(metric, key_cols, values)


def compare_csvs(
    baseline_csv: str,
    current_csv: str,
    warn: float = 1.10,
    fail: float = 1.15,
) -> int:
    """Print the A/B table; return the count of REGRESS rows (0 if none)."""
    base = parse_csv(baseline_csv)
    cur = parse_csv(current_csv)
    # A per-shape A/B needs identical columns; differing schemas mean the two CSVs
    # came from different bench_mha versions and can't be diffed row-for-row (e.g. a
    # pre-sliding-window main baseline lacks window_left/window_right). Report and stop
    # rather than emit a useless all-NEW/REMOVED dump.
    if (base.metric, base.key_cols) != (cur.metric, cur.key_cols):
        print("=== MHA bench A/B: cannot compare, CSV schemas differ ===")
        print(f"  baseline: metric={base.metric}, columns={list(base.key_cols)}")
        print(f"  current:  metric={cur.metric}, columns={list(cur.key_cols)}")
        only_b = [c for c in base.key_cols if c not in cur.key_cols]
        only_c = [c for c in cur.key_cols if c not in base.key_cols]
        if only_b:
            print(f"  only in baseline: {only_b}")
        if only_c:
            print(f"  only in current:  {only_c}")
        print("  Both CSVs must come from the same bench_mha version.")
        return 0
    metric = cur.metric
    lower_better = metric in _LOWER_IS_BETTER
    key_cols = cur.key_cols

    common = base.values.keys() & cur.values.keys()
    only_cur = cur.values.keys() - base.values.keys()
    only_base = base.values.keys() - cur.values.keys()

    # Each entry: (rank, tag, key, ratio, cur_val, base_val); rank sorts worst-first.
    entries = []
    counts = {"REGRESS": 0, "WARN": 0, "OK": 0, "SKIPPED": 0}
    for key in common:
        b, c = base.values[key], cur.values[key]
        if b is None or c is None:
            counts["SKIPPED"] += 1
            entries.append((5, "SKIPPED", key, None, c, b))
            continue
        ratio = c / b
        # slowdown > 1 means current is slower, whichever direction the metric runs.
        slowdown = (c / b) if lower_better else (b / c)
        if slowdown > fail:
            tag, rank = "REGRESS", 0
        elif slowdown > warn:
            tag, rank = "WARN", 1
        else:
            tag, rank = "OK", 2
        counts[tag] += 1
        entries.append((rank, tag, key, ratio, c, b))
    for key in only_cur:
        entries.append((3, "NEW", key, None, cur.values[key], None))
    for key in only_base:
        entries.append((4, "REMOVED", key, None, None, base.values[key]))
    entries.sort(key=lambda e: (e[0], e[2]))

    direction = "lower is faster" if lower_better else "higher is faster"
    print(f"=== MHA bench A/B: current vs baseline (metric={metric}, {direction}) ===")
    print(f"  baseline: {baseline_csv} ({len(base.values)} rows)")
    print(f"  current:  {current_csv} ({len(cur.values)} rows)")
    print(f"  thresholds: warn>{warn:.2f}x, fail>{fail:.2f}x slower\n")

    header = ["status", "ratio", f"cur({metric})", f"base({metric})", *key_cols]
    body = []
    for _rank, tag, key, ratio, c, b in entries:
        body.append(
            [
                f"[{tag}]",
                f"{ratio:.3f}" if ratio is not None else "-",
                f"{c:.3f}" if c is not None else "-",
                f"{b:.3f}" if b is not None else "-",
                *key,
            ]
        )
    widths = [
        max([len(header[i])] + [len(r[i]) for r in body]) for i in range(len(header))
    ]

    def _line(cells):
        return "  ".join(
            cells[i].rjust(widths[i]) if 1 <= i <= 3 else cells[i].ljust(widths[i])
            for i in range(len(cells))
        )

    print(_line(header))
    print("  ".join("-" * w for w in widths))
    for row in body:
        print(_line(row))

    print("\nSummary:")
    print(f"  compared: {len(common)}")
    for tag in ("REGRESS", "WARN", "OK"):
        print(f"  {tag}:  {counts[tag]}")
    print(f"  NEW:      {len(only_cur)}")
    print(f"  REMOVED:  {len(only_base)}")
    print(f"  SKIPPED:  {counts['SKIPPED']}")
    return counts["REGRESS"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("baseline_csv")
    parser.add_argument("current_csv")
    parser.add_argument(
        "--warn",
        type=float,
        default=1.10,
        help="warn threshold: slowdown > this is WARN (default 1.10 = 10%% slower)",
    )
    parser.add_argument(
        "--fail",
        type=float,
        default=1.15,
        help="regress threshold: slowdown > this is REGRESS (default 1.15 = 15%% slower)",
    )
    parser.add_argument(
        "--fail-on-regress",
        action="store_true",
        help="exit 1 if any REGRESS row found (default: report only, exit 0)",
    )
    args = parser.parse_args(argv)
    if args.warn >= args.fail:
        raise SystemExit(f"--warn ({args.warn}) must be < --fail ({args.fail})")
    n_regress = compare_csvs(args.baseline_csv, args.current_csv, args.warn, args.fail)
    return 1 if (args.fail_on_regress and n_regress) else 0


if __name__ == "__main__":
    sys.exit(main())
