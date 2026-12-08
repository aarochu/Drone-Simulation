"""Trace persistence: Zstandard-compressed Parquet, one file per attempt."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def write_trace(rows: list[dict], path: Path, decision_rate_only: bool = False) -> Path:
    if decision_rate_only:
        rows = [r for r in rows if r["decision"]] + [rows[-1]]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pylist(rows), tmp, compression="zstd")
    tmp.replace(path)
    return path


def read_trace(path: Path) -> list[dict]:
    return pq.read_table(path).to_pylist()
