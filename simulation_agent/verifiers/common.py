from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    path = Path(path)
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def floats(rows: list[dict[str, str]], column: str) -> list[float]:
    out: list[float] = []
    for row in rows:
        try:
            out.append(float(row[column]))
        except (KeyError, TypeError, ValueError):
            out.append(float("nan"))
    return out


def ints(rows: list[dict[str, str]], column: str) -> list[int]:
    out: list[int] = []
    for row in rows:
        try:
            out.append(int(float(row[column])))
        except (KeyError, TypeError, ValueError):
            out.append(0)
    return out


def finite(values: list[float]) -> bool:
    return bool(values) and all(math.isfinite(float(value)) for value in values)


def monotonic_non_decreasing(values: list[float], tolerance: float = 0.0) -> bool:
    return all(values[i] >= values[i - 1] - tolerance for i in range(1, len(values)))


def monotonic_non_increasing(values: list[float], tolerance: float = 0.0) -> bool:
    return all(values[i] <= values[i - 1] + tolerance for i in range(1, len(values)))
