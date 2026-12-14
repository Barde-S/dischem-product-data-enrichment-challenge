"""Write official CSV cells from structured rule outputs."""

import csv
import json
from pathlib import Path

from dischem.schema import COLUMNS, EMPTY


def serialise(row: dict) -> dict[str, str]:
    cells = {"article_id": str(row.get("article_id") or "")}
    for field in COLUMNS[1:]:
        value = row.get(field, EMPTY[field])
        if value == EMPTY[field]:
            cells[field] = ""
        elif isinstance(value, str):
            cells[field] = value
        else:
            cells[field] = json.dumps(value, separators=(",", ":"), ensure_ascii=False)
    return cells


def write_csv(rows: list[dict], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(serialise(row) for row in rows)
