"""Local evaluation against reference outputs (the 14 template pairs or a self-masked set).

This is a rough stand-in for the LLM judge, not a copy of it. Structured fields: every leaf value
is one atomic value, matched after normalisation; TP, FP and FN are pooled over records and give
one F1 per field, as in the official metric. Text fields: token-overlap F1 per record, averaged.
The judge matches by meaning, so these numbers are lower bounds for exact-form agreement and are
only useful to compare two pipeline versions on the same records.
"""

from __future__ import annotations

import json
import re

TEXT_FIELDS = ("online_name", "short_description", "long_description")
STRUCTURED_FIELDS = (
    "ingredient_information",
    "storage_instructions",
    "variant_attributes",
    "product_specifications",
    "weight",
    "dimensions",
    "nutritional_information",
)
WORD = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)?")


def _norm(value: object) -> str:
    return re.sub(r"[^a-z0-9.%]+", "", str(value).lower().replace(",", "."))


def atoms(field: str, cell: str) -> list[tuple[str, str]]:
    """Leaf values of one cell as (path, normalised value); a blank cell has none."""
    if not cell:
        return []
    found: list[tuple[str, str]] = []

    def walk(node: object, path: str) -> None:
        if isinstance(node, dict):
            if set(node) == {"attribute", "value"}:  # an `other` entry is one value
                found.append((f"{path}.{_norm(node['attribute'])}", _norm(node["value"])))
                return
            for key, child in node.items():
                walk(child, f"{path}.{key}")
        elif isinstance(node, list):
            for child in node:
                walk(child, path)
        elif node is not None and str(node).strip():
            found.append((path, _norm(node)))

    walk(json.loads(cell), field)
    return found


def _token_f1(pred: str, ref: str) -> float:
    p, r = WORD.findall(pred.lower()), WORD.findall(ref.lower())
    if not p or not r:
        return 0.0
    common = sum(min(p.count(t), r.count(t)) for t in set(p))
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(r)
    return 2 * precision * recall / (precision + recall)


def evaluate(predictions: dict[str, dict[str, str]], references: dict[str, dict[str, str]]) -> dict:
    """Score predicted cells against reference cells, keyed by article_id."""
    result: dict = {}
    for field in TEXT_FIELDS:
        scores = [
            _token_f1(predictions.get(i, {}).get(field, ""), ref[field])
            for i, ref in references.items()
            if ref[field]
        ]
        result[field] = {
            "records": len(scores),
            "token_f1": round(sum(scores) / len(scores), 4) if scores else None,
        }
    for field in STRUCTURED_FIELDS:
        tp = fp = fn = 0
        for i, ref in references.items():
            pred = atoms(field, predictions.get(i, {}).get(field, ""))
            gold = atoms(field, ref[field])
            if not gold:
                # evaluation.md: "A field without reference information for a product is not
                # evaluated for that product." Values there are neither true nor false positives.
                continue
            remaining = list(gold)
            for item in pred:  # each reference value can be matched once
                if item in remaining:
                    remaining.remove(item)
                    tp += 1
                else:
                    fp += 1
            fn += len(remaining)
        denominator = 2 * tp + fp + fn
        result[field] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "f1": round(2 * tp / denominator, 4) if denominator else None,
        }
    evaluated = [
        v["token_f1"] if "token_f1" in v else v["f1"]
        for v in result.values()
        if (v.get("token_f1", v.get("f1")) is not None)
    ]
    result["mean"] = round(sum(evaluated) / len(evaluated), 4) if evaluated else None
    return result
