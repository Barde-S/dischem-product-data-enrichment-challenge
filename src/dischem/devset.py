"""Self-masked development set from the unlabelled file.

The unlabelled records have no target outputs, but their specification tables are complete. So a
development record is an unlabelled record with part of its table hidden the way Test hides it, and
its reference is what the rules produce from the full, unmasked record. This scores how well a
pipeline recovers hidden values from the rest of the record, and how often it invents one.

Masking rates come from aggregate Test counts in the format survey:
558 of 1,162 Test table cells are masked (48%) and 476 of 1,157 Test records have no description
(41%). Text fields have no reference here and are not scored. No Test record is used.
"""

from __future__ import annotations

import json
import random
import re

from dischem.baseline import rules_row
from dischem.evaluate import STRUCTURED_FIELDS
from dischem.submission import serialise

CELL_MASK_RATE = 558 / 1162
BLANK_DESCRIPTION_RATE = 476 / 1157
_VALUE_CELL = re.compile(r"(<tr><td>[^<]*</td><td>)([^<]*)(</td></tr>)")


def _mask_table(html: str, rng: random.Random) -> str:
    return _VALUE_CELL.sub(
        lambda m: m.group(1) + ("[MASKED]" if rng.random() < CELL_MASK_RATE else m.group(2)) + m.group(3),
        html,
    )


def build(
    records: list[dict[str, str]], n: int = 300, seed: int = 2026
) -> tuple[list[dict], dict[str, dict]]:
    """Return (masked input records, reference cells by record id) for n records with a table."""
    rng = random.Random(seed)
    pool = sorted((r for r in records if "<tr>" in r.get("Specifications", "")), key=lambda r: r["record_id"])
    chosen = rng.sample(pool, min(n, len(pool)))
    inputs, references = [], {}
    for record in sorted(chosen, key=lambda r: r["record_id"]):
        reference = serialise(rules_row(record | {"do_not_predict_fields": "[]"}))
        masked = dict(record)
        masked["Specifications"] = _mask_table(record["Specifications"], rng)
        if rng.random() < BLANK_DESCRIPTION_RATE:
            masked["Short Description"] = ""
            masked["Product Description"] = ""
        masked["do_not_predict_fields"] = json.dumps([])
        inputs.append(masked)
        # Text fields have no reference in the unlabelled file, so they are left out of the score.
        references[record["record_id"]] = {
            field: (reference[field] if field in STRUCTURED_FIELDS else "")
            for field in reference
            if field != "article_id"
        }
    return inputs, references
