"""Frozen prompts and rows from the upload 3 code, before T12 changes."""

import csv
import json
from pathlib import Path

from dischem.llm import FakeGenerator
from dischem.submission import serialise
from dischem.text_stage import text_rows


def test_no_switches_reproduce_upload_three_bytes():
    root = Path(__file__).parent
    with (root / "fixtures/records.csv").open(newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    calls = []

    def reply(prompt, cap):
        calls.append({"cap": cap, "messages": prompt})
        return "{}"

    rows, _ = text_rows(records, [], FakeGenerator(reply))
    actual = {"calls": calls, "rows": [serialise(row) for row in rows]}
    expected = (root / "golden/off_default.json").read_bytes()
    assert (json.dumps(actual, ensure_ascii=False, indent=2) + "\n").encode() == expected
