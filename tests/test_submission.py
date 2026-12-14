import json
from pathlib import Path

import pandas as pd

from dischem.baseline import rules_row
from dischem.schema import COLUMNS, EMPTY
from dischem.submission import serialise, write_csv


def test_serialise_shapes_and_unicode():
    row = {"article_id": "0007", **EMPTY, "online_name": "Crème", "weight": {"value": "12", "unit": "g"}}
    cells = serialise(row)
    assert cells["online_name"] == "Crème"
    assert cells["weight"] == '{"value":"12","unit":"g"}'
    assert cells["dimensions"] == ""
    assert cells["variant_attributes"] == ""
    assert tuple(cells) == COLUMNS


def test_csv_round_trip_two_complete_input_records(tmp_path: Path):
    records = pd.read_csv(
        Path(__file__).parent / "fixtures" / "records.csv", dtype=str, keep_default_na=False
    )
    assert len(records) == 2
    rows = [rules_row(record) for record in records.to_dict("records")]
    output = tmp_path / "submission.csv"
    write_csv(rows, output)
    result = pd.read_csv(output, dtype=str, keep_default_na=False)
    assert tuple(result.columns) == COLUMNS
    first = result.iloc[0].to_dict()
    assert first == {
        "article_id": "0001",
        "online_name": "Example Soap 200ml",
        "short_description": "A simple soap.",
        "long_description": "A plain soap. Storage: Keep dry.",
        "ingredient_information": "",
        "storage_instructions": '["Keep dry."]',
        "variant_attributes": "",
        "product_specifications": json.dumps(
            {
                "pack_size": {"value": "200", "unit": "ml"},
                "application_area": [],
                "packaging_type": "Box",
                "packaging_material": [],
                "other": [],
            },
            separators=(",", ":"),
        ),
        "weight": "",
        "dimensions": "",
        "nutritional_information": "",
    }
    assert result.iloc[1].to_dict() == {field: "" for field in COLUMNS} | {"article_id": "0002"}
