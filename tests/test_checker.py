"""Tests for the submission checker (task T1). Records and values are made up; only formats are real."""

import csv
import json
from pathlib import Path

import pytest

from dischem.checker import check, main

FIXTURES = Path(__file__).parent / "fixtures"
FORMAT = FIXTURES / "submission_format.json"
COLUMNS = json.loads(FORMAT.read_text())["required_columns"]
TEST_ROWS = [
    {"record_id": "000123", "VOLUME": "8.305", "do_not_predict_fields": '["nutritional_information"]'},
    {"record_id": "42", "VOLUME": "", "do_not_predict_fields": '["cleaning_and_care"]'},
    {"record_id": "7001002", "VOLUME": "0.648", "do_not_predict_fields": "[]"},
]


def write(path: Path, columns: list[str], rows: list[dict]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return path


def blank_row(article_id: str) -> dict:
    return {column: "" for column in COLUMNS} | {"article_id": article_id}


@pytest.fixture
def files(tmp_path):
    test = write(tmp_path / "test.csv", ["record_id", "VOLUME", "do_not_predict_fields"], TEST_ROWS)

    def run(rows, columns=COLUMNS, template_ids=None):
        submission = write(tmp_path / "submission.csv", columns, rows)
        template = None
        if template_ids is not None:
            template = write(
                tmp_path / "template.csv",
                ["record_id"],
                [{"record_id": i} for i in template_ids],
            )
        return check(submission, test, FORMAT, template)

    return run


def good_rows() -> list[dict]:
    rows = [blank_row(r["record_id"]) for r in TEST_ROWS]
    rows[0] |= {
        "online_name": "Example Cot Comforter Pink",
        "short_description": "A soft cot comforter.",
        "variant_attributes": json.dumps({"shade": ["Pink"], "flavour": [], "fragrance": [], "other": []}),
        "product_specifications": json.dumps(
            {
                "pack_size": {"value": "4", "unit": "pack"},
                "application_area": [],
                "packaging_type": "Box",
                "packaging_material": [],
                "other": [{"attribute": "certification", "value": "Halaal"}],
            }
        ),
        "weight": json.dumps({"value": "19", "unit": ""}),
        "dimensions": json.dumps({"height": "108", "width": "69", "depth": "18", "unit": ""}),
    }
    rows[2] |= {
        "storage_instructions": json.dumps(["Store in a cool, dry place."]),
        "nutritional_information": json.dumps(
            {
                "serving_size": {"value": "117", "unit": "gram (g)"},
                "per_100g": {"energy_kj": 288, "total_fat_g": "<0.1"},
                "per_serving": {},
            }
        ),
    }
    return rows


def test_valid_file_passes(files):
    report = files(good_rows())
    assert report.errors == []


def test_all_blank_file_passes(files):
    report = files([blank_row(r["record_id"]) for r in TEST_ROWS])
    assert report.errors == []


def test_wrong_column_order_fails(files):
    columns = [COLUMNS[0], COLUMNS[2], COLUMNS[1], *COLUMNS[3:]]
    report = files(good_rows(), columns=columns)
    assert any("columns" in e for e in report.errors)


def test_missing_and_extra_ids_fail(files):
    rows = good_rows()[:2] + [blank_row("999")]
    report = files(rows)
    assert any("missing" in e for e in report.errors)
    assert any("not Test record ids" in e for e in report.errors)


def test_id_with_lost_leading_zero_fails(files):
    rows = good_rows()
    rows[0]["article_id"] = "123"  # what a numeric dtype would do to "000123"
    report = files(rows)
    assert any("missing" in e for e in report.errors)


def test_duplicate_id_fails(files):
    rows = good_rows() + [blank_row("42")]
    report = files(rows)
    assert any("duplicate" in e for e in report.errors)


def test_template_id_fails(files):
    report = files(good_rows(), template_ids=["42"])
    assert any("template" in e for e in report.errors)


def test_blocked_field_must_be_blank(files):
    rows = good_rows()
    rows[0]["nutritional_information"] = json.dumps(
        {"serving_size": {"value": "", "unit": ""}, "per_100g": {"energy_kj": 1}, "per_serving": {}}
    )
    report = files(rows)
    assert any("do_not_predict_fields" in e for e in report.errors)


def test_group_label_blocks_nothing(files):
    rows = good_rows()
    rows[1]["online_name"] = "A Product"  # record 42 lists only "cleaning_and_care"
    assert files(rows).errors == []


@pytest.mark.parametrize(
    ("column", "cell", "fragment"),
    [
        ("weight", "{bad json", "not valid JSON"),
        ("weight", json.dumps({"value": "19"}), "keys must be exactly"),
        ("weight", json.dumps({"value": 19, "unit": "g"}), "must be text"),
        ("ingredient_information", json.dumps("water"), "array of strings"),
        ("ingredient_information", json.dumps(["water", 3]), "array of strings"),
        (
            "variant_attributes",
            json.dumps({"shade": "Pink", "flavour": [], "fragrance": [], "other": []}),
            "shade must be",
        ),
        ("dimensions", json.dumps({"height": "1", "width": "2", "depth": "3"}), "keys must be exactly"),
        ("online_name", "N/A", "placeholder"),
        ("storage_instructions", json.dumps(["unknown"]), "placeholder"),
        ("short_description", "Pack size [MASKED]", "[MASKED]"),
        ("short_description", "bad\x07bell", "control character"),
    ],
)
def test_bad_cells_fail(files, column, cell, fragment):
    rows = good_rows()
    rows[1][column] = cell
    report = files(rows)
    assert any(fragment in e for e in report.errors), report.errors


@pytest.mark.parametrize(
    ("cell", "fragment"),
    [
        (
            json.dumps(
                {
                    "pack_size": {"value": 4, "unit": "pack"},
                    "application_area": [],
                    "packaging_type": "",
                    "packaging_material": [],
                    "other": [],
                }
            ),
            "pack_size",
        ),
        (
            json.dumps(
                {
                    "pack_size": {"value": "", "unit": ""},
                    "application_area": [],
                    "packaging_type": "",
                    "packaging_material": [],
                    "other": [{"attribute": "x"}],
                }
            ),
            "other must be",
        ),
        (
            json.dumps(
                {
                    "pack_size": {"value": "", "unit": ""},
                    "application_area": "Lip",
                    "packaging_type": "",
                    "packaging_material": [],
                    "other": [],
                }
            ),
            "application_area",
        ),
    ],
)
def test_bad_specifications_fail(files, cell, fragment):
    rows = good_rows()
    rows[1]["product_specifications"] = cell
    assert any(fragment in e for e in files(rows).errors)


def test_bad_nutrition_fails(files):
    rows = good_rows()
    rows[2]["nutritional_information"] = json.dumps(
        {"serving_size": {"value": "", "unit": ""}, "per_100g": {"energy_kj": [1]}, "per_serving": {}}
    )
    assert any("per_100g" in e for e in files(rows).errors)


def test_volume_copied_into_dimensions_fails(files):
    rows = good_rows()
    rows[0]["dimensions"] = json.dumps({"height": "8.305", "width": "8.305", "depth": "8.305", "unit": ""})
    report = files(rows)
    assert any("copies VOLUME" in e for e in report.errors)


def test_empty_shape_is_only_a_warning(files):
    rows = good_rows()
    rows[1]["weight"] = json.dumps({"value": "", "unit": ""})
    report = files(rows)
    assert report.errors == []
    assert any("empty value" in w for w in report.warnings)


def test_main_exit_codes(tmp_path, files):
    files(good_rows())
    args = [
        "--submission",
        str(tmp_path / "submission.csv"),
        "--test",
        str(tmp_path / "test.csv"),
        "--format",
        str(FORMAT),
    ]
    assert main(args) == 0
    rows = good_rows()
    rows[0]["online_name"] = "none"
    files(rows)
    assert main(args) == 1


def test_unreadable_test_block_list_is_an_error(tmp_path):
    test = write(
        tmp_path / "t.csv",
        ["record_id", "VOLUME", "do_not_predict_fields"],
        [{"record_id": "1", "VOLUME": "", "do_not_predict_fields": "[broken"}],
    )
    submission = write(tmp_path / "s.csv", COLUMNS, [blank_row("1") | {"online_name": "A"}])
    report = check(submission, test, FORMAT)
    assert any("not valid JSON" in e for e in report.errors)
