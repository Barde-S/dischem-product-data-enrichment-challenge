import json

import pytest

from dischem.parse import (
    clean_text,
    nutrient_key,
    parse_description,
    parse_nutrition,
    parse_spec_table,
    split_sections,
)


def test_parse_spec_table():
    source = "<table><tr><td>Pack <b>Size</b></td><td> 110&nbsp; millilitre (ml) </td></tr><tr><td>Weight</td><td>[MASKED]</td></tr><tr><td>Width</td><td> </td></tr></table>"
    assert parse_spec_table(source) == [("Pack Size", "110 millilitre (ml)")]


@pytest.mark.parametrize(
    "source",
    ["", "[MASKED]", "<p>Weight: 10</p>", "<table><tr><td>Weight</td><td>[MASKED]</td></tr></table>"],
)
def test_no_spec_rows(source):
    assert parse_spec_table(source) == []


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Energy (kJ)", "energy_kj"),
        ("Carbohydrate (g)", "carbohydrate_g"),
        ("Of which total sugar (g)", "total_sugar_g"),
        ("Dietary fibre (g)", "dietary_fibre_g"),
        ("Total fat (g)", "total_fat_g"),
        ("Of which saturated fat (g)", "saturated_fat_g"),
        ("Protein (g)", "protein_g"),
        ("Total sodium (mg)", "sodium_mg"),
        ("Polyunsaturated fat (g)", "polyunsaturated_fat_g"),
        ("Trans fat (g)", "trans_fat_g"),
        ("Cholesterol (mg)", "cholesterol_mg"),
    ],
)
def test_nutrient_key(name, expected):
    assert nutrient_key(name) == expected


def test_parse_nutrition():
    source = {
        "nutrients": {
            "Energy (kJ)": {"per_100g": "242", "per_serving": "278", "percent_nrv": None},
            "Of which total sugar (g)": {"per_100g": "4,8", "per_serving": "<0.1"},
            "Protein (g)": {"per_100g": "[MASKED]", "per_serving": None},
        },
        "serving_size": "10 g",
        "source_column_labels": {},
    }
    assert parse_nutrition(json.dumps(source)) == {
        "per_100g": {"energy_kj": 242, "total_sugar_g": 4.8},
        "per_serving": {"energy_kj": 278, "total_sugar_g": "<0.1"},
    }
    assert parse_nutrition("{}") is None
    assert parse_nutrition(json.dumps({"nutrients": {"Protein (g)": {"per_100g": "[MASKED]"}}})) is None


def test_sections_and_clean_text():
    source = " A  • useful thing.\nUsage Instructions: • Apply once.\nStorage: unopened: keep cool. Opened: chill.\nSpecifications: Weight: 10"
    expected = {
        "": "A useful thing.",
        "Usage Instructions": "Apply once.",
        "Storage": "unopened: keep cool. Opened: chill.",
        "Specifications": "Weight: 10",
    }
    assert split_sections(source) == expected
    assert parse_description(source) == expected
    assert split_sections("") == {"": ""}
    assert clean_text(" • One\n  two") == "One two"


def test_unreadable_nutrition_is_none(capsys):
    from dischem.parse import parse_nutrition

    assert parse_nutrition('{"nutrients": {') is None
    assert "WARNING" in capsys.readouterr().err


def test_section_ends_at_blank_line():
    """Regression (template pairs): an unheaded bullet list after a gap is not part of Storage."""
    from dischem.parse import split_sections

    text = "A cleanser.\n\nUsage Instructions:\n• Rinse well.\n\nStorage: store in a cool, dry place.\n\n\n• Soap free."
    sections = split_sections(text)
    assert sections["Storage"] == "store in a cool, dry place."
    assert sections["Usage Instructions"] == "Rinse well."
    assert sections[""] == "A cleanser. Soap free."


def test_header_followed_by_blank_line_keeps_its_body():
    from dischem.parse import split_sections

    sections = split_sections("Key Features:\n\n• Soft\n• Light\n\nStorage: keep dry.")
    assert sections["Key Features"] == "Soft Light"
    assert sections["Storage"] == "keep dry."
def test_serving_size_json_parser():
    from dischem.parse import parse_serving_size

    assert parse_serving_size('{"serving_size":"117gram (g"}') == {"value": "117", "unit": "gram (g)"}
    assert parse_serving_size('{"serving_size":"2,5millilitre (ml"}') == {"value": "2.5", "unit": "millilitre (ml)"}
    assert parse_serving_size('{"serving_size":"117"}') == {"value": "117", "unit": ""}
    for raw in ('{"serving_size":null}', '{"serving_size":"[MASKED]"}',
                '{"serving_size":"gram (g"}', '{}'):
        assert parse_serving_size(raw) is None


def test_serving_size_restores_any_cut_bracket():
    from dischem.parse import parse_serving_size

    assert parse_serving_size('{"serving_size": "1kilogram (kg"}') == {"value": "1", "unit": "kilogram (kg)"}
    assert parse_serving_size('{"serving_size": "30 g"}') == {"value": "30", "unit": "g"}
