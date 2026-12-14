import json

from dischem.baseline import rules_row
from dischem.schema import EMPTY


def _table(*rows):
    return (
        "<table>" + "".join(f"<tr><td>{name}</td><td>{value}</td></tr>" for name, value in rows) + "</table>"
    )


def test_rules_row_maps_every_spec_rule():
    record = {
        "record_id": "000123",
        "Product Name": "Example Lotion 200ml",
        "Short Description": " • A simple lotion. ",
        "Product Description": "Body text.\nKey Features: • Soft texture.\nStorage: Keep cool. Keep dry\nSpecifications: private table copy",
        "Nutritional Information": json.dumps({"nutrients": {"Energy (kJ)": {"per_100g": "242"}}}),
        "Specifications": _table(
            ("Pack Size", "110 millilitre (ml)"),
            ("Weight", "122"),
            ("Height", "164"),
            ("Width", "59"),
            ("Depth", "37"),
            ("Packaging Type", "Bottle"),
            ("Packaging Material", "Glass, Paper"),
            ("Application Area", "Lip, Cheeks"),
            ("Certifications", "Halaal, Vegan"),
            ("Recyclable Packaging", "Yes"),
            ("Colour", "Blue And White"),
            ("Shade", "Light"),
            ("Flavour", "Berry"),
            ("Fragrance", "Rose"),
            ("Serving Size", "25 g"),
            ("Skin Type", "Dry"),
            ("SPF", "[MASKED]"),
        ),
        "VOLUME": "8.305",
        "T_VOLUME_UNIT": "Cubic decimeter",
        "T_WEIGHT_UNIT": "Kilogram",
        "do_not_predict_fields": "[]",
    }
    row = rules_row(record)
    assert row["article_id"] == "000123"
    assert row["online_name"] == "Example Lotion 200ml"
    assert row["short_description"] == "A simple lotion."
    assert row["long_description"] == "Body text. Key Features: Soft texture. Storage: Keep cool. Keep dry"
    assert row["storage_instructions"] == ["Keep cool.", "Keep dry."]
    assert row["ingredient_information"] == []
    assert row["product_specifications"] == {
        "pack_size": {"value": "110", "unit": "millilitre (ml)"},
        "application_area": ["Lip", "Cheeks"],
        "packaging_type": "Bottle",
        "packaging_material": ["Glass", "Paper"],
        "other": [
            {"attribute": "certification", "value": "Halaal"},
            {"attribute": "certification", "value": "Vegan"},
            {"attribute": "recyclable_packaging", "value": "Yes"},
            {"attribute": "skin_type", "value": "Dry"},
        ],
    }
    assert row["weight"] == {"value": "122", "unit": ""}
    assert row["dimensions"] == {"height": "164", "width": "59", "depth": "37", "unit": ""}
    assert row["variant_attributes"] == {
        "shade": ["Blue And White", "Light"],
        "flavour": ["Berry"],
        "fragrance": ["Rose"],
        "other": [],
    }
    assert row["nutritional_information"] == {
        "serving_size": {"value": "25", "unit": "g"},
        "per_100g": {"energy_kj": 242},
        "per_serving": {},
    }
    assert "8.305" not in str(row)
    assert "Kilogram" not in str(row)


def test_name_fallback_blocking_and_empty_fields():
    record = {
        "record_id": "000124",
        "Product Name": "Example Cream 4,8g",
        "Specifications": _table(("Weight", "[MASKED]"), ("Height", "50")),
        "do_not_predict_fields": '["variant_attributes","product_specifications","cleaning_and_care"]',
    }
    row = rules_row(record)
    assert row["product_specifications"] == EMPTY["product_specifications"]
    assert row["variant_attributes"] == EMPTY["variant_attributes"]
    assert row["dimensions"] == {"height": "50", "width": "", "depth": "", "unit": ""}
    assert row["weight"] == EMPTY["weight"]
    assert row["long_description"] == ""
    record["do_not_predict_fields"] = "[]"
    assert rules_row(record)["product_specifications"]["pack_size"] == {"value": "4.8", "unit": "g"}


def test_empty_record_and_missing_words():
    row = rules_row(
        {
            "record_id": "",
            "Product Name": "nan",
            "Short Description": "N/A",
            "Product Description": "none",
            "Specifications": "<p>unknown</p>",
            "Nutritional Information": "{}",
            "do_not_predict_fields": "[]",
        }
    )
    assert row == {"article_id": "", **EMPTY}
    assert rules_row({"record_id": "5"}) == {"article_id": "5", **EMPTY}


def test_storage_excludes_trailing_bullets():
    row = rules_row(
        {
            "record_id": "9",
            "Product Name": "Example Balm 4,8g",
            "Product Description": "A balm.\n\nStorage: store in a cool, dry place.\n\n\n• Dermatologically approved.",
            "do_not_predict_fields": "[]",
        }
    )
    assert row["storage_instructions"] == ["store in a cool, dry place."]


def test_serving_switch_without_nutrients_and_spec_precedence():
    record = {"record_id": "9", "Product Name": "Plain Food", "Nutritional Information":
              '{"serving_size":"117gram (g"}', "do_not_predict_fields": "[]"}
    assert rules_row(record)["nutritional_information"]["serving_size"]["value"] == ""
    selected = frozenset({"serving_size_json"})
    assert rules_row(record, selected)["nutritional_information"]["serving_size"] == {
        "value": "117", "unit": "gram (g)"}
    record["Specifications"] = _table(("Serving Size", "25 g"))
    assert rules_row(record, selected)["nutritional_information"]["serving_size"] == {
        "value": "25", "unit": "g"}


def test_fallback_header_switch_removes_headers_and_footnotes():
    record = {"record_id": "9", "Product Name": "Acme Cream", "Product Description":
              "A cream.\nKey Features: **Soft** skin and *81% moisture.\nSpecifications: 100 ml",
              "do_not_predict_fields": "[]"}
    assert "Key Features:" in rules_row(record)["long_description"]
    assert rules_row(record, frozenset({"fallback_headers"}))["long_description"] == \
        "A cream. Soft skin and 81% moisture."


def test_weight_name_switch_exactly_one_mass_and_spec_wins():
    record = {"record_id": "9", "Product Name": "Acme Powder 4,8g", "do_not_predict_fields": "[]"}
    selected = frozenset({"weight_from_name"})
    assert rules_row(record)["weight"] == EMPTY["weight"]
    assert rules_row(record, selected)["weight"] == {"value": "4.8", "unit": "g"}
    record["Product Name"] = "Acme Powder 5mg"
    assert rules_row(record, selected)["weight"] == EMPTY["weight"]
    record["Product Name"] = "Acme Powder 4g and 6kg"
    assert rules_row(record, selected)["weight"] == EMPTY["weight"]
    record["Product Name"] = "Acme Powder 4g"
    record["Specifications"] = _table(("Weight", "19"))
    assert rules_row(record, selected)["weight"] == {"value": "19", "unit": ""}
    record["Specifications"] = ""
    record["do_not_predict_fields"] = '["weight"]'
    assert rules_row(record, selected)["weight"] == EMPTY["weight"]


def test_fallback_header_switch_ends_bullet_items_with_a_full_stop():
    record = {"record_id": "9", "Product Name": "Acme Spray", "Product Description":
              "Feel the vibe.\n\nKey Features:\n• Long lasting\n• Vegan formula!\n\nUsage Instructions:\nSpray on wrists",
              "do_not_predict_fields": "[]"}
    assert rules_row(record, frozenset({"fallback_headers"}))["long_description"] == \
        "Feel the vibe. Long lasting. Vegan formula! Spray on wrists."
