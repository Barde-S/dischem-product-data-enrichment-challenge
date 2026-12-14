from dischem.schema import COLUMNS, EMPTY, blocked_fields


def test_columns_and_empty_shapes():
    assert COLUMNS == (
        "article_id",
        "online_name",
        "short_description",
        "long_description",
        "ingredient_information",
        "storage_instructions",
        "variant_attributes",
        "product_specifications",
        "weight",
        "dimensions",
        "nutritional_information",
    )
    assert len(EMPTY) == 10
    assert EMPTY["variant_attributes"] == {"shade": [], "flavour": [], "fragrance": [], "other": []}
    assert EMPTY["product_specifications"] == {
        "pack_size": {"value": "", "unit": ""},
        "application_area": [],
        "packaging_type": "",
        "packaging_material": [],
        "other": [],
    }
    assert EMPTY["nutritional_information"] == {
        "serving_size": {"value": "", "unit": ""},
        "per_100g": {},
        "per_serving": {},
    }


def test_blocked_fields_ignores_groups():
    assert blocked_fields('["cleaning_and_care","ingredient_information","medicine_supplement_fields"]') == {
        "ingredient_information"
    }
    assert blocked_fields("") == set()


def test_unreadable_block_list_fails_closed(capsys):
    from dischem.schema import STRUCTURED, blocked_fields

    assert blocked_fields('["ingredient_information"') == set(STRUCTURED)
    assert blocked_fields('"weight"') == set(STRUCTURED)
    assert "WARNING" in capsys.readouterr().err
    assert "online_name" not in STRUCTURED and len(STRUCTURED) == 7
