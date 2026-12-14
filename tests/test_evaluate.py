"""Tests for the local evaluator. Values are made up; expected numbers are computed by hand."""

import json

from dischem.evaluate import atoms, evaluate


def ref_row(**cells):
    base = {
        "online_name": "",
        "short_description": "",
        "long_description": "",
        "ingredient_information": "",
        "storage_instructions": "",
        "variant_attributes": "",
        "product_specifications": "",
        "weight": "",
        "dimensions": "",
        "nutritional_information": "",
    }
    return base | cells


def test_atoms_flattens_and_normalises():
    cell = json.dumps({"height": "108", "width": "69", "depth": "", "unit": ""})
    assert atoms("dimensions", cell) == [("dimensions.height", "108"), ("dimensions.width", "69")]
    assert atoms("weight", "") == []
    assert atoms("ingredient_information", json.dumps(["Shea Butter", "4,8 g"])) == [
        ("ingredient_information", "sheabutter"),
        ("ingredient_information", "4.8g"),
    ]


def test_other_entry_is_one_atom():
    cell = json.dumps(
        {
            "pack_size": {"value": "4", "unit": "pack"},
            "application_area": [],
            "packaging_type": "",
            "packaging_material": [],
            "other": [{"attribute": "certification", "value": "Halaal"}],
        }
    )
    assert ("product_specifications.other.certification", "halaal") in atoms("product_specifications", cell)
    assert len(atoms("product_specifications", cell)) == 3  # pack value, pack unit, one other entry


def test_pooled_f1_matches_hand_count():
    references = {
        "1": ref_row(dimensions=json.dumps({"height": "108", "width": "69", "depth": "18", "unit": ""})),
        "2": ref_row(dimensions=json.dumps({"height": "10", "width": "", "depth": "", "unit": "cm"})),
    }
    predictions = {
        "1": {"dimensions": json.dumps({"height": "108", "width": "70", "depth": "", "unit": ""})},
        "2": {"dimensions": ""},
    }
    result = evaluate(predictions, references)["dimensions"]
    # record 1: height TP, width FP + FN, depth FN; record 2: height FN, unit FN
    assert (result["tp"], result["fp"], result["fn"]) == (1, 1, 4)
    assert result["f1"] == round(2 / (2 + 1 + 4), 4)


def test_reference_value_matched_once():
    references = {"1": ref_row(ingredient_information=json.dumps(["water"]))}
    predictions = {"1": {"ingredient_information": json.dumps(["water", "water"])}}
    result = evaluate(predictions, references)["ingredient_information"]
    assert (result["tp"], result["fp"], result["fn"]) == (1, 1, 0)


def test_field_without_reference_is_not_evaluated():
    references = {"1": ref_row(online_name="Example Balm 4.8g")}
    result = evaluate({"1": {"online_name": "Example Balm 4.8g"}}, references)
    assert result["online_name"]["token_f1"] == 1.0
    assert result["short_description"]["records"] == 0
    assert result["weight"]["f1"] is None
    assert result["mean"] == 1.0


def test_structured_value_on_a_product_with_empty_reference_is_not_counted():
    # evaluation.md: "A field without reference information for a product is not evaluated for that
    # product." So a predicted weight on a product whose reference weight is empty costs nothing.
    references = {
        "1": ref_row(weight=json.dumps({"value": "250", "unit": "g"})),
        "2": ref_row(weight=""),
        "3": ref_row(weight=json.dumps({"value": "", "unit": ""})),
    }
    predictions = {
        "1": {"weight": json.dumps({"value": "250", "unit": "g"})},
        "2": {"weight": json.dumps({"value": "411", "unit": "g"})},
        "3": {"weight": json.dumps({"value": "5", "unit": "kg"})},
    }
    result = evaluate(predictions, references)["weight"]
    assert (result["tp"], result["fp"], result["fn"]) == (2, 0, 0)
    assert result["f1"] == 1.0


def test_text_token_f1_partial():
    references = {"1": ref_row(short_description="a soft cot comforter")}
    result = evaluate({"1": {"short_description": "a soft comforter for cots"}}, references)
    # tokens pred {a, soft, comforter, for, cots}, ref {a, soft, cot, comforter}: 3 common
    expected = 2 * (3 / 5) * (3 / 4) / ((3 / 5) + (3 / 4))
    assert result["short_description"]["token_f1"] == round(expected, 4)
