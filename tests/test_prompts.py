import hashlib
import json

from dischem.baseline import rules_row
from dischem.prompts import (
    empty_slots,
    filter_example,
    prompt_structured,
    prompt_text,
    record_text,
    select_examples,
)


def record(record_id="1", category="SOAP", department="CARE"):
    return {
        "record_id": record_id,
        "Product Name": "Éclat Soap 100ml",
        "T_BRAND": "Éclat",
        "category_group": category,
        "T_DEPARTMENT": department,
        "T_CATEGORY": "Soap",
        "Short Description": "A soap with almond oil.",
        "Product Description": "Storage: Keep cool.",
        "Specifications": "<table><tr><td>Packaging Type</td><td>Box</td></tr><tr><td>Weight</td><td>[MASKED]</td></tr></table>",
        "VOLUME": "8.305",
        "T_VOLUME_UNIT": "Cubic decimeter",
        "T_WEIGHT_UNIT": "Kilogram",
        "do_not_predict_fields": '["ingredient_information", "weight"]',
    }


def test_record_text_excludes_shipping_and_masked_cells():
    source = record_text(record())
    assert "Éclat Soap 100ml" in source and "Specification Packaging Type: Box" in source
    assert "VOLUME" not in source and "8.305" not in source
    assert "Kilogram" not in source and "[MASKED]" not in source


def test_select_examples_score_and_tie_break_and_leave_one_out():
    pairs = [
        (record("2", "SOAP", "CARE"), {}),
        (record("1", "SOAP", "CARE"), {}),
        (record("3", "OTHER", "CARE"), {}),
    ]
    assert [p[0]["record_id"] for p in select_examples(record("0"), pairs)] == ["1", "2"]
    assert [p[0]["record_id"] for p in select_examples(record("1"), pairs)] == ["2", "3"]


def test_filter_example_removes_unsupported_reference_values():
    source = record()
    output = {
        "short_description": "An edited summary.",
        "long_description": "An edited full description.",
        "ingredient_information": json.dumps(["almond oil", "vitamin C"]),
        "variant_attributes": json.dumps({"shade": ["Green"], "flavour": [], "fragrance": [], "other": []}),
        "product_specifications": json.dumps(
            {
                "pack_size": {"value": "100", "unit": "ml"},
                "packaging_type": "Box",
                "application_area": [],
                "packaging_material": [],
                "other": [],
            }
        ),
    }
    filtered = filter_example(source, output)
    assert filtered["ingredient_information"] == ["almond oil"]
    assert filtered["variant_shade"] == []
    assert filtered["pack_size"] == {"value": "100", "unit": "ml"}
    assert filtered["short_description"] == "An edited summary."


def test_structured_prompt_omits_blocked_and_filled_slots():
    source = record()
    prompt = prompt_structured(source, [], rules_row(source))
    user = prompt[1]["content"]
    assert "ingredient_information" not in user
    assert '"packaging_type"' not in user
    assert "weight" not in user.lower()
    assert "T_WEIGHT_UNIT" not in user and "VOLUME" not in user
    assert '"variant_flavour"' in user


def test_empty_pack_prompts_keep_the_previous_bytes():
    source = record()
    structured = prompt_structured(source, [], rules_row(source))
    assert structured == prompt_structured(source, [], rules_row(source), pack_text="")
    assert structured[0]["content"].startswith("Use only facts stated in this exact record. If absent")
    assert "Pack text" not in str(structured)
    text = prompt_text(source, [], {})
    assert text == prompt_text(source, [], {}, pack_text="")
    assert text[0]["content"].startswith(
        "Write neutral original product copy in UK English from the supplied record and verified facts only. "
    )
    assert "Pack text" not in str(text)
    assert "Pack text (transcribed" in str(prompt_structured(source, [], rules_row(source), "Printed claim"))
    # Hashes of the full prompt objects from HEAD before T11, using this same fixture and
    # json.dumps(..., ensure_ascii=False, separators=(",", ":")). This catches any byte change.
    digest = lambda prompt: hashlib.sha256(
        json.dumps(prompt, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    assert digest(structured) == "2bc3948109d28dc611b01504f8e090bc182c31e97719c7106583b254558e2791"
    assert digest(text) == "43a768bdd29aa00000c3f85f9a24be821f642a78d3071d3d8918eecbe6dc4d42"


def test_structured_switch_slots_and_system_rules():
    source = record()
    source["do_not_predict_fields"] = '["ingredient_information"]'
    source["Specifications"] = "<table><tr><td>Recyclable Packaging</td><td>Yes</td></tr></table>"
    base = rules_row(source)
    assert "other" not in empty_slots(base, set())
    selected = frozenset({"other_append", "variant_evidence", "labelled_measures"})
    prompt = prompt_structured(source, [], base, switches=selected)
    assert '"other": []' in prompt[1]["content"]
    assert '"weight": {"value": "", "unit": ""}' in prompt[1]["content"]
    assert '"dimensions": {"height": "", "width": "", "depth": "", "unit": ""}' in prompt[1]["content"]
    assert "fabric_composition" in prompt[0]["content"]
    assert "fruity notes" in prompt[0]["content"]
    assert "fabric_composition" not in prompt_structured(source, [], base)[0]["content"]
    source["do_not_predict_fields"] = '["weight","dimensions"]'
    assert "weight" not in empty_slots(base, {"weight", "dimensions"}, selected)


def test_long_gate_prompt_only_asks_for_long_when_short_is_supplied():
    source = record()
    selected = frozenset({"long_gate"})
    text = prompt_text(source, [], {}, switches=selected)
    assert 'Return {"long_description":"..."}.' in text[1]["content"]
    assert "short_description" not in text[0]["content"]
    assert "Do not repeat" not in text[0]["content"]
    assert "Long: 180 to 760" in prompt_text(source, [], {}, switches=selected, long_floor=180)[0]["content"]
    source["Short Description"] = ""
    assert "short_description" in prompt_text(source, [], {}, switches=selected)[0]["content"]
    source["Short Description"] = "A cream."
    assert "short_description" in prompt_text(source, [], {}, pack_path=True, switches=selected)[0]["content"]


def test_long_gate_prompt_follows_the_callers_short_test():
    # A record whose input has a short description but whose rules row keeps none (for example a
    # blocked field) must get the two-text prompt, as the check in text_stage expects.
    source = record()
    selected = frozenset({"long_gate"})
    assert "short_description" in prompt_text(source, [], {}, switches=selected, keeps_short=False)[0]["content"]
    assert "short_description" not in prompt_text(source, [], {}, switches=selected, keeps_short=True)[0]["content"]
