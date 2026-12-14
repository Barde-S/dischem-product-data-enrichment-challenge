"""Round G4: call D (variant names copied from the product name) and the variant_name_only post rule.

Every fixture is synthetic (charter rule 3.8)."""

import json
from collections import Counter

from dischem.evidence import accept_name_variants, name_variant_reason
from dischem.llm import FakeGenerator
from dischem.post import apply_post
from dischem.prompts import prompt_variants, variant_examples
from dischem.schema import EMPTY
from dischem.text_stage import VARIANT_CALL_TOKENS, text_rows

_DESCRIPTION = ("Acme Lip Balm keeps lips soft all day. It has a sweet vanilla scent and a light finish "
                "that suits everyday use.")


def _record(record_id="r1", name="Acme Lip Balm Cherry Red 4g", blocked="[]", description=_DESCRIPTION,
            specifications=""):
    return {
        "record_id": record_id,
        "Product Name": name,
        "T_BRAND": "Acme",
        "category_group": "BEAUTY",
        "T_DEPARTMENT": "LIPS",
        "T_CATEGORY": "Lip Balms",
        "T_BMC": "",
        "T_ARTICLE_CATEGORY": "",
        "Short Description": description,
        "Product Description": description,
        "Specifications": specifications,
        "do_not_predict_fields": blocked,
    }


def _template(record_id, name, variants):
    source = _record(record_id, name)
    return (source, {"short_description": "", "long_description": "",
                     "variant_attributes": json.dumps(variants)})


def test_name_variant_reason_accepts_only_name_words_that_are_not_brand_size_or_category():
    source = _record()
    assert name_variant_reason("Cherry Red", source) == ""
    assert name_variant_reason("cherry red", source) == ""  # the name check ignores case
    assert name_variant_reason("Vanilla", source) == "not_in_name"  # in the description, not the name
    assert name_variant_reason("Red Cherry", source) == "not_in_name"  # the words must keep their order
    assert name_variant_reason("Acme Lip", source) == "brand"
    assert name_variant_reason("4g", source) == "quantity"
    assert name_variant_reason("Lip Balm", source) == "category"  # "Lip Balms" in T_CATEGORY
    assert name_variant_reason("Balm Cherry Red 4g Acme", source) == "long"
    assert name_variant_reason("", source) == "empty"
    assert name_variant_reason(None, source) == "empty"
    assert name_variant_reason(["Cherry"], source) == "empty"
    whole = _record(name="Cherry Red")
    whole["T_BRAND"] = ""
    assert name_variant_reason("Cherry Red", whole) == "whole_name"
    # Whole words only: "Cherry" is not inside "Cherryade".
    assert name_variant_reason("Cherry", _record(name="Acme Cherryade 330ml")) == "not_in_name"
    for size_name, size in (("Acme Vitamin C Orange 30's", "30's"), ("Acme Wash Mint 2 x 100ml", "100ml"),
                            ("Acme Plasters Clear 20 Pack", "20 Pack"), ("Acme Tissues Aloe 110", "110")):
        assert name_variant_reason(size, _record(name=size_name)) == "quantity", size


def test_accept_name_variants_caps_slots_drops_repeats_and_counts_reasons():
    source = _record(name="Acme Lip Balm Cherry Red Matte Gloss Shine 4g")
    parsed = {"shade": ["Cherry Red", "Matte", "Gloss"], "flavour": "Cherry Red", "fragrance": [""],
              "other": ["Shine", "Vanilla", 7]}
    accepted, outcome = accept_name_variants(parsed, source)
    assert accepted == {"shade": ["Cherry Red", "Matte"], "flavour": [], "fragrance": [], "other": ["Shine"]}
    assert outcome == Counter({"accepted_shade": 2, "accepted_other": 1, "refused_slot_full": 1,
                               "refused_duplicate": 1, "refused_not_in_name": 1, "refused_empty": 1})
    empty, outcome = accept_name_variants(None, source)
    assert empty == {"shade": [], "flavour": [], "fragrance": [], "other": []} and outcome == {"parse": 1}
    _, outcome = accept_name_variants({"shade": [], "flavour": [], "fragrance": [], "other": []}, source)
    assert outcome == Counter()


def test_variant_examples_use_name_supported_templates_and_never_the_record_itself():
    positive = _template("t2", "Acme Lip Balm Cherry Red 4g", {"shade": ["Cherry Red"], "flavour": [],
                                                                "fragrance": [], "other": []})
    described = _template("t1", "Acme Lip Balm 4g", {"shade": [], "flavour": ["Vanilla"],
                                                     "fragrance": [], "other": []})
    negative = _template("t3", "Acme Lip Balm 4g", {"shade": [], "flavour": [], "fragrance": [], "other": []})
    second_negative = _template("t4", "Acme Lip Oil 4g", {})
    blocked = _template("t0", "Acme Lip Balm Rose 4g", {"shade": ["Rose"]})
    blocked[0]["do_not_predict_fields"] = '["variant_attributes"]'
    templates = [second_negative, negative, positive, described, blocked]
    chosen = variant_examples(templates)
    assert [source["record_id"] for source, _ in chosen] == ["t2", "t3"]
    assert chosen[0][1]["shade"] == ["Cherry Red"]
    assert [source["record_id"] for source, _ in variant_examples(templates, own_id="t2")] == ["t3"]


def test_variant_prompt_holds_name_brand_and_category_but_no_description():
    example = variant_examples([_template("t2", "Acme Lip Balm Cherry Red 4g",
                                          {"shade": ["Cherry Red"], "flavour": [], "fragrance": [],
                                           "other": []})])
    system, user = prompt_variants(_record(name="Acme Lip Balm Peach 4g"), example)
    assert "vanilla" not in user["content"].lower() and "vanilla" not in system["content"].lower()
    head, tail = user["content"].split("\n\nProduct:\n")
    assert head.startswith("Example input:\nName: Acme Lip Balm Cherry Red 4g")
    # K22 time fix: an example shows only the slots with a value; an example with no variant shows {}.
    assert head.endswith('Example output:\n{"shade": ["Cherry Red"]}')
    assert tail.startswith("Name: Acme Lip Balm Peach 4g\nBrand: Acme\nCategory: LIPS > Lip Balms\n")
    assert tail.endswith("\nReturn only the JSON object.")
    negative = variant_examples([_template("t3", "Acme Lip Balm 4g", {})], positives=0)
    _, with_negative = prompt_variants(_record(), negative)
    assert "Example output:\n{}\n\nProduct:" in with_negative["content"]
    assert "each one as its own value" in system["content"]
    _, alone = prompt_variants(_record(), [])
    assert alone["content"].startswith("Product:\nName: ")


def _answer(call_d_reply, calls):
    def answer(prompt, cap):
        calls.append((cap, prompt))
        if cap == 256:
            # Call A: the "kept" record gets a name shade, so call D must skip it.
            text = prompt[-1]["content"]
            if "Rose Pink" in text:
                return json.dumps({"variant_shade": ["Rose Pink"]})
            return "{}"
        if cap == VARIANT_CALL_TOKENS:
            return call_d_reply
        return "{}"
    return answer


def test_call_d_fills_only_empty_unblocked_records_and_keeps_calls_a_and_b():
    empty = _record("empty")
    kept = _record("kept", name="Acme Lip Balm Rose Pink 4g")
    blocked = _record("blocked", blocked='["variant_attributes"]')
    reply = json.dumps({"shade": ["Cherry Red"], "flavour": ["Vanilla"], "fragrance": [], "other": []})
    off_calls, on_calls = [], []
    switches = frozenset({"save_replies"})
    off, _ = text_rows([empty, kept, blocked], [], FakeGenerator(_answer(reply, off_calls)), switches=switches)
    on, stats = text_rows([empty, kept, blocked], [], FakeGenerator(_answer(reply, on_calls)),
                          switches=switches | {"variant_name_call"})
    assert [call for call in off_calls] == [call for call in on_calls if call[0] != VARIANT_CALL_TOKENS]
    call_d = [prompt for cap, prompt in on_calls if cap == VARIANT_CALL_TOKENS]
    assert len(call_d) == 1 and "Name: Acme Lip Balm Cherry Red 4g" in call_d[0][-1]["content"]
    assert off[1]["variant_attributes"]["shade"] == ["Rose Pink"] == on[1]["variant_attributes"]["shade"]
    assert on[0]["variant_attributes"] == {"shade": ["Cherry Red"], "flavour": [], "fragrance": [], "other": []}
    assert off[0]["variant_attributes"] == EMPTY["variant_attributes"]
    assert on[2]["variant_attributes"] == EMPTY["variant_attributes"]
    for before, after in zip(off, on):
        assert {field for field in before if before[field] != after[field]} <= {"variant_attributes"}
    assert stats["variant_name_call"] == {"gated": 1, "accepted_shade": 1, "refused_not_in_name": 1,
                                          "records_filled": 1}
    assert stats["call_d"] == 1
    assert [line["call"] for line in stats["_replies"]].count("D") == 1


def test_call_d_accepts_a_compact_reply_and_an_empty_object():
    calls = []
    rows, stats = text_rows([_record(), _record("r2", name="Acme Lip Balm 4g")], [],
                            FakeGenerator(lambda prompt, cap: _answer('{"shade": ["Cherry Red"]}', calls)(prompt, cap)
                                          if "Cherry" in prompt[-1]["content"] else "{}"),
                            switches=frozenset({"variant_name_call"}))
    assert rows[0]["variant_attributes"]["shade"] == ["Cherry Red"]
    assert rows[1]["variant_attributes"] == EMPTY["variant_attributes"]
    assert stats["variant_name_call"] == {"gated": 2, "accepted_shade": 1, "records_filled": 1}


def test_call_d_leaves_the_record_empty_when_no_value_passes():
    calls = []
    rows, stats = text_rows([_record()], [], FakeGenerator(_answer("not json", calls)),
                            switches=frozenset({"variant_name_call"}))
    assert rows[0]["variant_attributes"] == EMPTY["variant_attributes"]
    assert stats["variant_name_call"] == {"gated": 1, "parse": 1}
    calls = []
    text_rows([], [], FakeGenerator(_answer("{}", calls)), switches=frozenset({"variant_name_call"}))
    assert all(cap != VARIANT_CALL_TOKENS for cap, _ in calls)


def _post_row(variants):
    row = json.loads(json.dumps(EMPTY))
    row["variant_attributes"].update(variants)
    return row


def test_variant_name_only_keeps_name_and_specification_values_and_drops_description_values():
    source = _record(specifications="<table><tr><td>Colour</td><td>Deep Plum</td></tr></table>")
    row = _post_row({"shade": ["Cherry Red", "Deep Plum"], "fragrance": ["Vanilla"]})
    stats: Counter = Counter()
    out = apply_post(row, source, "", frozenset({"variant_name_only"}), {}, stats)
    assert out["variant_attributes"] == {"shade": ["Cherry Red", "Deep Plum"], "flavour": [], "fragrance": [],
                                         "other": []}
    assert stats == Counter({"variant_name_only_dropped": 1, "variant_name_only_dropped_fragrance": 1})
    blocked = _record(blocked='["variant_attributes"]')
    row = _post_row({"fragrance": ["Vanilla"]})
    out = apply_post(row, blocked, "", frozenset({"variant_name_only"}), {}, Counter())
    assert out["variant_attributes"]["fragrance"] == ["Vanilla"]
    row = _post_row({"fragrance": ["Vanilla"]})
    assert apply_post(row, source, "", frozenset(), {}, Counter())["variant_attributes"]["fragrance"] == ["Vanilla"]


def test_wrong_name_accepts_are_refused():
    # Finding 2: a word of a multi-word brand, a product-type span, an inch size; finding 4: commas.
    labs = _record(name="Acme Labs Lip Balm Cherry 4g")
    labs["T_BRAND"] = "Acme Labs"
    assert name_variant_reason("Acme", labs) == "brand"
    assert name_variant_reason("Labs Lip", labs) == "brand"
    assert name_variant_reason("Cherry", labs) == ""
    assert name_variant_reason("55 inch", _record(name="Acme TV Black 55 inch")) == "quantity"
    assert name_variant_reason('55"', _record(name='Acme TV Black 55"')) == "quantity"
    many = _record(name="Acme Lip Balm Cherry Red Matte Gloss Shine 4g")
    assert name_variant_reason("Cherry,Red,Matte,Gloss,Shine", many) == "long"
    # The value must be the name's own text: other punctuation is refused, case is not.
    assert name_variant_reason("Cherry,Red", many) == "not_in_name"
    assert name_variant_reason("Cherry-Red", many) == "not_in_name"
    assert name_variant_reason("CHERRY  red", many) == ""


def test_variant_name_only_drops_name_sizes_brand_and_product_type_but_keeps_spec_values():
    source = _record(specifications="<table><tr><td>Skin Type</td><td>Oily</td></tr></table>")
    row = _post_row({"shade": ["Cherry Red"], "fragrance": ["Oily"], "other": ["4g", "Acme", "Lip Balm"]})
    stats: Counter = Counter()
    out = apply_post(row, source, "", frozenset({"variant_name_only"}), {}, stats)
    assert out["variant_attributes"] == {"shade": ["Cherry Red"], "flavour": [], "fragrance": ["Oily"],
                                         "other": []}
    assert stats["variant_name_only_dropped_other"] == 3


def test_accept_name_variants_cap3_keeps_a_third_listed_value():
    # A name that lists three flavours (the template 203412003 shape, synthetic words here).
    source = _record(name="Acme Puree Pear Mango Plum 4g")
    parsed = {"flavour": ["Pear", "Mango", "Plum"]}
    two, outcome = accept_name_variants(parsed, source)
    assert two["flavour"] == ["Pear", "Mango"] and outcome["refused_slot_full"] == 1
    three, outcome = accept_name_variants(parsed, source, per_slot=3)
    assert three["flavour"] == ["Pear", "Mango", "Plum"] and outcome["refused_slot_full"] == 0


def test_u12_switches_change_only_kept_values_not_prompts():
    shade_and_other = _record("r1", name="Acme Lip Balm Cherry Red Matte Gloss Shine 4g")
    other_only = _record("r2", name="Acme Lip Balm Shine 4g")
    reply = {"r1": json.dumps({"shade": ["Cherry Red", "Matte", "Gloss"], "other": ["Shine"]}),
             "r2": json.dumps({"other": ["Shine"]})}

    def run(extra):
        calls = []

        def answer(prompt, cap):
            calls.append((cap, prompt))
            if cap == VARIANT_CALL_TOKENS:
                return reply["r1"] if "Cherry" in prompt[-1]["content"] else reply["r2"]
            return "{}"
        rows, stats = text_rows([shade_and_other, other_only], [], FakeGenerator(answer),
                                switches=frozenset({"variant_name_call"}) | extra)
        return rows, stats, calls

    base, base_stats, base_calls = run(frozenset())
    no_other, no_other_stats, no_other_calls = run(frozenset({"variant_name_no_other"}))
    cap3, cap3_stats, cap3_calls = run(frozenset({"variant_name_cap3"}))
    assert base_calls == no_other_calls == cap3_calls  # same prompts and caps, so the same replies
    assert base[0]["variant_attributes"] == {"shade": ["Cherry Red", "Matte"], "flavour": [], "fragrance": [],
                                             "other": ["Shine"]}
    assert base[1]["variant_attributes"]["other"] == ["Shine"]
    # no_other: shade stays, `other` goes, and a record with only `other` values stays empty.
    assert no_other[0]["variant_attributes"] == {"shade": ["Cherry Red", "Matte"], "flavour": [],
                                                 "fragrance": [], "other": []}
    assert no_other[1]["variant_attributes"] == EMPTY["variant_attributes"]
    assert no_other_stats["variant_name_call"]["dropped_other"] == 2
    assert no_other_stats["variant_name_call"]["records_filled"] == 1
    assert base_stats["variant_name_call"]["records_filled"] == 2
    # cap3: the third shade is kept; nothing else changes.
    assert cap3[0]["variant_attributes"]["shade"] == ["Cherry Red", "Matte", "Gloss"]
    assert cap3[1]["variant_attributes"] == base[1]["variant_attributes"]
    assert "refused_slot_full" in base_stats["variant_name_call"]
    assert "refused_slot_full" not in cap3_stats["variant_name_call"]


def test_cap3_refuses_a_fourth_value_and_moves_a_shared_value_into_its_listed_slot():
    # The fourth value is refused, and the shared dedupe moves "Plum" out of `other`.
    source = _record(name="Acme Puree Pear Mango Plum Fig 4g")
    four = {"flavour": ["Pear", "Mango", "Plum", "Fig"]}
    accepted, outcome = accept_name_variants(four, source, per_slot=3)
    assert accepted["flavour"] == ["Pear", "Mango", "Plum"] and outcome["refused_slot_full"] == 1
    shared = {"flavour": ["Pear", "Mango", "Plum"], "other": ["Plum"]}
    two, _ = accept_name_variants(shared, source)
    three, outcome = accept_name_variants(shared, source, per_slot=3)
    assert two["flavour"] == ["Pear", "Mango"] and two["other"] == ["Plum"]
    assert three["flavour"] == ["Pear", "Mango", "Plum"] and three["other"] == []
    assert outcome["refused_duplicate"] == 1


def test_cap3_and_no_other_together_keep_the_third_value_and_drop_other():
    record = _record(name="Acme Puree Pear Mango Plum Chunky 4g")

    def answer(prompt, cap):
        if cap == VARIANT_CALL_TOKENS:
            return json.dumps({"flavour": ["Pear", "Mango", "Plum"], "other": ["Chunky"]})
        return "{}"
    rows, stats = text_rows([record], [], FakeGenerator(answer),
                            switches=frozenset({"variant_name_call", "variant_name_cap3", "variant_name_no_other"}))
    assert rows[0]["variant_attributes"] == {"shade": [], "flavour": ["Pear", "Mango", "Plum"], "fragrance": [],
                                             "other": []}
    assert stats["variant_name_call"]["dropped_other"] == 1


def test_k25_brand_hygiene_refuses_short_spaced_and_embedded_brands():
    # K25 found 1 Test value equal to the brand: brands of short words passed the 3-letter brand check.
    shop = _record(name="M&S Sweet Chilli Crisps 150g")
    shop["T_BRAND"] = "M&S"
    shop["T_CATEGORY"] = "Crisps"
    assert name_variant_reason("M&S", shop) == "brand"  # only brand words, each under 3 letters
    assert name_variant_reason("M&S Sweet", shop) == "brand"  # holds the whole brand
    assert name_variant_reason("M", shop) == "brand"  # a part of a short brand
    assert name_variant_reason("Sweet Chilli", shop) == ""
    short = _record(name="GU Energy Gel Salted Caramel")
    short["T_BRAND"] = "GU"
    assert name_variant_reason("GU", short) == "brand"
    assert name_variant_reason("Salted Caramel", short) == ""
    spaced = _record(name="Baby Care Wipes Aloe Fresh")
    spaced["T_BRAND"] = "BabyCare"
    assert name_variant_reason("Baby Care", spaced) == "brand"  # the brand with other spacing
    assert name_variant_reason("Aloe Fresh", spaced) == ""
    # A word that only contains the brand's letters is not a brand value.
    redken = _record(name="Redken Shades Eq Red Gloss")
    redken["T_BRAND"] = "Redken"
    assert name_variant_reason("Red", redken) == ""
