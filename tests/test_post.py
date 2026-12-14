"""Upload 7 rules after the model calls: more weights and variant names from the name."""

import json
import re
from collections import Counter
from copy import deepcopy

from dischem.extract import template_text
from dischem.llm import FakeGenerator
from dischem.post import (
    _article,
    apply_post,
    build_variant_vocabulary,
    clean_short_description,
    count_pack_size_from_name,
    ingredients_from_text,
    name_variants,
    remove_short_footnote_marks,
    storage_sentences,
    weight_from_description,
    weight_from_pack_size,
    weight_from_pack_text,
)
from dischem.schema import EMPTY
from dischem.text_stage import text_rows


def table(*rows):
    return "<table>" + "".join(f"<tr><td>{a}</td><td>{v}</td></tr>" for a, v in rows) + "</table>"


def rec(name="Acme Bar", specs="", blocked="[]", record_id="r1", description=""):
    return {"record_id": record_id, "Product Name": name, "Specifications": specs,
            "do_not_predict_fields": blocked, "Short Description": description,
            "Product Description": description, "T_CATEGORY": "Food", "T_BRAND": "Acme"}


def empty_row():
    row = {"article_id": "r1"}
    row.update(deepcopy(EMPTY))
    return row


# weight_from_pack_size

def test_pack_size_mass_forms():
    assert weight_from_pack_size({"value": "450", "unit": "gram (g)"}) == {"value": "450", "unit": "g"}
    assert weight_from_pack_size({"value": "1.5", "unit": "kilogram (kg)"}) == {"value": "1.5", "unit": "kg"}
    assert weight_from_pack_size({"value": "450", "unit": "g"}) == {"value": "450", "unit": "g"}
    assert weight_from_pack_size({"value": "2", "unit": "KG"}) == {"value": "2", "unit": "kg"}


def test_pack_size_that_is_not_a_mass_gives_nothing():
    for value, unit in (("200", "millilitre (ml)"), ("500", "milligram (mg)"), ("4", "Pack (pk)"), ("", ""),
                        ("0", "gram (g)"), ("about 450", "g"), ("1,000", "g"), ("1.000", "g"), ("450", "")):
        assert weight_from_pack_size({"value": value, "unit": unit}) is None, (value, unit)


def test_pack_size_cell_reaches_the_weight_through_the_rules_row():
    from dischem.baseline import rules_row

    row = rules_row(rec(specs=table(("Pack Size", "450 gram (g)"))))
    assert weight_from_pack_size(row["product_specifications"]["pack_size"]) == {"value": "450", "unit": "g"}


# weight_from_pack_text

def test_pack_text_single_mass():
    assert weight_from_pack_text(rec(), "NET WT. 411g") == {"value": "411", "unit": "g"}
    assert weight_from_pack_text(rec(), "450 g\nRich and creamy\n450g") == {"value": "450", "unit": "g"}
    assert weight_from_pack_text(rec(), "1kg\n1000g") == {"value": "1", "unit": "kg"}
    assert weight_from_pack_text(rec(), "Net 4,8g") == {"value": "4.8", "unit": "g"}
    assert weight_from_pack_text(rec(), "NET 1,000g") is None  # thousands mark or decimal comma


def test_pack_text_nutrient_amounts_and_bases_do_not_count():
    assert weight_from_pack_text(rec(), "20g PROTEIN\n60g") == {"value": "60", "unit": "g"}
    for text in ("0g sugar", "Protein: 20g", "15g of protein", "Energy per 100g", "6 x 50g", "50g x 6",
                 "Serving size 30g", "of which sugars 5g", "",
                 # Separators, per-unit and per-dose amounts
                 "Serving size = 30g", "PROTEIN - 20G", "Protein \u2013 20g", "6 PACKS 50G EACH", "PER BAR 45G",
                 "each 50g", "STARCH 30G", "5g per scoop", "30g scoop", "2g sachet"):
        assert weight_from_pack_text(rec(), text) is None, text


def test_pack_text_whole_product_words_still_count():
    assert weight_from_pack_text(rec(), "450g pack") == {"value": "450", "unit": "g"}
    assert weight_from_pack_text(rec(), "Value pack 450g") == {"value": "450", "unit": "g"}
    assert weight_from_pack_text(rec(), "45g bar") == {"value": "45", "unit": "g"}
    assert weight_from_pack_text(rec(), "500g = 20 servings") == {"value": "500", "unit": "g"}


def test_pack_text_needs_one_distinct_mass_and_no_mass_in_the_name():
    assert weight_from_pack_text(rec(), "250g\n500g") is None
    assert weight_from_pack_text(rec(name="Acme Bar 60g"), "60g") is None
    assert weight_from_pack_text(rec(name="Acme Vitamin C 500mg"), "100g") is None
    assert weight_from_pack_text(rec(name="Acme Juice 1l"), "1kg") == {"value": "1", "unit": "kg"}


# build_variant_vocabulary

def unlabelled(name, attribute, value, record_id):
    return {"record_id": record_id, "Product Name": name, "Specifications": table((attribute, value))}


def vocabulary_records():
    return [
        unlabelled("Yum Yoghurt Strawberry 1kg", "Flavour", "Strawberry", "u1"),
        unlabelled("Yum Drink Strawberry", "Flavour", "Strawberry", "u2"),
        unlabelled("Yum Original Mango", "Flavour", "Mango", "u3"),
        unlabelled("Yum Original Peach", "Flavour", "Peach", "u4"),
        unlabelled("Yum Original", "Flavour", "Original", "u5"),
        unlabelled("Yum Original Cola", "Flavour", "Original", "u6"),
        unlabelled("Glow Lipstick Nude", "Colour", "Nude", "u7"),
        unlabelled("Glow Gloss Nude", "Shade", "Nude", "u8"),
        unlabelled("Bloom Soap Rose", "Fragrance", "Rose", "u9"),
        unlabelled("Bloom Lotion Rose", "Fragrance", "Rose", "u10"),
        unlabelled("Tea Rose", "Flavour", "Rose", "u11"),
        unlabelled("Sweet Rose", "Flavour", "Rose", "u12"),
        unlabelled("Bloom Vanilla Soap", "Fragrance", "Vanilla", "u13"),
        unlabelled("Bloom Vanilla Wash", "Fragrance", "Vanilla", "u14"),
        unlabelled("Bloom Vanilla Mist", "Fragrance", "Vanilla", "u15"),
        unlabelled("Yum Vanilla Shake", "Flavour", "Vanilla", "u16"),
        unlabelled("Yum Vanilla Ice", "Flavour", "Vanilla", "u17"),
        unlabelled("Yum Mixed Berry Drink", "Flavour", "Mixed Berry", "u18"),
        unlabelled("Yum Mixed Berry Bar", "Flavour", "Mixed Berry", "u19"),
        unlabelled("Glow Shade 01 Lipstick", "Shade", "Shade 01", "u20"),
        unlabelled("Glow Shade 01 Gloss", "Shade", "Shade 01", "u21"),
        unlabelled("Yum Lemon Drink", "Flavour", "Lime", "u22"),
        unlabelled("Yum Lemon Bar", "Flavour", "Lime", "u23"),
    ]


def test_vocabulary_support_precision_slots_and_ties():
    vocabulary = build_variant_vocabulary(vocabulary_records())
    assert vocabulary[("strawberry",)] == "flavour"
    assert vocabulary[("nude",)] == "shade"  # Colour and Shade both map to the shade slot
    assert vocabulary[("mixed", "berry")] == "flavour"
    assert vocabulary[("vanilla",)] == "fragrance"  # 3 fragrance records against 2 flavour records
    assert ("original",) not in vocabulary  # in 2 names as the value, but 4 names with a flavour: 0.5
    assert ("mango",) not in vocabulary  # support 1
    assert ("rose",) not in vocabulary  # 2 against 2: a tie
    assert ("lime",) not in vocabulary and ("lemon",) not in vocabulary  # the value must be in the name
    assert not any(any(c.isdigit() for c in "".join(key)) for key in vocabulary)


def test_vocabulary_thresholds_are_parameters():
    assert ("mango",) in build_variant_vocabulary(vocabulary_records(), min_support=1)
    assert ("original",) in build_variant_vocabulary(vocabulary_records(), min_precision=0.5)


# name_variants

VOCABULARY = {("strawberry",): "flavour", ("mixed", "berry"): "flavour", ("berry",): "flavour",
              ("rose",): "fragrance", ("nude",): "shade", ("apple",): "flavour", ("peach",): "flavour",
              ("mango",): "flavour", ("lime",): "flavour"}


def test_name_variants_longest_match_whole_words_and_written_form():
    assert name_variants(rec(name="Yum MIXED BERRY & Strawberry Yoghurt"), VOCABULARY) == {
        "flavour": ["MIXED BERRY", "Strawberry"]}
    assert name_variants(rec(name="Acme Rosehip Oil"), VOCABULARY) == {}
    assert name_variants(rec(name="Bloom Rose-Scented Soap"), VOCABULARY) == {"fragrance": ["Rose"]}
    assert name_variants(rec(name="Glow Nude Lipstick 4g"), VOCABULARY) == {"shade": ["Nude"]}
    assert name_variants(rec(name=""), VOCABULARY) == {}


def test_name_variants_caps_each_slot():
    found = name_variants(rec(name="Yum Apple Peach Mango Lime Juice"), VOCABULARY)
    assert found == {"flavour": ["Apple", "Peach", "Mango"]}


# apply_post

ALL = frozenset({"weight_from_pack_size", "weight_from_pack_text", "variant_from_name"})


def row_with_pack_size(value, unit):
    row = empty_row()
    row["product_specifications"]["pack_size"] = {"value": value, "unit": unit}
    return row


def test_apply_post_fills_empty_cells_and_counts():
    stats = Counter()
    record = rec(name="Yum Strawberry Bar")
    row = apply_post(row_with_pack_size("45", "gram (g)"), record, "NET WT 50g", ALL, VOCABULARY, stats)
    assert row["weight"] == {"value": "45", "unit": "g"}  # the labelled cell wins over the pack text
    assert row["variant_attributes"]["flavour"] == ["Strawberry"]
    assert stats == Counter({"weight_from_pack_size": 1, "variant_from_name": 1, "variant_from_name_flavour": 1})
    stats = Counter()
    row = apply_post(empty_row(), rec(name="Yum Bar"), "NET WT 50g", ALL, VOCABULARY, stats)
    assert row["weight"] == {"value": "50", "unit": "g"}
    assert stats == Counter({"weight_from_pack_text": 1})


def test_apply_post_never_overwrites_and_respects_blocks_and_switches():
    record = rec(name="Yum Strawberry Bar")
    filled = row_with_pack_size("45", "gram (g)")
    filled["weight"] = {"value": "19", "unit": ""}
    filled["variant_attributes"]["flavour"] = ["Choc"]
    row = apply_post(deepcopy(filled), record, "", ALL, VOCABULARY, Counter())
    assert row["weight"] == {"value": "19", "unit": ""} and row["variant_attributes"]["flavour"] == ["Choc"]
    blocked = rec(name="Yum Strawberry Bar", blocked='["weight", "variant_attributes"]')
    sized = row_with_pack_size("45", "gram (g)")
    assert apply_post(deepcopy(sized), blocked, "50g", ALL, VOCABULARY, Counter()) == sized
    assert apply_post(deepcopy(sized), record, "50g", frozenset(), VOCABULARY, Counter()) == sized
    assert apply_post(empty_row(), record, "", frozenset({"variant_from_name"}), {}, Counter()) == empty_row()


def test_apply_post_writes_a_repeated_name_word_once():
    row = apply_post(empty_row(), rec(name="Bloom Rose Soap Rose"), "", ALL, VOCABULARY, Counter())
    assert row["variant_attributes"]["fragrance"] == ["Rose"]


def test_apply_post_skips_a_value_already_in_another_slot():
    row = empty_row()
    row["variant_attributes"]["other"] = ["strawberry"]
    row = apply_post(row, rec(name="Yum Strawberry Bar"), "", ALL, VOCABULARY, Counter())
    assert row["variant_attributes"]["flavour"] == []


def test_count_pack_size_is_copied_as_written_and_rejects_ambiguous_counts():
    assert count_pack_size_from_name("Acme 30 Capsules") == {"value": "30", "unit": "capsules"}
    assert count_pack_size_from_name("Acme 60’s") == {"value": "60", "unit": "'s"}
    assert count_pack_size_from_name("Acme 30's") == {"value": "30", "unit": "'s"}
    assert count_pack_size_from_name("Acme 30 's") is None
    assert count_pack_size_from_name("Acme 30 Capsules, 30 Capsules") == {"value": "30", "unit": "capsules"}
    assert count_pack_size_from_name("Acme 30 Capsules and 60 Tablets") is None


def test_count_pack_size_boundaries_and_block_list():
    for name in ("Omega 3 Capsules", "Size 4 Nappies", "B12s", "1990's", "2 x 30's", "0 Tablets",
                 "Stage 2 Wipes", "Age 3 Tablets", "No. 2 Capsules", "1.5 Tablets", "3-in-1 Wipes",
                 "30sec", "Model 3 Capsules", "Vitamin B 12 Tablets", "Omega-3 Softgels", "30s"):
        assert count_pack_size_from_name(name) is None, name


def test_storage_sentences_keep_only_supported_safe_instructions():
    record = rec(description=("Storage: Store in a cool, dry place. Keep refrigerated after opening.\n"
                              "Store in a cool, dry place. Keep out of reach of children.\n"
                              "Warning: avoid contact with eyes. This product is gentle."))
    assert storage_sentences(record) == ["Store in a cool, dry place.", "Keep refrigerated after opening."]


def test_ingredients_section_requires_a_list_and_stops_at_heading():
    record = rec(description="Ingredients: Water, glycerin (plant), fragrance. Directions: Use daily.")
    assert ingredients_from_text(record) == ["Water", "glycerin (plant)", "fragrance"]
    assert ingredients_from_text(rec(description="Ingredients: A nourishing formula for soft skin.")) == []


def test_weight_from_description_requires_one_labelled_non_range_mass():
    assert weight_from_description(rec(description="Net weight: 250 g.")) == {"value": "250", "unit": "g"}
    for description in ("Weight: 9 - 18 kg.", "Weight: 9 to 18 kg.", "Net weight: up to 18 kg.",
                        "Net weight: 9g to 18g.",
                        "Per serving 18 g.", "Net weight per serving 18 g.", "About 250 g.",
                        "Weight: 250 g and net mass: 300 g."):
        assert weight_from_description(rec(description=description)) is None, description
    assert weight_from_description(rec(name="Acme Soap 250g", description="Net weight: 250 g.")) is None


def test_t16_post_rules_respect_filled_and_blocked_fields_and_switches():
    description = "Storage: Store below 25 C. Ingredients: Water, glycerin. Directions: Use daily. Net weight: 250 g."
    source = rec(description=description)
    empty = empty_row()
    switches = frozenset({"storage_from_text", "ingredients_section", "weight_from_description"})
    changed = apply_post(deepcopy(empty), source, "", switches, {}, Counter())
    assert changed["storage_instructions"] == ["Store below 25 C."]
    assert changed["ingredient_information"] == ["Water", "glycerin"]
    assert changed["weight"] == {"value": "250", "unit": "g"}
    assert apply_post(deepcopy(empty), source, "", frozenset(), {}, Counter()) == empty

    filled = deepcopy(empty)
    filled["storage_instructions"] = ["Keep cool."]
    filled["ingredient_information"] = ["Existing ingredient"]
    filled["weight"] = {"value": "100", "unit": "g"}
    assert apply_post(deepcopy(filled), source, "", switches, {}, Counter()) == filled

    blocked = rec(description=description, blocked='["storage_instructions", "ingredient_information", "weight"]')
    assert apply_post(deepcopy(empty), blocked, "", switches, {}, Counter()) == empty


def test_spec_weight_names_move_weight_and_color_out_of_other():
    source = rec(specs=table(("Net Weight", "25 g"), ("Color", "Blue")))
    row = apply_post(empty_row(), source, "", frozenset({"spec_weight_names"}), {}, Counter())
    assert row["weight"] == {"value": "25 g", "unit": ""}
    assert row["variant_attributes"]["shade"] == ["Blue"]
    assert not row["product_specifications"]["other"]

    preserved = empty_row()
    preserved["weight"] = {"value": "9", "unit": "g"}
    preserved["variant_attributes"]["shade"] = ["Green"]
    assert apply_post(preserved, source, "", frozenset({"spec_weight_names"}), {}, Counter()) == preserved
    blocked = rec(specs=source["Specifications"], blocked='["weight", "variant_attributes"]')
    untouched = apply_post(empty_row(), blocked, "", frozenset({"spec_weight_names"}), {}, Counter())
    assert untouched["weight"]["value"] == ""
    assert untouched["variant_attributes"]["shade"] == []
    for prefix in ("size", "stage", "age", "no", "step", "phase", "type", "series", "model", "omega",
                   "vitamin", "vit", "b", "d", "q", "coq", "in", "x", "×"):
        assert count_pack_size_from_name(f"{prefix.title()} 3 Tablets") is None, prefix


def test_count_pack_size_rejects_a_count_followed_by_a_multiplier():
    # "30 Tablets x 2" is two packs of 30.
    for name in ("Acme 30 Tablets x 2", "Acme 30's X2", "Acme 30 Capsules × 2", "Acme 30 Wipes x2 Pack"):
        assert count_pack_size_from_name(name) is None, name
    assert count_pack_size_from_name("Acme 30 Wipes Xtra Soft") == {"value": "30", "unit": "wipes"}
    assert count_pack_size_from_name("Acme 30 Wipes X-Large") == {"value": "30", "unit": "wipes"}


def test_count_pack_size_post_rule_requires_empty_unblocked_pack_slot():
    rule = frozenset({"pack_size_count_name"})
    record = rec(name="Acme 30 Capsules")
    stats = Counter()
    row = apply_post(empty_row(), record, "", rule, {}, stats)
    assert row["product_specifications"]["pack_size"] == {"value": "30", "unit": "capsules"}
    assert stats["pack_size_count_name"] == 1
    filled = row_with_pack_size("90", "tablets")
    assert apply_post(filled, record, "", rule, {}, Counter()) == filled
    blocked = rec(name="Acme 30 Capsules", blocked='["product_specifications"]')
    assert apply_post(empty_row(), blocked, "", rule, {}, Counter()) == empty_row()


def _template_row(record, switches):
    row = empty_row()
    row["short_description"], row["long_description"] = template_text(record, switches)
    return row


def test_rich_template_text_adds_only_supported_size_and_variant_sentences():
    switches = frozenset({"filler_text", "rich_template_text", "rich_template_short"})
    record = rec(name="Acme Bar", record_id="r1")
    row = _template_row(record, switches)
    row["product_specifications"]["pack_size"] = {"value": "8", "unit": "ml"}
    row["variant_attributes"]["flavour"] = ["Apple"]
    row["variant_attributes"]["fragrance"] = ["Rose", "Citrus"]
    row["variant_attributes"]["shade"] = ["Blue"]
    stats = Counter()
    result = apply_post(row, record, "", switches, {}, stats)
    assert result["long_description"] == (
        "Acme Bar is a product in the food range from Acme. It comes in an 8 ml size. "
        "It has an Apple flavour. It has a Rose and Citrus fragrance. It comes in the Blue shade."
    )
    assert result["short_description"] == "Acme product in the food range, in an 8 ml size, Apple flavour, Rose and Citrus fragrance, Blue shade."
    assert stats == Counter({"rich_template_text_short": 1, "rich_template_text_long": 1})


def test_rich_template_text_size_variants_and_weight_fallback():
    switches = frozenset({"filler_text", "rich_template_text", "rich_template_short"})
    cases = [("8", "g", "It comes in an 8 g size."), ("8.5", "g", "It comes in an 8.5 g size."),
             ("11", "ml", "It comes in an 11 ml size."),
             ("18", "kg", "It comes in an 18 kg size."), ("80", "ml", "It comes in an 80 ml size."),
             ("800", "ml", "It comes in an 800 ml size."), ("1", "ml", "It comes in a 1 ml size."),
             ("100", "ml", "It comes in a 100 ml size.")]
    for value, unit, expected in cases:
        record = rec(name="Acme Powder")
        row = _template_row(record, switches)
        row["product_specifications"]["pack_size"] = {"value": value, "unit": unit}
        assert expected in apply_post(row, record, "", switches, {}, Counter())["long_description"]
    record = rec(name="Acme Wipes")
    row = _template_row(record, switches)
    row["product_specifications"]["pack_size"] = {"value": "30", "unit": "capsules"}
    assert "It contains 30 capsules." in apply_post(row, record, "", switches, {}, Counter())["long_description"]
    row = _template_row(record, switches)
    row["product_specifications"]["pack_size"] = {"value": "60", "unit": "'s"}
    assert "It comes in a pack of 60." in apply_post(row, record, "", switches, {}, Counter())["long_description"]
    row = _template_row(record, switches)
    row["weight"] = {"value": "8", "unit": "g"}
    weighted = apply_post(row, record, "", switches, {}, Counter())
    assert "It weighs 8 g." in weighted["long_description"]
    assert ", in an 8 g size" not in weighted["short_description"]


def test_rich_template_text_alone_keeps_the_name_as_the_short_text():
    # K16: the short rewrite lowered the template short F1 (0.111 to 0.050), so it has its own switch.
    record = rec(name="Acme Bar")
    long_only = frozenset({"filler_text", "rich_template_text"})
    row = _template_row(record, long_only)
    row["product_specifications"]["pack_size"] = {"value": "8", "unit": "ml"}
    stats = Counter()
    result = apply_post(row, record, "", long_only, {}, stats)
    assert result["short_description"] == "Acme Bar."
    assert result["long_description"] == "Acme Bar is a product in the food range from Acme. It comes in an 8 ml size."
    assert stats == Counter({"rich_template_text_long": 1})
    short_only = frozenset({"filler_text", "rich_template_short"})
    row = _template_row(record, short_only)
    row["product_specifications"]["pack_size"] = {"value": "8", "unit": "ml"}
    stats = Counter()
    result = apply_post(row, record, "", short_only, {}, stats)
    assert result["short_description"] == "Acme product in the food range, in an 8 ml size."
    assert result["long_description"] == "Acme Bar is a product in the food range from Acme."
    assert stats == Counter({"rich_template_text_short": 1})


def test_rich_template_text_joins_only_the_sentences_that_exist():
    # K16 found 43 long texts with a double space: a variant sentence after an empty size sentence.
    switches = frozenset({"filler_text", "rich_template_text"})
    record = rec(name="Acme Bar")
    expected = "Acme Bar is a product in the food range from Acme. It has an Apple flavour."
    for pack in ({"value": "", "unit": ""}, {"value": "1", "unit": "jar"}, {"value": "30", "unit": ""}):
        row = _template_row(record, switches)
        row["product_specifications"]["pack_size"] = dict(pack)
        row["variant_attributes"]["flavour"] = ["Apple"]
        assert apply_post(row, record, "", switches, {}, Counter())["long_description"] == expected, pack


def test_article_rule_uses_the_design_number_onsets():
    assert [_article(str(n)) for n in (8, 11, 18, 80, 800, 1, 100)] == ["an", "an", "an", "an", "an", "a", "a"]
    assert _article("apple") == "an" and _article("blue") == "a"


def test_rich_template_text_respects_short_and_long_blocks_independently():
    switches = frozenset({"filler_text", "rich_template_text", "rich_template_short"})
    record = rec(name="Acme Powder", blocked='["short_description"]')
    row = _template_row(record, switches)
    row["product_specifications"]["pack_size"] = {"value": "8", "unit": "ml"}
    original_short = row["short_description"]
    result = apply_post(row, record, "", switches, {}, Counter())
    assert result["short_description"] == original_short
    assert "It comes in an 8 ml size." in result["long_description"]
    record = rec(name="Acme Powder", blocked='["long_description"]')
    row = _template_row(record, switches)
    original_long = row["long_description"]
    result = apply_post(row, record, "", switches, {}, Counter())
    assert result["long_description"] == original_long
    assert result["short_description"] == "Acme product in the food range."


# text_rows

def test_post_rules_run_after_both_calls_and_leave_prompts_unchanged():
    records = [rec(name="Yum Strawberry Bar", specs=table(("Pack Size", "45 gram (g)")), record_id="a",
                   description="A chewy bar for snacks with oats and honey in every bite."),
               rec(name="Yum Bar", record_id="b")]
    seen = {}

    def run(switches):
        prompts = []

        def reply(prompt, cap):
            prompts.append(json.dumps(prompt))
            return "{}"

        rows, stats = text_rows(records, [], FakeGenerator(reply), {"b": "NET WT 50g\nOats and honey bar"},
                                switches, VOCABULARY)
        seen[switches] = prompts
        return rows, stats

    rows_off, stats_off = run(frozenset())
    rows_on, stats_on = run(ALL)
    assert seen[frozenset()] == seen[ALL]
    assert "post" not in stats_off
    assert stats_on["post"] == {"variant_from_name": 1, "variant_from_name_flavour": 1,
                                "weight_from_pack_size": 1, "weight_from_pack_text": 1}
    assert rows_on[0]["weight"] == {"value": "45", "unit": "g"}
    assert rows_on[0]["variant_attributes"]["flavour"] == ["Strawberry"]
    assert rows_on[1]["weight"] == {"value": "50", "unit": "g"}
    for on, off in zip(rows_on, rows_off):
        assert {k: v for k, v in on.items() if k not in {"weight", "variant_attributes"}} == \
               {k: v for k, v in off.items() if k not in {"weight", "variant_attributes"}}


def test_short_clean_runs_after_keep_input_short_restores_the_supplied_value():
    supplied = "A concise supplied description that is long enough to keep its meaning. Specifications apply this product carefully."
    record = rec(description=supplied)
    prompts = {}

    def run(switches):
        seen = []

        def reply(prompt, cap):
            seen.append(json.dumps(prompt))
            return "{}"

        rows, stats = text_rows([record], [], FakeGenerator(reply), switches=switches)
        prompts[switches] = seen
        return rows[0], stats

    off_row, _ = run(frozenset())
    on_row, stats = run(frozenset({"short_clean"}))
    assert prompts[frozenset()] == prompts[frozenset({"short_clean"})]
    assert off_row["short_description"] == supplied
    assert on_row["short_description"] == "A concise supplied description that is long enough to keep its meaning."
    assert stats["post"] == {"short_clean_header": 1}


def test_rich_template_text_keeps_a_real_short_text_when_the_long_text_is_blocked():
    # A blocked long text is empty for every record, so it alone must not mark
    # the template path; a described record keeps its supplied short description.
    switches = frozenset({"filler_text", "rich_template_text", "rich_template_short"})
    record = rec(name="Acme Bar", blocked='["long_description"]')
    row = empty_row()
    row["short_description"] = "A crunchy oat bar with honey."
    row["product_specifications"]["pack_size"] = {"value": "40", "unit": "g"}
    result = apply_post(row, record, "", switches, {}, Counter())
    assert result["short_description"] == "A crunchy oat bar with honey."
    assert result["long_description"] == ""
    template_row = empty_row()
    template_row["short_description"] = template_text(record, switches)[0]
    template_row["product_specifications"]["pack_size"] = {"value": "40", "unit": "g"}
    result = apply_post(template_row, record, "", switches, {}, Counter())
    assert result["short_description"] == "Acme product in the food range, in a 40 g size."
    assert result["long_description"] == ""


def test_rich_template_text_size_sentence_for_long_unit_forms_and_pieces():
    switches = frozenset({"filler_text", "rich_template_text"})
    record = rec(name="Acme Powder")
    for value, unit, expected in (("500", "grams", "It comes in a 500 grams size."),
                                  ("2", "litres", "It comes in a 2 litres size."),
                                  ("4", "pieces", "It contains 4 pieces."),
                                  ("6", "pcs", "It contains 6 pcs.")):
        row = _template_row(record, switches)
        row["product_specifications"]["pack_size"] = {"value": value, "unit": unit}
        assert expected in apply_post(row, record, "", switches, {}, Counter())["long_description"], unit


# Four fixes, each with a test that fails on the first build.

def test_spec_net_weight_wins_over_a_description_mass():
    from dischem.baseline import rules_row

    source = rec(specs=table(("Net Weight", "25 g")), description="Weight: 30 g.")
    switches = frozenset({"spec_weight_names", "weight_from_description"})
    row = apply_post(rules_row(source), source, "", switches, {}, Counter())
    assert row["weight"] == {"value": "25 g", "unit": ""}
    assert {"attribute": "net_weight", "value": "25 g"} not in row["product_specifications"]["other"]


def test_spec_rows_leave_other_only_when_their_value_moves():
    from dischem.baseline import rules_row

    source = rec(specs=table(("Net Weight", "25 g"), ("Color", "Blue")))
    base = rules_row(source)
    assert {"attribute": "color", "value": "Blue"} in base["product_specifications"]["other"]
    switches = frozenset({"spec_weight_names"})
    # A different shade and a weight are already there: nothing moves, nothing is dropped.
    filled = deepcopy(base)
    filled["variant_attributes"]["shade"] = ["Green"]
    filled["weight"] = {"value": "9", "unit": "g"}
    assert apply_post(deepcopy(filled), source, "", switches, {}, Counter()) == filled
    # The same shade is already there: the duplicate leaves other, the shade is not repeated.
    same = deepcopy(base)
    same["variant_attributes"]["shade"] = ["blue"]
    row = apply_post(same, source, "", switches, {}, Counter())
    assert row["variant_attributes"]["shade"] == ["blue"]
    assert {"attribute": "color", "value": "Blue"} not in row["product_specifications"]["other"]
    # A masked value never moves.
    masked = rec(specs=table(("Color", "[MASKED]")))
    assert apply_post(rules_row(masked), masked, "", switches, {}, Counter()) == rules_row(masked)


def test_ingredients_stop_at_a_sentence_after_the_list():
    record = rec(description="Ingredients: Water, Salt. Store in a cool place.")
    assert ingredients_from_text(record) == ["Water", "Salt"]


def test_weight_from_description_uses_only_the_gate_labels():
    assert weight_from_description(rec(description="Mass: 250 g.")) is None
    assert weight_from_description(rec(description="Net mass: 250 g.")) == {"value": "250", "unit": "g"}
    assert weight_from_description(rec(description="Weight: 250 g.")) == {"value": "250", "unit": "g"}


# Qualified weight labels, prose in an ingredient section, and the weight branch of the label fix.

def test_weight_from_description_refuses_qualified_labels():
    for description in ("Gross weight: 600 g.", "Shipping weight: 1.2 kg.", "Tare weight: 50 g.",
                        "Max weight: 18 kg.", "Maximum weight 18 kg.", "Suitable up to weight 9 kg.",
                        "Weight per serving: 30 g."):
        assert weight_from_description(rec(description=description)) is None, description
    assert weight_from_description(rec(description="Net weight: 600 g.")) == {"value": "600", "unit": "g"}


def test_ingredients_refuse_prose_and_stop_at_any_sentence_end_outside_brackets():
    for description in ("Ingredients: This product contains water, glycerin and fragrance.",
                        "Ingredients: water, salt directions: apply daily"):
        assert ingredients_from_text(rec(description=description)) == [], description
    cases = {
        "Ingredients: Water, Salt. directions: apply daily.": ["Water", "Salt"],
        "Ingredients: Water, Extract (Vit. E), Salt. Store cool.": ["Water", "Extract (Vit. E)", "Salt"],
        "Ingredients: Water, Fragrance*. *Natural origin.": ["Water", "Fragrance*"],
    }
    for description, expected in cases.items():
        assert ingredients_from_text(rec(description=description)) == expected, description


def test_measure_label_fix_weight_branch():
    raw = json.dumps({"weight": {"value": "250", "unit": "g"}})
    switches = frozenset({"measure_label_fix"})

    def fixed(description, row=None, blocked="[]"):
        source = rec(description=description, blocked=blocked)
        return apply_post(row or empty_row(), source, "", switches, {}, Counter(), raw_call_a_reply=raw,
                          sources=[description])

    assert fixed("Net weight: 250 g.")["weight"] == {"value": "250", "unit": "g"}
    assert fixed("Net weight: 300 g.")["weight"]["value"] == ""
    assert fixed("Net weight: 250 g.", blocked='["weight"]')["weight"]["value"] == ""
    filled = empty_row()
    filled["weight"] = {"value": "9", "unit": "g"}
    assert fixed("Net weight: 250 g.", row=filled)["weight"] == {"value": "9", "unit": "g"}


# measure_unit_values (H9 after K20 v1): call A values written with their unit, or as a range.

def _unit_fix(description, raw, switches=frozenset({"measure_unit_values"}), row=None, blocked="[]"):
    source = rec(description=description, blocked=blocked)
    return apply_post(row or empty_row(), source, "", switches, {}, Counter(),
                      raw_call_a_reply=json.dumps(raw), sources=[description])


def test_measure_unit_values_accepts_labelled_values_with_units_and_ranges():
    description = "Height: 61 cm - 81 cm. Width: 50 cm. Seat length 40.5 cm."
    raw = {"dimensions": {"height": "61 cm - 81 cm", "width": "50 cm", "depth": "40.5 cm", "unit": "cm"}}
    dims = _unit_fix(description, raw)["dimensions"]
    assert dims == {"height": "61 cm - 81 cm", "width": "50 cm", "depth": "", "unit": "cm"}
    # Without the switch, only bare numbers are re-checked, so nothing changes.
    assert _unit_fix(description, raw, frozenset({"measure_label_fix"}))["dimensions"] == empty_row()["dimensions"]
    weight = _unit_fix("Net weight: 250 g.", {"weight": {"value": "250 g", "unit": "g"}})["weight"]
    assert weight == {"value": "250", "unit": "g"}


def test_measure_unit_values_range_takes_the_label_of_its_start():
    # K20 v2: the high end of "61cm-81cm" is nearer to the next label ("width"), so each end checked
    # alone failed. Printed together after "height", the range is the height (template 422169 form).
    raw = {"dimensions": {"height": "61 cm - 81 cm", "width": "50 cm", "unit": "cm"}}
    for description in ("Height 61cm-81cm, width 50cm", "Height: 61 cm - 81 cm, Width: 50 cm",
                        "Seat height 61 to 81 cm, width 50 cm"):
        dims = _unit_fix(description, raw)["dimensions"]
        assert dims == {"height": "61 cm - 81 cm", "width": "50 cm", "depth": "", "unit": "cm"}, description


def test_measure_unit_values_refuses_unsupported_values():
    raw = {"dimensions": {"width": "50 mm", "unit": "mm"}}
    assert _unit_fix("Width: 50 cm.", raw)["dimensions"]["width"] == ""  # the unit differs from the source
    assert _unit_fix("Size 50 cm.", {"dimensions": {"width": "50 cm"}})["dimensions"]["width"] == ""  # no label
    # A high number that belongs to another axis is not part of the height range.
    raw = {"dimensions": {"height": "61 cm - 81 cm", "unit": "cm"}}
    assert _unit_fix("Height: 61 cm - Width: 81 cm", raw)["dimensions"]["height"] == ""
    assert _unit_fix("Height: 61 cm, width 81 cm", raw)["dimensions"]["height"] == ""
    # The range start must carry the axis label: here 61 to 81 is the width.
    assert _unit_fix("Width 61cm-81cm, height 50cm", raw)["dimensions"]["height"] == ""
    # The printed unit after the high end must be the written unit.
    assert _unit_fix("Height 61cm-81mm, width 50cm", raw)["dimensions"]["height"] == ""
    # The label and the printed range must be on one line, not anywhere in the record.
    assert _unit_fix("Height: 61 cm.\nSizes 61cm-81cm, width 50cm", raw)["dimensions"]["height"] == ""
    assert _unit_fix("Weight: 9 kg - 18 kg.", {"weight": {"value": "9 kg - 18 kg"}})["weight"]["value"] == ""
    assert _unit_fix("Width: 50 cm.", {"dimensions": {"width": "50 cm"}},
                     blocked='["dimensions"]')["dimensions"]["width"] == ""
    filled = empty_row()
    filled["dimensions"]["height"] = "10"
    assert _unit_fix("Width: 50 cm.", {"dimensions": {"width": "50 cm"}}, row=filled)["dimensions"]["width"] == ""


def test_measure_rules_recover_one_digit_values_and_never_a_weight_range():
    raw = {"weight": {"value": "5", "unit": "kg"}}
    assert _unit_fix("Net weight: 5 kg.", raw, frozenset({"measure_label_fix"}))["weight"] == {"value": "5", "unit": "kg"}
    raw = {"weight": {"value": "9 kg - 18 kg"}}
    assert _unit_fix("Weight: 9 kg - 18 kg.", raw)["weight"]["value"] == ""
    raw = {"dimensions": {"width": "5 cm", "unit": "cm"}}
    assert _unit_fix("Width: 5 cm.", raw)["dimensions"] == {"height": "", "width": "5 cm", "depth": "", "unit": "cm"}


def test_short_clean_cuts_run_in_header_from_supplied_short_text():
    supplied = (
        "This foam wrap is works best with wavy to very curly hair. A lightweight foaming wrap infused "
        "with the nourishing and strengthening properties of monoi oil, shea butter and anti breakage "
        "ceramides, this hair foam keeps styles in place and gives wet sets a flawless finish. "
        "Specifications apply the foam wrap evenly to damp hair. Comb through, then wrap, twist or style "
        "the hair as desired. Sit under"
    )
    cleaned, stats = clean_short_description(supplied)
    assert cleaned == (
        "This foam wrap is works best with wavy to very curly hair. A lightweight foaming wrap infused "
        "with the nourishing and strengthening properties of monoi oil, shea butter and anti breakage "
        "ceramides, this hair foam keeps styles in place and gives wet sets a flawless finish."
    )
    assert stats["short_clean_header"] == 1
    assert stats["short_clean_cut"] == 0


def test_short_clean_removes_only_footnote_marks_and_preserves_their_facts():
    supplied = (
        "The long lasting fragrance, with olibanum & lavender natural essential oils, has a vegan formula "
        "and is dermatologically tested. The packaging is made with recycled materials **, discover the "
        "full vibes fragrance collection. 6 mood fragrances. *81% agreement in a consumer test of 106 "
        "participants. **96% pcr cap, 25% pcr glass, fsc carton"
    )
    marked = remove_short_footnote_marks(supplied)
    assert "81% agreement in a consumer test of 106 participants." in marked
    assert "96% pcr cap, 25% pcr glass, fsc carton" in marked
    assert "*" not in marked
    assert "  " not in marked and not re.search(r"\s+[,.;:!?]", marked)

    # The text is 339 characters, below the 380 of a cut input, so step 3 keeps
    # the final fact list that the 461017 reference keeps. Only the marks go.
    assert len(supplied) < 380
    cleaned, stats = clean_short_description(supplied)
    assert cleaned == marked
    assert cleaned.endswith("participants. 96% pcr cap, 25% pcr glass, fsc carton")
    assert stats == Counter({"short_clean_marks": 1})


def test_short_clean_leaves_clean_text_byte_identical():
    text = 'A clean short description has no section header or footnote marks, and ends neatly.'
    cleaned, stats = clean_short_description(text)
    assert cleaned == text
    assert not stats


_CUT_BODY = ("A gentle daily cream with shea butter and glycerin that softens dry skin and keeps it smooth for "
             "hours. It absorbs quickly, leaves no greasy feel and suits the whole family, including children "
             "over three years. The light formula has a soft fresh scent and comes in a handy pump bottle that "
             "is easy to use. Apply a small amount to clean skin and massage in gently until it is absorbed "
             "and the skin feels")


def test_short_clean_cuts_the_final_fragment_only_of_a_cut_input():
    assert len(_CUT_BODY) >= 380
    cleaned, stats = clean_short_description(_CUT_BODY)
    assert cleaned == _CUT_BODY[:_CUT_BODY.rindex(".") + 1]
    assert stats == Counter({"short_clean_cut": 1})
    # Below 380 characters a text with no sentence end is not a cut input: unchanged.
    short = _CUT_BODY[_CUT_BODY.index("It absorbs"):]
    assert len(short) < 380 and clean_short_description(short) == (short, Counter())


def test_short_clean_keeps_a_cut_single_sentence_below_the_sixty_character_floor():
    text = "A useful product summary ends here. " + "Tail words " * 40
    assert len(text) >= 380
    cleaned, stats = clean_short_description(text)
    assert cleaned == text
    assert stats["short_clean_cut"] == 0


def test_short_clean_does_not_treat_a_decimal_as_a_sentence_end():
    text = (
        "A deliberately long introductory phrase that already exceeds sixty characters before the decimal "
        "quantity 2.5 mg, followed by more words and no sentence ending" + " and more words" * 20
    )
    assert len(text) >= 380
    cleaned, stats = clean_short_description(text)
    assert cleaned == text
    assert stats["short_clean_cut"] == 0


def test_short_clean_respects_blocked_fields():
    text = "A complete sentence that should stay byte-identical and has enough words to exceed sixty characters. Tail"
    row = empty_row()
    row["short_description"] = text
    blocked = rec(description=text, blocked='["short_description"]')
    kept = apply_post(deepcopy(row), blocked, "", frozenset({"short_clean"}), {}, Counter())
    assert kept["short_description"] == text


def test_short_clean_switch_off_preserves_defective_text_byte_for_byte():
    text = "A complete sentence that should stay byte-identical and has enough words to exceed sixty characters. Tail"
    row = empty_row()
    row["short_description"] = text
    result = apply_post(deepcopy(row), rec(description=text), "", frozenset(), {}, Counter())
    assert result["short_description"] == text


def test_short_clean_keeps_prose_that_starts_with_a_header_word_and_no_colon():
    # Only a colon makes these words a header; "Specifications" is the
    # one run-in header seen without a colon (template 290721).
    first = "This cream is rich, smooth and suitable for daily use on normal skin and dry hands. "
    for tail in ("Features a soft pump that gives one dose.", "Storage ideas are clever and easy.",
                 "Usage is simple for the whole family.", "Warning signs on the pack are clear."):
        assert clean_short_description(first + tail) == (first + tail, Counter()), tail
    cleaned, stats = clean_short_description(first + "Features: soft pump, one dose.")
    assert cleaned == first.rstrip() and stats == Counter({"short_clean_header": 1})
    cleaned, stats = clean_short_description(first + "Specifications apply to damp skin.")
    assert cleaned == first.rstrip() and stats == Counter({"short_clean_header": 1})
