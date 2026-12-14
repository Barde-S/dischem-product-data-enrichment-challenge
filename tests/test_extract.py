from dischem.baseline import rules_row
from dischem.extract import apply_structured, apply_text, ground_sentences, parse_json, template_text


def record():
    return {
        "record_id": "x",
        "Product Name": "Example Cream 100ml",
        "T_CATEGORY": "Cream",
        "T_BRAND": "Example",
        "Short Description": "A cream with almond oil.",
        "Product Description": "Contains almond oil. Recyclable packaging. Use on hands.",
        "Specifications": "<table><tr><td>Packaging Type</td><td>Box</td></tr></table>",
        "do_not_predict_fields": '["ingredient_information"]',
    }


def test_parse_json_fence_preamble_and_failure():
    assert parse_json('Before: ```json\n{"a":"brace } here"}\n``` after') == {"a": "brace } here"}
    assert parse_json("broken {oops") is None


def test_structured_gate_empty_slots_other_and_blocked():
    source = record()
    row = rules_row(source)
    parsed = {
        "ingredient_information": ["almond oil"],
        "packaging_type": "Bottle",
        "application_area": ["hands", "hands", "feet"],
        "other": [
            {"attribute": "recyclable_packaging", "value": "Yes"},
            {"attribute": "secret", "value": "hands"},
        ],
        "variant_flavour": ["Cherry"],
    }
    result, counts = apply_structured(
        row, parsed, [source["Product Description"] + " Yes."], {"ingredient_information"}
    )
    assert result["ingredient_information"] == []
    assert result["product_specifications"]["packaging_type"] == "Box"
    assert result["product_specifications"]["application_area"] == ["hands"]
    assert result["product_specifications"]["other"] == [
        {"attribute": "recyclable_packaging", "value": "Yes"}
    ]
    assert result["variant_attributes"]["flavour"] == []
    assert counts["dropped"]["application_area"] == 2
    assert counts["dropped"]["other"] == 1
    assert counts["dropped"]["variant_flavour"] == 1


def test_recyclable_yes_requires_the_word_recyclable():
    row = rules_row(record())
    parsed = {"other": [{"attribute": "recyclable_packaging", "value": "Yes"}]}
    result, counts = apply_structured(row, parsed, ["Yes, this is a box."])
    assert result["product_specifications"]["other"] == []
    assert counts["dropped"]["other"] == 1


def test_text_number_length_and_repeated_opening_fall_back():
    row = rules_row(record())
    short = "Example Cream is a cream with almond oil for hands. It comes in a 100ml pack for everyday use."
    long = (
        "Example Cream 100ml is a cream for hands. It contains almond oil. "
        + "Use it as described on the pack. " * 5
    )
    assert 190 <= len(long) <= 760
    assert (
        apply_text(
            row,
            {"short_description": short, "long_description": long},
            ["Example Cream 100ml for hands with almond oil"],
        )["short_description"]
        == short
    )
    assert (
        apply_text(
            row,
            {"short_description": short.replace("100ml", "999ml"), "long_description": long},
            ["Example Cream 100ml"],
        )["short_description"]
        == row["short_description"]
    )
    assert (
        apply_text(
            row, {"short_description": "Too short", "long_description": long}, ["Example Cream 100ml"]
        )["long_description"]
        == row["long_description"]
    )
    repeated = short + " Additional details about the cream. " * 6
    assert (
        apply_text(row, {"short_description": short, "long_description": repeated}, ["Example Cream 100ml"])[
            "short_description"
        ]
        == row["short_description"]
    )


def test_template_text_uses_only_identity():
    assert template_text({"Product Name": "Example Soap", "T_CATEGORY": "Soap", "T_BRAND": "Acme"}) == (
        "Example Soap.",
        "Example Soap is a soap product from Acme.",
    )


def test_ground_sentences_drops_general_knowledge():
    sources = [
        "Product Name: Acme Baby Oil 200ml",
        "BABY OIL\nMOISTURISES & CONDITIONS\nTO KEEP SKIN SOFT\nMild & gentle\nLocks in moisture",
    ]
    first = "Acme Baby Oil is a mild and gentle oil that moisturises and conditions skin to keep it soft."
    kept, dropped = ground_sentences(first + " Store in a cool, dry place. It locks in moisture. It is 200ml.", sources)
    assert kept == first + " It locks in moisture."
    assert dropped == 2  # the storage sentence (general knowledge) and the sentence with no content word


def test_ground_sentences_share_boundary():
    sources = ["Acme Baby Gentle"]
    assert ground_sentences("Acme baby gentle formula designed.", sources) == ("Acme baby gentle formula designed.", 0)
    assert ground_sentences("Acme baby formula designed lasting.", sources) == ("", 1)
    # A word counts as found by its first 5 letters: "moisturising" matches "moisture".
    assert ground_sentences("Moisturising lotion.", ["moisture lotion"]) == ("Moisturising lotion.", 0)


def test_variant_switch_drops_descriptions_but_keeps_cued_and_name_values():
    from dischem.prompts import record_text

    source = record()
    source["Product Name"] = "Example Mango Cream 100ml"
    source["Product Description"] = "It has a mild peppery flavour. It has fruity notes."
    parsed = {"variant_flavour": ["Mango", "mild peppery", "fruity notes"]}
    off, _ = apply_structured(rules_row(source), parsed, [record_text(source)])
    on, stats = apply_structured(rules_row(source), parsed, [record_text(source)], record=source,
                                 switches=frozenset({"variant_evidence"}))
    assert off["variant_attributes"]["flavour"] == ["Mango", "mild peppery", "fruity notes"]
    assert on["variant_attributes"]["flavour"] == ["Mango", "mild peppery"]
    assert stats["dropped"]["variant_no_evidence"] == 1


def test_other_append_dedupes_existing_values_and_uses_extended_allow_list():
    from dischem.prompts import record_text

    source = record()
    source["Specifications"] = "<table><tr><td>Certifications</td><td>Vegan</td></tr></table>"
    source["Product Description"] = "Model A1. Vegan certified product."
    parsed = {"other": [{"attribute": "certification", "value": "Vegan"},
                         {"attribute": "model", "value": "A1"},
                         {"attribute": "secret", "value": "A1"}]}
    off, _ = apply_structured(rules_row(source), parsed, [record_text(source)])
    on, stats = apply_structured(rules_row(source), parsed, [record_text(source)],
                                 switches=frozenset({"other_append"}))
    assert off["product_specifications"]["other"] == [{"attribute": "certification", "value": "Vegan"}]
    assert on["product_specifications"]["other"] == [
        {"attribute": "certification", "value": "Vegan"}, {"attribute": "model", "value": "A1"}]
    assert stats["dropped"]["other"] == 2


def test_labelled_measure_switch_keeps_only_labelled_values():
    source = record()
    source["Product Description"] = "Net weight: 450 g. Height: 50cm. Width: 20 cm. Length: 9 cm."
    parsed = {"weight": {"value": "450", "unit": "g"},
              "dimensions": {"height": "50", "width": "20", "depth": "9", "unit": "cm"}}
    on, stats = apply_structured(rules_row(source), parsed, [source["Product Description"]],
                                 switches=frozenset({"labelled_measures"}))
    assert on["weight"] == {"value": "450", "unit": "g"}
    assert on["dimensions"] == {"height": "50", "width": "20", "depth": "", "unit": "cm"}
    assert stats["kept"]["dimensions"] == 2 and stats["dropped"]["dimensions"] == 1
    assert apply_structured(rules_row(source), parsed, [source["Product Description"]])[0]["weight"]["value"] == ""


def test_long_gate_skips_unused_short_and_filler_switch():
    source = record()
    row = rules_row(source)
    long = "Example Cream 100ml contains almond oil and is used on hands."
    parsed = {"short_description": "x", "long_description": long}
    assert apply_text(row, parsed, [source["Product Name"], source["Product Description"]],
                      long_limits=(60, 760)) == row
    accepted = apply_text(row, parsed, [source["Product Name"], source["Product Description"]],
                          long_limits=(60, 760),
                          check_short=False)
    assert accepted["short_description"] == row["short_description"]
    assert accepted["long_description"] == long
    identity = {"Product Name": "Acme Toy", "T_CATEGORY": "TOYS", "T_BRAND": "Acme"}
    assert template_text(identity)[1] == "Acme Toy is a toys product from Acme."
    assert template_text(identity, frozenset({"filler_text"}))[1] == \
        "Acme Toy is a product in the toys range from Acme."
    identity["T_CATEGORY"] = ""
    assert template_text(identity, frozenset({"filler_text"}))[1] == "Acme Toy from Acme."


# Shortened from the real call A reply for template 290721 in job K11 (labelled_measures): the reply
# was cut at max_new_tokens inside the weight object.
CUT_REPLY = ('{"ingredient_information": ["aqua/water", "oleth-20"], "variant_shade": [], '
             '"packaging_type": "", "pack_size": {"value": "", "unit": ""}, "weight": {"value":')


def test_parse_json_rejects_a_cut_reply_instead_of_a_nested_object():
    assert parse_json(CUT_REPLY) is None
    assert parse_json('{"a": [1, 2], "b": {"c": 1}}') == {"a": [1, 2], "b": {"c": 1}}


def test_salvage_json_keeps_complete_pairs_only():
    from dischem.extract import salvage_json

    assert salvage_json(CUT_REPLY) == {
        "ingredient_information": ["aqua/water", "oleth-20"], "variant_shade": [],
        "packaging_type": "", "pack_size": {"value": "", "unit": ""},
    }
    assert salvage_json('```json\n{"a": ["x"], "b": ["y", "z"') == {"a": ["x"]}  # cut list dropped
    assert salvage_json('{"a": ["x"], "n": 12') == {"a": ["x"]}  # "12" may be cut from "125"
    assert salvage_json('{"a": ["x"], "n": 12}') == {"a": ["x"], "n": 12}
    assert salvage_json('{"a" ["x"]}') is None
    assert salvage_json('{"a": "cut str') is None
    assert salvage_json("no object") is None
    assert salvage_json("") is None


def test_cut_at_sentence_end_safe_boundaries_and_exact_limit():
    from dischem.extract import cut_at_sentence_end

    text = "A cream measures 2.5 ml. It is approx. 5 cm long. E.g. Soap is listed. 1. Apply gently. Final sentence! Tail"
    assert cut_at_sentence_end(text, text.index(". It is") + 1) == "A cream measures 2.5 ml."
    assert cut_at_sentence_end("A volume is 2.5 ml", len("A volume is 2.5 ml")) == ""
    assert cut_at_sentence_end("Use approx.", len("Use approx.")) == ""
    assert cut_at_sentence_end("Read e.g.", len("Read e.g.")) == ""
    assert cut_at_sentence_end("1. Apply gently.", 2) == ""
    assert cut_at_sentence_end("A cream is approx. 5 cm. E.g. Soap is listed. Next sentence.", 48) == \
        "A cream is approx. 5 cm. E.g. Soap is listed."
    assert cut_at_sentence_end("1. Apply gently. Next sentence.", 16) == "1. Apply gently."
    assert cut_at_sentence_end("No sentence ending here", 100) == ""
    exact = "A complete sentence. Tail"
    assert cut_at_sentence_end(exact, len("A complete sentence.")) == "A complete sentence."
    assert cut_at_sentence_end(exact, len("A complete sentence")) == ""


def test_other_more_is_opt_in_grounded_and_rejects_boolean_values(monkeypatch):
    from dischem import extract

    monkeypatch.setattr(extract, "OTHER_MORE_ATTRIBUTES", frozenset({"test_attribute"}))
    source = record()
    source["Specifications"] = ""
    source["Product Description"] = "This item uses solid wood. Yes."
    parsed = {"other": [
        {"attribute": "test_attribute", "value": "solid wood"},
        {"attribute": "test_attribute", "value": "yes"},
        {"attribute": "test_attribute", "value": "ungrounded"},
    ]}
    from dischem.prompts import record_text
    sources = [record_text(source)]
    off, _ = apply_structured(rules_row(source), parsed, sources)
    on, stats = apply_structured(rules_row(source), parsed, sources, switches=frozenset({"other_more"}))
    assert off["product_specifications"]["other"] == []
    assert on["product_specifications"]["other"] == [
        {"attribute": "test_attribute", "value": "solid wood"}
    ]
    assert stats["kept"]["other"] == 1
    assert stats["dropped"]["other"] == 2


def test_other_more_does_not_change_call_a_prompts_or_example_filter():
    from dischem.prompts import filter_example, prompt_structured

    source = record()
    row = rules_row(source)
    switches_off = frozenset()
    switches_on = frozenset({"other_more"})
    assert prompt_structured(source, [], row, switches=switches_off) == \
        prompt_structured(source, [], row, switches=switches_on)
    template_output = {"short_description": "", "long_description": "", "product_specifications": "{}"}
    assert filter_example(source, template_output, switches_off) == \
        filter_example(source, template_output, switches_on)


def test_text_stage_salvages_a_cut_structured_reply_only_with_the_switch():
    from dischem.llm import FakeGenerator
    from dischem.text_stage import text_rows

    record = {"record_id": "s", "Product Name": "Acme Wash", "Short Description": "",
              "Product Description": "Ingredients: Aqua/Water, Oleth-20.", "do_not_predict_fields": "[]"}

    def reply(prompt, cap):
        return CUT_REPLY if cap == 256 else "{}"

    off, off_stats = text_rows([record], [], FakeGenerator(reply))
    on, on_stats = text_rows([record], [], FakeGenerator(reply), switches=frozenset({"salvage_json"}))
    assert off[0]["ingredient_information"] == []
    assert off_stats["parse_failures"]["structured"] == 1 and "structured_salvaged" not in off_stats
    assert on[0]["ingredient_information"] == ["aqua/water", "oleth-20"]
    assert on_stats["parse_failures"]["structured"] == 0 and on_stats["structured_salvaged"] == 1
