import json
from collections import Counter
from copy import deepcopy

from dischem.llm import FakeGenerator
from dischem.post import apply_post
from dischem.schema import EMPTY
from dischem.text_stage import text_rows


def record(record_id, description):
    return {
        "record_id": record_id,
        "Product Name": "Acme Soap 100ml",
        "T_CATEGORY": "Soap",
        "T_BRAND": "Acme",
        "category_group": "CARE",
        "T_DEPARTMENT": "CARE",
        "Short Description": description,
        "Product Description": description,
        "Specifications": "",
        "do_not_predict_fields": "[]",
    }


def test_two_calls_parse_failure_gate_and_no_description():
    calls = []

    def reply(prompt, cap):
        calls.append((prompt, cap))
        user = prompt[-1]["content"]
        if cap == 256:
            if "Record ID (metadata only): a" in user:
                return (
                    "Result: ```json\n"
                    + json.dumps(
                        {"variant_flavour": ["Cherry"], "ingredient_information": ["almond oil", "ghost"]}
                    )
                    + "\n```"
                )
            return "broken reply"
        return "broken reply"

    generator = FakeGenerator(reply)
    rows, stats = text_rows([record("a", "Contains almond oil."), record("b", "")], [], generator)
    assert rows[0]["ingredient_information"] == ["almond oil"]
    assert rows[0]["variant_attributes"]["flavour"] == []
    assert rows[0]["short_description"] == "Contains almond oil."
    assert rows[1]["short_description"] == "Acme Soap 100ml."
    assert rows[1]["long_description"] == "Acme Soap 100ml is a soap product from Acme."
    assert stats["parse_failures"] == {"structured": 1, "text": 1}
    assert stats["text_fallbacks"]["parse"] == 1
    assert stats["kept"]["ingredient_information"] == 1
    assert stats["dropped"]["ingredient_information"] == 1
    assert stats["call_a"] == 2 and stats["call_b"] == 1
    assert [cap for _, cap in calls] == [256, 256, 320]


def test_call_b_examples_come_only_from_described_templates():
    """A template with no input description must never be a call B example."""
    from dischem.llm import FakeGenerator
    from dischem.text_stage import text_rows

    def pair(record_id, description):
        source = {
            "record_id": record_id,
            "category_group": "BEAUTY",
            "T_DEPARTMENT": "SKIN",
            "Product Name": f"Example {record_id}",
            "Short Description": description,
            "Product Description": description,
            "do_not_predict_fields": "[]",
        }
        target = {
            "article_id": record_id,
            "short_description": f"Reference text {record_id}",
            "long_description": "",
        }
        return source, target

    templates = [
        pair("A1", ""),
        pair("A2", ""),
        pair("B1", "A described example."),
        pair("B2", "Another one."),
    ]
    seen = []

    def reply(prompt, _max):
        seen.append(prompt[-1]["content"])
        return "{}"

    record = pair("Z9", "A lotion for dry skin.")[0]
    text_rows([record], templates, FakeGenerator(reply))
    call_b = [text for text in seen if "Verified facts" in text]
    assert len(call_b) == 1
    assert "Reference text B1" in call_b[0] and "Reference text B2" in call_b[0]
    assert "Reference text A1" not in call_b[0] and "Reference text A2" not in call_b[0]


def test_supplied_short_description_is_kept():
    import json

    from dischem import text_stage
    from dischem.llm import FakeGenerator
    from dischem.text_stage import text_rows

    long = (
        "Example Lotion 200ml is a light body lotion for daily use, with a fresh scent and a soft finish that sinks in quickly. "
        * 2
    )
    reply = json.dumps(
        {
            "short_description": "A light body lotion for daily use, with a fresh scent and a soft finish that suits every skin type well.",
            "long_description": long.strip(),
        }
    )
    record = {
        "record_id": "1",
        "Product Name": "Example Lotion 200ml",
        "Short Description": "A light body lotion.",
        "Product Description": long,
        "do_not_predict_fields": "[]",
    }
    rows, _ = text_rows(
        [record],
        [],
        FakeGenerator(lambda prompt, _max: reply if "Verified facts" in prompt[-1]["content"] else "{}"),
    )
    assert rows[0]["short_description"] == "A light body lotion."
    assert rows[0]["long_description"] == long.strip()  # the model reply passed every gate
    text_stage.KEEP_INPUT_SHORT = False
    try:
        rows, _ = text_rows(
            [record],
            [],
            FakeGenerator(lambda prompt, _max: reply if "Verified facts" in prompt[-1]["content"] else "{}"),
        )
        assert rows[0]["short_description"].startswith("A light body lotion for daily use, with")
    finally:
        text_stage.KEEP_INPUT_SHORT = True


def test_pack_path_success_gate_number_and_blocked_field():
    source = record("p", "")
    source["Product Name"] = "Acme Soap"
    source["do_not_predict_fields"] = '["ingredient_information"]'
    pack = "A gentle soap with printed lavender fragrance and 250 ml net content."
    short = "Acme Soap is a gentle soap with lavender fragrance."
    long = (
        "Acme Soap has 250 ml net content and a printed lavender fragrance. "
        "It is a gentle soap with a printed lavender fragrance."
    )
    seen = []

    def reply(prompt, cap):
        seen.append(prompt)
        if cap == 256:
            return json.dumps({"variant_fragrance": ["lavender"], "ingredient_information": ["lavender"],
                               "pack_size": {"value": "250", "unit": "ml"}})
        return json.dumps({"short_description": short, "long_description": long})

    rows, stats = text_rows([source], [], FakeGenerator(reply), {"p": pack})
    assert "Pack text (transcribed" in seen[0][1]["content"]
    assert rows[0]["variant_attributes"]["fragrance"] == ["lavender"]
    assert rows[0]["ingredient_information"] == []
    assert rows[0]["product_specifications"]["pack_size"] == {"value": "250", "unit": "ml"}
    assert rows[0]["short_description"] == short
    assert "250 ml" in rows[0]["long_description"]
    assert stats["call_b_pack_path"] == 1 and stats["pack_path_fallbacks"] == 0
    assert stats["call_a_stats"]["input_tokens"] > 0
    assert stats["call_b_stats"]["output_tokens"] > 0


def test_pack_path_failure_uses_template_text_and_rejects_removed_number():
    from dischem.pack import clean_pack_text

    source = record("p", "")
    source["Product Name"] = "Acme Candle 411g"
    pack = clean_pack_text(source, ["NET WT 415 g\nA warm scented candle with a clear glass jar."])
    assert "415" not in pack
    proposed = {"short_description": "Acme Candle 415g is a warm scented candle.",
                "long_description": "Acme Candle 415g is a warm scented candle with a clear glass jar. " * 2}
    rows, stats = text_rows([source], [], FakeGenerator(
        lambda prompt, cap: json.dumps(proposed) if cap == 320 else "{}"), {"p": pack})
    assert rows[0]["short_description"] == "Acme Candle 411g."
    assert rows[0]["long_description"] == "Acme Candle 411g is a soap product from Acme."
    assert stats["pack_path_fallbacks"] == 1
    assert stats["text_fallbacks"]["pack_template"] == 1


def test_described_record_keeps_input_short_with_pack():
    source = record("p", "A mild soap.")
    pack = "Lavender fragrance is printed on the front of the soap package."
    rows, _ = text_rows([source], [], FakeGenerator(lambda prompt, cap: "{}"), {"p": pack})
    assert rows[0]["short_description"] == "A mild soap."


def test_pack_path_drops_ungrounded_sentences():
    source = record("p", "")
    pack = "Acme Soap\nA gentle soap with printed lavender fragrance for soft clean skin."
    grounded = "Acme Soap 100ml is a gentle soap with a printed lavender fragrance that leaves skin soft and clean."
    proposed = {"short_description": "Acme Soap is a gentle soap with lavender fragrance.",
                "long_description": grounded + " Store in a cool, dry place."}
    rows, stats = text_rows([source], [], FakeGenerator(
        lambda prompt, cap: json.dumps(proposed) if cap == 320 else "{}"), {"p": pack})
    assert rows[0]["long_description"] == grounded
    assert stats["pack_sentences_dropped"] == 1 and stats["pack_path_fallbacks"] == 0


def test_pack_path_with_no_grounded_sentence_falls_back():
    source = record("p", "")
    pack = "Acme Soap\nA gentle soap with printed lavender fragrance for soft clean skin."
    invented = "Store in a cool, dry place. Suitable for everyday family bathroom routines and travel."
    rows, stats = text_rows([source], [], FakeGenerator(lambda prompt, cap: json.dumps(
        {"short_description": invented, "long_description": invented * 2}) if cap == 320 else "{}"), {"p": pack})
    assert rows[0]["short_description"] == "Acme Soap 100ml."
    assert stats["pack_path_fallbacks"] == 1


def test_ingredients_on_no_description_records_need_a_pack_list():
    def reply(prompt, cap):
        return json.dumps({"ingredient_information": ["Mango"]}) if cap == 256 else "{}"

    no_list = record("p", "")
    rows, stats = text_rows([no_list], [], FakeGenerator(reply), {"p": "Yoghurt with Mango and Berries"})
    assert rows[0]["ingredient_information"] == [] and stats["ingredients_dropped_no_list"] == 1
    rows, stats = text_rows([no_list], [], FakeGenerator(reply), {"p": "Ingredients: Milk, Mango puree"})
    assert rows[0]["ingredient_information"] == ["Mango"] and stats["ingredients_dropped_no_list"] == 0
    described = record("p", "A soap.")
    rows, _ = text_rows([described], [], FakeGenerator(reply), {"p": "Yoghurt with Mango and Berries"})
    assert rows[0]["ingredient_information"] == ["Mango"]  # described records are not changed by this rule


def test_long_gate_keeps_valid_long_despite_unused_short():
    source = record("l", "A simple soap.")
    source["Product Description"] = "Acme Soap 100ml is a simple soap with almond oil."
    long = "Acme Soap 100ml contains almond oil. It is a simple soap for the hands."
    reply = lambda prompt, cap: json.dumps({"short_description": "tiny", "long_description": long}) \
        if cap == 320 else "{}"
    off, off_stats = text_rows([source], [], FakeGenerator(reply))
    on, on_stats = text_rows([source], [], FakeGenerator(reply), switches=frozenset({"long_gate"}))
    assert off[0]["long_description"] == source["Product Description"]
    assert on[0]["long_description"] == long
    assert on[0]["short_description"] == "A simple soap."
    assert off_stats["text_fallbacks"]["short_length"] == 1
    assert on_stats["text_fallbacks"]["short_length"] == 0


def test_text_fallback_reason_categories():
    from dischem.extract import text_failure_reason

    short = "A simple soap with almond oil for hands and a soft finish that lasts through normal use."
    long = "Acme Soap 100ml is a simple soap with almond oil for hands. " * 4
    sources = ["Acme Soap 100ml is a simple soap with almond oil for hands."]
    assert text_failure_reason(None, sources, (90, 280), (190, 760)) == "parse"
    assert text_failure_reason({"short_description": "tiny", "long_description": long},
                               sources, (90, 280), (190, 760)) == "short_length"
    assert text_failure_reason({"short_description": short, "long_description": "tiny"},
                               sources, (0, 280), (190, 760)) == "long_length"
    assert text_failure_reason({"short_description": short, "long_description": long + " 999g"},
                               sources, (0, 280), (190, 760)) == "numbers"
    repeated = short + " " + long
    assert text_failure_reason({"short_description": short, "long_description": repeated},
                               sources, (0, 280), (0, 760)) == "repeat"
    assert text_failure_reason({"short_description": "999g", "long_description": long},
                               sources, (90, 280), (60, 760), check_short=False) == ""


def test_long_cut_rescues_only_safe_long_length_failures():
    source = record("cut", "A gentle soap with almond oil for clean, soft skin during everyday washing.")
    source["Product Description"] = "Acme Soap 100ml contains almond oil for skin."
    short = "A gentle soap with almond oil for clean, soft skin during everyday washing and regular use."
    sentence = "Acme Soap 100ml contains almond oil for skin and is gentle for everyday washing."
    long = (sentence + " ") * 13
    assert len(long) > 900

    def run(long_text, switches):
        reply = {"short_description": short, "long_description": long_text}
        return text_rows([source], [], FakeGenerator(
            lambda _prompt, cap: json.dumps(reply) if cap == 320 else "{}"), switches=switches)

    off, off_stats = run(long, frozenset())
    on, on_stats = run(long, frozenset({"long_cut"}))
    assert off[0]["long_description"] == source["Product Description"]
    assert on[0]["long_description"].endswith(".")
    assert len(on[0]["long_description"]) <= 760
    assert on_stats["rescued"] == {"long_cut": 1, "pack_repeat_keep": 0, "long_cap1000": 0}
    assert on_stats["text_fallbacks"]["long_length"] == 0
    assert off_stats["text_fallbacks"]["long_length"] == 1

    warning_tail = long + " Keep out of reach of children."
    refused, refused_stats = run(warning_tail, frozenset({"long_cut"}))
    assert refused[0]["long_description"] == source["Product Description"]
    assert refused_stats["rescued"]["long_cut"] == 0
    assert refused_stats["text_fallbacks"]["long_length"] == 1

    short_cut = ("Acme Soap 100ml " + "gentle lavender soap for clean skin " * 3 + "skin. " + "X" * 800)
    assert len("Acme Soap 100ml " + "gentle lavender soap for clean skin " * 3 + "skin.") < 190
    refused, refused_stats = run(short_cut, frozenset({"long_cut"}))
    assert refused[0]["long_description"] == source["Product Description"]
    assert refused_stats["rescued"]["long_cut"] == 0

    too_short = run("Acme Soap 100ml contains almond oil.", frozenset({"long_cut"}))[0]
    assert too_short[0]["long_description"] == source["Product Description"]


def test_long_cut_measures_and_cuts_the_cleaned_text():
    # The length check and job K17 use the cleaned text (whitespace collapsed),
    # so the cut must too. Raw separators of 10 characters keep 8 sentences; cleaned ones keep 9.
    from dischem.extract import cut_at_sentence_end
    from dischem.parse import usable

    source = record("clean", "A gentle soap with almond oil for clean, soft skin during everyday washing.")
    source["Product Description"] = "Acme Soap 100ml contains almond oil for skin."
    short = "A gentle soap with almond oil for clean, soft skin during everyday washing and regular use."
    sentence = "Acme Soap 100ml contains almond oil for skin and is gentle for everyday washing."
    raw = ("\n" * 10).join([sentence] * 13)
    expected = cut_at_sentence_end(usable(raw), 760)
    assert expected.count(".") == 9 and usable(cut_at_sentence_end(raw, 760)).count(".") == 8
    reply = json.dumps({"short_description": short, "long_description": raw})
    rows, stats = text_rows([source], [], FakeGenerator(lambda _prompt, cap: reply if cap == 320 else "{}"),
                            switches=frozenset({"long_cut"}))
    assert rows[0]["long_description"] == expected
    assert stats["rescued"]["long_cut"] == 1


def test_pack_repeat_keep_is_pack_only_and_rejects_exact_duplicates():
    pack_source = record("pack-repeat", "")
    pack_source["Product Name"] = "Acme Soap"
    pack = ("Acme Soap gentle lavender soap for clean soft skin. It cleans skin with a gentle "
            "lavender scent and leaves hands feeling soft and clean during everyday washing.")
    short = ("Acme Soap is a gentle lavender soap for clean soft skin, with everyday washing "
             "and a fresh scent for hands.")
    long = short + " It cleans skin with a gentle lavender scent and leaves hands feeling soft and clean."
    assert len(short) >= 40 and len(long) >= 90
    repeated_reply = json.dumps({"short_description": short, "long_description": long})
    switches = frozenset({"pack_repeat_keep"})
    kept, stats = text_rows([pack_source], [], FakeGenerator(
        lambda _prompt, cap: repeated_reply if cap == 320 else "{}"), {"pack-repeat": pack}, switches)
    assert kept[0]["short_description"] == short
    assert kept[0]["long_description"] == long
    assert stats["rescued"]["pack_repeat_keep"] == 1
    assert stats["text_fallbacks"]["repeat"] == 0
    assert stats["pack_path_fallbacks"] == 0
    assert stats["text_fallbacks"]["pack_template"] == 0

    described = record("described-repeat", "A soap described for hands and daily cleaning with a gentle lavender scent.")
    described["Product Description"] = pack
    described_rows, described_stats = text_rows([described], [], FakeGenerator(
        lambda _prompt, cap: repeated_reply if cap == 320 else "{}"), {"described-repeat": pack}, switches)
    assert described_rows[0]["long_description"] == pack
    assert described_stats["rescued"]["pack_repeat_keep"] == 0
    assert described_stats["text_fallbacks"]["repeat"] == 1

    duplicate = json.dumps({"short_description": long, "long_description": long})
    duplicate_rows, duplicate_stats = text_rows([pack_source], [], FakeGenerator(
        lambda _prompt, cap: duplicate if cap == 320 else "{}"), {"pack-repeat": pack}, switches)
    assert duplicate_rows[0]["long_description"] != long
    assert duplicate_stats["rescued"]["pack_repeat_keep"] == 0
    assert duplicate_stats["text_fallbacks"]["repeat"] == 1


def test_long_cut_refuses_a_cut_that_fails_the_number_check_or_drops_external_use():
    source = record("cut-numbers", "A gentle soap with almond oil for clean, soft skin during everyday washing.")
    source["Product Description"] = "Acme Soap 100ml contains almond oil for skin."
    short = "A gentle soap with almond oil for clean, soft skin during everyday washing and regular use."
    sentence = "Acme Soap 100ml contains almond oil for skin and is gentle for everyday washing."

    def run(long_text):
        reply = json.dumps({"short_description": short, "long_description": long_text})
        return text_rows([source], [], FakeGenerator(lambda _prompt, cap: reply if cap == 320 else "{}"),
                         switches=frozenset({"long_cut"}))

    with_number = "It holds 999 g of soap. " + " ".join([sentence] * 12)
    rows, stats = run(with_number)
    assert rows[0]["long_description"] == source["Product Description"]
    assert stats["rescued"]["long_cut"] == 0
    external = " ".join([sentence] * 12) + " For external use only."
    rows, stats = run(external)
    assert rows[0]["long_description"] == source["Product Description"]
    assert stats["rescued"]["long_cut"] == 0


def test_pack_repeat_keep_leaves_a_blocked_short_empty():
    from dischem.schema import blocked_fields

    pack_source = record("pack-blocked", "")
    pack_source["Product Name"] = "Acme Soap"
    pack_source["do_not_predict_fields"] = '["short_description"]'
    assert "short_description" in blocked_fields(pack_source["do_not_predict_fields"])
    pack = ("Acme Soap gentle lavender soap for clean soft skin. It cleans skin with a gentle "
            "lavender scent and leaves hands feeling soft and clean during everyday washing.")
    short = ("Acme Soap is a gentle lavender soap for clean soft skin, with everyday washing "
             "and a fresh scent for hands.")
    long = short + " It cleans skin with a gentle lavender scent and leaves hands feeling soft and clean."
    reply = json.dumps({"short_description": short, "long_description": long})
    rows, _ = text_rows([pack_source], [], FakeGenerator(lambda _prompt, cap: reply if cap == 320 else "{}"),
                        {"pack-blocked": pack}, frozenset({"pack_repeat_keep"}))
    assert rows[0]["short_description"] == ""


def _sized_long(length, tail=""):
    # Whole sentences, then letters that keep the cleaned text at exactly `length` characters.
    sentence = "Acme Soap 100ml contains almond oil for skin and is gentle for everyday washing."
    body = " ".join([sentence] * ((length - len(tail) - 40) // 81)) + (" " + tail if tail else "")
    text = body + " It is " + "a" * (length - len(body) - 8) + "."
    assert len(text) == length
    return text


def test_long_cap1000_accepts_up_to_1000_characters_with_no_cut():
    # A 1,000-character limit with no cut was chosen over the 760 cut (K17: 93 against 68).
    from dischem.parse import usable

    source = record("cap", "A gentle soap with almond oil for clean, soft skin during everyday washing.")
    source["Product Description"] = "Acme Soap 100ml contains almond oil for skin."
    short = "A gentle soap with almond oil for clean, soft skin during everyday washing and regular use."
    prompts = {}

    def run(long_text, switches):
        reply = json.dumps({"short_description": short, "long_description": long_text})

        def answer(prompt, cap):
            prompts.setdefault(switches, []).append(prompt)
            return reply if cap == 320 else "{}"
        return text_rows([source], [], FakeGenerator(answer), switches=switches)

    cap = frozenset({"long_cap1000"})
    exact = _sized_long(1000)
    off, off_stats = run(exact, frozenset())
    on, on_stats = run(exact, cap)
    assert off[0]["long_description"] == source["Product Description"]
    assert off_stats["text_fallbacks"]["long_length"] == 1
    assert on[0]["long_description"] == usable(exact) == exact
    assert on_stats["rescued"] == {"long_cut": 0, "pack_repeat_keep": 0, "long_cap1000": 1}
    assert on_stats["text_fallbacks"]["long_length"] == 0
    assert prompts[cap] == prompts[frozenset()]

    over, over_stats = run(_sized_long(1001), cap)
    assert over[0]["long_description"] == source["Product Description"]
    assert over_stats["rescued"]["long_cap1000"] == 0
    assert over_stats["text_fallbacks"]["long_length"] == 1

    warning = _sized_long(900, tail="Keep out of reach of children.")
    kept, kept_stats = run(warning, cap)
    assert kept[0]["long_description"] == warning
    assert kept[0]["long_description"].count("Keep out of reach of children.") == 1
    assert kept_stats["rescued"]["long_cap1000"] == 1

    normal = _sized_long(700)
    within, within_stats = run(normal, cap)
    assert within[0]["long_description"] == normal
    assert within_stats["rescued"]["long_cap1000"] == 0

    numbers, numbers_stats = run(_sized_long(900, tail="Each pack holds 999 bars."), cap)
    assert numbers[0]["long_description"] == source["Product Description"]
    assert numbers_stats["text_fallbacks"]["numbers"] == 1
    assert numbers_stats["rescued"]["long_cap1000"] == 0


def test_long_cap1000_also_applies_on_the_pack_path():
    pack_source = record("cap-pack", "")
    long = _sized_long(850)
    pack = long + " Acme Soap 100ml gentle almond oil soap."
    short = "Gentle almond oil soap for skin and everyday washing."  # does not open like the long text
    reply = json.dumps({"short_description": short, "long_description": long})

    def run(switches):
        return text_rows([pack_source], [], FakeGenerator(lambda _prompt, cap: reply if cap == 320 else "{}"),
                         {"cap-pack": pack}, switches)

    off, off_stats = run(frozenset())
    on, on_stats = run(frozenset({"long_cap1000"}))
    assert off[0]["long_description"] != long
    assert off_stats["text_fallbacks"]["pack_template"] == 1
    assert on[0]["long_description"] == long
    assert on[0]["short_description"] == short
    assert on_stats["rescued"]["long_cap1000"] == 1
    assert on_stats["text_fallbacks"]["pack_template"] == 0
    assert off_stats["text_fallbacks"]["long_length"] == 1


def test_long_cut_and_long_cap1000_cannot_both_be_on():
    import pytest

    source = record("both", "A gentle soap.")
    calls = []
    with pytest.raises(ValueError, match="cannot both be on"):
        text_rows([source], [], FakeGenerator(lambda prompt, cap: calls.append(cap) or "{}"),
                  switches=frozenset({"long_cut", "long_cap1000"}))
    assert calls == []  # fails before any model call


def test_upload9_switches_keep_a_long_pack_text_that_fails_only_repeat():
    # The upload 9 pair on a pack record whose long text is 761 to 1,000
    # characters and fails only the repeat check. E3b's recheck must use the 1,000 limit.
    pack_source = record("u9-pack", "")
    long = _sized_long(850)
    pack = long + " Acme Soap 100ml gentle almond oil soap."
    short = "Acme Soap 100ml contains almond oil for skin and is gentle."  # opens like the long text
    reply = json.dumps({"short_description": short, "long_description": long})

    def run(switches):
        return text_rows([pack_source], [], FakeGenerator(lambda _prompt, cap: reply if cap == 320 else "{}"),
                         {"u9-pack": pack}, switches)

    cap_only, cap_stats = run(frozenset({"long_cap1000"}))
    assert cap_only[0]["long_description"] != long
    assert cap_stats["text_fallbacks"]["repeat"] == 1
    both, both_stats = run(frozenset({"long_cap1000", "pack_repeat_keep"}))
    assert both[0]["long_description"] == long
    assert both[0]["short_description"] == short
    assert both_stats["rescued"] == {"long_cut": 0, "pack_repeat_keep": 1, "long_cap1000": 0}
    assert both_stats["text_fallbacks"]["repeat"] == 0
    assert both_stats["text_fallbacks"]["pack_template"] == 0


def test_long_cap1000_with_long_gate_changes_only_the_upper_limit():
    # A described record with a supplied short: long_gate skips the short checks and keeps the
    # supplied short; long_cap1000 only widens the long window to 1,000 characters.
    source = record("gate", "A gentle soap with almond oil for clean, soft skin during everyday washing.")
    source["Product Description"] = "Acme Soap 100ml contains almond oil for skin."
    long = _sized_long(900)
    reply = json.dumps({"short_description": "tiny 999", "long_description": long})
    rows, stats = text_rows([source], [], FakeGenerator(lambda _prompt, cap: reply if cap == 320 else "{}"),
                            switches=frozenset({"long_gate", "long_cap1000"}))
    assert rows[0]["long_description"] == long
    assert rows[0]["short_description"] == source["Short Description"]
    assert stats["rescued"]["long_cap1000"] == 1
    too_short = json.dumps({"short_description": "tiny", "long_description": "Acme Soap 100ml."})
    rows, stats = text_rows([source], [], FakeGenerator(lambda _prompt, cap: too_short if cap == 320 else "{}"),
                            switches=frozenset({"long_gate", "long_cap1000"}))
    assert rows[0]["long_description"] == source["Product Description"]
    assert stats["text_fallbacks"]["long_length"] == 1


def test_long_cap1200_accepts_1200_refuses_1201_and_counts_only_its_rescue():
    source = record("cap1200", "A gentle soap with almond oil for clean, soft skin during everyday washing.")
    source["Product Description"] = "Acme Soap 100ml contains almond oil for skin."
    short = "A gentle soap with almond oil for clean, soft skin during everyday washing and regular use."

    def run(length, switches):
        long = _sized_long(length)
        reply = json.dumps({"short_description": short, "long_description": long})
        return text_rows([source], [], FakeGenerator(lambda _prompt, cap: reply if cap == 320 else "{}"),
                         switches=switches)

    exact, exact_stats = run(1200, frozenset({"long_cap1200"}))
    assert len(exact[0]["long_description"]) == 1200
    assert exact_stats["rescued"]["long_cap1200"] == 1
    over, over_stats = run(1201, frozenset({"long_cap1200"}))
    assert over[0]["long_description"] == source["Product Description"]
    assert over_stats["rescued"]["long_cap1200"] == 0

    within_1000, within_1000_stats = run(900, frozenset({"long_cap1000", "long_cap1200"}))
    assert within_1000[0]["long_description"] == _sized_long(900)
    assert within_1000_stats["rescued"]["long_cap1000"] == 1
    assert within_1000_stats["rescued"]["long_cap1200"] == 0
    only_1200, only_1200_stats = run(1100, frozenset({"long_cap1000", "long_cap1200"}))
    assert only_1200[0]["long_description"] == _sized_long(1100)
    assert only_1200_stats["rescued"]["long_cap1000"] == 0
    assert only_1200_stats["rescued"]["long_cap1200"] == 1


def test_long_cut_and_long_cap1200_fail_before_any_model_call():
    import pytest

    source = record("both1200", "A gentle soap.")
    calls = []
    with pytest.raises(ValueError, match="long_cut.*long_cap1000/long_cap1200"):
        text_rows([source], [], FakeGenerator(lambda _prompt, cap: calls.append(cap) or "{}"),
                  switches=frozenset({"long_cut", "long_cap1200"}))
    assert calls == []


def test_t16_switches_do_not_change_call_a_or_call_b_prompts():
    source = record("t16-prompts", "Storage: Store in a cool, dry place. Ingredients: Water, glycerin.")
    source["Product Description"] = (
        "dimensions: 40.5 cm (length) x 50 cm (width) x 61 cm (height). Net weight: 250 g."
    )
    source["Specifications"] = "<table><tr><td>Net Weight</td><td>25 g</td></tr>"
    source["Specifications"] += "<tr><td>Color</td><td>Blue</td></tr></table>"
    a_reply = json.dumps({"dimensions": {"height": "61", "width": "50", "depth": "40.5", "unit": "cm"},
                          "weight": {"value": "250", "unit": "g"}})
    b_reply = json.dumps({"short_description": "A gentle soap with a clean, soft finish for everyday use.",
                          "long_description": "Acme Soap 100ml is a gentle soap with a clean, soft finish for everyday use."})

    def prompts_for(switches):
        captured = []
        def answer(prompt, cap):
            captured.append(prompt)
            return a_reply if cap == 256 else b_reply
        rows, _ = text_rows([source], [], FakeGenerator(answer), switches=switches)
        return captured, rows

    off_prompts, off_rows = prompts_for(frozenset())
    six = frozenset({"storage_from_text", "ingredients_section", "measure_label_fix", "spec_weight_names",
                     "long_cap1200", "weight_from_description"})
    on_prompts, on_rows = prompts_for(six)
    assert on_prompts == off_prompts
    assert on_rows[0]["dimensions"]["width"] == "50"
    assert on_rows[0]["dimensions"]["height"] == "61"
    assert on_rows[0]["dimensions"]["depth"] == ""
    assert off_rows[0]["dimensions"]["width"] == ""

    raw = json.dumps({"dimensions": {"height": "61", "width": "50", "depth": "40.5", "unit": "cm"},
                      "weight": {"value": "250", "unit": "g"}})
    blocked = dict(source, do_not_predict_fields='["dimensions", "weight"]')
    blocked_row = deepcopy(EMPTY)
    blocked_row["weight"] = {"value": "", "unit": ""}
    blocked_fixed = apply_post(
        blocked_row, blocked, "", frozenset({"measure_label_fix"}), {}, Counter(),
        raw_call_a_reply=raw, sources=[source["Product Description"]])
    assert blocked_fixed["dimensions"]["width"] == ""
    assert blocked_fixed["weight"]["value"] == ""

    filled = deepcopy(EMPTY)
    filled["dimensions"]["width"] = "99"
    fixed = apply_post(
        filled, source, "", frozenset({"measure_label_fix"}), {}, Counter(),
        raw_call_a_reply=raw, sources=[source["Product Description"]])
    assert fixed["dimensions"]["width"] == "99"
    assert fixed["dimensions"]["height"] == ""


# Call C rewrites a long or defective supplied short description after call B.

_LONG_SHORT = ("Acme Soap 100ml is a gentle bar soap with almond oil for clean and soft skin. "
               "It lathers well in warm water and rinses away easily. Enjoy the fresh scent every day "
               "and share it with the whole family. Perfect as a gift for every occasion and season.")
_NEW_SHORT = "A gentle Acme bar soap with almond oil for clean and soft skin, which lathers well in warm water."
_LONG = ("Acme Soap 100ml is a gentle bar soap made with almond oil. It cleans the skin and leaves it soft. "
         "It lathers well in warm water and rinses away easily after each wash.")


def _rewrite_record(record_id="r", short=_LONG_SHORT, blocked="[]"):
    source = record(record_id, "")
    source["Short Description"] = short
    source["Product Description"] = _LONG
    source["do_not_predict_fields"] = blocked
    return source


def _template(record_id, supplied, reference):
    source = record(record_id, "")
    source["Short Description"] = supplied
    source["Product Description"] = _LONG
    return (source, {"short_description": reference, "long_description": _LONG})


def _run_rewrite(records, switches, short_reply=_NEW_SHORT, templates=()):
    calls = []

    def answer(prompt, cap):
        calls.append((cap, prompt))
        if cap == 320:
            return json.dumps({"long_description": _LONG})
        if cap == 120:
            return json.dumps({"short_description": short_reply})
        return "{}"

    rows, stats = text_rows(records, list(templates), FakeGenerator(answer), switches=frozenset(switches))
    return rows, stats, calls


def test_short_needs_rewrite_gate():
    from dischem.extract import short_needs_rewrite

    assert len(_LONG_SHORT) > 240 and short_needs_rewrite(_LONG_SHORT)
    assert short_needs_rewrite("a" * 241) and not short_needs_rewrite("a" * 240)
    assert short_needs_rewrite("A soap. **Made with recycled card.")
    assert short_needs_rewrite("A soap for skin. Directions: apply to wet skin.")
    for header in ("Storage:", "Storage Instructions:", "Benefits:", "Features:", "How to apply:",
                   "Directions for use:"):
        assert short_needs_rewrite(f"A soap for skin. {header} see the pack."), header
    assert not short_needs_rewrite("A gentle soap with almond oil for soft skin.")
    assert not short_needs_rewrite("")


def test_short_rewrite_failure_reasons():
    from dischem.extract import short_rewrite_failure

    supplied, name = "A 100ml soap with almond oil for soft skin. It lasts for 30 washes and suits the whole family.", "Acme Soap 100ml"
    good = "A gentle soap with almond oil for soft skin that lasts for 30 washes and suits every member of the family."
    assert short_rewrite_failure(good, supplied, name, _LONG) == ""
    for total, reason in ((89, "length"), (90, ""), (240, ""), (241, "length")):
        assert short_rewrite_failure("A" * (total - 1) + ".", supplied, name, _LONG) == reason, total
    assert short_rewrite_failure(good[:-1], supplied, name, _LONG) == "no_sentence_end"
    assert short_rewrite_failure(good[:-1] + ". **Made with recycled card.", supplied, name, _LONG) == "defect"
    assert short_rewrite_failure("Benefits: " + good, supplied, name, _LONG) == "defect"
    assert short_rewrite_failure(supplied, supplied, name, _LONG) == "same"
    assert short_rewrite_failure("A gentle soap with almond oil for soft skin that lasts for 40 washes and suits every "
                                 "member of the family.", supplied, name,
                                 _LONG) == "numbers"
    assert short_rewrite_failure("A gentle soap with 100ml of almond oil for clean and soft skin that suits every "
                                 "member of the family.", supplied, name,
                                 _LONG) == ""
    assert short_rewrite_failure(_LONG.split(". ")[0] + ". It cleans the skin and suits every member of the family.",
                                 supplied, name, _LONG) == "repeat"


def test_short_rewrite_replaces_a_long_supplied_short_and_keeps_call_a_and_b_prompts():
    base = ["long_gate"]
    off_rows, off_stats, off_calls = _run_rewrite([_rewrite_record()], base)
    on_rows, on_stats, on_calls = _run_rewrite([_rewrite_record()], base + ["short_rewrite"])
    assert off_rows[0]["short_description"] == _LONG_SHORT
    assert on_rows[0]["short_description"] == _NEW_SHORT
    assert on_rows[0]["long_description"] == off_rows[0]["long_description"]
    assert on_stats["short_rewrite"] == {"gated": 1, "accepted": 1}
    assert "short_rewrite" not in off_stats and 120 not in [cap for cap, _ in off_calls]
    assert [c for c in on_calls if c[0] != 120] == off_calls
    (prompt,) = [p for cap, p in on_calls if cap == 120]
    assert _LONG_SHORT in prompt[-1]["content"] and "Name: Acme Soap 100ml" in prompt[-1]["content"]
    assert _LONG not in prompt[-1]["content"]


def test_short_rewrite_keeps_the_supplied_short_when_not_gated_or_refused():
    switches = ["long_gate", "short_rewrite"]
    clean = "A gentle soap with almond oil for clean, soft skin during everyday washing and regular use."
    rows, stats, calls = _run_rewrite([_rewrite_record(short=clean)], switches)
    assert rows[0]["short_description"] == clean and stats["short_rewrite"] == {"gated": 0}
    assert 120 not in [cap for cap, _ in calls]
    blocked = '["short_description"]'
    rows, stats, _ = _run_rewrite([_rewrite_record(blocked=blocked)], switches)
    assert stats["short_rewrite"] == {"gated": 0}
    # Call B can write a model short into a blocked short field (apply_text does not blank it; no Test
    # record blocks the short text). Call C must still leave such a record alone.
    long_model_short = _LONG_SHORT.replace("100ml ", "")
    model_long = _LONG + " It suits every skin type in the family."
    assert 240 < len(long_model_short) <= 280 and len(model_long) >= 190

    def answer(prompt, cap):
        if cap == 320:
            return json.dumps({"short_description": long_model_short, "long_description": model_long})
        return json.dumps({"short_description": _NEW_SHORT}) if cap == 120 else "{}"

    rows, stats = text_rows([_rewrite_record(blocked=blocked)], [], FakeGenerator(answer),
                            switches=frozenset(switches))
    assert rows[0]["short_description"] == long_model_short and stats["short_rewrite"] == {"gated": 0}
    for reply, reason in (("Too short.", "length"), ("No end " * 14, "no_sentence_end"),
                          ("A gentle soap with almond oil for 7 days of clean and soft skin, for every member of the family.",
                           "numbers"),
                          ("", "parse")):
        rows, stats, _ = _run_rewrite([_rewrite_record()], switches, short_reply=reply)
        assert rows[0]["short_description"] == _LONG_SHORT, reason
        assert stats["short_rewrite"] == {"gated": 1, reason: 1}
    rows, stats, _ = _run_rewrite([_rewrite_record(), record("pack", "")], switches)
    assert stats["short_rewrite"]["gated"] == 1


def test_short_rewrite_examples_are_rewritten_templates_only_and_never_the_record_itself():
    rewritten = _template("t1", "T1 supplied text. " + "x" * 240 + ".", "T1 reference rewrite.")
    same = _template("t2", "T2 text. " + "y" * 240 + ".", "T2 text. " + "y" * 240 + ".")
    clean = _template("t3", "T3 short supplied text.", "T3 different reference.")
    _, _, calls = _run_rewrite([_rewrite_record("t1")], ["long_gate", "short_rewrite"],
                               templates=[rewritten, same, clean])
    (prompt,) = [p for cap, p in calls if cap == 120]
    assert "T1 reference rewrite." not in prompt[-1]["content"]
    _, _, calls = _run_rewrite([_rewrite_record("r")], ["long_gate", "short_rewrite"],
                               templates=[rewritten, same, clean])
    (prompt,) = [p for cap, p in calls if cap == 120]
    text = prompt[-1]["content"]
    assert "T1 reference rewrite." in text
    assert "T2 text." not in text and "T3 different reference." not in text


def test_short_rewrite_replies_are_saved_as_call_c():
    _, stats, _ = _run_rewrite([_rewrite_record()], ["long_gate", "short_rewrite", "save_replies"])
    calls = [line["call"] for line in stats["_replies"]]
    assert calls == ["A", "B", "C"]


# Integration of T16 and T17 (uploads 10 and 11): the replays of K20 and K21 need call A and call B
# prompts that do not change when the new switches are added to the upload 9 switches.
_UPLOAD9 = frozenset({
    "fallback_headers", "filler_text", "labelled_measures", "long_cap1000", "long_gate", "other_append",
    "pack_repeat_keep", "pack_size_count_name", "rich_template_text", "salvage_json", "save_replies",
    "serving_size_json", "variant_evidence", "weight_from_name", "weight_from_pack_size", "weight_from_pack_text",
})
_T16 = frozenset({"storage_from_text", "ingredients_section", "measure_label_fix", "spec_weight_names",
                  "long_cap1200", "weight_from_description", "measure_unit_values"})


def test_upload10_and_11_switches_keep_upload9_call_a_and_b_prompts():
    gated = _rewrite_record("gated")
    cues = _rewrite_record("cues", short="A gentle soap with almond oil for clean, soft skin during everyday use.")
    cues["Product Description"] = _LONG + " Store in a cool, dry place. Ingredients: Water, glycerin."
    cues["Specifications"] = "<table><tr><td>Net Weight</td><td>25 g</td></tr></table>"

    def run_with(switches):
        prompts = {}

        def answer(prompt, cap):
            prompts.setdefault(cap, []).append(prompt)
            if cap == 320:
                return json.dumps({"long_description": _LONG + " It suits every skin type in the family."})
            return json.dumps({"short_description": _NEW_SHORT}) if cap == 120 else "{}"

        rows, stats = text_rows([gated, cues], [], FakeGenerator(answer), switches=switches)
        return prompts, rows, stats

    u9_prompts, u9_rows, _ = run_with(_UPLOAD9)
    u10_prompts, u10_rows, _ = run_with(_UPLOAD9 | _T16)
    u11_prompts, u11_rows, u11_stats = run_with(_UPLOAD9 | _T16 | {"short_rewrite"})
    for cap in (256, 320):
        assert u9_prompts[cap] == u10_prompts[cap] == u11_prompts[cap], cap
    assert 120 not in u10_prompts and len(u11_prompts[120]) == 1
    assert u11_stats["short_rewrite"] == {"gated": 1, "accepted": 1}
    # Upload 10 changes only T16 cells; upload 11 changes only the gated short text on top of upload 10.
    assert u10_rows[1]["storage_instructions"] == ["Store in a cool, dry place."]
    assert u10_rows[1]["weight"] == {"value": "25 g", "unit": ""}
    assert u9_rows[1]["storage_instructions"] == [] and u9_rows[1]["weight"]["value"] == ""
    for before, after in zip(u10_rows, u11_rows):
        assert {f for f in before if before[f] != after[f]} <= {"short_description"}
    assert u11_rows[0]["short_description"] == _NEW_SHORT and u10_rows[0]["short_description"] == _LONG_SHORT


def test_short_prompt_separates_the_examples_from_the_record():
    from dischem.prompts import prompt_short

    example = _template("t1", _LONG_SHORT, _NEW_SHORT)
    system, user = prompt_short(_rewrite_record(), _LONG_SHORT, [example])
    head, tail = user["content"].split("\n\nProduct to rewrite:\n")
    assert head.startswith("Example input:\n") and head.endswith(json.dumps({"short_description": _NEW_SHORT}))
    assert tail.startswith("Name: ") and tail.endswith('\nReturn only {"short_description": "..."}')
    assert "brand" in system["content"] and "section headers" in system["content"]
    _, alone = prompt_short(_rewrite_record(), _LONG_SHORT, [])
    assert alone["content"].startswith("Product to rewrite:\nName: ")
