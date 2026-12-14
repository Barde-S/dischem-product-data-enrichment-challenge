import pytest

from dischem.evidence import labelled_measure, variant_supported


@pytest.mark.parametrize("value", [
    "sweet and intense fragrance", "fruity notes", "hints of almond",
    "mellow and spicy", "bright green", "intense colour",
])
def test_variant_descriptive_phrases_drop(value):
    record = {"Product Name": "Orchard Soap", "Product Description": f"It has {value}."}
    assert not variant_supported(value, "flavour", record)


def test_variant_name_spec_and_cue_evidence():
    record = {"Product Name": "Orchard Rose Soap", "Product Description": "It has a mild peppery flavour.",
              "Specifications": "<table><tr><td>Shade</td><td>Warm Gold</td></tr></table>"}
    assert variant_supported("Rose", "fragrance", record)
    assert variant_supported("Warm Gold", "shade", record)
    assert variant_supported("mild peppery", "flavour", record)
    assert variant_supported("Lavender", "fragrance", record, "Scent: Lavender")
    assert not variant_supported("Pepper", "fragrance", record)
    assert not variant_supported("one two three four five", "other", record)


def test_labelled_measures_require_axis_and_adjacent_unit():
    sources = ["Height: 50cm. Width 20 cm. Length: 9 cm. Net weight: 450 g."]
    assert labelled_measure("450", "g", ("weight", "net weight"), sources) == (True, "g")
    assert labelled_measure("50", "cm", ("height",), sources) == (True, "cm")
    assert labelled_measure("9", "cm", ("depth", "deep"), sources) == (False, "")
    assert labelled_measure("450", "kg", ("weight", "net weight"), sources) == (True, "g")
    assert labelled_measure("20", "cm", ("mass",), sources) == (False, "")
    assert labelled_measure("9", "cm", ("depth",), ["Depth 5 cm, Length 9 cm."]) == (False, "")
    assert labelled_measure("50", "cm", ("height",), ["Height: 50, measured on the pack."]) == (True, "")


def test_bracket_after_binds_dimension_labels_only_when_requested():
    line = "dimensions: 40.5 cm (length) x 50 cm (width) x 61 cm (height)"
    sources = [line]
    assert labelled_measure("50", "cm", ("width",), sources) == (False, "")
    assert labelled_measure("50", "cm", ("width",), sources, bracket_after=True) == (True, "cm")
    assert labelled_measure("61", "cm", ("height",), sources, bracket_after=True) == (True, "cm")
    assert labelled_measure("40.5", "cm", ("depth",), sources, bracket_after=True) == (False, "")
    assert labelled_measure("40.5", "cm", ("length",), sources) == (True, "cm")
    assert labelled_measure("50", "cm", ("width",), sources, bracket_after=False) == (False, "")


def test_value_ending_in_a_generic_word_is_dropped_even_with_a_cue():
    # "intense colour" sits in a sentence that has the cue "colour" (the value itself), so only
    # the end-word rule drops it; "Rose" with the same cue sentence is kept.
    record = {"Product Name": "Acme Balm", "Product Description": "It delivers an intense colour. Shade: Rose."}
    assert not variant_supported("intense colour", "shade", record)
    assert variant_supported("Rose", "shade", record)


def test_variant_evidence_needs_whole_words():
    # "Red" once matched inside "Prepared" because normalise removes spaces.
    record = {"Product Name": "Acme Soup Mixed Berries", "Specifications":
              "<table><tr><td>Preparation State</td><td>Prepared</td></tr></table>",
              "Product Description": "A rosehip flavour soup."}
    assert not variant_supported("Red", "shade", record)
    assert not variant_supported("Rose", "flavour", record)
    assert variant_supported("Mixed Berries", "flavour", record)
    assert variant_supported("rosehip", "flavour", record)


def test_labelled_measure_join_units_matches_one_digit_values_with_a_space():
    from dischem.evidence import labelled_measure

    labels = ("weight", "net weight")
    assert labelled_measure("9", "kg", labels, ["Weight: 9 kg."]) == (False, "")  # the old behaviour stays
    assert labelled_measure("9", "kg", labels, ["Weight: 9 kg."], join_units=True) == (True, "kg")
    assert labelled_measure("9", "kg", labels, ["Weight: 19 kg."], join_units=True) == (False, "")
    # A bare labelled number was already accepted without a unit; join_units never invents one.
    assert labelled_measure("9", "kg", labels, ["Weight: 9 boxes of 1 kg."], join_units=True) == (True, "")
