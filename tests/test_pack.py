"""Hand-checked image scope and pack evidence cases."""

from dischem.pack import clean_pack_text, clean_pack_text_with_count, image_scope, pack_adds_text


def record(name="Acme Candle 411g", description="", specifications=""):
    return {
        "record_id": "one", "Product Name": name, "Short Description": description,
        "Product Description": "", "Specifications": specifications,
    }


def row(pack=""):
    return {"product_specifications": {"pack_size": {"value": pack}}}


def test_none_duplicates_and_length_caps():
    source = record()
    assert clean_pack_text(source, ["NONE", "None.", " none ", " ... "]) == ""
    assert clean_pack_text(source, ["Brand\nFresh claim", "Brand\nAnother claim"]) == (
        "Brand\nFresh claim\n\nAnother claim"
    )
    assert len(clean_pack_text(source, ["x" * 1500])) == 1200
    # The record cap cuts at the last line break: the second image would end mid-token.
    assert clean_pack_text(source, ["a" * 1200, "b" * 1200]) == "a" * 1200


def test_caps_never_cut_a_number_in_half():
    source = record("Acme Candle")
    text = "x " * 599 + "411g"  # "411g" spans characters 1198 to 1201, across the 1,200 limit
    assert text[1198:1202] == "411g"
    cleaned = clean_pack_text(source, [text])
    assert "4" not in cleaned and cleaned.endswith("x")
    first, second = ("word " * 230).strip(), "y " * 423 + "411g"
    joined = first + "\n\n" + second
    assert joined[1997:2001] == "411g"  # spans the 2,000 record cap
    many = clean_pack_text(source, [first, second])
    assert len(many) <= 2000 and "4" not in many and many.endswith("y")


def test_conflict_needs_no_equal_input_quantity():
    two_masses = record("Acme Candle 411g with 50g refill")
    assert clean_pack_text(two_masses, ["NET WT 411g"]) == "NET WT 411g"
    assert "415" not in clean_pack_text(two_masses, ["NET WT 415g"])


def test_quantity_conflict_and_compatible_units():
    source = record()
    cleaned, removed = clean_pack_text_with_count(source, ["NET WT 415 g\nA warm scented candle"])
    assert "415" not in cleaned and "NET WT" in cleaned and removed == 1
    assert clean_pack_text(record("Acme Cream 500g"), ["NET WT 0.5 kg"]) == "NET WT 0.5 kg"
    assert clean_pack_text(source, ["415 ml liquid"]) == "415 ml liquid"
    assert clean_pack_text(record("Acme Candle"), ["415 g candle"]) == "415 g candle"
    spec = "<table><tr><td>Pack Size</td><td>411g</td></tr></table>"
    assert "415" not in clean_pack_text(record("Acme Candle", specifications=spec), ["415 g"])


def test_pack_adds_text_threshold_excludes_name_lines():
    source = record()
    assert not pack_adds_text(source, "Acme Candle 411g\nFresh")
    assert pack_adds_text(source, "Acme Candle 411g\nA warm scented candle for the living room.")


def test_image_scope_description_and_pack_size():
    records = [record(), record(description="A candle."), record(description="A candle.")]
    for index, item in enumerate(records):
        item["record_id"] = str(index)
    rows = [row(), row(), row("411")]
    assert image_scope(records, rows, "none") == {"0": False}
    assert image_scope(records, rows, "no_pack_size_first_image") == {"0": False, "1": True}
