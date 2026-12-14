from dischem.gate import grounded, normalise


def test_normalise_and_grounding():
    assert normalise(" 4,8 g / 100 ML! ") == "4.8g100ml"
    assert grounded("236 ml", ["8 FL OZ/236ml"])
    assert grounded("236 ml", ["no amount here", "8 FL OZ/236ml"])
    assert grounded("4.8g", ["4,8 g"])
    assert not grounded("", ["any source"])
    assert not grounded("200 ml", ["100ml", "SPF 30"])


def test_unit_synonyms_accents_ampersands_and_short_words():
    assert normalise("100 millilitre") == normalise("100ml") == normalise("100 ml")
    assert normalise("100 millilitre (ml)") == normalise("100ml")
    assert normalise("2 grams") == normalise("2g")
    assert normalise("1 kilogram") == normalise("1kg")
    assert normalise("3 litres") == normalise("3l")
    assert normalise("8 fluid ounces") == normalise("8 fl oz")
    assert normalise("Crème & Honey-Lemon/Soap") == normalise("Creme and Honey Lemon Soap")
    assert grounded("ml", ["100 ml"])
    assert not grounded("ml", ["100ml"])
    assert not grounded("yes", ["yesterday"])
