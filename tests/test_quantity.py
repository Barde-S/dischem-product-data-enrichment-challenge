from dischem.quantity import Quantity, find_quantities, name_pack_size


def test_find_quantities_and_spans():
    source = "411g 200ml 4,8g 6.2kg 8 FL OZ/236 ml 4 Pack 150g 100 ML"
    found = find_quantities(source)
    assert [(item.value, item.unit) for item in found] == [
        ("411", "g"),
        ("200", "ml"),
        ("4.8", "g"),
        ("6.2", "kg"),
        ("8", "fl oz"),
        ("236", "ml"),
        ("4", "pack"),
        ("150", "g"),
        ("100", "ml"),
    ]
    assert [source[item.span[0] : item.span[1]] for item in found] == [
        "411g",
        "200ml",
        "4,8g",
        "6.2kg",
        "8 FL OZ",
        "236 ml",
        "4 Pack",
        "150g",
        "100 ML",
    ]
    assert find_quantities("SPF 30 and 3-In-1 and 12") == []
    assert find_quantities("") == []


def test_name_pack_size_conflict_and_equivalent_units():
    assert name_pack_size("Example Lotion 200ml") == Quantity("200", "ml", (15, 20))
    assert name_pack_size("Example 150g and 200g") is None
    assert name_pack_size("Example 8 FL OZ/236 ml") == Quantity("236", "ml", (16, 22))
    assert name_pack_size("Example 4 Pack") == Quantity("4", "pack", (8, 14))
    assert name_pack_size("Example SPF 30") is None
