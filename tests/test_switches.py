import pytest

from dischem.switches import SWITCHES, parse_switches


def test_parse_switches_valid_empty_and_unknown():
    assert len(SWITCHES) == 33
    assert parse_switches("") == frozenset()
    assert parse_switches(" variant_evidence, other_append,variant_evidence ") == {
        "variant_evidence", "other_append"
    }
    with pytest.raises(SystemExit, match="valid:.*weight_from_name"):
        parse_switches("bad_switch")


def test_post_rules_are_registered_switches():
    from dischem.post import POST_SWITCHES

    assert POST_SWITCHES <= SWITCHES


def test_t15_switches_are_registered():
    assert {"long_cut", "pack_repeat_keep", "other_more", "long_cap1000"} <= SWITCHES


def test_t16_switches_are_registered():
    assert {"storage_from_text", "ingredients_section", "measure_label_fix", "spec_weight_names",
            "long_cap1200", "weight_from_description"} <= SWITCHES


def test_t17_switch_is_registered():
    from dischem.post import POST_SWITCHES

    assert "short_rewrite" in SWITCHES and "short_rewrite" not in POST_SWITCHES


def test_measure_unit_values_is_a_post_switch():
    from dischem.post import POST_SWITCHES

    assert "measure_unit_values" in SWITCHES and "measure_unit_values" in POST_SWITCHES


def test_short_clean_is_a_post_switch():
    from dischem.post import POST_SWITCHES

    assert "short_clean" in SWITCHES and "short_clean" in POST_SWITCHES


def test_call_d_option_switches_need_call_d():
    with pytest.raises(SystemExit, match="variant_name_no_other need variant_name_call"):
        parse_switches("short_clean,variant_name_no_other")
    with pytest.raises(SystemExit, match="variant_name_cap3 need variant_name_call"):
        parse_switches("variant_name_cap3")
    assert parse_switches("variant_name_call,variant_name_no_other,variant_name_cap3") == {
        "variant_name_call", "variant_name_no_other", "variant_name_cap3"}
