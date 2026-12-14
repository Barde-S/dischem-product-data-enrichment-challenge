"""Named, opt-in changes to the upload 3 pipeline."""

SWITCHES = frozenset({
    "variant_evidence", "other_append", "serving_size_json", "labelled_measures",
    "long_gate", "fallback_headers", "filler_text", "weight_from_name",
    "salvage_json", "weight_from_pack_size", "weight_from_pack_text", "variant_from_name",
    "pack_size_count_name", "rich_template_text", "rich_template_short", "save_replies",
    "long_cut", "pack_repeat_keep", "other_more", "long_cap1000",
    "storage_from_text", "ingredients_section", "measure_label_fix", "spec_weight_names",
    "long_cap1200", "weight_from_description",
    "short_rewrite", "measure_unit_values", "short_clean",
    "variant_name_call", "variant_name_only",
    "variant_name_no_other", "variant_name_cap3",
})

# Switches that change only what call D keeps; without call D they would do nothing.
NEEDS_VARIANT_NAME_CALL = frozenset({"variant_name_no_other", "variant_name_cap3"})


def parse_switches(text: str) -> frozenset[str]:
    selected = frozenset(part.strip() for part in text.split(",") if part.strip())
    unknown = selected - SWITCHES
    if unknown:
        raise SystemExit(f"unknown switches: {', '.join(sorted(unknown))}; valid: {', '.join(sorted(SWITCHES))}")
    orphans = selected & NEEDS_VARIANT_NAME_CALL
    if orphans and "variant_name_call" not in selected:
        raise SystemExit(f"switches {', '.join(sorted(orphans))} need variant_name_call")
    return selected
