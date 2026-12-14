"""Evidence-only prompts and safe template examples for text extraction."""

import json
from copy import deepcopy

from dischem.evidence import _contains, _words
from dischem.gate import grounded
from dischem.parse import clean_text, parse_spec_table, split_sections, usable
from dischem.schema import blocked_fields

OTHER_ATTRIBUTES = frozenset(
    {
        "certification",
        "recyclable_packaging",
        "skin_type",
        "hair_type",
        "skin_condition",
        "spf",
        "preparation_state",
        "finish",
        "coverage",
        "product_type",
        "colour",
        "material",
    }
)
EXTRA_OTHER_ATTRIBUTES = frozenset({"model", "fabric_composition", "safety_certification",
                                    "installation_type", "fragrance_type"})
LIST_SLOTS = (
    "ingredient_information",
    "variant_shade",
    "variant_flavour",
    "variant_fragrance",
    "variant_other",
    "storage_instructions",
    "packaging_material",
    "application_area",
)
SLOTS = LIST_SLOTS + ("packaging_type", "other", "pack_size")
FIELD_RULES = (
    "Use only facts stated in this exact record or its pack text. If absent or conflicting, leave the slot empty. "
    "Keep named ingredients in the source wording and order; never invent a full declaration. "
    "Keep shade, flavour and fragrance separate. Preserve qualifiers, quantities and units. "
    "Use and storage need supplied wording. Do not infer safety, suitability, efficacy or free-from claims. "
    "For other, use only these attributes: " + ", ".join(sorted(OTHER_ATTRIBUTES)) + ". "
    "Use recyclable_packaging=Yes only when the text says recyclable. "
    "Never use a sibling product, outside knowledge, or an unsupported value."
)


def record_text(record: dict) -> str:
    """Only columns approved as evidence for the text-only stage."""
    lines = []
    for key in (
        "Product Name",
        "T_BRAND",
        "category_group",
        "T_DEPARTMENT",
        "T_CATEGORY",
        "T_BMC",
        "T_ARTICLE_CATEGORY",
    ):
        value = clean_text(record.get(key, ""))
        if value:
            lines.append(f"{key}: {value}")
    for key in ("Short Description", "Product Description"):
        sections = split_sections(record.get(key, ""))
        for name, body in sections.items():
            if body:
                lines.append(f"{key} {name}: {body}" if name else f"{key}: {body}")
    for attribute, value in parse_spec_table(record.get("Specifications", "")):
        lines.append(f"Specification {attribute}: {value}")
    return "\n".join(lines)


def select_examples(record: dict, templates: list[tuple[dict, dict]], k: int = 2) -> list[tuple[dict, dict]]:
    own_id = str(record.get("record_id", ""))

    def key(pair: tuple[dict, dict]) -> tuple[int, str]:
        source = pair[0]
        score = 2 * (source.get("category_group") == record.get("category_group"))
        score += source.get("T_DEPARTMENT") == record.get("T_DEPARTMENT")
        return (-score, str(source.get("record_id", "")))

    return sorted((pair for pair in templates if str(pair[0].get("record_id", "")) != own_id), key=key)[:k]


def _json_cell(value: object) -> object:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return None
    return value


def filter_example(template_input: dict, template_output: dict,
                   switches: frozenset[str] = frozenset()) -> dict:
    """Keep only example reference atoms supported by its own input text."""
    source = record_text(template_input)
    result = {key: template_output.get(key, "") for key in ("short_description", "long_description")}
    for field in ("ingredient_information", "storage_instructions"):
        values = _json_cell(template_output.get(field))
        result[field] = (
            [v for v in values if isinstance(v, str) and grounded(v, [source])]
            if isinstance(values, list)
            else []
        )
    variants = _json_cell(template_output.get("variant_attributes"))
    variants = variants if isinstance(variants, dict) else {}
    for key in ("shade", "flavour", "fragrance", "other"):
        values = variants.get(key, [])
        result[f"variant_{key}"] = (
            [v for v in values if isinstance(v, str) and grounded(v, [source])]
            if isinstance(values, list)
            else []
        )
    specs = _json_cell(template_output.get("product_specifications"))
    specs = specs if isinstance(specs, dict) else {}
    for key in ("application_area", "packaging_material"):
        values = specs.get(key, [])
        result[key] = (
            [v for v in values if isinstance(v, str) and grounded(v, [source])]
            if isinstance(values, list)
            else []
        )
    value = specs.get("packaging_type", "")
    result["packaging_type"] = value if isinstance(value, str) and grounded(value, [source]) else ""
    result["other"] = [
        deepcopy(item)
        for item in specs.get("other", [])
        if isinstance(item, dict)
        and item.get("attribute") in (OTHER_ATTRIBUTES | EXTRA_OTHER_ATTRIBUTES
                                       if "other_append" in switches else OTHER_ATTRIBUTES)
        and isinstance(item.get("value"), str)
        and grounded(item["value"], [source])
    ]
    pack = specs.get("pack_size", {})
    result["pack_size"] = (
        deepcopy(pack)
        if isinstance(pack, dict)
        and pack.get("value")
        and grounded(f"{pack['value']} {pack.get('unit', '')}".strip(), [source])
        else {"value": "", "unit": ""}
    )
    return result


def empty_slots(row: dict, blocked: set[str], switches: frozenset[str] = frozenset()) -> list[str]:
    slots = []
    if "ingredient_information" not in blocked and not row["ingredient_information"]:
        slots.append("ingredient_information")
    if "variant_attributes" not in blocked:
        slots.extend(f"variant_{key}" for key, values in row["variant_attributes"].items() if not values)
    if "storage_instructions" not in blocked and not row["storage_instructions"]:
        slots.append("storage_instructions")
    if "product_specifications" not in blocked:
        specs = row["product_specifications"]
        slots.extend(
            key
            for key in ("packaging_type", "packaging_material", "application_area", "other")
            if not specs[key]
        )
        if not specs["pack_size"]["value"]:
            slots.append("pack_size")
        if "other_append" in switches and "other" not in slots:
            slots.append("other")
    if "labelled_measures" in switches:
        if "weight" not in blocked and not row["weight"]["value"]:
            slots.append("weight")
        if "dimensions" not in blocked and not any(row["dimensions"][axis]
                                                   for axis in ("height", "width", "depth")):
            slots.append("dimensions")
    return slots


def _examples(examples: list[tuple[dict, dict]], slots: list[str],
              switches: frozenset[str] = frozenset()) -> str:
    return "\n".join(
        "Example input:\n"
        + record_text(source)
        + "\nExample output:\n"
        + json.dumps({key: filtered[key] for key in slots if key in filtered}, ensure_ascii=False)
        for source, target in examples
        if (filtered := filter_example(source, target, switches))
    )


def _pack_block(pack_text: str) -> str:
    return (
        "\nPack text (transcribed from the product image; may contain reading errors):\n" + pack_text
        if pack_text else ""
    )


def prompt_structured(record: dict, examples: list[tuple[dict, dict]], rules_row: dict,
                      pack_text: str = "", switches: frozenset[str] = frozenset()) -> list[dict]:
    slots = empty_slots(rules_row, blocked_fields(record.get("do_not_predict_fields", "")), switches)
    shapes = {key: [] for key in slots if key in LIST_SLOTS or key == "other"}
    shapes.update({key: "" for key in slots if key == "packaging_type"})
    if "pack_size" in slots:
        shapes["pack_size"] = {"value": "", "unit": ""}
    if "weight" in slots:
        shapes["weight"] = {"value": "", "unit": ""}
    if "dimensions" in slots:
        shapes["dimensions"] = {"height": "", "width": "", "depth": "", "unit": ""}
    rules = FIELD_RULES if pack_text else FIELD_RULES.replace(" or its pack text", "")
    if "other_append" in switches:
        rules = rules.replace(", ".join(sorted(OTHER_ATTRIBUTES)),
                              ", ".join(sorted(OTHER_ATTRIBUTES | EXTRA_OTHER_ATTRIBUTES)))
    if "variant_evidence" in switches:
        rules += (" Variant values are the short names the product is sold as, usually in the product name "
                  "(a flavour, scent or shade name). Never use descriptive phrases such as 'fruity notes' "
                  "or 'intense colour' as variants.")
    if "labelled_measures" in switches:
        rules += (" For weight and dimensions, use only explicitly labelled values. "
                  "Never relabel length as depth; leave a unit empty unless printed next to its number.")
    return [
        {
            "role": "system",
            "content": rules + " Return one flat JSON object only. Use empty values when unsupported.",
        },
        {
            "role": "user",
            "content": _examples(examples, slots, switches)
            + "\nRecord ID (metadata only): "
            + str(record.get("record_id", ""))
            + "\nRecord:\n"
            + record_text(record)
            + _pack_block(pack_text)
            + "\nReturn only these slots: "
            + json.dumps(shapes),
        },
    ]


def prompt_text(
    record: dict, examples: list[tuple[dict, dict]], facts: dict, pack_text: str = "",
    pack_path: bool = False, switches: frozenset[str] = frozenset(), long_floor: int = 60,
    keeps_short: bool | None = None,
) -> list[dict]:
    # `keeps_short` is the caller's own test (the rules row keeps a supplied short description), so
    # the prompt and the check in text_stage always agree; the input field is only the default.
    if keeps_short is None:
        keeps_short = bool(usable(record.get("Short Description", "")))
    long_only = "long_gate" in switches and not pack_path and keeps_short
    example_text = _examples(examples, ["long_description"] if long_only else
                             ["short_description", "long_description"], switches)
    return [
        {
            "role": "system",
            "content": "Write neutral original product copy in UK English from the supplied record "
            + ("and its pack text " if pack_text else "")
            + "and verified facts only. "
            "Keep every qualifier and exact variant. No bullets or unsupported safety, health, efficacy or free-from claims. "
            + ("Use only claims stated in the record or its pack text. " if pack_path else "")
            + (f"Long: {long_floor} to 760 characters, start with the full product name. "
               "Return only JSON with a long_description string."
               if long_only else
               ("Short: 40 to 280 characters, a concise summary. Long: 90 to 760 characters, start with the full product name. "
                if pack_path else
                "Short: 90 to 280 characters, a concise summary. Long: 190 to 760 characters, start with the full product name. ")
               + "Do not repeat the short description as the opening of the long one. Return only JSON with "
               "short_description and long_description strings."),
        },
        {
            "role": "user",
            "content": example_text
            + "\nRecord ID (metadata only): "
            + str(record.get("record_id", ""))
            + "\nRecord:\n"
            + record_text(record)
            + _pack_block(pack_text)
            + "\nVerified facts:\n"
            + json.dumps(facts, ensure_ascii=False)
            + ('\nReturn {"long_description":"..."}.' if long_only else
               '\nReturn {"short_description":"...","long_description":"..."}.'),
        },
    ]


def prompt_short(record: dict, supplied: str, examples: list[tuple[dict, dict]]) -> list[dict]:
    """Call C: a neutral rewrite of a long or defective supplied short description.

    The input is only the name, the brand and the supplied short text, so every fact of the output
    is in the supplied record. Examples are template pairs whose reference short text is a
    rewrite of their supplied one (prompt examples come only from the 14 templates).
    """

    def block(source: dict, text: str) -> str:
        return (f"Name: {usable(source.get('Product Name', ''))}\nBrand: {usable(source.get('T_BRAND', ''))}\n"
                f"Supplied short description: {text}")

    # A blank line and a header between the examples and the record, the brand and
    # section headers named in the instructions, and a target length inside the 90 to 240 check.
    example_text = "\n\n".join(
        "Example input:\n" + block(source, usable(source.get("Short Description", "")))
        + "\nExample output:\n"
        + json.dumps({"short_description": usable(target.get("short_description", ""))}, ensure_ascii=False)
        for source, target in examples
    )
    return [
        {
            "role": "system",
            "content": "Rewrite the supplied short description of one product as a neutral short description "
            "in UK English: one or two complete sentences, about 120 to 215 characters. Keep the brand, the "
            "product type, the exact variant and every concrete product fact and qualifier. Remove hype, usage "
            "instructions, section headers, footnote marks and any incomplete last sentence, without guessing "
            "its missing words. Do not add any fact, number or claim that is not in the supplied name, brand "
            "or text. Return only JSON with a short_description string.",
        },
        {
            "role": "user",
            "content": (example_text + "\n\n" if example_text else "") + "Product to rewrite:\n"
            + block(record, supplied) + '\nReturn only {"short_description": "..."}',
        },
    ]


VARIANT_SLOTS = ("shade", "flavour", "fragrance", "other")


def variant_examples(templates: list[tuple[dict, dict]], own_id: str = "", positives: int = 3,
                     negatives: int = 1) -> list[tuple[dict, dict]]:
    """Template pairs for call D (prompt examples come only from the 14 template pairs).

    A positive example has at least one reference variant value, and every one of its values is a run of
    words in its own product name, so the example teaches "copy from the name" and nothing else. A
    negative example has no reference variant value. The record itself is never its own example."""
    chosen_pos, chosen_neg = [], []
    for source, target in sorted(templates, key=lambda pair: str(pair[0].get("record_id", ""))):
        if str(source.get("record_id", "")) == own_id or "variant_attributes" in blocked_fields(
                source.get("do_not_predict_fields", "")):
            continue
        variants = _json_cell(target.get("variant_attributes"))
        if not isinstance(variants, dict):
            continue
        values = {slot: [v for v in variants.get(slot, []) if isinstance(v, str) and v.strip()]
                  for slot in VARIANT_SLOTS}
        flat = [value for slot in VARIANT_SLOTS for value in values[slot]]
        name = source.get("Product Name", "")
        if flat and all(_words(value) and _contains(_words(value), name) for value in flat):
            if len(chosen_pos) < positives:
                chosen_pos.append((source, values))
        elif not flat and len(chosen_neg) < negatives:
            chosen_neg.append((source, values))
    return chosen_pos + chosen_neg


def prompt_variants(record: dict, examples: list[tuple[dict, dict]]) -> list[dict]:
    """Call D: name, brand and category only; the reply copies variant words from the name."""

    def block(source: dict) -> str:
        category = " > ".join(part for part in (usable(source.get(key, "")) for key in
                                                ("T_DEPARTMENT", "T_CATEGORY", "T_BMC")) if part)
        return (f"Name: {usable(source.get('Product Name', ''))}\nBrand: {usable(source.get('T_BRAND', ''))}\n"
                f"Category: {category}")

    # K22: the four empty keys cost about 20 of the 32 output tokens per reply, and decoding is most of the
    # call D time (projected 173.3 min against the 172 gate). So a reply holds only the slots with a value.
    example_text = "\n\n".join(
        "Example input:\n" + block(source) + "\nExample output:\n"
        + json.dumps({slot: values[slot] for slot in VARIANT_SLOTS if values.get(slot)}, ensure_ascii=False)
        for source, values in examples
    )
    return [
        {
            "role": "system",
            "content": "Find the variant of one product in its name. A variant is the name of the shade "
            "(a colour or tone), flavour, fragrance or scent, or another variant name such as a style, "
            "type or edition that tells this product apart from others in the same range. Copy each value "
            "exactly as it is written in the name, at most four words. When the name lists several flavours, "
            "shades or fragrances, give each one as its own value. Never return the brand, the product type, "
            "a size, a weight, a volume or a pack count. Return only a JSON object with the slots shade, "
            "flavour, fragrance and other that have a value, each a list of strings; return {} when the name "
            "has no variant.",
        },
        {
            "role": "user",
            "content": (example_text + "\n\n" if example_text else "") + "Product:\n" + block(record)
            + "\nReturn only the JSON object.",
        },
    ]
