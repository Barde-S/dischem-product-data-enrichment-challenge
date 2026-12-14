"""Deterministic enrichment from one supplied input record."""

import re
from copy import deepcopy

from dischem.parse import (
    clean_text,
    parse_nutrition,
    parse_serving_size,
    parse_spec_table,
    split_sections,
    usable,
)
from dischem.quantity import find_quantities, name_pack_size
from dischem.schema import EMPTY, blocked_fields


def _parts(value: str) -> list[str]:
    return [part for item in value.split(",") if (part := usable(item))]


def _amount(value: str) -> dict[str, str]:
    value = usable(value)
    match = re.fullmatch(r"([+-]?\d+(?:[.,]\d+)?)\s*(.*)", value)
    if not match:
        return {"value": value, "unit": ""} if value else {"value": "", "unit": ""}
    return {"value": match.group(1).replace(",", "."), "unit": usable(match.group(2))}


def _attribute(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _sentences(value: str) -> list[str]:
    return [
        sentence.rstrip(".!? ") + "."
        for piece in re.split(r"(?<=[.!?])\s+", value)
        if (sentence := usable(piece))
    ]


def rules_row(record: dict, switches: frozenset[str] = frozenset()) -> dict:
    row = {"article_id": str(record.get("record_id") or "")}
    row.update(deepcopy(EMPTY))
    row["online_name"] = usable(record.get("Product Name", ""))
    row["short_description"] = usable(record.get("Short Description", ""))

    description = record.get("Product Description", "")
    if usable(description):
        sections = split_sections(description)
        if "fallback_headers" in switches:
            # Without headers, bullet items would run together ("Long lasting Vegan formula"), so
            # each bullet line ends with a full stop unless it already ends in punctuation. This
            # copy of the sections is used for the long text only; storage keeps `sections`.
            stopped = "\n".join(
                f"{line}." if line.lstrip().startswith("•") and line.rstrip()[-1] not in ".!?:;" else line
                for line in description.splitlines()
            )
            long_sections = split_sections(stopped)
            bodies = [long_sections.get("", "")] + [body for name, body in long_sections.items()
                                                    if name and name != "Specifications"]
            text = " ".join(body if body[-1] in ".!?:;" else f"{body}." for body in bodies if body)
            row["long_description"] = re.sub(r"(?<!\w)\*+|\*+(?!\w)", "", clean_text(text))
        else:
            row["long_description"] = clean_text(
                " ".join(
                    [sections.get("", "")]
                    + [f"{name}: {body}" for name, body in sections.items() if name and name != "Specifications"]
                )
            )
        storage = sections.get("Storage", "")
        if storage:
            row["storage_instructions"] = _sentences(storage)

    nutrition = parse_nutrition(record.get("Nutritional Information", ""))
    if nutrition:
        row["nutritional_information"].update(nutrition)
    if "serving_size_json" in switches:
        serving = parse_serving_size(record.get("Nutritional Information", ""))
        if serving:
            row["nutritional_information"]["serving_size"] = serving

    specs = row["product_specifications"]
    variant = row["variant_attributes"]
    for attribute, value in parse_spec_table(record.get("Specifications", "")):
        key = attribute.casefold()
        if key == "pack size":
            specs["pack_size"] = _amount(value)
        elif key == "weight":
            row["weight"] = {"value": value, "unit": ""}
        elif key in {"height", "width", "depth"}:
            row["dimensions"][key] = value
        elif key == "packaging type":
            specs["packaging_type"] = value
        elif key == "packaging material":
            specs["packaging_material"] = _parts(value)
        elif key == "application area":
            specs["application_area"] = _parts(value)
        elif key == "certifications":
            specs["other"].extend({"attribute": "certification", "value": item} for item in _parts(value))
        elif key == "recyclable packaging":
            specs["other"].append({"attribute": "recyclable_packaging", "value": value})
        elif key in {"colour", "shade"}:
            variant["shade"].append(value)
        elif key in {"flavour", "fragrance"}:
            variant[key].append(value)
        elif key == "serving size":
            row["nutritional_information"]["serving_size"] = _amount(value)
        else:
            specs["other"].append({"attribute": _attribute(attribute), "value": value})

    if not specs["pack_size"]["value"]:
        quantity = name_pack_size(row["online_name"])
        if quantity:
            specs["pack_size"] = {"value": quantity.value, "unit": quantity.unit}

    if "weight_from_name" in switches and not row["weight"]["value"] and \
            "weight" not in blocked_fields(record.get("do_not_predict_fields", "")):
        masses = [q for q in find_quantities(row["online_name"])
                  if q.unit in {"g", "gram", "grams", "kg", "kilogram", "kilograms"}]
        if len(masses) == 1:
            quantity = masses[0]
            row["weight"] = {"value": quantity.value,
                             "unit": "kg" if quantity.unit.startswith("k") else "g"}

    for field in blocked_fields(record.get("do_not_predict_fields", "")):
        row[field] = deepcopy(EMPTY[field])
    return row
