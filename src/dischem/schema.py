"""Submission columns and their official empty shapes."""

import json
import sys

COLUMNS = (
    "article_id",
    "online_name",
    "short_description",
    "long_description",
    "ingredient_information",
    "storage_instructions",
    "variant_attributes",
    "product_specifications",
    "weight",
    "dimensions",
    "nutritional_information",
)

EMPTY = {
    "online_name": "",
    "short_description": "",
    "long_description": "",
    "ingredient_information": [],
    "storage_instructions": [],
    "variant_attributes": {"shade": [], "flavour": [], "fragrance": [], "other": []},
    "product_specifications": {
        "pack_size": {"value": "", "unit": ""},
        "application_area": [],
        "packaging_type": "",
        "packaging_material": [],
        "other": [],
    },
    "weight": {"value": "", "unit": ""},
    "dimensions": {"height": "", "width": "", "depth": "", "unit": ""},
    "nutritional_information": {
        "serving_size": {"value": "", "unit": ""},
        "per_100g": {},
        "per_serving": {},
    },
}

STRUCTURED = tuple(name for name in EMPTY if not isinstance(EMPTY[name], str))


def blocked_fields(do_not_predict_json: str) -> set[str]:
    """Return only output field names from a JSON array of blocked names."""
    if not do_not_predict_json or not do_not_predict_json.strip():
        return set()
    try:
        names = json.loads(do_not_predict_json)
    except ValueError:
        names = None
    if not isinstance(names, list):
        # Fail closed: a list we cannot read might block any field, so block every structured one.
        print(
            f"WARNING: unreadable do_not_predict_fields {do_not_predict_json[:80]!r}; blocking all structured fields",
            file=sys.stderr,
        )
        return set(STRUCTURED)
    return {name for name in names if isinstance(name, str) and name in EMPTY}
