"""Extract explicitly written net contents and pack counts."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Quantity:
    value: str
    unit: str
    span: tuple[int, int]


_QUANTITY = re.compile(
    r"(?<![\w-])(?P<value>\d+(?:[.,]\d+)?)\s*"
    r"(?P<unit>fl\s*oz|millilitres?|milliliters?|litres?|liters?|kilograms?|grams?|"
    r"packs?|pieces?|pcs|kg|mg|ml|g|l)\b",
    re.IGNORECASE,
)


def find_quantities(text: str) -> list[Quantity]:
    if not text:
        return []
    return [
        Quantity(match.group("value").replace(",", "."), match.group("unit").lower(), match.span())
        for match in _QUANTITY.finditer(text)
    ]


def _millilitres(quantity: Quantity) -> float | None:
    value = float(quantity.value)
    if quantity.unit.replace(" ", "") == "floz":
        return value * 29.5735
    if quantity.unit in {"ml", "millilitre", "millilitres", "milliliter", "milliliters"}:
        return value
    if quantity.unit in {"l", "litre", "litres", "liter", "liters"}:
        return value * 1000
    return None


def _grams(quantity: Quantity) -> float | None:
    value = float(quantity.value)
    if quantity.unit in {"g", "gram", "grams"}:
        return value
    if quantity.unit in {"kg", "kilogram", "kilograms"}:
        return value * 1000
    if quantity.unit == "mg":
        return value / 1000
    return None


# Public aliases for the image-stage conflict rule. Keep the old names for T4a callers.
millilitres = _millilitres
grams = _grams


def name_pack_size(name: str) -> Quantity | None:
    quantities = find_quantities(name)
    if not quantities:
        return None
    net = [item for item in quantities if _grams(item) is not None or _millilitres(item) is not None]
    if net:
        first = net[0]
        for item in net[1:]:
            a = _grams(first) if _grams(first) is not None else _millilitres(first)
            b = _grams(item) if _grams(item) is not None else _millilitres(item)
            if (_grams(first) is None) != (_grams(item) is None) or abs(a - b) > max(1, a * 0.01):
                return None
        return net[-1]
    return quantities[-1]
