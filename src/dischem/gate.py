"""Format-insensitive checks against evidence from the same record."""

import re
import unicodedata

_UNITS = {
    "millilitres": "ml",
    "millilitre": "ml",
    "milliliters": "ml",
    "milliliter": "ml",
    "grams": "g",
    "gram": "g",
    "kilograms": "kg",
    "kilogram": "kg",
    "litres": "l",
    "litre": "l",
    "liters": "l",
    "liter": "l",
    "fluid ounces": "floz",
    "fluid ounce": "floz",
    "fl oz": "floz",
}
_UNIT_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(x) for x in sorted(_UNITS, key=len, reverse=True)) + r")\b"
)


def _words(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text or "").casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    text = text.replace("&", " and ").replace("-", " ").replace("/", " ")
    text = _UNIT_RE.sub(lambda match: _UNITS[match.group()], text)
    return re.sub(r"\b(ml|g|kg|l|floz)\s*\(\s*\1\s*\)", r"\1", text)


def normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9.%]", "", _words(text))


def grounded(value: str, sources: list[str]) -> bool:
    needle = normalise(value)
    if not needle:
        return False
    if len(needle) <= 3:
        return any(needle in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?%?", _words(source)) for source in sources)
    return any(needle in normalise(source) for source in sources)
