"""Additional evidence checks used only by opt-in structured switches."""

import re
from collections import Counter

from dischem.gate import grounded, normalise
from dischem.parse import parse_spec_table

_CUES = {
    "flavour": ("flavour", "flavor", "flavoured", "taste"),
    "fragrance": ("fragrance", "scent", "scented", "aroma"),
    "shade": ("shade", "colour", "color", "tone"),
}
_END_WORDS = {"notes", "fragrance", "colour", "color", "finish", "texture"}
_NUMBER = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?(?!\d)")
_ADJACENT_UNIT = re.compile(r"^\s*([a-zA-Z]+)\b")
_MEASURE_UNITS = {"g", "gram", "grams", "kg", "kilogram", "kilograms", "mg", "cm", "mm",
                  "m", "metre", "metres", "meter", "meters", "in", "inch", "inches", "lb", "lbs"}
_ALL_LABELS = re.compile(
    r"\b(?:net weight|nett weight|net wt|weight|mass|weighs|height|high|tall|width|wide|"
    r"depth|deep|length|long)\b", re.IGNORECASE
)
_EXTRA_BRACKET_LABELS = re.compile(r"\bnet\s+mass\b", re.IGNORECASE)


def _words(text: str) -> list[str]:
    """Normalised whole words, so that "Red" never matches inside "Prepared"."""
    return [word for word in (normalise(part).strip(".") for part in re.split(r"[\s,;:()&+/]+", text or ""))
            if word]


def _contains(needle: list[str], text: str) -> bool:
    """True when the words of `needle` occur in `text` as a run of whole words."""
    hay = _words(text)
    return any(hay[i:i + len(needle)] == needle for i in range(len(hay) - len(needle) + 1))


def variant_supported(value: str, slot: str, record: dict, pack_text: str = "") -> bool:
    words = value.split()
    if not words or len(words) > 4 or words[-1].casefold().strip(".,;:!?") in _END_WORDS:
        return False
    needle = _words(value)
    if not needle:
        return False
    if _contains(needle, record.get("Product Name", "")):
        return True
    if any(_contains(needle, spec_value)
           for _, spec_value in parse_spec_table(record.get("Specifications", ""))):
        return True
    cues = _CUES.get(slot, tuple(word for group in _CUES.values() for word in group))
    for source in (record.get("Short Description", ""), record.get("Product Description", ""), pack_text):
        for sentence in re.split(r"(?<=[.!?])\s+|\n", source or ""):
            if _contains(needle, sentence) and re.search(
                r"\b(?:" + "|".join(cues) + r")\b", sentence, re.IGNORECASE
            ):
                return True
    return False


def labelled_measure(value: str, unit: str, labels: tuple[str, ...], sources: list[str],
                     bracket_after: bool = False, join_units: bool = False) -> tuple[bool, str]:
    """Require a labelled number; retain a unit only when printed next to that number.

    `grounded` matches a value of 3 characters or fewer ("9kg") only as a whole token, so "9 kg" in the
    source never matched. With `join_units` (the post-stage re-check only, so call A and call B do not
    change) the number and its unit are also matched with the space removed.
    """
    if not re.fullmatch(r"\d+(?:[.,]\d+)?", value):
        return False, ""
    wanted = value.replace(",", ".")
    for source in sources:
        for line in re.split(r"(?<=[.!?])\s+|\n", source):
            found_labels = list(_ALL_LABELS.finditer(line))
            if bracket_after:
                found_labels.extend(_EXTRA_BRACKET_LABELS.finditer(line))
            if not found_labels:
                continue
            for match in _NUMBER.finditer(line):
                if match.group().replace(",", ".") != wanted:
                    continue
                label_after = ""
                has_bracket_label = False
                if bracket_after:
                    tail = line[match.end():]
                    unit_match = _ADJACENT_UNIT.match(tail)
                    if unit_match and unit_match.group(1).casefold() in _MEASURE_UNITS:
                        tail = tail[unit_match.end():]
                    bracket = re.match(r"\s*\(\s*([A-Za-z ]+)\s*\)", tail)
                    if bracket:
                        has_bracket_label = True
                        label_after = bracket.group(1).strip().casefold()
                nearest_label = label_after
                if has_bracket_label and nearest_label not in labels:
                    continue
                if not has_bracket_label:
                    nearest = min(found_labels, key=lambda item: min(abs(match.start() - item.end()),
                                                                      abs(item.start() - match.end())))
                    nearest_label = nearest.group().casefold()
                if nearest_label not in labels:
                    continue
                next_word = _ADJACENT_UNIT.match(line[match.end():])
                printed = next_word.group(1) if next_word and next_word.group(1).casefold() in _MEASURE_UNITS \
                    else ""
                if not grounded(f"{value} {printed}".strip(), [line]) and not (
                        join_units and printed and
                        grounded(f"{value}{printed}", [re.sub(r"(?<=\d)\s+(?=[A-Za-z])", "", line)])):
                    continue
                if printed:
                    # The source spelling wins over a model unit that disagrees or is absent.
                    return True, unit if unit and normalise(unit) == normalise(printed) else printed
                return True, ""
    return False, ""


_QUANTITY = re.compile(
    r"\d+(?:[.,]\d+)?\s*(?:x\b|ml\b|l\b|ltr\b|litres?\b|g\b|gr?ms?\b|grams?\b|kg\b|mg\b|mcg\b|cm\b|mm\b|m\b|oz\b|"
    r"s\b|'s\b|pack\b|pk\b|caps(?:ules)?\b|tabs?\b|tablets?\b|sachets?\b|pieces?\b|pcs\b|sheets?\b|"
    r"wipes?\b|pairs?\b|units?\b|inch(?:es)?\b|\"|ft\b|feet\b|watts?\b|w\b|v\b|mah\b|lbs?\b)|"
    r"^\s*\d+(?:[.,]\d+)?\s*$",
    re.IGNORECASE,
)
_CATEGORY_KEYS = ("category_group", "T_DEPARTMENT", "T_CATEGORY", "T_BMC", "T_ARTICLE_CATEGORY")
NAME_VARIANT_SLOTS = ("shade", "flavour", "fragrance", "other")
NAME_VARIANT_PER_SLOT = 2


def _has_run(words: list[str], run: list[str]) -> bool:
    """True when `run` appears as consecutive whole words inside `words`."""
    size = len(run)
    return size > 0 and any(words[start:start + size] == run for start in range(len(words) - size + 1))


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def name_variant_reason(value: object, record: dict) -> str:
    """Why a call D value is refused ("" when it is accepted). Call D may only copy from the name."""
    if not isinstance(value, str) or not value.strip():
        return "empty"
    needle = _words(value)
    if not needle:
        return "empty"
    # Count the words as `_words` splits them, so "Cherry,Red,Matte,Gloss,Shine" is long.
    if len(value.split()) > 4 or len(needle) > 4:
        return "long"
    name = record.get("Product Name", "")
    # The value must be the name's own text (case aside), not a run rebuilt with other punctuation.
    surface = re.compile(r"(?<!\w)" + r"\s+".join(re.escape(part) for part in value.split()) + r"(?!\w)",
                         re.IGNORECASE)
    if not _contains(needle, name) or not surface.search(name):
        return "not_in_name"
    if needle == _words(name):
        return "whole_name"
    brand = _words(record.get("T_BRAND", ""))
    # Any brand word of three or more letters ("Acme" of the brand "Acme Labs") is a brand value.
    # K25 hygiene (1 Test value equal to the brand): also a value made only of brand words ("GU", "M" of "M&S"),
    # a value that holds the whole brand ("M&S Sweet"), or the brand with other spacing ("Baby Care", "BabyCare").
    if brand and (any(word in brand for word in needle if len(word) >= 3)
                  or all(word in brand for word in needle)
                  or _has_run(needle, brand)
                  or "".join(needle) == "".join(brand)):
        return "brand"
    if _QUANTITY.search(value):
        return "quantity"
    category = {_stem(word) for key in _CATEGORY_KEYS for word in _words(record.get(key, ""))}
    if all(_stem(word) in category for word in needle):
        return "category"
    return ""


def accept_name_variants(parsed: object, record: dict,
                         per_slot: int = NAME_VARIANT_PER_SLOT) -> tuple[dict[str, list[str]], Counter]:
    """Keep the call D values that pass `name_variant_reason`, at most `per_slot` per slot, no repeats."""
    outcome: Counter = Counter()
    accepted: dict[str, list[str]] = {slot: [] for slot in NAME_VARIANT_SLOTS}
    if not isinstance(parsed, dict):
        outcome["parse"] += 1
        return accepted, outcome
    seen: set[str] = set()
    for slot in NAME_VARIANT_SLOTS:
        values = parsed.get(slot, [])
        values = [values] if isinstance(values, str) else values if isinstance(values, list) else []
        for value in values:
            if isinstance(value, str) and not value.strip():
                continue  # an empty string is the model's way of saying "none"
            reason = name_variant_reason(value, record)
            key = normalise(value) if isinstance(value, str) else ""
            if not reason and key in seen:
                reason = "duplicate"
            if not reason and len(accepted[slot]) >= per_slot:
                reason = "slot_full"
            if reason:
                outcome[f"refused_{reason}"] += 1
                continue
            seen.add(key)
            accepted[slot].append(value.strip())
            outcome[f"accepted_{slot}"] += 1
    return accepted, outcome
