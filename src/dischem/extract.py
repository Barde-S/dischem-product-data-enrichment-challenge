"""Parse model replies and keep only evidence-backed values in empty slots."""

import json
import re
from collections import defaultdict
from copy import deepcopy

from dischem.evidence import labelled_measure, variant_supported
from dischem.gate import grounded, normalise
from dischem.parse import usable
from dischem.prompts import EXTRA_OTHER_ATTRIBUTES, OTHER_ATTRIBUTES
from dischem.schema import EMPTY

# K17 uses the same sentence boundary rule. Populate the candidate allow-list only after K17.
OTHER_MORE_ATTRIBUTES = frozenset()
_SENTENCE_ABBREVIATIONS = frozenset({
    "approx", "e.g", "i.e", "etc", "dr", "no", "fl", "oz", "vs", "st", "mr", "mrs", "ms", "inc",
    "ltd", "co", "min", "max", "incl", "pp", "vol", "u.s", "u.k", "a.m", "p.m",
})
_WARNING_WORDS = re.compile(
    r"warning|caution|children|pregnan|allerg|consult|avoid|do not|not suitable|keep out of reach|"
    r"discontinue|irritat|external use|medical advice|broken skin|patch test|swallow|flammable|keep away|"
    r"stop use",
    re.IGNORECASE,
)


def cut_at_sentence_end(text: str, limit: int) -> str:
    """Return the last sentence ending at or before limit, or an empty string."""
    ends = []
    for match in re.finditer(r"[.!?](?=\s+[A-Z]|\s*$)", text):
        if match.end() > limit:
            break
        word = re.search(r"([\w.]+)$", text[:match.start()])
        word = word.group(1).casefold() if word else ""
        if word in _SENTENCE_ABBREVIATIONS or word.isdigit():
            continue
        ends.append(match.end())
    return text[:ends[-1]].strip() if ends else ""


def parse_json(reply: str) -> dict | None:
    reply = re.sub(r"```(?:json)?\s*|```", "", str(reply or ""), flags=re.IGNORECASE)
    for start, char in enumerate(reply):
        if char != "{":
            continue
        depth = 0
        quoted = escaped = False
        for end in range(start, len(reply)):
            c = reply[end]
            if quoted:
                if escaped:
                    escaped = False
                elif c == "\\":
                    escaped = True
                elif c == '"':
                    quoted = False
            elif c == '"':
                quoted = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        value = json.loads(reply[start : end + 1])
                    except ValueError:
                        break
                    if isinstance(value, dict):
                        return value
                    break
        else:
            # The object is never closed: the reply was cut at max_new_tokens. Every later "{" is
            # inside it, so a later match would be a nested value such as pack_size, not the reply
            # (job K11: a cut call A reply returned {"value": "", "unit": ""} and lost 23 ingredients).
            return None
    return None


def salvage_json(reply: str) -> dict | None:
    """The complete top-level pairs of a cut JSON object, or None. A value is kept only when a
    comma or the closing brace follows it, so a cut value ("12" from "125", a list without its
    closing bracket) is never kept."""
    text = re.sub(r"```(?:json)?\s*|```", "", str(reply or ""), flags=re.IGNORECASE)
    start = text.find("{")
    if start < 0:
        return None
    decoder = json.JSONDecoder()
    result = {}
    index = start + 1
    while True:
        try:
            index = _skip_space(text, index)
            key, index = decoder.raw_decode(text, index)
            index = _skip_space(text, index)
            if not isinstance(key, str) or text[index : index + 1] != ":":
                break
            value, index = decoder.raw_decode(text, _skip_space(text, index + 1))
        except ValueError:
            break
        index = _skip_space(text, index)
        if text[index : index + 1] not in {",", "}"}:
            break
        result[key] = value
        if text[index] == "}":
            break
        index += 1
    return result or None


def _skip_space(text: str, index: int) -> int:
    while index < len(text) and text[index].isspace():
        index += 1
    return index


def apply_structured(
    rules_row: dict, parsed: dict | None, sources: list[str], blocked: set[str] | None = None,
    record: dict | None = None, pack_text: str = "", switches: frozenset[str] = frozenset(),
) -> tuple[dict, dict]:
    row = deepcopy(rules_row)
    stats = {"kept": defaultdict(int), "dropped": defaultdict(int)}
    blocked = blocked or set()
    parsed = parsed if isinstance(parsed, dict) else {}

    def one(value: object, field: str, *, recyclable: bool = False) -> str:
        value = usable(value) if isinstance(value, str) else ""
        if not value:
            return ""
        valid = grounded(value, sources)
        if recyclable and normalise(value) == "yes":
            valid = valid and grounded("recyclable", sources)
        stats["kept" if valid else "dropped"][field] += 1
        return value if valid else ""

    def many(value: object, field: str, variant_slot: str = "") -> list[str]:
        if not isinstance(value, list):
            return []
        result = []
        seen = set()
        for item in value:
            if variant_slot and "variant_evidence" in switches and record is not None and \
                    isinstance(item, str) and not variant_supported(item, variant_slot, record, pack_text):
                stats["dropped"][field] += 1
                stats["dropped"]["variant_no_evidence"] += 1
                continue
            v = one(item, field)
            if not v:
                continue
            key = normalise(v)
            if key in seen:
                stats["dropped"][field] += 1
                stats["kept"][field] -= 1
                continue
            seen.add(key)
            result.append(v)
        return result

    for field in ("ingredient_information", "storage_instructions"):
        if field not in blocked and not row[field]:
            row[field] = many(parsed.get(field), field)
    if "variant_attributes" not in blocked:
        for key in row["variant_attributes"]:
            if not row["variant_attributes"][key]:
                row["variant_attributes"][key] = many(parsed.get(f"variant_{key}"), f"variant_{key}", key)
    if "product_specifications" not in blocked:
        specs = row["product_specifications"]
        for field in ("application_area", "packaging_material"):
            if not specs[field]:
                specs[field] = many(parsed.get(field), field)
        if not specs["packaging_type"]:
            specs["packaging_type"] = one(parsed.get("packaging_type"), "packaging_type")
        if (not specs["other"] or "other_append" in switches) and isinstance(parsed.get("other"), list):
            seen = {(item["attribute"], normalise(item["value"])) for item in specs["other"]} \
                if "other_append" in switches else set()
            for item in parsed["other"]:
                field = "other"
                allowed = OTHER_ATTRIBUTES | EXTRA_OTHER_ATTRIBUTES if "other_append" in switches \
                    else OTHER_ATTRIBUTES
                if "other_more" in switches:
                    allowed = allowed | OTHER_MORE_ATTRIBUTES
                if not isinstance(item, dict) or item.get("attribute") not in allowed:
                    stats["dropped"][field] += 1
                    continue
                value = one(item.get("value"), field, recyclable=item["attribute"] == "recyclable_packaging")
                if not value:
                    continue
                if item["attribute"] in OTHER_MORE_ATTRIBUTES and "other_more" in switches and \
                        value.casefold() in {"yes", "no", "true", "false"}:
                    stats["kept"][field] -= 1
                    stats["dropped"][field] += 1
                    continue
                key = (item["attribute"], normalise(value))
                if key in seen:
                    stats["dropped"][field] += 1
                    stats["kept"][field] -= 1
                    continue
                seen.add(key)
                specs["other"].append({"attribute": item["attribute"], "value": value})
        if not specs["pack_size"]["value"] and isinstance(parsed.get("pack_size"), dict):
            pack = parsed["pack_size"]
            value = usable(pack.get("value")) if isinstance(pack.get("value"), str) else ""
            unit = usable(pack.get("unit")) if isinstance(pack.get("unit"), str) else ""
            if value:
                match = grounded(f"{value} {unit}".strip(), sources)
                stats["kept" if match else "dropped"]["pack_size"] += 1
                if match:
                    specs["pack_size"] = {"value": value, "unit": unit}
    if "labelled_measures" in switches:
        if "weight" not in blocked and not row["weight"]["value"] and isinstance(parsed.get("weight"), dict):
            candidate = parsed["weight"]
            value = candidate.get("value", "")
            unit = candidate.get("unit", "")
            if isinstance(value, str) and value:
                valid, kept_unit = labelled_measure(value, unit if isinstance(unit, str) else "",
                                                    ("weight", "net weight", "nett weight", "net wt", "mass", "weighs"), sources)
                stats["kept" if valid else "dropped"]["weight"] += 1
                if valid:
                    row["weight"] = {"value": value.replace(",", "."), "unit": kept_unit}
        if "dimensions" not in blocked and not any(row["dimensions"][axis]
                                                   for axis in ("height", "width", "depth")) and \
                isinstance(parsed.get("dimensions"), dict):
            candidate = parsed["dimensions"]
            unit = candidate.get("unit", "")
            units = []
            for axis, labels in (("height", ("height", "high", "tall")),
                                 ("width", ("width", "wide")),
                                 ("depth", ("depth", "deep"))):
                value = candidate.get(axis, "")
                if not isinstance(value, str) or not value:
                    continue
                valid, kept_unit = labelled_measure(value, unit if isinstance(unit, str) else "",
                                                    labels, sources)
                stats["kept" if valid else "dropped"]["dimensions"] += 1
                if valid:
                    row["dimensions"][axis] = value.replace(",", ".")
                    units.append(kept_unit)
            if units and all(item == units[0] for item in units):
                row["dimensions"]["unit"] = units[0]
    for field in blocked:
        if field in EMPTY:
            row[field] = deepcopy(EMPTY[field])
    return row, {key: dict(value) for key, value in stats.items()}


_WORD = re.compile(r"[^\W\d_]+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_COMMON = frozenset({
    "about", "also", "been", "being", "both", "each", "from", "have", "into", "more", "most", "only",
    "other", "over", "such", "than", "that", "their", "them", "then", "there", "these", "they", "this",
    "those", "through", "under", "very", "what", "when", "where", "which", "while", "with", "your",
})  # common words of 4 or more letters that carry no claim


def _stem(word: str) -> str:
    return word[:5]


def ground_sentences(text: str, sources: list[str], share: float = 0.6) -> tuple[str, int]:
    """Keep the sentences whose content words are mostly found in the sources (pack path).

    A content word has at least 4 letters and is not a common function word. It counts as found
    when a source word has the same first 5 letters ("moisturises" and "moisturise"). Returns the
    kept text and the number of sentences dropped. The number gate in `apply_text` still applies.
    """
    stems = {_stem(word) for source in sources for word in _WORD.findall(source.casefold())}
    kept, dropped = [], 0
    for sentence in _SENTENCE.split(text.strip()):
        words = [w for w in _WORD.findall(sentence.casefold()) if len(w) >= 4 and w not in _COMMON]
        if words and sum(_stem(w) in stems for w in words) >= share * len(words):
            kept.append(sentence)
        elif sentence:
            dropped += 1
    return " ".join(kept), dropped


_NUMBER = re.compile(r"(?<!\w)\d+(?:[.,]\d+)?|(?<!\d)\d+(?:[.,]\d+)?(?=[a-zA-Z])")


def _numbers(text: str) -> set[str]:
    return {v.replace(",", ".") for v in _NUMBER.findall(text)}


def apply_text(
    rules_row: dict,
    parsed: dict | None,
    sources: list[str],
    short_limits: tuple[int, int] = (90, 280),
    long_limits: tuple[int, int] = (190, 760),
    check_short: bool = True,
) -> dict:
    row = deepcopy(rules_row)
    if text_failure_reason(parsed, sources, short_limits, long_limits, check_short):
        return row
    short = (
        usable(parsed.get("short_description")) if isinstance(parsed.get("short_description"), str) else ""
    )
    long = usable(parsed.get("long_description")) if isinstance(parsed.get("long_description"), str) else ""
    if check_short:
        row["short_description"] = short
    row["long_description"] = long
    return row


def text_failure_reason(parsed: dict | None, sources: list[str], short_limits: tuple[int, int],
                        long_limits: tuple[int, int], check_short: bool = True) -> str:
    if not isinstance(parsed, dict):
        return "parse"
    short = usable(parsed.get("short_description")) if isinstance(parsed.get("short_description"), str) else ""
    long = usable(parsed.get("long_description")) if isinstance(parsed.get("long_description"), str) else ""
    if check_short and not short_limits[0] <= len(short) <= short_limits[1]:
        return "short_length"
    if not long_limits[0] <= len(long) <= long_limits[1]:
        return "long_length"
    available = set().union(*(_numbers(source) for source in sources)) if sources else set()
    if ((_numbers(short) if check_short else set()) | _numbers(long)) - available:
        return "numbers"
    if check_short:
        short_words = normalise(" ".join(short.split()[:8]))
        if len(short_words) >= 20 and normalise(long).startswith(short_words):
            return "repeat"
    return ""


# Call C rewrites a supplied short description that is long or defective. On the 9 described
# templates, the 3 references equal to the supplied text are 143 to 233 characters long; the 6 rewritten
# ones come from supplied texts of 227 to 399 characters (job K19, data facts part 25).
SHORT_REWRITE_OVER = 240
# The call C text must be 90 to 240 characters (SYNTHESIS-G3): 90 is the call B lower limit, and a text
# over 240 would itself be selected by the gate.
SHORT_REWRITE_LIMITS = (90, 240)
# Raw section headers in a supplied short text.
_SECTION_HEADER = re.compile(
    r"\b(?:specifications|usage instructions|(?:key )?features|directions(?: for use)?|ingredients|warnings?|"
    r"how to (?:use|apply)|storage(?: instructions)?|benefits)\s*:",
    re.IGNORECASE,
)


def short_needs_rewrite(text: str) -> bool:
    """True for a supplied short text over 240 characters, or with "**" or a raw section header.

    A text cut at 380 or more characters without a sentence end is always over 240, so the
    length test covers it.
    """
    text = usable(text)
    return bool(text) and (len(text) > SHORT_REWRITE_OVER or "**" in text or bool(_SECTION_HEADER.search(text)))


def short_rewrite_failure(short: str, supplied: str, name: str, long_text: str) -> str:
    """Why a call C short text is refused ("" when it is used); `short` is already cleaned."""
    if not SHORT_REWRITE_LIMITS[0] <= len(short) <= SHORT_REWRITE_LIMITS[1]:
        return "length"
    if short[-1] not in ".!?":
        return "no_sentence_end"
    if "**" in short or _SECTION_HEADER.search(short):
        return "defect"  # the defects that select a text must not come back
    if normalise(short) == normalise(usable(supplied)):
        return "same"
    if _numbers(short) - (_numbers(name) | _numbers(supplied)):
        return "numbers"
    opening = normalise(" ".join(short.split()[:8]))
    if len(opening) >= 20 and normalise(long_text).startswith(opening):
        return "repeat"
    return ""


def template_text(record: dict, switches: frozenset[str] = frozenset()) -> tuple[str, str]:
    name = usable(record.get("Product Name", ""))
    category = usable(record.get("T_CATEGORY", "")).lower()
    brand = usable(record.get("T_BRAND", ""))
    short = f"{name}." if name else ""
    if "filler_text" in switches and name and brand:
        long = f"{name} is a product in the {category} range from {brand}." if category else f"{name} from {brand}."
    else:
        long = f"{name} is a {category} product from {brand}." if name and category and brand else short
    return short, long
