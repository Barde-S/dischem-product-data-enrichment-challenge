"""Rules that run after both model calls (upload 7).

Upload 6 showed that recall on a nearly empty structured field moves the judge most (weight from
the name: +0.043 public). These rules add more of the same kind of value. Each rule fills only a
cell that is still empty after call A and call B, so the model prompts are the same as without the
switch, and every changed cell traces to one rule.

- weight_from_pack_size: the pack size field when it is a g or kg mass, whatever filled it (the
  specification cell, the name, or a call A value that passed the evidence gate). Job K13 found that
  every Test record with a Pack Size mass cell already has a weight, so the cell alone fills nothing.
- weight_from_pack_text: the single mass printed on the pack images already read, when the product
  name has no mass. Nutrient amounts ("20g protein", "Protein 5g"), bases ("per 100g") and
  multipack unit sizes ("6 x 50g") do not count.
- variant_from_name: flavour, shade and fragrance names in the record's own product name. A value
  list from the unlabelled file's specification cells (used only as a vocabulary) says which
  words are variant names. The value itself always comes from the record's own name.
- variant_name_only (round G4): keep a call A variant value only when its words are a run of words in
  the record's own name or in one of its specification values. All 5 template false positives of
  upload 9 were description phrases; 7 of the 8 reachable misses were name words.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict

from dischem.evidence import _contains, _words, labelled_measure, name_variant_reason
from dischem.extract import parse_json, salvage_json, template_text
from dischem.gate import normalise
from dischem.parse import parse_spec_table, usable
from dischem.quantity import find_quantities, grams
from dischem.schema import blocked_fields

POST_SWITCHES = frozenset({"weight_from_pack_size", "weight_from_pack_text", "variant_from_name",
                           "pack_size_count_name", "rich_template_text", "rich_template_short",
                           "storage_from_text", "ingredients_section", "measure_label_fix",
                           "spec_weight_names", "weight_from_description", "measure_unit_values",
                           "variant_name_only", "short_clean"})

# Specification attributes whose values are variant names, and the output slot they map to
# (data facts part 4: spec "Colour" goes to `shade` in the template references).
VARIANT_ATTRIBUTES = {"flavour": "flavour", "flavor": "flavour", "colour": "shade", "color": "shade",
                      "shade": "shade", "fragrance": "fragrance", "scent": "fragrance"}
MASS_UNITS = {"g", "gram", "grams", "kg", "kilogram", "kilograms"}
MAX_VALUES_PER_SLOT = 3

_PACK_SIZE_MASS = re.compile(r"(\d+(?:[.,]\d+)?)\s*(kilograms?|kg|grams?|g)(?:\s*\(\s*(?:kg|g)\s*\))?",
                             re.IGNORECASE)
_NUTRIENTS = (r"protein|proteins|sugar|sugars|fat|fats|saturates|saturated|carb|carbs|carbohydrates?|"
              r"fib(?:re|er)|salt|sodium|energy|kcal|kj|caffeine|collagen|creatine|calories|dextrose|"
              r"glucose|fructose|lactose|starch|ash|moisture|alcohol|polyols")
# A separator such as ":", "=" or "-" may stand between a label and its amount ("Serving size = 30g",
# "PROTEIN - 20G").
_SEPARATOR = r"\s*[:=\-\u2013]?\s*"
_NOT_WEIGHT_BEFORE = re.compile(
    r"(?:\bper(?:\s+\w+)?|\beach|/|\bx|×|\b(?:" + _NUTRIENTS + r")|\bof which|\bserving(?:\s+size)?|\bportion)"
    + _SEPARATOR + r"$", re.IGNORECASE)
# Words after a mass that make it the amount of one unit or one dose, not of the product.
_NOT_WEIGHT_AFTER = re.compile(
    r"^" + _SEPARATOR + r"(?:x\s*\d|×|(?:of\s+)?(?:" + _NUTRIENTS + r"|per|each|serving|servings|portion|"
    r"portions|scoop|scoops|tablet|tablets|capsule|capsules|sachet|sachets)\b)", re.IGNORECASE)
_SPLIT = re.compile(r"[\s,;:()&+/\-]+")

_COUNT_WORDS = ("tablets?", "tabs?", "caplets?", "capsules?", "caps?", "vegicaps?", "softgels?",
                "chews?", "sachets?", "wipes?", "nappies", "gummies", "lozenges?", "teabags?",
                r"tea\s+bags", "pads?", "liners?", "tampons?", "plasters?", "strips?", "pods?", "sheets?")
_COUNT_PATTERN = re.compile(
    r"(?<![\w\-/,.])(?P<number>\d+)(?:(?P<apostrophe>['’]s)"
    r"|\s*(?P<word>" + "|".join(_COUNT_WORDS) + r"))(?=\b)", re.IGNORECASE)
_COUNT_BLOCKED_PREFIXES = frozenset({
    "size", "stage", "age", "no", "step", "phase", "type", "series", "model", "omega",
    "vitamin", "vit", "b", "d", "q", "coq", "in", "x", "×",
})
# Also the long unit forms that `quantity.find_quantities` returns for a name ("500 grams").
_COUNT_MULTIPLIER_AFTER = re.compile(r"\s*[x×]\s*\d", re.IGNORECASE)
_MASS_VOLUME_UNITS = {"ml", "l", "g", "kg", "mg", "fl oz", "gram", "grams", "kilogram", "kilograms",
                      "litre", "litres", "liter", "liters", "millilitre", "millilitres", "milliliter",
                      "milliliters"}
_PACK_UNITS = {"'s", "pack", "pk", "pack (pk)", "single", "single (s)"}
_COUNT_UNIT_WORDS = frozenset({"tablet", "tablets", "tab", "tabs", "caplet", "caplets", "capsule", "capsules",
    "cap", "caps", "vegicap", "vegicaps", "softgel", "softgels", "chew", "chews", "sachet", "sachets",
    "wipe", "wipes", "nappies", "gummy", "gummies", "lozenge", "lozenges", "teabag", "teabags", "tea bag",
    "pads", "pad", "liner", "liners", "tampon", "tampons", "plaster", "plasters", "strip", "strips", "pod",
    "pods", "sheet", "sheets", "piece", "pieces", "pcs"})

_SHORT_HEADERS = (
    "Directions for use", "Usage Instructions", "How to apply", "How to use", "Specifications",
    "Directions", "Key Features", "Ingredients", "Warnings", "Warning", "Features", "Storage",
    "Usage",
)
# A header word with a colon is a section header. Without a colon only "Specifications" counts (the run-in
# header of template 290721): "Features a soft grip." and "Storage space is ample." are prose, and the cut
# would drop every sentence after them.
_HEADER_PATTERN = re.compile(
    r"(?:^|(?<=[.!?] ))(?:(?:" + "|".join(re.escape(word) for word in _SHORT_HEADERS) +
    r")\s*:|Specifications (?=(?-i:[a-z])))",
    re.IGNORECASE,
)
_FOOTNOTE_MARKS = re.compile(r"(?<=\S)\*+|\*+(?=\S)")
_DECIMAL_POINT = re.compile(r"(?<=\d)\.(?=\d)")
_ABBREVIATION_PERIOD = re.compile(r"\b(?:e\.g|i\.e)\.$", re.IGNORECASE)
_TRAILING_CLOSERS = "\"'”’)]}»"
# The supplied short texts that are cut mid-sentence are cut at about 400 characters
# (template 290721 is 399). A shorter text with no sentence end is not cut; template 461017 (339
# characters) ends with a footnote fact list ("96% PCR cap, 25% PCR glass, FSC carton") that its
# reference keeps, so step 3 must leave it.
SHORT_CUT_MIN_INPUT = 380


def _weight(value: str, unit: str) -> dict[str, str]:
    return {"value": value.replace(",", "."), "unit": "kg" if unit.casefold().startswith("k") else "g"}


def clean_short_description(text: str) -> tuple[str, Counter]:
    """Remove a run-in section, attached footnote stars, and a cut final fragment."""
    value = text
    changes: Counter = Counter()

    header = _HEADER_PATTERN.search(value)
    if header:
        prefix = value[:header.start()].rstrip()
        if len(prefix) >= 60 and prefix.endswith((".", "!", "?")):
            value = prefix
            changes["short_clean_header"] += 1

    marked = remove_short_footnote_marks(value)
    if marked != value:
        value = marked
        changes["short_clean_marks"] += 1

    if len(text) < SHORT_CUT_MIN_INPUT:
        return value, changes
    trimmed_end = len(value.rstrip())
    effective_end = trimmed_end
    while effective_end and value[effective_end - 1] in _TRAILING_CLOSERS:
        effective_end -= 1
    if effective_end and value[effective_end - 1] in ".!?":
        return value, changes

    sentence_ends = []
    for match in re.finditer(r"[.!?][\"'”’)}\]»]*(?=\s)", value):
        punctuation = match.start()
        if value[punctuation] == ".":
            if _DECIMAL_POINT.search(value[punctuation - 1:punctuation + 2]):
                continue
            if _ABBREVIATION_PERIOD.search(value[:punctuation + 1]):
                continue
        sentence_ends.append(match.end())

    if sentence_ends:
        # Keep punctuation and any closing quote/bracket, removing only whitespace and the trailing fragment.
        cut_at = sentence_ends[-1]
        cut = value[:cut_at].rstrip()
        if len(cut) >= 60:
            value = cut
            changes["short_clean_cut"] += 1
    return value, changes


def remove_short_footnote_marks(text: str) -> str:
    """Remove attached asterisk markers without removing their adjacent content."""
    marked = _FOOTNOTE_MARKS.sub("", text)
    if marked == text:
        return text
    marked = re.sub(r" {2,}", " ", marked)
    return re.sub(r"\s+([,.;:!?])", r"\1", marked)


_THOUSANDS = re.compile(r"\d{1,3}\.\d{3}")  # "1,000" and "1.000" after find_quantities


def _one_mass(quantities: list) -> dict[str, str] | None:
    """The single distinct positive mass in `quantities` (same mass within 1%), or None.

    A value such as "1,000" or "1.000" is left out: the mark may be a thousands mark or a decimal mark.
    """
    if any(q.unit in MASS_UNITS and _THOUSANDS.fullmatch(q.value) for q in quantities):
        return None
    masses = [q for q in quantities if q.unit in MASS_UNITS and float(q.value) > 0]
    if not masses:
        return None
    first = grams(masses[0])
    if any(abs(grams(q) - first) > first * 0.01 for q in masses[1:]):
        return None
    return _weight(masses[0].value, masses[0].unit)


def weight_from_pack_size(pack_size: dict) -> dict[str, str] | None:
    """The pack size as a weight when it is a g or kg mass, such as {"value": "450", "unit": "gram (g)"}."""
    match = _PACK_SIZE_MASS.fullmatch(usable(f"{pack_size.get('value', '')} {pack_size.get('unit', '')}"))
    if not match:
        return None
    return _one_mass(find_quantities(f"{match.group(1)}{match.group(2)}"))


def weight_from_pack_text(record: dict, pack_text: str) -> dict[str, str] | None:
    """The single mass printed on the pack, when the name has no mass of its own."""
    if not pack_text or any(q.unit in MASS_UNITS | {"mg"} for q in find_quantities(record.get("Product Name", ""))):
        return None
    candidates = []
    for line in pack_text.splitlines():
        for quantity in find_quantities(line):
            start, end = quantity.span
            if _NOT_WEIGHT_BEFORE.search(line[:start]) or _NOT_WEIGHT_AFTER.match(line[end:]):
                continue
            candidates.append(quantity)
    return _one_mass(candidates)


def _tokens(text: str) -> list[tuple[str, str]]:
    """(normalised word, word as written) pairs, so "Rose" never matches inside "Rosehip"."""
    pairs = []
    for part in _SPLIT.split(text or ""):
        key = normalise(part).strip(".")
        if key:
            pairs.append((key, part.strip(".")))
    return pairs


def _grams_of(keys: list[str], longest: int = 3) -> set[tuple[str, ...]]:
    return {tuple(keys[i:i + n]) for n in range(1, longest + 1) for i in range(len(keys) - n + 1)}


def _variant_values(record: dict) -> dict[str, set[tuple[str, ...]]]:
    values: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for attribute, value in parse_spec_table(record.get("Specifications", "")):
        slot = VARIANT_ATTRIBUTES.get(attribute.casefold())
        if not slot:
            continue
        for part in value.split(","):
            keys = tuple(key for key, _ in _tokens(part))
            if 1 <= len(keys) <= 3 and len("".join(keys)) >= 3 and not any(c.isdigit() for c in "".join(keys)):
                values[slot].add(keys)
    return values


def build_variant_vocabulary(records: list[dict], min_support: int = 2,
                             min_precision: float = 0.7) -> dict[tuple[str, ...], str]:
    """Map a word run to a variant slot, learned from specification cells of `records`.

    Support: records whose own name contains their own variant value. Precision: among records
    that have a value for that slot and whose name contains the words, the share whose value is
    those words; it removes words such as "Original" that occur in names next to other values.
    A word run that two slots claim goes to the slot with more support, or is dropped on a tie.
    """
    support: Counter = Counter()
    per_record = []
    for record in records:
        values = _variant_values(record)
        if not values:
            continue
        name = _grams_of([key for key, _ in _tokens(record.get("Product Name", ""))])
        for slot, items in values.items():
            for keys in items & name:
                support[(keys, slot)] += 1
        per_record.append((name, values))
    candidates: dict[tuple[str, ...], set[str]] = defaultdict(set)
    for (keys, slot), count in support.items():
        if count >= min_support:
            candidates[keys].add(slot)
    seen: Counter = Counter()
    hits: Counter = Counter()
    for name, values in per_record:
        for keys in name.intersection(candidates):
            for slot in candidates[keys]:
                if values.get(slot):
                    seen[(keys, slot)] += 1
                    hits[(keys, slot)] += keys in values[slot]
    vocabulary = {}
    for keys, slots in candidates.items():
        kept = sorted((support[(keys, slot)], slot) for slot in slots
                      if hits[(keys, slot)] >= min_precision * seen[(keys, slot)])
        if not kept or (len(kept) > 1 and kept[-1][0] == kept[-2][0]):
            continue
        vocabulary[keys] = kept[-1][1]
    return vocabulary


def name_variants(record: dict, vocabulary: dict[tuple[str, ...], str]) -> dict[str, list[str]]:
    """Variant names in the product name, longest match first, written as the name writes them."""
    tokens = _tokens(record.get("Product Name", ""))
    keys = [key for key, _ in tokens]
    taken: list[tuple[int, int, str]] = []
    for size in (3, 2, 1):
        for start in range(len(keys) - size + 1):
            slot = vocabulary.get(tuple(keys[start:start + size]))
            if slot and not any(s < start + size and start < e for s, e, _ in taken):
                taken.append((start, start + size, slot))
    result: dict[str, list[str]] = defaultdict(list)
    for start, end, slot in sorted(taken):
        if len(result[slot]) < MAX_VALUES_PER_SLOT:
            result[slot].append(" ".join(written for _, written in tokens[start:end]))
    return dict(result)


def count_pack_size_from_name(name: str) -> dict[str, str] | None:
    """Return one explicit count quantity, copied from the product name."""
    matches = list(_COUNT_PATTERN.finditer(name or ""))
    valid = []
    for match in matches:
        number = match.group("number")
        integer = int(number)
        if integer == 0 or integer >= 1000 or len(number) == 4:
            continue
        prefix = re.sub(r"[^A-Za-z0-9×]+$", "", (name[:match.start("number")].rstrip().split() or [""])[-1]).casefold()
        if prefix in _COUNT_BLOCKED_PREFIXES:
            continue
        # "30 Tablets x 2" names two packs of 30, so the count is not the pack size.
        if _COUNT_MULTIPLIER_AFTER.match(name[match.end():]):
            continue
        unit = "'s" if match.group("apostrophe") else match.group("word").casefold()
        valid.append((number, unit))
    distinct = set(valid)
    if not distinct or len(distinct) > 1:
        return None
    number, unit = next(iter(distinct))
    return {"value": number, "unit": unit}


_STORAGE_CUE = re.compile(
    r"\b(?:store\s+in|store\s+at|store\s+below|store\s+away|store\s+upright|"
    r"keep\s+refrigerated|refrigerate|keep\s+in\s+a\s+cool|keep\s+in\s+the\s+fridge)\b", re.IGNORECASE
)
_STORAGE_BAD = re.compile(r"\b(?:reach\s+of\s+children|warning|caution|avoid\s+contact|eyes)\b", re.IGNORECASE)
_STORAGE_START = re.compile(r"^(?:store\b|keep\s+refrigerated\b)", re.IGNORECASE)


def storage_sentences(record: dict) -> list[str]:
    kept, seen = [], set()
    for field in ("Short Description", "Product Description"):
        source = str(record.get(field, "") or "")
        for part in re.split(r"(?<=[.!?])\s+|[\r\n]+", source):
            sentence = usable(part)
            sentence = re.sub(r"^Storage(?:\s+Instructions)?\s*:\s*", "", sentence, flags=re.IGNORECASE).strip()
            if not sentence or len(sentence) > 200 or _STORAGE_BAD.search(sentence):
                continue
            if not (_STORAGE_START.search(sentence) or _STORAGE_CUE.search(sentence)):
                continue
            key = normalise(sentence)
            if key not in seen:
                seen.add(key)
                kept.append(sentence)
            if len(kept) == 3:
                return kept
    return kept


_INGREDIENT_HEADING = re.compile(r"\bIngredients\s*[:\-]", re.IGNORECASE)
_NEXT_HEADING = re.compile(r"(?<!\w)[A-Z][A-Za-z]*(?:\s+[A-Z][A-Za-z]*){0,2}\s*:")


def _split_ingredient_items(value: str) -> list[str]:
    items, current = [], []
    depth = 0
    for char in value:
        if char in "([{«":
            depth += 1
        elif char in ")]}»":
            depth = max(0, depth - 1)
        if char in ",;" and depth == 0:
            items.append(usable("".join(current)).removesuffix(".").strip())
            current = []
        else:
            current.append(char)
    items.append(usable("".join(current)).removesuffix(".").strip())
    return [item for item in items if item]


def ingredients_from_text(record: dict) -> list[str]:
    for field in ("Product Description", "Short Description"):
        source = str(record.get(field, "") or "")
        match = _INGREDIENT_HEADING.search(source)
        if not match:
            continue
        tail = source[match.end():]
        tail = re.split(r"\n\s*\n", tail, maxsplit=1)[0]
        heading = _NEXT_HEADING.search(tail)
        if heading:
            tail = tail[:heading.start()]
        # A sentence after the list ("..., Salt. Store in a cool place.") is not an ingredient.
        items = _split_ingredient_items(_cut_at_sentence_end(tail))[:80]
        if len(items) >= 2 and all(len(item) <= 80 and ":" not in item and not _PROSE.search(item)
                                   for item in items):
            return items
    return []


# Words that mark a sentence, not an ingredient name ("Ingredients: This product contains water, ...").
_PROSE = re.compile(r"\b(?:is|are|was|contains?|made|helps?|provides?|this|these|our|your|we)\b", re.IGNORECASE)


def _cut_at_sentence_end(text: str) -> str:
    """The text up to the first full stop followed by a space, outside brackets."""
    depth = 0
    for index, char in enumerate(text):
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth = max(0, depth - 1)
        elif char == "." and depth == 0 and text[index + 1:index + 2].isspace():
            return text[:index]
    return text


# The labels of the G3 gate ("net weight", "weight", "net mass") and two spellings of "net weight".
# A qualified label ("Gross weight", "Max weight", "up to weight") is not the product's net weight.
_WEIGHT_QUALIFIER = re.compile(
    r"\b(?:gross|tare|shipping|delivery|courier|dimensional|package|packaging|packed|max|maximum|min|minimum|"
    r"recommended|baby|babies|child|children|user|body|load|carrying|to)\s*$", re.IGNORECASE
)
_DESCRIPTION_WEIGHT_LABEL = re.compile(r"\b(?:net\s+weight|nett\s+weight|net\s+wt|net\s+mass|weight)\b", re.IGNORECASE)
_DESCRIPTION_RANGE_BEFORE = re.compile(
    r"(?:\d+(?:[.,]\d+)?\s*(?:kg|g|kilograms?|grams?)?\s*(?:-|\bto\b)\s*|\bup\s+to\s*)$", re.IGNORECASE
)
_DESCRIPTION_RANGE_AFTER = re.compile(
    r"^\s*(?:-|\bto\b)\s*\d+(?:[.,]\d+)?\s*(?:kg|g|kilograms?|grams?)\b", re.IGNORECASE
)


def weight_from_description(record: dict) -> dict[str, str] | None:
    if any(q.unit in MASS_UNITS | {"mg"} for q in find_quantities(record.get("Product Name", ""))):
        return None
    candidates = []
    for field in ("Short Description", "Product Description"):
        source = str(record.get(field, "") or "")
        for quantity in find_quantities(source):
            if quantity.unit not in MASS_UNITS:
                continue
            start, end = quantity.span
            if _DESCRIPTION_RANGE_AFTER.match(source[end:]):
                continue
            prefix = source[max(0, start - 90):start]
            labels = list(_DESCRIPTION_WEIGHT_LABEL.finditer(prefix))
            if not labels:
                continue
            label = labels[-1]
            # Only separators (space, colon, equals, hyphen) may stand between the label and the mass, so
            # "Weight per serving: 30 g" is refused too.
            if re.sub(r"[\s:=-]", "", prefix[label.end():]):
                continue
            if _WEIGHT_QUALIFIER.search(prefix[:label.start()]):
                continue
            if _DESCRIPTION_RANGE_BEFORE.search(prefix):
                continue
            candidates.append(quantity)
    return _one_mass(candidates)


def _spec_weight_names(row: dict, record: dict, blocked: set[str], stats: Counter) -> None:
    """A "Net Weight" row fills an empty weight; a "Color" row fills an empty shade (or is already there).

    The entry leaves `product_specifications.other` only when its value moves to (or is already in) the
    target cell. Otherwise the row stays as it is today: a value is never dropped.
    """
    other = row["product_specifications"]["other"]
    for attribute, value in parse_spec_table(record.get("Specifications", "")):
        key = attribute.casefold().strip()
        if not value or value.casefold() == "[masked]":
            continue
        if key in {"net weight", "nett weight", "net mass"}:
            if "weight" in blocked or row["weight"]["value"]:
                continue
            row["weight"] = {"value": value, "unit": ""}
            stats["spec_weight_names"] += 1
        elif key == "color":
            shade = row["variant_attributes"]["shade"]
            present = normalise(value) in {normalise(item) for item in shade}
            if "variant_attributes" in blocked or (shade and not present):
                continue
            if not present:
                shade.append(value)
                stats["spec_color_shade"] += 1
        else:
            continue
        name = re.sub(r"[^a-z0-9]+", "_", key).strip("_")
        other[:] = [item for item in other if not (item.get("attribute") == name and item.get("value") == value)]


_BARE_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_UNIT_VALUE = re.compile(r"^(\d+(?:[.,]\d+)?)\s*([A-Za-z]+)$")
_UNIT_RANGE = re.compile(r"^(\d+(?:[.,]\d+)?)\s*([A-Za-z]+)?\s*(?:-|to)\s*(\d+(?:[.,]\d+)?)\s*([A-Za-z]+)$")
_LENGTH_UNITS = {"cm", "mm", "m", "metre", "metres", "meter", "meters", "in", "inch", "inches"}
_WEIGHT_LABELS = ("weight", "net weight", "nett weight", "net wt", "net mass", "mass", "weighs")
_AXES = (("height", ("height", "high", "tall")), ("width", ("width", "wide")), ("depth", ("depth", "deep")))


def _printed_range(low: str, high: str, unit: str, labels: tuple[str, ...], sources: list[str]) -> str:
    """The unit as printed when one source line holds "low[unit] - high unit" and low carries a label.

    `labelled_measure` labels each number by the nearest label, so the high end of "Height 61cm-81cm,
    width 50cm" takes "width" and the range failed (K20 v2, template 422169). A range is one value: its
    high end shares the label of its low end when the two are printed together.
    """
    pattern = re.compile(rf"(?<![\w.]){re.escape(low)}\s*(?:{re.escape(unit)})?\s*(?:-|–|to)\s*"
                         rf"{re.escape(high)}\s*({re.escape(unit)})(?![A-Za-z])", re.IGNORECASE)
    for source in sources:
        for line in re.split(r"(?<=[.!?])\s+|\n", source):
            match = pattern.search(line)
            if match and labelled_measure(low, unit, labels, [line], bracket_after=True, join_units=True)[0]:
                return match.group(1)
    return ""


def _checked_measure(value: str, unit_hint: str, labels: tuple[str, ...], sources: list[str],
                     switches: frozenset[str], units: set[str]) -> tuple[str, str, str] | None:
    """(number or range as written, unit, rule) when a call A value is a labelled number in the sources.

    `measure_label_fix` handles a bare number ("50"). `measure_unit_values` handles a number with its
    unit inside ("50 cm") or a range ("61 cm - 81 cm"): K20 v1 found call A writes values this way (the
    template 422169 reference does too), and the bare-number check drops them before any label check.
    Every number must pass `labelled_measure`, and the unit in the value must be the unit printed next
    to that number in the source.
    """
    value = " ".join(value.split())
    if _BARE_NUMBER.fullmatch(value):
        if "measure_label_fix" not in switches:
            return None
        valid, unit = labelled_measure(value, unit_hint, labels, sources, bracket_after=True, join_units=True)
        return (value.replace(",", "."), unit, "measure_label_fix") if valid else None
    if "measure_unit_values" not in switches:
        return None
    single = _UNIT_VALUE.match(value)
    if single and single.group(2).casefold() in units:
        number, written = single.group(1), single.group(2)
        valid, unit = labelled_measure(number, written, labels, sources, bracket_after=True, join_units=True)
        if valid and normalise(unit) == normalise(written):
            return number.replace(",", "."), unit, "measure_unit_values"
        return None
    span = _UNIT_RANGE.match(value)
    if span and span.group(4).casefold() in units and \
            (span.group(2) is None or normalise(span.group(2)) == normalise(span.group(4))):
        low, high, written = span.group(1), span.group(3), span.group(4)
        low_ok, low_unit = labelled_measure(low, written, labels, sources, bracket_after=True, join_units=True)
        high_ok, high_unit = labelled_measure(high, written, labels, sources, bracket_after=True, join_units=True)
        if low_ok and not (high_ok and normalise(high_unit) == normalise(written)):
            printed = _printed_range(low, high, written, labels, sources)
            if printed:
                high_ok, high_unit = True, printed
        if low_ok and high_ok and normalise(high_unit) == normalise(written) and \
                (not low_unit or normalise(low_unit) == normalise(written)):
            low_text = f"{low} {high_unit}" if span.group(2) else low
            return f"{low_text} - {high} {high_unit}".replace(",", "."), high_unit, "measure_unit_values_range"
    return None


def _measure_label_fix(row: dict, raw_reply: str, sources: list[str], blocked: set[str], switches: frozenset[str],
                       stats: Counter) -> None:
    """Re-check the saved call A weight and dimensions for cells that are still empty (H9)."""
    parsed = parse_json(raw_reply)
    if parsed is None and "salvage_json" in switches:
        parsed = salvage_json(raw_reply)
    if not isinstance(parsed, dict):
        return
    if "weight" not in blocked and not row["weight"]["value"] and isinstance(parsed.get("weight"), dict):
        candidate = parsed["weight"]
        value, unit = candidate.get("value", ""), candidate.get("unit", "")
        if isinstance(value, str) and value:
            checked = _checked_measure(value, unit if isinstance(unit, str) else "", _WEIGHT_LABELS, sources,
                                       switches, set(MASS_UNITS))
            if checked and checked[2] != "measure_unit_values_range":
                row["weight"] = {"value": checked[0], "unit": checked[1]}
                stats[f"{checked[2]}_weight"] += 1
    dimensions = row["dimensions"]
    if "dimensions" in blocked or any(dimensions[axis] for axis in ("height", "width", "depth")):
        return
    candidate = parsed.get("dimensions")
    if not isinstance(candidate, dict):
        return
    hint = candidate.get("unit", "") if isinstance(candidate.get("unit"), str) else ""
    units = []
    for axis, labels in _AXES:
        value = candidate.get(axis, "")
        if not isinstance(value, str) or not value:
            continue
        checked = _checked_measure(value, hint, labels, sources, switches, _LENGTH_UNITS)
        if checked:
            number, unit, rule = checked
            # A value written with its unit keeps the reference style "50 cm". A bare number stays bare, as
            # today; a range already holds its units ("61 cm - 81 cm").
            dimensions[axis] = f"{number} {unit}" if rule == "measure_unit_values" else number
            units.append(unit)
            stats[f"{rule}_dimensions"] += 1
    if units and all(unit == units[0] for unit in units):
        dimensions["unit"] = units[0]


def _article(value: str) -> str:
    """Choose an article by the spoken onset of a number or the first value word."""
    token = value.strip().split(maxsplit=1)[0].casefold() if value.strip() else ""
    number = re.match(r"(\d+)", token)
    if number:
        integer = int(number.group(1))
        starts_vowel = str(integer)[0] == "8" or integer in {11, 18} or 11000 <= integer <= 11999 \
            or 18000 <= integer <= 18999
    else:
        starts_vowel = bool(token) and token[0] in "aeiou"
    return "an" if starts_vowel else "a"


def _join_values(values: list[str]) -> str:
    values = [value.strip() for value in values if isinstance(value, str) and value.strip()][:3]
    if len(values) < 2:
        return "".join(values)
    return f"{', '.join(values[:-1])} and {values[-1]}"


def _rich_template(row: dict, record: dict, switches: frozenset[str], blocked: set[str], stats: Counter) -> None:
    """Expand only the known identity template with facts already present in this row."""
    base_short, base_long = template_text(record, switches)
    if not base_long:
        return
    # With the long text blocked, only the name-only fixed short text marks the template path; a
    # described record keeps its supplied or model short text.
    eligible = row.get("long_description") == base_long or (
        "long_description" in blocked and not row.get("long_description")
        and row.get("short_description") == base_short
    )
    if not eligible:
        return
    pack = row["product_specifications"]["pack_size"]
    value, unit = str(pack.get("value", "")).strip(), str(pack.get("unit", "")).strip()
    size_long = size_short = ""
    unit_key = unit.casefold()
    short_unit = {"millilitre (ml)": "ml", "milliliter (ml)": "ml", "litre (l)": "l",
                  "liter (l)": "l", "gram (g)": "g", "kilogram (kg)": "kg",
                  "milligram (mg)": "mg", "fluid ounce (fl oz)": "fl oz"}.get(unit_key, unit)
    if value and unit:
        if unit_key in _MASS_VOLUME_UNITS or unit_key in {"millilitre (ml)", "milliliter (ml)", "litre (l)", "liter (l)",
                          "gram (g)", "kilogram (kg)", "milligram (mg)", "fluid ounce (fl oz)"}:
            article = _article(value)
            size_long = f"It comes in {article} {value} {short_unit} size."
            size_short = f", in {article} {value} {short_unit} size"
        elif unit_key in _COUNT_UNIT_WORDS:
            size_long = f"It contains {value} {unit}."
            size_short = f", containing {value} {unit}"
        elif unit_key in _PACK_UNITS:
            size_long = f"It comes in a pack of {value}."
            size_short = f", in a pack of {value}"
    elif not value and not unit:
        weight = row["weight"]
        if weight.get("value") and weight.get("unit"):
            value, unit = weight["value"], weight["unit"]
            size_long = f"It weighs {value} {unit}."
    variant_sentences, variant_short = [], []
    for slot in ("flavour", "fragrance", "shade"):
        values = _join_values(row["variant_attributes"].get(slot, []))
        if not values:
            continue
        if slot == "shade":
            variant_sentences.append(f"It comes in the {values} shade.")
        else:
            variant_sentences.append(f"It has {_article(values)} {values} {slot}.")
        variant_short.append(f", {values} {slot}")
    # Join only the sentences that exist: an empty size sentence left a double space (K16).
    long_value = " ".join(part for part in (base_long, size_long, *variant_sentences) if part)
    # The short rewrite has its own switch: it lowered the template short F1 in K16 (0.111 to 0.050),
    # so upload 8 keeps the name as the short text.
    short_value = base_short
    brand, category = record.get("T_BRAND", "").strip(), record.get("T_CATEGORY", "").strip().casefold()
    if brand and category:
        short_value = f"{brand} product in the {category} range{size_short}{''.join(variant_short)}."
    if "rich_template_short" in switches and "short_description" not in blocked \
            and short_value != row["short_description"]:
        row["short_description"] = short_value
        stats["rich_template_text_short"] += 1
    if "rich_template_text" in switches and "long_description" not in blocked \
            and long_value != row["long_description"]:
        row["long_description"] = long_value
        stats["rich_template_text_long"] += 1


def _variant_name_only(row: dict, record: dict, stats: Counter) -> None:
    """Keep a value found in a specification value, or one that passes the call D name checks. A name
    match alone kept sizes such as "4g", the brand and product-type words."""
    specs = [value for _, value in parse_spec_table(record.get("Specifications", ""))]

    def keep(value: object) -> bool:
        if not isinstance(value, str) or not _words(value):
            return False
        return any(_contains(_words(value), spec) for spec in specs) or not name_variant_reason(value, record)

    for slot, values in row["variant_attributes"].items():
        if not isinstance(values, list):
            continue
        kept = [value for value in values if keep(value)]
        if len(kept) != len(values):
            stats["variant_name_only_dropped"] += len(values) - len(kept)
            stats[f"variant_name_only_dropped_{slot}"] += len(values) - len(kept)
            row["variant_attributes"][slot] = kept


def apply_post(row: dict, record: dict, pack_text: str, switches: frozenset[str],
               vocabulary: dict[tuple[str, ...], str], stats: Counter, *, raw_call_a_reply: str = "",
               sources: list[str] | None = None) -> dict:
    """Fill still-empty weight and variant cells; count each fill in `stats` by rule."""
    blocked = blocked_fields(record.get("do_not_predict_fields", ""))
    if "weight" not in blocked and not row["weight"]["value"]:
        for rule, find in (("weight_from_pack_size",
                            lambda: weight_from_pack_size(row["product_specifications"]["pack_size"])),
                           ("weight_from_pack_text", lambda: weight_from_pack_text(record, pack_text))):
            if rule in switches and (weight := find()):
                row["weight"] = weight
                stats[rule] += 1
                break
    if "spec_weight_names" in switches:
        # Before the description mass: a specification row is the more direct evidence.
        _spec_weight_names(row, record, blocked, stats)
    if "weight" not in blocked and not row["weight"]["value"] and "weight_from_description" in switches \
            and (weight := weight_from_description(record)):
        row["weight"] = weight
        stats["weight_from_description"] += 1
    if switches & {"measure_label_fix", "measure_unit_values"}:
        _measure_label_fix(row, raw_call_a_reply, sources or [], blocked, switches, stats)
    if "storage_from_text" in switches and "storage_instructions" not in blocked \
            and not row["storage_instructions"]:
        found = storage_sentences(record)
        if found:
            row["storage_instructions"] = found
            stats["storage_from_text"] += 1
            stats["storage_from_text_sentences"] += len(found)
    if "ingredients_section" in switches and "ingredient_information" not in blocked \
            and not row["ingredient_information"]:
        found = ingredients_from_text(record)
        if found:
            row["ingredient_information"] = found
            stats["ingredients_section"] += 1
            stats["ingredients_section_items"] += len(found)
    if "variant_name_only" in switches and "variant_attributes" not in blocked:
        # Before variant_from_name, so a slot emptied here can still take a name value.
        _variant_name_only(row, record, stats)
    if "variant_from_name" in switches and vocabulary and "variant_attributes" not in blocked:
        variants = row["variant_attributes"]
        present = {normalise(value) for values in variants.values() for value in values if isinstance(value, str)}
        for slot, values in name_variants(record, vocabulary).items():
            if variants.get(slot):
                continue
            new = []
            for value in values:
                if normalise(value) not in present:
                    present.add(normalise(value))
                    new.append(value)
            if new:
                variants[slot] = new
                stats["variant_from_name"] += len(new)
                stats[f"variant_from_name_{slot}"] += len(new)
    if "pack_size_count_name" in switches and "product_specifications" not in blocked:
        pack_size = row["product_specifications"]["pack_size"]
        if not pack_size.get("value") and not pack_size.get("unit"):
            found = count_pack_size_from_name(record.get("Product Name", ""))
            if found:
                pack_size.update(found)
                stats["pack_size_count_name"] += 1
    if switches & {"rich_template_text", "rich_template_short"}:
        _rich_template(row, record, switches, blocked, stats)
    if "short_clean" in switches and "short_description" not in blocked and row["short_description"]:
        cleaned, changes = clean_short_description(row["short_description"])
        row["short_description"] = cleaned
        stats.update(changes)
    return row
