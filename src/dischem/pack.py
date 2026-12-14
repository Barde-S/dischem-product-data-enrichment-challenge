"""Pure scope and evidence cleaning for the image stage."""

from dischem.gate import normalise
from dischem.parse import parse_spec_table, usable
from dischem.quantity import find_quantities, grams, millilitres


def has_description(record: dict) -> bool:
    return bool(usable(record.get("Short Description", "")) or usable(record.get("Product Description", "")))


def image_scope(records: list[dict], rules_rows: list[dict], mode: str) -> dict[str, bool]:
    """Map scoped IDs to first-only flags. The image mapping decides whether files exist."""
    if mode not in {"none", "no_pack_size_first_image"}:
        raise ValueError(f"unknown image scope {mode!r}")
    if len(records) != len(rules_rows):
        raise ValueError("records and rules rows differ in length")
    scope = {}
    for record, row in zip(records, rules_rows):
        record_id = str(record["record_id"])
        if not has_description(record):
            scope[record_id] = False
        elif mode == "no_pack_size_first_image" and not row["product_specifications"]["pack_size"]["value"]:
            scope[record_id] = True
    return scope


def _input_quantities(record: dict) -> list:
    values = [record.get("Product Name", "")]
    values.extend(value for _, value in parse_spec_table(record.get("Specifications", "")))
    return [quantity for value in values for quantity in find_quantities(value)]


def _conflicts(pack_quantity, input_quantities: list) -> bool:
    for converter in (grams, millilitres):
        amount = converter(pack_quantity)
        if amount is None:
            continue
        comparable = [value for value in map(converter, input_quantities) if value is not None]
        # A conflict needs a comparable input quantity and no equal one: a name with "411g" and
        # "50g" must keep a pack "411g".
        return bool(comparable) and all(abs(value - amount) > 1e-6 for value in comparable)
    return False


def _cut(text: str, limit: int) -> str:
    """Cut at the last space or line break before the limit, so a number is never cut in half."""
    if len(text) <= limit or text[limit].isspace():
        return text[:limit]
    head = text[:limit]
    space = max(head.rfind(" "), head.rfind("\n"))
    return head[:space] if space > 0 else head


def clean_pack_text_with_count(record: dict, transcripts: list[str]) -> tuple[str, int]:
    """Clean image texts in image order and count removed conflicting quantities."""
    input_quantities = _input_quantities(record)
    seen_lines = set()
    images = []
    removed = 0
    for raw in transcripts:
        raw = str(raw or "").strip()
        if not raw.rstrip(" .,!?:;\t\r\n").strip() or raw.rstrip(" .,!?:;\t\r\n").strip().casefold() == "none":
            continue
        lines = []
        for line in _cut(raw, 1200).splitlines():
            line = line.strip()
            if not line or line in seen_lines:
                continue
            seen_lines.add(line)
            quantities = find_quantities(line)
            for quantity in reversed(quantities):
                if _conflicts(quantity, input_quantities):
                    line = line[: quantity.span[0]] + line[quantity.span[1] :]
                    removed += 1
            line = line.strip()
            if line:
                lines.append(line)
        if lines:
            images.append("\n".join(lines))
    return _cut("\n\n".join(images), 2000).rstrip(), removed


def clean_pack_text(record: dict, transcripts: list[str]) -> str:
    return clean_pack_text_with_count(record, transcripts)[0]


def pack_adds_text(record: dict, pack: str) -> bool:
    name = normalise(record.get("Product Name", ""))
    return sum(len(line) for line in pack.splitlines() if (normal := normalise(line)) and normal not in name) >= 40
