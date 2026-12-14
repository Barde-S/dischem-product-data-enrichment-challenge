"""Parse supplied specification, description and nutrition cells."""

import html
import json
import re
import sys
from html.parser import HTMLParser

_MISSING = {"", "[masked]", "n/a", "none", "unknown", "nan"}


def clean_text(text: str) -> str:
    """Remove bullet marks and collapse whitespace without changing wording."""
    return re.sub(r"\s+", " ", re.sub(r"[•●▪◦]+", " ", html.unescape(str(text or "")))).strip()


def usable(text: str) -> str:
    value = clean_text(text)
    return "" if value.casefold() in _MISSING else value


class _TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.in_table = 0
        self.in_row = False
        self.in_cell = False
        self.cells: list[str] = []
        self.parts: list[str] = []
        self.rows: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "table":
            self.in_table += 1
        elif tag == "tr" and self.in_table:
            self.in_row = True
            self.cells = []
        elif tag in {"td", "th"} and self.in_row:
            self.in_cell = True
            self.parts = []
        elif tag == "br" and self.in_cell:
            self.parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"td", "th"} and self.in_cell:
            self.cells.append(usable("".join(self.parts)))
            self.in_cell = False
        elif tag == "tr" and self.in_row:
            if len(self.cells) == 2 and all(self.cells):
                self.rows.append((self.cells[0], self.cells[1]))
            self.in_row = False
        elif tag == "table" and self.in_table:
            self.in_table -= 1

    def handle_data(self, data: str) -> None:
        if self.in_cell:
            self.parts.append(data)


def parse_spec_table(html_text: str) -> list[tuple[str, str]]:
    if not html_text or "<table" not in html_text.lower():
        return []
    parser = _TableParser()
    parser.feed(html_text)
    return parser.rows


_HEADER = re.compile(r"(?m)^[ \t]*([A-Z][A-Za-z]*(?:[ \t]+[A-Z][A-Za-z]*)*):[ \t]*")


def split_sections(text: str) -> dict[str, str]:
    """Split description paragraphs at capitalised line-start headers."""
    if not usable(text):
        return {"": ""}
    source = str(text)
    matches = list(_HEADER.finditer(source))
    if not matches:
        return {"": clean_text(source)}
    sections = {"": clean_text(source[: matches[0].start()])}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(source)
        name = clean_text(match.group(1))
        # A section ends at the first blank line. Descriptions often end with an unheaded bullet
        # list after a gap ("Storage: keep dry.\n\n\n\u2022 Soap free."); those bullets are not
        # part of the section before them, so they go back to the body (found on template pairs).
        # Leading blank lines are dropped first, so "Key Features:\n\n- a" keeps its bullets.
        parts = re.split(r"\n[ \t]*\n", source[match.end() : end].lstrip(" \t\n"), maxsplit=1)
        body = clean_text(parts[0])
        tail = parts[1] if len(parts) > 1 else ""
        sections[name] = clean_text(" ".join(filter(None, (sections.get(name, ""), body))))
        if clean_text(tail):
            sections[""] = clean_text(" ".join(filter(None, (sections[""], tail))))
    return sections


def parse_description(text: str) -> dict[str, str]:
    """Alias used by the shared strategy interface."""
    return split_sections(text)


def nutrient_key(name: str) -> str:
    """Convert printed nutrient names to reference-style snake case."""
    value = clean_text(name).casefold()
    value = re.sub(r"^of which\s+", "", value)
    value = re.sub(r"^total\s+", "", value) if value.startswith("total sodium") else value
    value = re.sub(r"\(([^)]*)\)", r" \1", value)
    return re.sub(r"[^a-z0-9]+", "_", value).strip("_")


def _number(value: object) -> int | float | str | None:
    if value is None:
        return None
    value = usable(str(value))
    if not value:
        return None
    numeric = value.replace(",", ".")
    if re.fullmatch(r"[+-]?\d+", numeric):
        return int(numeric)
    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+)", numeric):
        return float(numeric)
    return value


def parse_nutrition(text: str) -> dict | None:
    if not usable(text):
        return None
    try:
        source = json.loads(text)
    except ValueError:
        print(
            f"WARNING: unreadable Nutritional Information {text[:80]!r}; no nutrition used", file=sys.stderr
        )
        return None
    nutrients = source.get("nutrients", {}) if isinstance(source, dict) else {}
    result: dict[str, dict] = {"per_100g": {}, "per_serving": {}}
    if not isinstance(nutrients, dict):
        return None
    for name, bases in nutrients.items():
        if not isinstance(bases, dict):
            continue
        key = nutrient_key(name)
        for basis, values in result.items():
            value = _number(bases.get(basis))
            if value is not None and key:
                values[key] = value
    return result if any(result.values()) else None


def parse_serving_size(text: str) -> dict[str, str] | None:
    """Read a printed serving size from nutrition JSON, including its truncated unit bracket."""
    if not usable(text):
        return None
    try:
        source = json.loads(text)
    except ValueError:
        return None
    raw = source.get("serving_size") if isinstance(source, dict) else None
    if not isinstance(raw, str):
        return None
    raw = usable(raw)
    match = re.match(r"^([0-9]+(?:[.,][0-9]+)?)\s*(.*)$", raw)
    if not match:
        return None
    unit = match.group(2).strip()
    if unit.count("(") > unit.count(")"):  # the input cuts the closing bracket ("gram (g")
        unit += ")"
    return {"value": match.group(1).replace(",", "."), "unit": unit}
