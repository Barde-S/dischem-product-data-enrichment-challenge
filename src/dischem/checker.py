"""Submission checker: validate a submission file before it is uploaded.

It reads the official `submission_format.json` and the Test file itself, so it does not depend on
the pipeline's own schema code. Run it on Kaggle after the pipeline:

    python -m dischem.checker --submission submission.csv --test Test_Masked.csv \
        --format submission_format.json [--template template_input.csv]

Exit code 0 means no errors (warnings may remain); exit code 1 means the file must not be uploaded.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Text that the guardrail and columns.docx forbid as a value ("Do not write N/A, none, unknown").
PLACEHOLDERS = {"n/a", "na", "none", "null", "unknown", "nan", "not available", "not applicable", "-"}
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def error(self, where: str, message: str) -> None:
        self.errors.append(f"{where}: {message}")

    def warn(self, where: str, message: str) -> None:
        self.warnings.append(f"{where}: {message}")


def read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    # utf-8-sig: the challenge CSV files start with a byte-order mark (see dischem.run).
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def _strings(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _walk_strings(value: object):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _walk_strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_strings(child)


def check_shape(name: str, spec: dict, value: object) -> list[str]:
    """Return the shape problems of one parsed cell value against its field format."""
    kind = spec["type"]
    if kind == "string":
        return [] if isinstance(value, str) else ["must be text"]
    if kind == "array":
        return [] if _strings(value) else ["must be a JSON array of strings"]
    if not isinstance(value, dict):
        return ["must be a JSON object"]
    problems = []
    keys = set(spec["required_keys"])
    if set(value) != keys:
        problems.append(f"keys must be exactly {sorted(keys)}, found {sorted(value)}")
        return problems
    if name == "variant_attributes":
        problems += [f"{k} must be an array of strings" for k in keys if not _strings(value[k])]
    elif name in ("weight", "dimensions"):
        problems += [f"{k} must be text" for k in keys if not isinstance(value[k], str)]
    elif name == "product_specifications":
        pack = value["pack_size"]
        if not (
            isinstance(pack, dict)
            and set(pack) == {"value", "unit"}
            and all(isinstance(v, str) for v in pack.values())
        ):
            problems.append('pack_size must be {"value": text, "unit": text}')
        for key in ("application_area", "packaging_material"):
            if not _strings(value[key]):
                problems.append(f"{key} must be an array of strings")
        if not isinstance(value["packaging_type"], str):
            problems.append("packaging_type must be text")
        other = value["other"]
        if not (
            isinstance(other, list)
            and all(
                isinstance(item, dict)
                and set(item) == {"attribute", "value"}
                and all(isinstance(v, str) for v in item.values())
                for item in other
            )
        ):
            problems.append('other must be a list of {"attribute": text, "value": text}')
    elif name == "nutritional_information":
        serving = value["serving_size"]
        if not (
            isinstance(serving, dict)
            and set(serving) == {"value", "unit"}
            and all(isinstance(v, str) for v in serving.values())
        ):
            problems.append('serving_size must be {"value": text, "unit": text}')
        for key in ("per_100g", "per_serving"):
            table = value[key]
            if not isinstance(table, dict):
                problems.append(f"{key} must be an object")
            elif not all(
                isinstance(k, str) and isinstance(v, (int, float, str)) and not isinstance(v, bool)
                for k, v in table.items()
            ):
                problems.append(f"{key} values must be numbers or text")
    return problems


def check(submission: Path, test: Path, format_path: Path, template: Path | None = None) -> Report:
    report = Report()
    fmt = json.loads(format_path.read_text(encoding="utf-8-sig"))
    required = fmt["required_columns"]
    formats = fmt["field_formats"]
    columns, rows = read_rows(submission)
    if columns != required:
        report.error("columns", f"must be exactly {required} in this order, found {columns}")
        return report
    test_columns, test_rows = read_rows(test)
    if "record_id" not in test_columns or "do_not_predict_fields" not in test_columns:
        report.error("test file", f"lacks record_id or do_not_predict_fields; found {test_columns[:5]}")
        return report
    records = {row["record_id"]: row for row in test_rows}
    ids = [row["article_id"] for row in rows]
    if len(ids) != len(set(ids)):
        report.error("article_id", f"{len(ids) - len(set(ids))} duplicate ids")
    missing, extra = set(records) - set(ids), set(ids) - set(records)
    if missing:
        report.error(
            "article_id", f"{len(missing)} Test record ids are missing, for example {sorted(missing)[:3]}"
        )
    if extra:
        report.error(
            "article_id", f"{len(extra)} ids are not Test record ids, for example {sorted(extra)[:3]}"
        )
    if template is not None:
        _, template_rows = read_rows(template)
        leaked = set(ids) & {row["record_id"] for row in template_rows}
        if leaked:
            report.error("article_id", f"template records must not be submitted: {sorted(leaked)}")
    for row in rows:
        record = records.get(row["article_id"])
        try:
            blocked = set(json.loads(record["do_not_predict_fields"])) if record else set()
        except ValueError:
            report.error(
                f"{row['article_id']}.do_not_predict_fields", "Test cell is not valid JSON; check by hand"
            )
            blocked = set()
        for name in required[1:]:
            cell = row[name]
            where = f"{row['article_id']}.{name}"
            if cell == "":
                continue
            if CONTROL.search(cell):
                report.error(where, "contains a control character")
            if name in blocked:
                report.error(where, "is listed in do_not_predict_fields and must be blank")
            spec = formats[name]
            if spec["type"] == "string":
                value: object = cell
            else:
                try:
                    value = json.loads(cell)
                except ValueError:
                    report.error(where, "is not valid JSON")
                    continue
            for problem in check_shape(name, spec, value):
                report.error(where, problem)
            texts = list(_walk_strings(value))
            for text in texts:
                if text.strip().lower() in PLACEHOLDERS:
                    report.error(where, f"contains the placeholder {text!r}; leave it blank instead")
                if "[MASKED]" in text:
                    report.error(where, "contains [MASKED]")
            if value == spec["empty_value"]:
                report.warn(where, "equals the empty value; a blank cell is clearer")
            if record and name in ("weight", "dimensions") and isinstance(value, dict):
                volume = record.get("VOLUME", "").strip()
                axes = [value.get(k, "") for k in ("height", "width", "depth", "value")]
                if volume and volume in axes:
                    report.error(
                        where, f"copies VOLUME {volume!r}, which is not a product weight or dimension"
                    )
                filled = [a for a in axes if a]
                if name == "dimensions" and len(filled) == 3 and len(set(filled)) == 1:
                    report.warn(
                        where, "height, width and depth are all equal; check that one value was not copied"
                    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--format", type=Path, required=True)
    parser.add_argument("--template", type=Path)
    args = parser.parse_args(argv)
    report = check(args.submission, args.test, args.format, args.template)
    for line in report.errors:
        print("ERROR", line)
    for line in report.warnings[:50]:
        print("WARNING", line)
    print(f"{len(report.errors)} errors, {len(report.warnings)} warnings")
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
