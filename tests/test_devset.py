"""Tests for the self-masked development set. Records are made up; only the formats are real."""

import csv
import json

from dischem import devset, run

COLUMNS = [
    "record_id",
    "category_group",
    "Product Name",
    "Short Description",
    "Product Description",
    "Nutritional Information",
    "Specifications",
    "T_DEPARTMENT",
    "T_CATEGORY",
    "T_BMC",
    "T_BRAND",
    "T_ARTICLE_CATEGORY",
    "T_WEIGHT_UNIT",
    "VOLUME",
    "T_VOLUME_UNIT",
]


def table(*rows):
    return "<table>" + "".join(f"<tr><td>{a}</td><td>{v}</td></tr>" for a, v in rows) + "</table>"


def records(n=200):
    out = []
    for i in range(n):
        spec = (
            table(
                ("Pack Size", f"{100 + i} millilitre (ml)"),
                ("Weight", str(50 + i)),
                ("Height", "164"),
                ("Packaging Type", "Bottle"),
            )
            if i % 4
            else ""
        )
        out.append(
            {c: "" for c in COLUMNS}
            | {
                "record_id": f"{i:05d}",
                "Product Name": f"Example Lotion {100 + i}ml",
                "Short Description": "A lotion.",
                "Product Description": "A lotion.\n\nStorage: keep dry.",
                "Nutritional Information": "{}",
                "Specifications": spec,
            }
        )
    return out


def test_build_is_deterministic_and_uses_only_records_with_tables():
    a_inputs, a_refs = devset.build(records(), n=50, seed=7)
    b_inputs, b_refs = devset.build(records(), n=50, seed=7)
    assert a_inputs == b_inputs and a_refs == b_refs
    assert len(a_inputs) == 50
    assert all("<tr>" in r["Specifications"] for r in a_inputs)
    assert devset.build(records(), n=50, seed=8)[0] != a_inputs


def test_masking_rates_are_close_to_test():
    inputs, _ = devset.build(records(400), n=300, seed=1)
    cells = sum(r["Specifications"].count("<tr>") for r in inputs)
    masked = sum(r["Specifications"].count("[MASKED]") for r in inputs)
    blank = sum(1 for r in inputs if not r["Product Description"])
    assert abs(masked / cells - devset.CELL_MASK_RATE) < 0.05
    assert abs(blank / len(inputs) - devset.BLANK_DESCRIPTION_RATE) < 0.07


def test_reference_comes_from_the_unmasked_record():
    inputs, refs = devset.build(records(), n=30, seed=3)
    for record in inputs:
        ref = refs[record["record_id"]]
        assert "[MASKED]" not in json.dumps(ref)
        assert json.loads(ref["weight"])["value"] == str(50 + int(record["record_id"]))
        assert ref["online_name"] == "" and ref["short_description"] == ""  # text is not scored


def test_dev_split_runs_and_scores(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    with (data / "unlabelled_data.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(records())
    summary = run.run(data, tmp_path / "dev.csv", "rules", "dev", limit=60)
    result = summary["dev_eval"]
    assert summary["records"] == 60
    # Rules only copy unmasked cells, so they never add a false weight; masked weights are misses.
    assert result["weight"]["fp"] == 0 and result["weight"]["fn"] > 0
    assert 0 < result["weight"]["f1"] < 1
    assert result["online_name"]["records"] == 0
