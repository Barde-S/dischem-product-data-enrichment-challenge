"""End-to-end: the pipeline command on a small data folder, then the real checker on its output."""

import csv
import json
import shutil
from pathlib import Path

from dischem import checker, run

FIXTURES = Path(__file__).parent / "fixtures"


def data_folder(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    data.mkdir()
    shutil.copy(FIXTURES / "records.csv", data / "Test_Masked.csv")
    shutil.copy(FIXTURES / "records.csv", data / "template_input.csv")
    shutil.copy(FIXTURES / "submission_format.json", data / "submission_format.json")
    columns = json.loads((FIXTURES / "submission_format.json").read_text())["required_columns"]
    with (data / "template.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerow(
            {c: "" for c in columns}
            | {
                "article_id": "0001",
                "online_name": "Example Soap 200ml",
                "product_specifications": json.dumps(
                    {
                        "pack_size": {"value": "200", "unit": "ml"},
                        "application_area": [],
                        "packaging_type": "Box",
                        "packaging_material": [],
                        "other": [],
                    }
                ),
            }
        )
        writer.writerow({c: "" for c in columns} | {"article_id": "0002"})
    return data


def test_rules_run_passes_the_checker(tmp_path):
    data = data_folder(tmp_path)
    out = tmp_path / "out" / "submission.csv"
    summary = run.run(data, out, "rules", "test")
    assert summary["records"] == 2
    with out.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["article_id"] for r in rows] == ["0001", "0002"]  # leading zeros kept
    assert rows[0]["ingredient_information"] == ""  # blocked in the fixture
    assert json.loads(rows[0]["product_specifications"])["packaging_type"] == "Box"
    assert "8.305" not in out.read_text()  # VOLUME never copied
    report = checker.check(out, data / "Test_Masked.csv", data / "submission_format.json")
    assert report.errors == []
    assert json.loads(out.with_suffix(".summary.json").read_text())["sha256"] == summary["sha256"]


def test_template_split_is_scored(tmp_path):
    data = data_folder(tmp_path)
    summary = run.run(data, tmp_path / "template_pred.csv", "rules", "template")
    result = summary["template_eval"]
    assert result["online_name"]["token_f1"] == 1.0
    spec = result["product_specifications"]
    # reference: pack value, pack unit, packaging type; prediction: pack 200 ml from the name, Box
    assert (spec["tp"], spec["fp"], spec["fn"]) == (3, 0, 0)


def test_rerun_gives_identical_file(tmp_path):
    data = data_folder(tmp_path)
    first = run.run(data, tmp_path / "a.csv", "rules", "test")["sha256"]
    second = run.run(data, tmp_path / "b.csv", "rules", "test")["sha256"]
    assert first == second


def test_cli_switches_are_recorded_without_changing_default_csv(tmp_path):
    data = data_folder(tmp_path)
    default = tmp_path / "default.csv"
    explicit = tmp_path / "explicit.csv"
    assert run.main(["--data", str(data), "--out", str(default), "--stage", "rules"]) == 0
    assert run.main(["--data", str(data), "--out", str(explicit), "--stage", "rules",
                     "--switches", ""]) == 0
    assert default.read_bytes() == explicit.read_bytes()
    assert json.loads(explicit.with_suffix(".summary.json").read_text())["switches"] == []


def test_byte_order_mark_is_handled(tmp_path):
    """Regression: the real CSV files start with a BOM; ids must survive and the checker must run."""
    data = data_folder(tmp_path)
    for name in ("Test_Masked.csv", "template.csv"):
        path = data / name
        path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
    out = tmp_path / "submission.csv"
    run.run(data, out, "rules", "test")
    with out.open(newline="", encoding="utf-8") as handle:
        assert [r["article_id"] for r in csv.DictReader(handle)] == ["0001", "0002"]
    assert checker.check(out, data / "Test_Masked.csv", data / "submission_format.json").errors == []
    assert (
        run.run(data, tmp_path / "t.csv", "rules", "template")["template_eval"]["online_name"]["token_f1"]
        == 1.0
    )


def test_missing_record_id_stops_the_run(tmp_path):
    import pytest

    data = data_folder(tmp_path)
    path = data / "Test_Masked.csv"
    path.write_text(path.read_text().replace("record_id", "id", 1))
    with pytest.raises(SystemExit, match="lacks the columns"):
        run.run(data, tmp_path / "s.csv", "rules", "test")
    path.write_text(path.read_text().replace("id", "record_id", 1).replace("0002,", ",", 1))
    with pytest.raises(SystemExit, match="empty record_id"):
        run.run(data, tmp_path / "s.csv", "rules", "test")


def test_text_run_with_fake_generator_passes_checker(tmp_path):
    from dischem.llm import FakeGenerator

    data = data_folder(tmp_path)
    seen = []

    def reply(prompt, cap):
        seen.append((prompt, cap))
        if cap == 256:
            return '{"variant_flavour":["Cherry"]}'  # ungrounded, so it is removed
        return "broken"  # keep the rules descriptions

    out = tmp_path / "text.csv"
    summary = run.run(data, out, "text", "test", generator=FakeGenerator(reply))
    assert summary["text_stage"]["call_a"] == 2
    assert summary["text_stage"]["call_b"] == 1
    assert summary["text_stage"]["dropped"]["variant_flavour"] == 2
    assert checker.check(out, data / "Test_Masked.csv", data / "submission_format.json").errors == []
    assert "ingredient_information" not in seen[0][0][-1]["content"]
    assert "8.305" not in str(seen)


def test_save_replies_writes_one_json_line_per_call_without_output_changes(tmp_path):
    from dischem.llm import FakeGenerator

    data = data_folder(tmp_path)
    base = tmp_path / "base.csv"
    saved = tmp_path / "saved.csv"
    base_summary = run.run(data, base, "text", "test", generator=FakeGenerator(lambda prompt, cap: "{}"))
    saved_summary = run.run(data, saved, "text", "test", generator=FakeGenerator(lambda prompt, cap: "{}"),
                            switches=frozenset({"save_replies"}))
    assert base.read_bytes() == saved.read_bytes()
    assert base_summary.keys() == saved_summary.keys()
    assert base_summary["text_stage"].keys() == saved_summary["text_stage"].keys()
    lines = saved.with_suffix(".replies.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == saved_summary["text_stage"]["call_a"] + saved_summary["text_stage"]["call_b"]
    replies = [json.loads(line) for line in lines]
    assert [item["call"] for item in replies] == ["A", "A", "B"]
    assert all("reply" in item and "record_id" in item and "pack_path" in item for item in replies)
    assert all("keeps_short" not in item and "long_floor" not in item for item in replies[:2])
    assert all("keeps_short" in item and "long_floor" in item for item in replies[2:])


def test_save_replies_rules_stage_writes_nothing(tmp_path):
    data = data_folder(tmp_path)
    out = tmp_path / "rules.csv"
    run.run(data, out, "rules", "test", switches=frozenset({"save_replies"}))
    assert not out.with_suffix(".replies.jsonl").exists()


def test_text_run_regression_with_empty_pack_setting(tmp_path):
    from dischem.llm import FakeGenerator

    data = data_folder(tmp_path)
    reply = lambda prompt, cap: "{}"
    old = tmp_path / "old.csv"
    explicit = tmp_path / "explicit.csv"
    run.run(data, old, "text", "test", generator=FakeGenerator(reply))
    run.run(data, explicit, "text", "test", generator=FakeGenerator(reply), image_scope="none")
    assert old.read_bytes() == explicit.read_bytes()
    rows = list(csv.DictReader(old.open(newline="", encoding="utf-8")))
    assert rows[0]["short_description"] != ""
    assert rows[1]["short_description"] == ""  # blank identity in this synthetic fixture


def test_image_run_with_fake_transcriber_and_real_checker(tmp_path):
    import pandas as pd

    from dischem.llm import FakeGenerator

    data = data_folder(tmp_path)
    images = data / "product_images" / "images"
    images.mkdir(parents=True)
    for name in ("img_000001.jpg", "img_000002.jpg"):
        (images / name).write_bytes(b"fixture")
    pd.DataFrame({"record_id": ["0001", "0002"],
                  "img_filename": ["images/img_000001.jpg", "images/img_000002.jpg"]}).to_excel(
        data / "image_mapping.xlsx", index=False
    )

    def transcriber(jobs):
        return ([{"record_id": record_id, "image": path.name,
                  "transcript": "A mild soap with lavender fragrance is printed on this package."}
                 for record_id, path in jobs],
                {"seconds": 0.01, "input_tokens": 12, "output_tokens": 9})

    out = tmp_path / "image.csv"
    summary = run.run(data, out, "image", "test", generator=FakeGenerator(lambda prompt, cap: "{}"),
                      transcriber=transcriber)
    assert summary["image_scope"] == "none"
    assert summary["image_stage"]["images_read"] == 1
    assert summary["image_stage"]["records_with_pack_text"] == 1
    assert summary["text_stage"]["call_b_pack_path"] == 1
    saved = [json.loads(line) for line in out.with_suffix(".transcripts.jsonl").read_text().splitlines()]
    assert [item["record_id"] for item in saved] == ["0002"]  # the record with no description
    assert checker.check(out, data / "Test_Masked.csv", data / "submission_format.json").errors == []


def _image_bundle_data(tmp_path, edits):
    import pandas as pd

    data = data_folder(tmp_path)
    path = data / "Test_Masked.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
        fields = list(rows[0])
    for index, values in edits.items():
        rows[index].update(values)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    images = data / "product_images" / "images"
    images.mkdir(parents=True)
    (images / "img_000001.jpg").write_bytes(b"fixture")
    (images / "img_000002.jpg").write_bytes(b"fixture")
    pd.DataFrame({"record_id": ["0002"], "img_filename": ["images/img_000002.jpg"]}).to_excel(
        data / "image_mapping.xlsx", index=False)
    return data


def _blank_transcriber(jobs):
    return [{"record_id": record_id, "image": path.name, "transcript": "NONE"}
            for record_id, path in jobs]


def test_image_upload_four_bundle_passes_checker(tmp_path):
    from dischem.llm import FakeGenerator

    data = _image_bundle_data(tmp_path, {0: {
        "Product Name": "Example Mango Soap 200ml",
        "Product Description": "It has a mild peppery flavour. It has fruity notes. Model A1. Net weight: 450 g. Height: 50 cm.",
        "Nutritional Information": '{"serving_size":"117gram (g"}',
        "Specifications": "<table><tr><td>Recyclable Packaging</td><td>Yes</td></tr></table>",
    }})
    switches = frozenset({"variant_evidence", "other_append", "serving_size_json", "labelled_measures"})

    def reply(prompt, cap):
        if cap != 256 or "Record ID (metadata only): 0002" in prompt[-1]["content"]:
            return "{}"
        return json.dumps({"variant_flavour": ["Mango", "mild peppery", "fruity notes"],
                           "other": [{"attribute": "recyclable_packaging", "value": "Yes"},
                                     {"attribute": "model", "value": "A1"}],
                           "weight": {"value": "450", "unit": "g"},
                           "dimensions": {"height": "50", "width": "", "depth": "9", "unit": "cm"}})

    out = tmp_path / "bundle4.csv"
    summary = run.run(data, out, "image", "test", generator=FakeGenerator(reply),
                      transcriber=_blank_transcriber, switches=switches)
    cells = list(csv.DictReader(out.open(newline="", encoding="utf-8")))
    assert json.loads(cells[0]["variant_attributes"])["flavour"] == ["Mango", "mild peppery"]
    assert json.loads(cells[0]["product_specifications"])["other"] == [
        {"attribute": "recyclable_packaging", "value": "Yes"}, {"attribute": "model", "value": "A1"}]
    assert json.loads(cells[0]["nutritional_information"])["serving_size"] == {
        "value": "117", "unit": "gram (g)"}
    assert json.loads(cells[0]["weight"]) == {"value": "450", "unit": "g"}
    assert json.loads(cells[0]["dimensions"])["depth"] == ""
    assert summary["text_stage"]["dropped"]["variant_no_evidence"] == 1
    assert summary["switches"] == sorted(switches)
    assert checker.check(out, data / "Test_Masked.csv", data / "submission_format.json").errors == []


def test_image_upload_five_bundle_passes_checker(tmp_path):
    from dischem.llm import FakeGenerator

    data = _image_bundle_data(tmp_path, {
        0: {"Product Description": "A plain soap.\nKey Features: **Soft** finish and *81% care.",
            "Short Description": "A plain soap."},
        1: {"Product Name": "Acme Toy", "T_CATEGORY": "TOYS", "T_BRAND": "Acme"},
    })
    switches = frozenset({"variant_evidence", "other_append", "serving_size_json", "labelled_measures",
                          "long_gate", "fallback_headers", "filler_text"})
    revised = "Example Soap 200ml is a plain soap with a soft finish and 81% care."
    def reply(prompt, cap):
        return json.dumps({"short_description": "tiny", "long_description": revised}) if cap == 320 else "{}"
    out = tmp_path / "bundle5.csv"
    summary = run.run(data, out, "image", "test", generator=FakeGenerator(reply),
                      transcriber=_blank_transcriber, switches=switches)
    cells = list(csv.DictReader(out.open(newline="", encoding="utf-8")))
    assert cells[0]["short_description"] == "A plain soap."
    assert cells[0]["long_description"] == revised
    assert cells[1]["long_description"] == "Acme Toy is a product in the toys range from Acme."
    assert summary["text_stage"]["text_fallbacks"]["short_length"] == 0
    assert checker.check(out, data / "Test_Masked.csv", data / "submission_format.json").errors == []


UPLOAD6 = frozenset({"variant_evidence", "other_append", "serving_size_json", "labelled_measures",
                     "long_gate", "fallback_headers", "filler_text", "salvage_json", "weight_from_name"})
UPLOAD7 = UPLOAD6 | {"weight_from_pack_size", "weight_from_pack_text", "variant_from_name"}


def test_image_upload_six_weight_rule_passes_checker(tmp_path):
    from dischem.llm import FakeGenerator

    data = _image_bundle_data(tmp_path, {0: {"Product Name": "Acme Powder 450g"}})
    out = tmp_path / "bundle6.csv"
    summary = run.run(data, out, "image", "test", generator=FakeGenerator(lambda prompt, cap: "{}"),
                      transcriber=_blank_transcriber, switches=UPLOAD6)
    cells = list(csv.DictReader(out.open(newline="", encoding="utf-8")))
    assert json.loads(cells[0]["weight"]) == {"value": "450", "unit": "g"}
    assert summary["weight_from_name"] == 1
    assert checker.check(out, data / "Test_Masked.csv", data / "submission_format.json").errors == []


def _unlabelled(data):
    rows = [{"record_id": f"u{i}", "Product Name": name, "Specifications":
             f"<table><tr><td>Flavour</td><td>{value}</td></tr></table>"}
            for i, (name, value) in enumerate([("Yum Strawberry Drink", "Strawberry"),
                                               ("Yum Strawberry Bar", "Strawberry"),
                                               ("Yum Mango Bar", "Mango")])]
    with (data / "unlabelled_data.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_image_upload_seven_post_rules_pass_checker(tmp_path):
    from dischem.llm import FakeGenerator

    data = _image_bundle_data(tmp_path, {
        0: {"Product Name": "Acme Lip Balm Strawberry",
            "Specifications": "<table><tr><td>Pack Size</td><td>15 gram (g)</td></tr></table>"},
        1: {"Product Name": "Acme Bar Mango"},
    })
    _unlabelled(data)

    def transcriber(jobs):
        return [{"record_id": record_id, "image": path.name, "transcript": "NET WT 450g\nProtein 20g"}
                for record_id, path in jobs]

    out = tmp_path / "bundle7.csv"
    summary = run.run(data, out, "image", "test", generator=FakeGenerator(lambda prompt, cap: "{}"),
                      transcriber=transcriber, switches=UPLOAD7)
    cells = list(csv.DictReader(out.open(newline="", encoding="utf-8")))
    assert json.loads(cells[0]["weight"]) == {"value": "15", "unit": "g"}
    assert json.loads(cells[0]["variant_attributes"])["flavour"] == ["Strawberry"]
    assert json.loads(cells[1]["weight"]) == {"value": "450", "unit": "g"}
    assert cells[1]["variant_attributes"] == ""  # "Mango" has support 1 in the unlabelled file
    assert summary["text_stage"]["post"] == {"variant_from_name": 1, "variant_from_name_flavour": 1,
                                             "weight_from_pack_size": 1, "weight_from_pack_text": 1}
    assert summary["variant_vocabulary"] == {"flavour": 1}
    assert checker.check(out, data / "Test_Masked.csv", data / "submission_format.json").errors == []


def test_variant_from_name_without_the_unlabelled_file_stops_the_run(tmp_path):
    import pytest

    from dischem.llm import FakeGenerator

    data = _image_bundle_data(tmp_path, {})
    with pytest.raises(FileNotFoundError):
        run.run(data, tmp_path / "x.csv", "image", "test", generator=FakeGenerator(lambda prompt, cap: "{}"),
                transcriber=_blank_transcriber, switches=UPLOAD7)


def test_dev_run_leaves_dev_records_out_of_the_vocabulary(tmp_path):
    from dischem.llm import FakeGenerator

    data = data_folder(tmp_path)
    _unlabelled(data)
    summary = run.run(data, tmp_path / "dev.csv", "text", "dev", generator=FakeGenerator(lambda prompt, cap: "{}"),
                      switches=frozenset({"variant_from_name"}))
    assert summary["records"] == 3  # every unlabelled record with a table is a dev record here
    assert summary["variant_vocabulary"] == {}
    summary = run.run(data, tmp_path / "test.csv", "text", "test", generator=FakeGenerator(lambda prompt, cap: "{}"),
                      switches=frozenset({"variant_from_name"}))
    assert summary["variant_vocabulary"] == {"flavour": 1}
