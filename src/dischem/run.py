"""The pipeline command (task T7). One command produces a submission file from the raw data.

    python -m dischem.run --data DIR --out submission.csv --stage rules
    python -m dischem.run --data DIR --out template_pred.csv --stage rules --split template

`--split test` reads Test_Masked.csv; `--split template` reads template_input.csv and, after the
run, scores the output against template.csv with `dischem.evaluate` (a rough local check only).
`--split dev` builds the self-masked development set from unlabelled_data.csv (`dischem.devset`,
`--limit` records, default 300) and scores the structured fields against the hidden values.
Stages: `rules` is upload 1 (no model); `text` adds the model calls; `image` also uses the image transcriptions.
A JSON summary (counts, timings, field fill rates) is written next to the output file.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path

from dischem import baseline, devset, evaluate, pack, post, submission, text_stage, vision
from dischem.switches import SWITCHES, parse_switches

SPLITS = {"test": "Test_Masked.csv", "template": "template_input.csv", "dev": "unlabelled_data.csv"}
STAGES = ("rules", "text", "image")
IMAGE_SCOPES = ("none", "no_pack_size_first_image")


REQUIRED_INPUT = ("record_id", "Product Name", "do_not_predict_fields")


def read_records(path: Path) -> list[dict[str, str]]:
    # csv keeps every cell as text, so ids such as "000123" keep their leading zeros.
    # utf-8-sig drops the byte-order mark that the challenge CSV files start with; with plain
    # utf-8 the first header became "\ufeffrecord_id" and every article_id came out blank
    # (first Kaggle run, commit 65bbc01).
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def check_inputs(records: list[dict[str, str]], path: Path) -> None:
    """Stop loudly when the input lacks what every output row depends on."""
    if not records:
        raise SystemExit(f"{path} has no records")
    missing = [column for column in REQUIRED_INPUT if column not in records[0]]
    if missing:
        raise SystemExit(f"{path} lacks the columns {missing}; found {list(records[0])[:5]}")
    blank = sum(1 for record in records if not record["record_id"].strip())
    if blank:
        raise SystemExit(f"{path} has {blank} records with an empty record_id")


def run(
    data: Path, out: Path, stage: str, split: str, limit: int | None = None,
    generator=None, image_scope: str = "none", transcriber=None,
    switches: frozenset[str] = frozenset(),
) -> dict:
    if stage not in STAGES:
        raise SystemExit(f"unknown stage {stage!r}; available: {STAGES}")
    if image_scope not in IMAGE_SCOPES:
        raise SystemExit(f"unknown image scope {image_scope!r}; available: {IMAGE_SCOPES}")
    unknown = switches - SWITCHES
    if unknown:
        raise SystemExit(f"unknown switches: {', '.join(sorted(unknown))}; valid: {', '.join(sorted(SWITCHES))}")
    started = time.time()
    records = read_records(data / SPLITS[split])
    references: dict[str, dict[str, str]] = {}
    if split == "dev":
        # The unlabelled file has no do_not_predict_fields; devset.build adds an empty list.
        records, references = devset.build(records, n=limit or 300)
    records = records[:limit]
    check_inputs(records, data / SPLITS[split])
    vocabulary = None
    if "variant_from_name" in switches:
        # The unlabelled file is used only as a value vocabulary. Dev records are left out of it, so a
        # dev score never sees its own hidden values.
        own = {str(record["record_id"]) for record in records} if split == "dev" else set()
        vocabulary = post.build_variant_vocabulary(
            [record for record in read_records(data / SPLITS["dev"]) if str(record["record_id"]) not in own])
    if stage in {"text", "image"}:
        template_inputs = read_records(data / "template_input.csv")
        template_outputs = read_records(data / "template.csv")
        if len(template_inputs) != len(template_outputs) or any(
            source["record_id"] != target["article_id"]
            for source, target in zip(template_inputs, template_outputs)
        ):
            raise SystemExit("template input and output IDs do not match")
        templates = list(zip(template_inputs, template_outputs))
        if generator is None:
            from dischem.llm import QwenGenerator

            generator = QwenGenerator()
        if stage == "image":
            rules_rows = [baseline.rules_row(record, switches) for record in records]
            scope = pack.image_scope(records, rules_rows, image_scope)
            jobs = vision.image_jobs(data, split, None if split == "dev" else limit,
                                     set(scope), {key for key, first in scope.items() if first})
            if transcriber is None:
                transcripts, image_stats = vision.transcribe(jobs, generator.model, generator.processor)
                import torch

                torch.cuda.empty_cache()
            else:
                image_started = time.monotonic()
                result = transcriber(jobs)
                if isinstance(result, tuple):
                    transcripts, image_stats = result
                else:
                    transcripts = result
                    image_stats = {"seconds": round(time.monotonic() - image_started, 2),
                                   "input_tokens": 0, "output_tokens": 0}
            # Keep the raw transcripts next to the output, so a submitted run can be audited.
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.with_suffix(".transcripts.jsonl").open("w", encoding="utf-8") as handle:
                for item in transcripts:
                    handle.write(json.dumps(item, ensure_ascii=False) + "\n")
            grouped: dict[str, list[str]] = {}
            for item in transcripts:
                grouped.setdefault(str(item["record_id"]), []).append(item["transcript"])
            pack_texts = {}
            removed = 0
            for record in records:
                record_id = str(record["record_id"])
                cleaned, count = pack.clean_pack_text_with_count(record, grouped.get(record_id, []))
                removed += count
                if cleaned:
                    pack_texts[record_id] = cleaned
            image_stats = dict(image_stats) | {
                "images_read": len(jobs),
                "records_with_pack_text": len(pack_texts),
                "pack_quantities_removed": removed,
            }
            rows, stage_stats = text_stage.text_rows(records, templates, generator, pack_texts, switches,
                                                     vocabulary)
        else:
            rows, stage_stats = text_stage.text_rows(records, templates, generator, switches=switches,
                                                     vocabulary=vocabulary)
    else:
        rows = [baseline.rules_row(record, switches) for record in records]
    out.parent.mkdir(parents=True, exist_ok=True)
    submission.write_csv(rows, out)
    if stage in {"text", "image"} and "save_replies" in switches:
        reply_lines = stage_stats.pop("_replies", [])
        with out.with_suffix(".replies.jsonl").open("w", encoding="utf-8") as handle:
            for item in reply_lines:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    cells = read_records(out)
    summary: dict = {
        "stage": stage,
        "image_scope": image_scope,
        "switches": sorted(switches),
        "split": split,
        "records": len(records),
        "seconds": round(time.time() - started, 2),
        "python": platform.python_version(),
        "output": str(out),
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "filled": {
            column: sum(1 for c in cells if c[column]) for column in cells[0] if column != "article_id"
        }
        if cells
        else {},
    }
    if stage in {"text", "image"}:
        summary["text_stage"] = stage_stats
    if stage == "image":
        summary["image_stage"] = image_stats
    if "weight_from_name" in switches:
        without = switches - {"weight_from_name"}
        summary["weight_from_name"] = sum(
            bool(baseline.rules_row(record, switches)["weight"]["value"])
            and not baseline.rules_row(record, without)["weight"]["value"]
            for record in records
        )
    if vocabulary is not None:
        summary["variant_vocabulary"] = dict(sorted(Counter(vocabulary.values()).items()))
    if split == "template":
        references = {row["article_id"]: row for row in read_records(data / "template.csv")}
        predictions = {row["article_id"]: row for row in cells}
        summary["template_eval"] = evaluate.evaluate(predictions, references)
    if split == "dev":
        predictions = {row["article_id"]: row for row in cells}
        summary["dev_eval"] = evaluate.evaluate(predictions, references)
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a submission file from the raw data.")
    parser.add_argument("--data", type=Path, required=True, help="folder with the challenge files")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", default="rules", choices=STAGES)
    parser.add_argument("--image-scope", default="none", choices=IMAGE_SCOPES)
    parser.add_argument("--switches", default="", help="comma-separated opt-in changes")
    parser.add_argument("--split", default="test", choices=sorted(SPLITS))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    summary = run(args.data, args.out, args.stage, args.split, args.limit,
                  image_scope=args.image_scope, switches=parse_switches(args.switches))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
