"""Stage 2: transcribe the text printed on each product image.

Qwen3.5-4B in fp16 on one T4, images at full size (1200 px; probe v2 showed that 896 and 672 px
turn "411g" into "415g"), batches of 4 (probe v2: batch 4 equals batch 1 for 32 of 33 cases),
greedy decoding. Every image is read once; the result is a JSON line per image.

    python -m dischem.vision --data DIR --out transcripts.jsonl [--split test|template] [--limit N]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path

MODEL, REVISION = "Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
PROMPT = (
    "Transcribe the text printed on this product packaging, line by line, exactly as printed. "
    "Output only the transcribed lines, with no introduction and no comments. "
    "If no text is legible, output NONE."
)
SPLITS = {"test": "Test_Masked.csv", "template": "template_input.csv", "dev": "unlabelled_data.csv"}
MAX_NEW_TOKENS = 384
BATCH = 4


def image_jobs(
    data: Path, split: str, limit: int | None = None,
    record_ids: set[str] | None = None, first_only: set[str] | None = None,
) -> list[tuple[str, Path]]:
    """(record_id, image path) for every record of the split that has an image, in a fixed order."""
    import pandas as pd

    with (data / SPLITS[split]).open(newline="", encoding="utf-8-sig") as handle:
        ids = [row["record_id"] for row in csv.DictReader(handle)]
    mapping = pd.read_excel(data / "image_mapping.xlsx", dtype=str).fillna("")
    image_dir = next(data.glob("**/images/img_000001.jpg")).parent
    wanted = set(ids[:limit] if limit is not None else ids)
    if record_ids is not None:
        wanted &= record_ids
    jobs = [
        (row.record_id, image_dir / Path(row.img_filename).name)
        for row in mapping.itertuples()
        if row.record_id in wanted and row.img_filename  # an empty name means "no image" (probe v2)
    ]
    missing = [str(path) for _, path in jobs if not path.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} mapped images are not on disk, for example {missing[:3]}")
    jobs.sort(key=lambda job: (job[0], job[1].name))
    if first_only:
        seen = set()
        filtered = []
        for job in jobs:
            if job[0] not in first_only or job[0] not in seen:
                filtered.append(job)
                seen.add(job[0])
        jobs = filtered
    return jobs


def transcribe(jobs: list[tuple[str, Path]], model, processor) -> tuple[list[dict], dict]:
    import torch
    from PIL import Image
    text = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}],
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    )
    started = time.monotonic()
    transcripts = []
    input_tokens = output_tokens = 0
    for i in range(0, len(jobs), BATCH):
        chunk = jobs[i : i + BATCH]
        with ExitStack() as stack:
            images = [stack.enter_context(Image.open(path)).convert("RGB") for _, path in chunk]
            inputs = processor(text=[text] * len(chunk), images=images, return_tensors="pt", padding=True).to(
                "cuda:0"
            )
            input_tokens += int(inputs["attention_mask"].sum().item())
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
            for (record_id, image_path), row in zip(chunk, generated):
                output = row[inputs["input_ids"].shape[1] :]
                output_tokens += int(output.shape[0])
                transcript = processor.decode(output, skip_special_tokens=True)
                transcripts.append({"record_id": record_id, "image": image_path.name, "transcript": transcript.strip()})
            for image in images:
                image.close()
            del images, inputs, generated, row, output
        if i % (BATCH * 25) == 0:
            done = i + len(chunk)
            rate = (time.monotonic() - started) / done
            print(f"{done}/{len(jobs)} images, {rate:.2f} s per image", flush=True)
    seconds = time.monotonic() - started
    return transcripts, {
        "images": len(jobs),
        "seconds": round(seconds, 1),
        "seconds_per_image": round(seconds / max(len(jobs), 1), 2),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "peak_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Transcribe the product images of one split.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", default="test", choices=sorted(SPLITS))
    parser.add_argument("--limit", type=int, help="first N records of the split only")
    args = parser.parse_args(argv)
    jobs = image_jobs(args.data, args.split, args.limit)
    from dischem.llm import QwenGenerator

    generator = QwenGenerator()
    transcripts, summary = transcribe(jobs, generator.model, generator.processor)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for item in transcripts:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    summary |= {"split": args.split, "model": MODEL, "revision": REVISION}
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
