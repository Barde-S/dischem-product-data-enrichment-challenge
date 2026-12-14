"""Small generator interface and the pinned local Qwen implementation."""

import re
import time
from collections.abc import Callable
from typing import Protocol

from dischem.vision import MODEL, REVISION


class Generator(Protocol):
    stats: dict

    def generate(self, prompts: list[list[dict]], max_new_tokens: int) -> list[str]: ...


def run_batches(items: list, size: int, run_chunk: Callable[[list], list[str]],
                oom_error: type[BaseException], on_oom: Callable[[], None]) -> list[str]:
    """Run `items` in batches of `size`, in order. A batch that runs out of GPU memory is retried
    once, one item at a time (charter rule 5 allows one retry). The upload 4 run (2026-12-02) failed
    after 164 minutes when a batch of the eight longest call B prompts ran out of memory on the T4.
    A batch that fits is run exactly as before, so its replies do not change."""
    results: list[str] = []
    for offset in range(0, len(items), size):
        chunk = items[offset : offset + size]
        try:
            results.extend(run_chunk(chunk))
            continue
        except oom_error:
            pass
        # Outside the except block, so the failed attempt's tensors are already released.
        on_oom()
        for item in chunk:
            results.extend(run_chunk([item]))
    return results


class FakeGenerator:
    def __init__(self, reply: Callable[[list[dict], int], str]):
        self.reply = reply
        self.stats = {"input_tokens": 0, "output_tokens": 0, "seconds": 0.0}

    def generate(self, prompts: list[list[dict]], max_new_tokens: int) -> list[str]:
        results = [self.reply(prompt, max_new_tokens) for prompt in prompts]
        self.stats["input_tokens"] += sum(len(str(prompt).split()) for prompt in prompts)
        self.stats["output_tokens"] += sum(len(result.split()) for result in results)
        return results


class QwenGenerator:
    """Text-only chat on one T4. Lazy imports keep unit tests independent of transformers."""

    def __init__(self):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForImageTextToText, AutoProcessor

        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        path = snapshot_download(MODEL, revision=REVISION)
        self.processor = AutoProcessor.from_pretrained(path)
        self.processor.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(
            path, dtype=torch.float16, device_map="cuda:0", attn_implementation="sdpa"
        )
        self.model.eval()
        self.stats = {
            "input_tokens": 0,
            "output_tokens": 0,
            "seconds": 0.0,
            "model": MODEL,
            "revision": REVISION,
            "batch_size": 8,
            "oom_retries": 0,
        }

    def generate(self, prompts: list[list[dict]], max_new_tokens: int) -> list[str]:
        import torch

        tokenizer = self.processor.tokenizer
        prepared = []
        for index, prompt in enumerate(prompts):
            chat = self.processor.apply_chat_template(
                prompt, add_generation_prompt=True, tokenize=False, enable_thinking=False
            )
            record_id = re.search(r"Record ID \(metadata only\): ([^\n]+)", prompt[-1]["content"])
            prepared.append(
                (index, chat, len(tokenizer.encode(chat)), record_id.group(1) if record_id else "")
            )
        prepared.sort(key=lambda item: (item[2], item[3]))
        def run_chunk(chunk: list) -> list[str]:
            inputs = self.processor(text=[item[1] for item in chunk], return_tensors="pt", padding=True).to(
                "cuda:0"
            )
            input_ids = inputs["input_ids"]
            with torch.inference_mode():
                generated = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            self.stats["input_tokens"] += int(inputs["attention_mask"].sum().item())
            replies = []
            for sequence in generated:
                output = sequence[input_ids.shape[1] :]
                self.stats["output_tokens"] += int(output.shape[0])
                replies.append(self.processor.decode(output, skip_special_tokens=True).strip())
            return replies

        def on_oom() -> None:
            torch.cuda.empty_cache()
            self.stats["oom_retries"] += 1

        results = [""] * len(prompts)
        started = time.monotonic()
        replies = run_batches(prepared, 8, run_chunk, torch.OutOfMemoryError, on_oom)
        for (index, _, _, _), reply in zip(prepared, replies, strict=True):
            results[index] = reply
        self.stats["seconds"] += time.monotonic() - started
        return results
