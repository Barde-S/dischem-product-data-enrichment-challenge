"""Kaggle kernel: Stage 2 image transcription (dischem.vision) on the template and Test images.

Inputs: dischem-code (from kaggle/pipeline/push.py --job transcribe) and dischem-enrichment-data.
push.py prepends RUN_CONFIG with the commit. Outputs in /kaggle/working: transcripts_template.jsonl,
transcripts_test.jsonl, their .summary.json files and run_meta.json.
"""

import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # the rules allow one GPU
WORK = Path("/kaggle/working")
PINS = ["transformers==5.22.2", "openpyxl==3.1.5"]


def one(pattern: str) -> Path:
    matches = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
    if len(matches) != 1:
        raise SystemExit(f"expected exactly one {pattern} under /kaggle/input, found {matches}")
    return Path(matches[0])


config = globals()["RUN_CONFIG"]
code = one("run_config.json").parent
packaged = json.loads((code / "run_config.json").read_text())
if packaged["commit"] != config["commit"]:
    raise SystemExit(f"code dataset is commit {packaged['commit']}, kernel expects {config['commit']}")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PINS], check=True)
print(subprocess.run(["nvidia-smi"], check=False, capture_output=True, text=True).stdout, flush=True)
data = one("Test_Masked.csv").parent
env = dict(os.environ, PYTHONPATH=str(code / "src"), PYTHONDONTWRITEBYTECODE="1")
meta = {"commit": config["commit"], "job": "transcribe", "steps": []}
started = time.time()
for split in ("template", "test"):
    t = time.time()
    out = WORK / f"transcripts_{split}.jsonl"
    # Output streams to the log, so a long run shows progress.
    result = subprocess.run(
        [sys.executable, "-m", "dischem.vision", "--data", str(data), "--out", str(out), "--split", split],
        check=False,
        env=env,
    )
    meta["steps"].append({"name": split, "exit": result.returncode, "seconds": round(time.time() - t, 1)})
    if result.returncode:
        break
meta["seconds_total"] = round(time.time() - started, 1)
(WORK / "run_meta.json").write_text(json.dumps(meta, indent=1))
print("RUN_META", json.dumps(meta), flush=True)
