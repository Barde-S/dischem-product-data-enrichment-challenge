"""Kaggle kernel: run the pipeline on the template pairs and on Test, then the submission checker.

Inputs (private datasets): dischem-code (src/ and run_config.json, from kaggle/pipeline/push.py)
and dischem-enrichment-data. push.py prepends RUN_CONFIG with the commit and the stage.
Outputs in /kaggle/working: submission.csv, template_pred.csv, their .summary.json files,
checker.txt and run_meta.json.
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
data = one("Test_Masked.csv").parent
# expandable_segments cuts allocator fragmentation: the upload 4 run ran out of memory with 1.2 GB
# reserved but unused. It changes memory layout only, not the numbers the model computes.
env = dict(os.environ, PYTHONPATH=str(code / "src"), PYTHONDONTWRITEBYTECODE="1",
           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
started = time.time()
meta = {**config, "python": sys.version.split()[0], "steps": []}


def step(name: str, args: list[str]) -> int:
    t = time.time()
    result = subprocess.run([sys.executable, *args], check=False, env=env, capture_output=True, text=True)
    print(
        f"== {name} (exit {result.returncode}, {time.time() - t:.1f} s)\n{result.stdout}\n{result.stderr}",
        flush=True,
    )
    meta["steps"].append({"name": name, "exit": result.returncode, "seconds": round(time.time() - t, 1)})
    if name == "checker":
        (WORK / "checker.txt").write_text(result.stdout + result.stderr)
    return result.returncode


stage = config["stage"]
test_limit = config.get("test_limit")  # None means the full Test set
dev_limit = config.get("dev_limit")  # None means no dev step
if stage != "rules":
    # The model stages need the pinned transformers (the version tested in probes v1 and v2).
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PINS], check=True)
    print(subprocess.run(["nvidia-smi"], check=False, capture_output=True, text=True).stdout, flush=True)


def run_split(split: str, out: str, limit: int | None) -> int:
    args = [
        "-m",
        "dischem.run",
        "--data",
        str(data),
        "--out",
        str(WORK / out),
        "--stage",
        stage,
        "--image-scope",
        config.get("image_scope", "none"),
        "--switches",
        config.get("switches", ""),
        "--split",
        split,
    ]
    return step(split, args + (["--limit", str(limit)] if limit else []))


run_split("template", "template_pred.csv", None)
if dev_limit:
    run_split("dev", "dev_pred.csv", dev_limit)
test_exit = run_split("test", "submission.csv", test_limit)
# The checker needs every Test id, so it runs only on a full Test run.
if test_exit == 0 and not test_limit:
    step(
        "checker",
        [
            "-m",
            "dischem.checker",
            "--submission",
            str(WORK / "submission.csv"),
            "--test",
            str(data / "Test_Masked.csv"),
            "--format",
            str(data / "submission_format.json"),
            "--template",
            str(data / "template_input.csv"),
        ],
    )
meta["seconds_total"] = round(time.time() - started, 1)
(WORK / "run_meta.json").write_text(json.dumps(meta, indent=1))
print("RUN_META", json.dumps(meta), flush=True)
