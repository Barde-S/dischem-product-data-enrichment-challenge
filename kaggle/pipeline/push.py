"""Package the committed code as a private Kaggle dataset and push the pipeline kernel.

    uv run python kaggle/pipeline/push.py --stage rules

Only committed code is packaged (git archive of HEAD), and the commit hash goes into the kernel,
so every Kaggle run maps to one commit.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from dischem.switches import parse_switches

KAGGLE = Path.home() / ".local/bin/kaggle"
USER = "shuaibusanibarde"
CODE_ID = f"{USER}/dischem-code"
DATA_ID = f"{USER}/dischem-enrichment-data"
JOBS = {
    "pipeline": ("kernel.py", f"{USER}/dischem-pipeline"),
    "transcribe": ("kernel_transcribe.py", f"{USER}/dischem-transcribe"),
}


def kernel_header(config: dict) -> str:
    """The first line of the pushed kernel. repr gives a Python literal: json.dumps wrote `null` for
    None, and the kernel failed with NameError (upload 2 run, commit 89ff524)."""
    return f"RUN_CONFIG = {config!r}\n"


def sh(*args: str, cwd: Path = ROOT) -> str:
    return subprocess.run(args, cwd=cwd, check=True, capture_output=True, text=True).stdout


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="rules", choices=("rules", "text", "image"))
    parser.add_argument("--image-scope", default="none", choices=("none", "no_pack_size_first_image"))
    parser.add_argument("--switches", default="", help="comma-separated opt-in changes")
    parser.add_argument("--job", default="pipeline", choices=sorted(JOBS))
    parser.add_argument("--test-limit", type=int, help="first N Test records only (no checker)")
    parser.add_argument("--dev-limit", type=int, help="also run N self-masked dev records")
    parser.add_argument("--gpu", action="store_true", help="request a T4 (stages that use the model)")
    args = parser.parse_args()
    args.switches = ",".join(sorted(parse_switches(args.switches)))
    kernel_file, kernel_id = JOBS[args.job]
    if args.job == "transcribe" or args.stage != "rules":
        args.gpu = True  # the model needs the T4 (and internet for the pinned weights)
    if sh("git", "status", "--porcelain", "src", "kaggle/pipeline").strip():
        raise SystemExit("src/ or kaggle/pipeline/ has uncommitted changes; commit before pushing a run")
    commit = sh("git", "rev-parse", "HEAD").strip()
    out = ROOT / "outputs/kaggle/pipeline_push"
    shutil.rmtree(out, ignore_errors=True)
    package = out / "package"
    package.mkdir(parents=True)
    archive = out / "code.tar"
    sh("git", "archive", "-o", str(archive), "HEAD", "src", "pyproject.toml", "uv.lock")
    sh("tar", "-xf", str(archive), "-C", str(package))
    archive.unlink()
    (package / "run_config.json").write_text(json.dumps({"commit": commit, "stage": args.stage,
                                                         "image_scope": args.image_scope,
                                                         "switches": args.switches}, indent=1))
    upload = out / "upload"
    upload.mkdir()
    # Kaggle unpacks an uploaded zip into a folder; the kernel finds run_config.json inside it.
    shutil.make_archive(str(upload / "code"), "zip", package)
    (upload / "dataset-metadata.json").write_text(
        json.dumps({"title": "dischem-code", "id": CODE_ID, "licenses": [{"name": "other"}]})
    )
    exists = (
        subprocess.run(
            [str(KAGGLE), "datasets", "status", CODE_ID], check=False, capture_output=True
        ).returncode
        == 0
    )
    if exists:
        print(sh(str(KAGGLE), "datasets", "version", "-p", str(upload), "-m", commit[:12], "-q"))
    else:
        print(sh(str(KAGGLE), "datasets", "create", "-p", str(upload), "-q"))

    kernel = out / "kernel"
    kernel.mkdir()
    source = (ROOT / "kaggle/pipeline" / kernel_file).read_text()
    # The kernel carries its own commit and stage, so it never reads a newer code dataset's settings.
    config = {
        "commit": commit,
        "stage": args.stage,
        "image_scope": args.image_scope,
        "switches": args.switches,
        "test_limit": args.test_limit,
        "dev_limit": args.dev_limit,
    }
    (kernel / "kernel.py").write_text(kernel_header(config) + source)
    (kernel / "kernel-metadata.json").write_text(
        json.dumps(
            {
                "id": kernel_id,
                "title": kernel_id.split("/")[1],
                "code_file": "kernel.py",
                "language": "python",
                "kernel_type": "script",
                "is_private": "true",
                "enable_gpu": "true" if args.gpu else "false",
                "enable_tpu": "false",
                "enable_internet": "true" if args.gpu else "false",
                "dataset_sources": [CODE_ID, DATA_ID],
                "competition_sources": [],
                "kernel_sources": [],
                "model_sources": [],
            },
            indent=1,
        )
    )
    print("code commit", commit)
    accelerator = " --accelerator NvidiaTeslaT4" if args.gpu else ""
    print(f"when the code dataset is ready, run:\n  {KAGGLE} kernels push -p {kernel}{accelerator}")


if __name__ == "__main__":
    main()
