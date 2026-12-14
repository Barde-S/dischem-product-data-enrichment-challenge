"""The kernel header written by kaggle/pipeline/push.py must be valid Python for every setting."""

import importlib.util
from pathlib import Path

PUSH = Path(__file__).parents[1] / "kaggle/pipeline/push.py"


def load_push():
    spec = importlib.util.spec_from_file_location("push", PUSH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_header_with_none_values_executes():
    config = {"commit": "abc123", "stage": "image", "image_scope": "no_pack_size_first_image",
              "switches": "labelled_measures,variant_evidence", "test_limit": None, "dev_limit": 100}
    namespace: dict = {}
    exec(load_push().kernel_header(config), namespace)  # noqa: S102 - the header is our own literal
    assert namespace["RUN_CONFIG"] == config
