"""The versions installed by the Colab notebooks must be those of requirements.txt."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
PINNED = dict(re.findall(r"^([\w-]+)==(\S+)", (ROOT / "requirements.txt").read_text(encoding="utf-8"), re.MULTILINE))


def code_of(name):
    cells = json.loads((ROOT / f"notebooks/{name}.ipynb").read_text(encoding="utf-8"))["cells"]
    return "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")


@pytest.mark.parametrize("name", ["02_train_classifier", "03_ocr_sroie", "03b_measure_ocr", "04_llm_baseline"])
def test_versions_written_in_the_notebook(name):
    code = code_of(name)
    expected = dict(re.findall(r'^    "([\w-]+)": "([\d.]+)",$', code, re.MULTILINE))
    assert {"datasets", "huggingface-hub"} <= set(expected)
    assert expected == {package: PINNED[package] for package in expected}
    assert "Wrong versions" in code


def test_versions_read_from_requirements():
    code = code_of("05_finetune_extractor")
    needed = re.findall(r'"([\w-]+)"', re.search(r"needed = \[(.*?)\]", code, re.DOTALL).group(1))
    assert {"datasets", "transformers", "peft", "bitsandbytes", "huggingface-hub"} <= set(needed) <= set(PINNED)
    assert "Wrong versions" in code
