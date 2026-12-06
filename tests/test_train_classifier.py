"""Two training epochs on fake images with a tiny random model (about 200 KB to download)."""

import json
from pathlib import Path

import pytest
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from train_classifier import check_same_accuracy, load_checked, main

TINY_MODEL = "hf-internal-testing/tiny-random-ViTForImageClassification"
NAMES = ["a", "b", "c"]


def same_weights(left, right):
    return left.keys() == right.keys() and all(torch.equal(left[k], right[k]) for k in left)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("run")
    data = tmp_path / "data"
    for split in ["train", "val", "test"]:
        for label, gray in zip(NAMES, [50, 120, 200], strict=True):
            (data / split / label).mkdir(parents=True)
            for i in range(2):
                Image.new("L", (40, 60), color=gray).save(data / split / label / f"{i}.png")

    main(["--model", TINY_MODEL, "--data", str(data), "--out", str(tmp_path / "out"), "--epochs", "2",
          "--batch-size", "2", "--num-workers", "0", "--mlruns", str(tmp_path / "mlruns")])
    return tmp_path


def test_outputs(run):
    out = run / "out"
    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert results["num_samples"] == {"train": 6, "validation": 6, "test": 6}
    assert 0.0 <= results["test"]["accuracy"] <= 1.0
    assert set(results["test"]["per_class"]) == set(NAMES)
    assert (out / "confusion_matrix.png").exists()
    assert any((run / "mlruns").iterdir())


def test_best_model_is_the_best_checkpoint(run):
    out = run / "out"
    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    history = [e["accuracy"] for e in results["validation_history"]]
    assert len(history) == 2
    assert results["validation"]["accuracy"] == pytest.approx(max(history), abs=0.001)

    # The best epoch is the first one here, so a model left at the last epoch would be detected.
    best = Path(results["best_checkpoint"])
    last = max((out / "checkpoints").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    assert best.name != last.name
    saved = load_file(out / "best_model" / "model.safetensors")
    assert same_weights(saved, load_file(best / "model.safetensors"))
    assert not same_weights(saved, load_file(last / "model.safetensors"))


def test_saved_model_reloads_with_class_names(run):
    model = load_checked(run / "out" / "best_model", NAMES)
    assert model.config.num_labels == 3
    assert model.config.label2id == {"a": 0, "b": 1, "c": 2}
    with pytest.raises(RuntimeError, match="wrong class names"):
        load_checked(run / "out" / "best_model", ["a", "c", "b"])


def test_incomplete_checkpoint_is_refused(run, tmp_path):
    load_checked(run / "out" / "best_model", NAMES).save_pretrained(tmp_path)
    weights = load_file(tmp_path / "model.safetensors")
    weights["unknown.weight"] = weights.pop("classifier.weight")
    save_file(weights, tmp_path / "model.safetensors", metadata={"format": "pt"})
    with pytest.raises(RuntimeError, match="not fully restored"):
        load_checked(tmp_path, NAMES)


def test_different_accuracy_is_refused():
    check_same_accuracy(0.8, 0.8005)
    with pytest.raises(RuntimeError, match="not restored correctly"):
        check_same_accuracy(0.8, 0.81)
