"""One training step on fake images with a tiny random model (about 200 KB to download)."""

import json

from PIL import Image
from train_classifier import main

TINY_MODEL = "hf-internal-testing/tiny-random-ViTForImageClassification"


def test_one_training_step(tmp_path):
    data = tmp_path / "data"
    for split in ["train", "val", "test"]:
        for label, gray in [("a", 50), ("b", 200)]:
            (data / split / label).mkdir(parents=True)
            for i in range(2):
                Image.new("L", (40, 60), color=gray).save(data / split / label / f"{i}.png")

    out = tmp_path / "out"
    main(["--model", TINY_MODEL, "--data", str(data), "--out", str(out), "--max-steps", "1",
          "--batch-size", "2", "--num-workers", "0", "--mlruns", str(tmp_path / "mlruns")])

    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert results["num_samples"] == {"train": 4, "validation": 4, "test": 4}
    assert 0.0 <= results["test"]["accuracy"] <= 1.0
    assert set(results["test"]["per_class"]) == {"a", "b"}
    assert (out / "confusion_matrix.png").exists()
    assert (out / "best_model" / "config.json").exists()
    assert any((tmp_path / "mlruns").iterdir())
