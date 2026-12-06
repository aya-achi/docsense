"""Deduplication between splits, on a small hand-made case (nothing is downloaded)."""

from PIL import Image
from prepare_rvlcdip import remove_cross_split_duplicates


def test_test_image_identical_to_train_image_is_removed(tmp_path):
    img = Image.new("L", (8, 8), color=128)
    manifest = []
    for split, name in [("train", "a.png"), ("test", "b.png")]:
        rel = f"{split}/x/{name}"
        (tmp_path / split / "x").mkdir(parents=True)
        img.save(tmp_path / rel)
        manifest.append({"file": rel, "split": split, "label_id": 0, "label_name": "x"})

    kept, removed = remove_cross_split_duplicates(tmp_path, manifest)

    assert [r["file"] for r in kept] == ["train/x/a.png"]
    assert removed == [{"removed": "test/x/b.png", "duplicate_of": "train/x/a.png"}]
    assert (tmp_path / "train/x/a.png").exists()
    assert not (tmp_path / "test/x/b.png").exists()
