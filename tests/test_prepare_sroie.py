"""SROIE preparation on receipts drawn with Pillow (nothing is downloaded)."""

import json

import prepare_sroie
import pytest
from datasets import Dataset, DatasetDict, Features, Image, Value, load_from_disk
from PIL import Image as PILImage
from PIL import ImageDraw, ImageFont
from prepare_sroie import coverage, main, make_splits, remove_train_duplicates

from docsense.extract.matching import is_found


def receipt(number):
    img = PILImage.new("L", (600, 330), 255)
    font = ImageFont.load_default(size=40)
    lines = ["BOOK STORE", "12 MAIN ROAD,", "LONDON", f"TOTAL {number}.50"]
    for i, line in enumerate(lines):
        ImageDraw.Draw(img).text((40, 30 + 70 * i), line, fill=0, font=font)
    return img


def make_dataset(numbers, prefix):
    features = Features({"key": Value("string"), "image": Image(), "company": Value("string"),
                         "date": Value("string"), "address": Value("string"), "total": Value("string")})
    return Dataset.from_dict({
        "key": [f"{prefix}{n}" for n in numbers],
        "image": [receipt(n) for n in numbers],
        "company": ["Book Store"] * len(numbers),
        "date": [""] * len(numbers),
        "address": ["12 MAIN ROAD, LONDON"] * len(numbers),
        "total": [f"{n}.50" for n in numbers],
    }, features=features)


@pytest.mark.parametrize(("field", "expected", "text", "found"), [
    ("address", "12 Main Road, London", "12 MAIN  ROAD,\nLONDON", True),
    ("total", "9.00", "TOTAL 9.00", True),
    ("total", "9.00", "TOTAL RM9.00", True),
    ("total", "9.00", "PAID 9.00.", True),
    ("total", "9.00", "TOTAL 19.00", False),
    ("total", "193.00", "TOTAL 1,193.00", False),
    ("total", "9.00", "CODE 9.001", False),
    ("total", "9.00", "TOTAL 9,00", False),
    ("date", "25/12/2018", "DATE 25/12/2018 8:13 PM", True),
    ("date", "25/12/2018", "DATE 25-12-2018", False),  # known limit: formats are not converted
])
def test_is_found(field, expected, text, found):
    assert is_found(field, expected, text) is found


def test_coverage_ignores_missing_annotations():
    ds = make_dataset([10, 20], "a")
    cov = coverage(ds, ["BOOK STORE TOTAL 10.50", "BOOK STORE"])
    assert cov["company"] == {"found": 2, "annotated": 2, "percent": 100.0}
    assert cov["total"] == {"found": 1, "annotated": 2, "percent": 50.0}
    assert cov["date"] == {"found": 0, "annotated": 0, "percent": None}


def test_duplicates_are_removed_from_train_only():
    train, test = make_dataset([10, 20, 20, 30], "train"), make_dataset([10, 40], "test")
    kept, removed = remove_train_duplicates(train, test)
    assert kept["key"][:] == ["train20", "train30"]
    assert removed == [{"removed": "train/train10", "duplicate_of": "test/test10"},
                       {"removed": "train/train20", "duplicate_of": "train/train20"}]


def test_validation_comes_from_train_only():
    train, test = make_dataset(range(10, 30), "train"), make_dataset([40, 41], "test")
    ds = make_splits(train, test, 0.1, seed=42)
    assert len(ds["validation"]) == 2
    assert sorted(ds["train"]["key"][:] + ds["validation"]["key"][:]) == sorted(train["key"][:])
    assert ds["test"]["key"][:] == test["key"][:]
    assert make_splits(train, test, 0.1, seed=42)["validation"]["key"][:] == ds["validation"]["key"][:]


def test_full_run(tmp_path, monkeypatch):
    train = make_dataset(range(10, 20), "train")
    wrong = train["total"][:-1] + ["77.77"]  # a total that is not on the image
    train = train.remove_columns("total").add_column("total", wrong)
    source = DatasetDict({"train": train, "test": make_dataset([40, 41], "test")})
    monkeypatch.setattr(prepare_sroie, "load_source", lambda: source)
    monkeypatch.setattr(prepare_sroie, "SETTINGS", prepare_sroie.SETTINGS[:2])

    main(["--compare-samples", "2", "--workers", "2", "--out", str(tmp_path)])

    stats = json.loads((tmp_path / "stats.json").read_text(encoding="utf-8"))
    assert stats["counts"] == {"train": 9, "validation": 1, "test": 2}
    assert stats["coverage"]["test"]["total"]["percent"] == 100.0
    assert stats["coverage"]["test"]["address"]["percent"] == 100.0
    assert len(stats["settings_comparison"]) == 2
    ds = load_from_disk(str(tmp_path / "dataset"))
    assert set(ds["test"].column_names) == {"key", "image", "company", "date", "address", "total", "ocr_text"}
    assert "TOTAL 40.50" in ds["test"][0]["ocr_text"]  # texts stay aligned with their image
    assert "TOTAL 41.50" in ds["test"][1]["ocr_text"]
