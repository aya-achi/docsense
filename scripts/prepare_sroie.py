"""Run our Tesseract OCR on the SROIE receipts and measure how many fields it recovers.

Steps:
1. Load SROIE, remove train images that are also in test (or repeated in train).
2. Create a validation split from train only; the test split is kept as it is.
3. Compare OCR settings on a sample of train receipts and keep the best one.
4. Run the OCR on every receipt with these settings.
5. Measure, for each field, how often the expected value appears in the OCR text.
6. Write the dataset, stats.json and 3 examples, and optionally push to the Hub.

Example (mini test):
    python scripts/prepare_sroie.py --limit 10 --compare-samples 4
"""

import argparse
import hashlib
import itertools
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pytesseract
from datasets import DatasetDict, load_dataset

from docsense.ocr.tesseract import image_to_text

REPO_ID = "jsdnrs/ICDAR2019-SROIE"
REVISION = "bffe40c26759f3376ec2b3ae9031dbba54cd587c"  # pinned commit, for reproducibility
FIELDS = ["company", "date", "address", "total"]
# Simplest settings first: on a tie, the first one is kept.
SETTINGS = [{"psm": psm, "scale": scale, "binarize": binarize}
            for binarize, scale, psm in itertools.product([False, True], [1, 2], [3, 4, 6])]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-fraction", type=float, default=0.1, help="part of train used for validation")
    p.add_argument("--compare-samples", type=int, default=50, help="train receipts used to choose the settings")
    p.add_argument("--limit", type=int, default=None, help="receipts per source split, for quick checks only")
    p.add_argument("--workers", type=int, default=os.cpu_count(), help="OCR processes running at the same time")
    p.add_argument("--out", type=Path, default=Path("data/processed/sroie_ocr"))
    p.add_argument("--push-to-hub", metavar="REPO_ID", default=None,
                   help="push to this PRIVATE dataset repo (token read from HF_TOKEN)")
    p.add_argument("--readme", type=Path, default=Path("docs/ocr.md"),
                   help="file used as the dataset README when pushing")
    return p.parse_args(argv)


def load_source():
    """SROIE with one column per field."""
    ds = load_dataset(REPO_ID, revision=REVISION)
    for split in ds:
        entities = ds[split]["entities"]
        ds[split] = ds[split].select_columns(["key", "image"])
        for field in FIELDS:
            ds[split] = ds[split].add_column(field, [e[field] or "" for e in entities])
    return ds


def pixel_hash(img):
    """Hash the image content (mode, size, pixels), not the file bytes."""
    return hashlib.sha256(f"{img.mode}{img.size}".encode() + img.tobytes()).hexdigest()


def remove_train_duplicates(train, test):
    """Drop train images already in test or seen earlier in train. Test is never modified."""
    first_seen = {}  # pixel hash -> receipt kept
    for row in test:
        first_seen.setdefault(pixel_hash(row["image"]), f"test/{row['key']}")
    kept, removed = [], []
    for i, row in enumerate(train):
        h = pixel_hash(row["image"])
        if h in first_seen:
            removed.append({"removed": f"train/{row['key']}", "duplicate_of": first_seen[h]})
        else:
            first_seen[h] = f"train/{row['key']}"
            kept.append(i)
    return train.select(kept), removed


def make_splits(train, test, val_fraction, seed):
    """Validation is taken from train only."""
    indices = list(range(len(train)))
    random.Random(seed).shuffle(indices)
    n_val = round(val_fraction * len(train))
    return DatasetDict({"train": train.select(sorted(indices[n_val:])),
                        "validation": train.select(sorted(indices[:n_val])),
                        "test": test})


def run_ocr(ds, settings, workers):
    """Return the OCR texts (in order) and the seconds spent on each image.

    Threads are enough: each call waits for its own tesseract process, which does the work.
    """
    def one(i):
        image = ds[i]["image"]
        start = time.perf_counter()
        text = image_to_text(image, **settings)
        return text, time.perf_counter() - start

    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(one, range(len(ds))))
    return [text for text, _ in results], [seconds for _, seconds in results]


def normalize(text):
    """Upper case; any run of spaces, tabs or line breaks becomes one space."""
    return " ".join(text.upper().split())


def is_found(field, expected, text):
    """Is the expected value written in the OCR text, after normalization?"""
    expected, text = normalize(expected), normalize(text)
    if field == "total":
        # The amount must stand alone: no 9.00 inside 19.00 or 9.001, no 193.00 inside 1,193.00.
        return re.search(rf"(?<!\d)(?<!\d[.,]){re.escape(expected)}(?![.,]?\d)", text) is not None
    return expected in text


def coverage(ds, texts):
    """For each field: receipts where the value is found / receipts where the field is annotated."""
    result = {}
    for field in FIELDS:
        pairs = [(value, text) for value, text in zip(ds[field], texts, strict=True) if value.strip()]
        found = sum(is_found(field, value, text) for value, text in pairs)
        result[field] = {"found": found, "annotated": len(pairs),
                         "percent": round(100 * found / len(pairs), 1) if pairs else None}
    return result


def mean_percent(cov):
    values = [c["percent"] for c in cov.values() if c["percent"] is not None]
    return round(sum(values) / len(values), 2)


def compare_settings(train, n_samples, seed, workers):
    """Try every setting on the same train receipts. Returns the best one and the full table."""
    rows = random.Random(seed).sample(range(len(train)), min(n_samples, len(train)))
    sample = train.select(rows)
    table = []
    for settings in SETTINGS:
        texts, seconds = run_ocr(sample, settings, workers)
        cov = coverage(sample, texts)
        table.append({**settings, **{f: cov[f]["percent"] for f in FIELDS}, "mean": mean_percent(cov),
                      "seconds_per_image": round(sum(seconds) / len(seconds), 2)})
        print(table[-1], flush=True)
    best = max(table, key=lambda row: row["mean"])  # max keeps the first row on a tie
    return {k: best[k] for k in ["psm", "scale", "binarize"]}, table


def missing_total_examples(ds, out, n=3):
    """Receipts whose total is not in the OCR text, taken from train (test is not inspected)."""
    folder = out / "examples"
    folder.mkdir(parents=True, exist_ok=True)
    examples = []
    for row in ds:
        if row["total"].strip() and not is_found("total", row["total"], row["ocr_text"]):
            row["image"].save(folder / f"{row['key']}.png")
            examples.append({"key": row["key"], "expected_total": row["total"], "ocr_text": row["ocr_text"]})
            if len(examples) == n:
                break
    return examples


def push_to_hub(ds, out, repo_id, readme):
    from huggingface_hub import DatasetCard, HfApi

    token = os.environ["HF_TOKEN"]
    ds.push_to_hub(repo_id, private=True, token=token)
    HfApi(token=token).upload_file(path_or_fileobj=out / "stats.json", path_in_repo="stats.json",
                                   repo_id=repo_id, repo_type="dataset")
    # Keep the YAML header written by push_to_hub (features, splits), replace the text.
    card = DatasetCard.load(repo_id, token=token)
    card.data.license = "cc-by-4.0"
    new_card = DatasetCard(f"---\n{card.data.to_yaml()}\n---\n\n{readme.read_text(encoding='utf-8')}")
    new_card.push_to_hub(repo_id, token=token)
    print(f"Pushed to https://huggingface.co/datasets/{repo_id} (private)")


def main(argv=None):
    args = parse_args(argv)
    if args.push_to_hub and not os.environ.get("HF_TOKEN"):  # checked before the long run
        raise SystemExit("HF_TOKEN environment variable is not set.")
    if args.push_to_hub and not args.readme.exists():
        raise SystemExit(f"README file not found: {args.readme}")
    # One thread per tesseract process: we already run one process per core.
    os.environ["OMP_THREAD_LIMIT"] = "1"
    start = time.time()

    source = load_source()
    if args.limit:
        source = DatasetDict({s: d.select(range(min(args.limit, len(d)))) for s, d in source.items()})
    train, removed = remove_train_duplicates(source["train"], source["test"])
    print(f"Removed {len(removed)} duplicates from train: {removed}")
    ds = make_splits(train, source["test"], args.val_fraction, args.seed)
    print("Receipts:", {split: len(d) for split, d in ds.items()})

    print(f"Comparing {len(SETTINGS)} settings on {min(args.compare_samples, len(ds['train']))} train receipts")
    settings, table = compare_settings(ds["train"], args.compare_samples, args.seed, args.workers)
    print("Best settings:", settings)

    ocr_start = time.time()
    all_seconds, cov = [], {}
    for split in ds:
        texts, seconds = run_ocr(ds[split], settings, args.workers)
        ds[split] = ds[split].add_column("ocr_text", texts)
        all_seconds += seconds
        cov[split] = coverage(ds[split], texts)
        print(split, {f: c["percent"] for f, c in cov[split].items()}, flush=True)
    ocr_elapsed = time.time() - ocr_start

    args.out.mkdir(parents=True, exist_ok=True)
    stats = {
        "source_repo": REPO_ID,
        "source_revision": REVISION,
        "date_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "tesseract_version": str(pytesseract.get_tesseract_version()),
        "seed": args.seed,
        "counts": {split: len(d) for split, d in ds.items()},
        "removed_duplicates": removed,
        "settings_comparison": table,
        "settings": settings,
        "coverage": cov,
        "workers": args.workers,
        "ocr_seconds_per_image": round(sum(all_seconds) / len(all_seconds), 2),
        "ocr_total_seconds": round(ocr_elapsed, 1),
        "missing_total_examples": missing_total_examples(ds["train"], args.out),
        "elapsed_seconds": round(time.time() - start, 1),
    }
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    ds.save_to_disk(str(args.out / "dataset"))
    print(f"OCR: {stats['ocr_seconds_per_image']} s per image, {ocr_elapsed / 60:.1f} min in total "
          f"for {len(all_seconds)} images with {args.workers} workers")

    if args.push_to_hub:
        push_to_hub(ds, args.out, args.push_to_hub, args.readme)


if __name__ == "__main__":
    main()
