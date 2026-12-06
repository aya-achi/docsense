"""Build a small, class-balanced subset of RVL-CDIP without downloading the full dataset.

Steps:
1. Index: read only the `label` column of each Parquet file (a few KB per file).
2. Sample: for each split and class, pick one file that holds enough images of
   that class, then pick random rows inside it (reproducible with --seed).
3. Read: stream only the chosen files, decode the chosen rows, resize, save as PNG.
4. Deduplicate: remove val/test images whose pixels already appear in an earlier split.
5. Write manifest.csv and stats.json, and optionally push the subset to the Hub.

Example (mini test):
    python scripts/prepare_rvlcdip.py --splits train --classes 0 --train-per-class 20
"""

import argparse
import csv
import hashlib
import io
import json
import os
import random
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import pyarrow.parquet as pq
from datasets import Image as ImageFeature
from datasets import load_dataset, load_dataset_builder
from huggingface_hub import HfFileSystem
from PIL import Image

REPO_ID = "chainyo/rvl-cdip"
REVISION = "66f430a1252ea1732413a80a56a1b6e8bc74264e"  # pinned commit, for reproducibility
BASE = f"datasets/{REPO_ID}@{REVISION}/data"  # path of the Parquet files on the Hub
MAX_SIDE = 512
# Our split name -> prefix of the Parquet files of the official split in the source repo.
SPLITS = {"train": "train", "val": "val", "test": "test"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-per-class", type=int, default=500)
    p.add_argument("--val-per-class", type=int, default=100)
    p.add_argument("--test-per-class", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("data/processed/rvlcdip_subset"))
    p.add_argument("--splits", nargs="+", choices=list(SPLITS), default=list(SPLITS))
    p.add_argument("--classes", nargs="+", type=int, default=None, help="label ids (default: all 16)")
    p.add_argument("--push-to-hub", metavar="REPO_ID", default=None,
                   help="push the subset to this PRIVATE dataset repo (token read from HF_TOKEN)")
    p.add_argument("--readme", type=Path, default=Path("docs/data.md"),
                   help="file used as the dataset README when pushing")
    return p.parse_args()


def get_class_names():
    """Read the class names from the dataset itself (its dataset_infos.json, no image download)."""
    return load_dataset_builder(REPO_ID, revision=REVISION).info.features["label"].names


def build_label_index(fs, split):
    """Return {file_name: [labels in row order]} for every Parquet file of the split."""
    names = sorted(f.rsplit("/", 1)[1] for f in fs.ls(BASE, detail=False))
    files = [n for n in names if n.startswith(SPLITS[split] + "-") and n.endswith(".parquet")]
    labels_per_file = {}
    for name in files:
        # Small block size: we only want the footer and the tiny `label` column, not the images.
        with fs.open(f"{BASE}/{name}", block_size=64 * 1024) as fh:
            labels_per_file[name] = pq.read_table(fh, columns=["label"]).column("label").to_pylist()
    return labels_per_file


def sample_rows(labels_per_file, classes, per_class, rng):
    """For each class: choose one file with enough rows of that class, then random rows in it.

    Returns {file_name: {row_index: label}}.
    """
    chosen = defaultdict(dict)
    for label in classes:
        candidates = [f for f, labels in labels_per_file.items() if labels.count(label) >= per_class]
        if not candidates:
            raise SystemExit(f"No single file holds {per_class} images of class {label}.")
        file_name = rng.choice(candidates)
        rows = [i for i, lab in enumerate(labels_per_file[file_name]) if lab == label]
        for i in rng.sample(rows, per_class):
            chosen[file_name][i] = label
    return chosen


def resize(img):
    """Keep grayscale and shrink so the longest side is at most MAX_SIDE (aspect ratio kept)."""
    if img.mode != "L":
        img = img.convert("L")
    img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    return img


def process_file(file_name, wanted, split, out, names, manifest):
    """Stream one Parquet file, save the wanted rows, return the number of skipped images."""
    ds = load_dataset(REPO_ID, revision=REVISION, data_files={"train": f"data/{file_name}"},
                      split="train", streaming=True)
    ds = ds.cast_column("image", ImageFeature(decode=False))  # raw bytes: we decode ourselves
    skipped = 0
    last = max(wanted)
    for i, row in enumerate(ds):
        if i in wanted:
            label = wanted[i]
            try:
                img = Image.open(io.BytesIO(row["image"]["bytes"]))
                img.load()  # forces full decoding, so a corrupt file fails here
                img = resize(img)
            # Pillow raises OSError (incl. UnidentifiedImageError), ValueError or SyntaxError
            # on unreadable or corrupt images: skip the image and count it.
            except (OSError, ValueError, SyntaxError) as e:
                print(f"  skipped {file_name} row {i}: {e}")
                skipped += 1
                continue
            rel = Path(split) / names[label] / f"{Path(file_name).stem}_{i:05d}.png"
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            img.save(out / rel)
            manifest.append({"file": rel.as_posix(), "split": split,
                             "label_id": label, "label_name": names[label]})
        if i >= last:
            break
    return skipped


def pixel_hash(path):
    """Hash the image content (mode, size, pixels), not the file bytes."""
    with Image.open(path) as img:
        h = hashlib.sha256(f"{img.mode}{img.size}".encode())
        h.update(img.tobytes())
    return h.hexdigest()


def remove_cross_split_duplicates(out, manifest):
    """Delete val/test images whose pixels already appear in an earlier split.

    Splits are visited in the order train, val, test and the first file seen for each hash
    is kept: train wins over val and test, val wins over test. No replacement image is drawn.
    Returns the new manifest and the list of {"removed", "duplicate_of"} pairs.
    """
    order = {"train": 0, "val": 1, "test": 2}
    first_seen = {}  # pixel hash -> file kept
    kept, removed = [], []
    for row in sorted(manifest, key=lambda r: order[r["split"]]):
        h = pixel_hash(out / row["file"])
        if h in first_seen and first_seen[h]["split"] != row["split"]:
            (out / row["file"]).unlink()
            removed.append({"removed": row["file"], "duplicate_of": first_seen[h]["file"]})
            continue
        first_seen.setdefault(h, row)
        kept.append(row)
    return kept, removed


def push_to_hub(out, repo_id, readme):
    from huggingface_hub import DatasetCard, HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN environment variable is not set.")
    if not readme.exists():
        raise SystemExit(f"README file not found: {readme}")
    ds = load_dataset("imagefolder", data_dir=str(out))
    ds.push_to_hub(repo_id, private=True, token=token)
    api = HfApi(token=token)
    for name in ["manifest.csv", "stats.json"]:
        api.upload_file(path_or_fileobj=out / name, path_in_repo=name,
                        repo_id=repo_id, repo_type="dataset")
    # Keep the YAML header written by push_to_hub (features, splits), replace the text.
    card = DatasetCard.load(repo_id, token=token)
    new_card = DatasetCard(f"---\n{card.data.to_yaml()}\n---\n\n{readme.read_text(encoding='utf-8')}")
    new_card.push_to_hub(repo_id, token=token)
    print(f"Pushed to https://huggingface.co/datasets/{repo_id} (private)")


def main():
    args = parse_args()
    start = time.time()
    per_class = {"train": args.train_per_class, "val": args.val_per_class, "test": args.test_per_class}

    fs = HfFileSystem()
    names = get_class_names()
    classes = args.classes if args.classes is not None else list(range(len(names)))

    args.out.mkdir(parents=True, exist_ok=True)
    manifest, skipped, files_read = [], {}, {}
    for split in args.splits:
        print(f"[{split}] indexing labels...")
        labels_per_file = build_label_index(fs, split)
        # One generator per split: the train sample does not depend on which other splits run.
        chosen = sample_rows(labels_per_file, classes, per_class[split], random.Random(args.seed))
        files_read[split] = sorted(chosen)
        skipped[split] = 0
        for file_name in sorted(chosen):
            print(f"[{split}] reading {file_name} ({len(chosen[file_name])} images)")
            skipped[split] += process_file(file_name, chosen[file_name], split, args.out, names, manifest)

    manifest, removed = remove_cross_split_duplicates(args.out, manifest)
    print(f"Removed {len(removed)} cross-split duplicates: {removed}")

    with open(args.out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "split", "label_id", "label_name"])
        writer.writeheader()
        writer.writerows(manifest)

    counts = {s: dict(sorted(Counter(r["label_name"] for r in manifest if r["split"] == s).items()))
              for s in args.splits}
    elapsed = round(time.time() - start, 1)
    stats = {
        "source_repo": REPO_ID,
        "source_revision": REVISION,
        "date_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "seed": args.seed,
        "requested_per_class": {s: per_class[s] for s in args.splits},
        "classes": {i: names[i] for i in classes},
        "counts": counts,
        "totals": {s: sum(c.values()) for s, c in counts.items()},
        "skipped_images": skipped,
        "removed_duplicates": removed,
        "source_files_read": files_read,
        "elapsed_seconds": elapsed,
    }
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Saved {len(manifest)} images to {args.out} in {elapsed} s (skipped: {skipped})")

    if args.push_to_hub:
        push_to_hub(args.out, args.push_to_hub, args.readme)


if __name__ == "__main__":
    main()
