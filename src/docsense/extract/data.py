"""Read the published OCR dataset."""

import json
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from docsense.extract.matching import FIELDS


def load_split(repo_id, split, stats=None):
    """Read the text columns of one split: the images stay on the Hub.

    If stats is a dict, stats["downloaded_bytes"] is increased by the bytes read from the Hub.
    """
    fs = HfFileSystem(token=os.environ.get("HF_TOKEN"))
    tables = []
    for path in sorted(fs.glob(f"datasets/{repo_id}/data/{split}-*.parquet")):
        with fs.open(path, block_size=64 * 1024) as f:
            tables.append(pq.read_table(f, columns=["key", "ocr_text", *FIELDS]))
            if stats is not None:
                stats["downloaded_bytes"] = stats.get("downloaded_bytes", 0) + f.cache.total_requested_bytes
    return pa.concat_tables(tables).to_pylist()


def load_split_cached(repo_id, split, folder=Path("data/sroie_text")):
    """Same rows as load_split, read once from the Hub and then from a local copy (data/ is not in Git)."""
    path = folder / f"{split}.jsonl"
    if not path.exists():
        rows = load_split(repo_id, split)
        folder.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
