"""Read the published OCR dataset."""

import os

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from docsense.extract.matching import FIELDS


def load_split(repo_id, split):
    """Read the text columns of one split: the images stay on the Hub."""
    fs = HfFileSystem(token=os.environ.get("HF_TOKEN"))
    tables = []
    for path in sorted(fs.glob(f"datasets/{repo_id}/data/{split}-*.parquet")):
        with fs.open(path, block_size=64 * 1024) as f:
            tables.append(pq.read_table(f, columns=["key", "ocr_text", *FIELDS]))
    return pa.concat_tables(tables).to_pylist()
