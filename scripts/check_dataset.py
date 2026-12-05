"""Check the subset made by prepare_rvlcdip.py.

- counts per split and per class (table)
- duplicates between splits (SHA-256 of the decoded pixels)
- total size on disk
- a grid with one image per class, saved to reports/samples.png
"""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

SPLITS = ["train", "val", "test"]
CELL = 256  # size of one grid cell in pixels
CAPTION = 20  # height of the caption band under each image


def pixel_hash(path):
    """Hash the image content (mode, size, pixels), not the file bytes."""
    with Image.open(path) as img:
        h = hashlib.sha256(f"{img.mode}{img.size}".encode())
        h.update(img.tobytes())
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/processed/rvlcdip_subset"))
    p.add_argument("--report", type=Path, default=Path("reports/samples.png"))
    args = p.parse_args()

    splits = [s for s in SPLITS if (args.data / s).is_dir()]
    files = {s: sorted((args.data / s).glob("*/*.png")) for s in splits}
    classes = sorted({f.parent.name for s in splits for f in files[s]})

    # 1. Counts table
    print(f"{'class':<24}" + "".join(f"{s:>8}" for s in splits))
    for c in classes:
        print(f"{c:<24}" + "".join(f"{sum(f.parent.name == c for f in files[s]):>8}" for s in splits))
    print(f"{'TOTAL':<24}" + "".join(f"{len(files[s]):>8}" for s in splits))

    # 2. Duplicates between splits
    seen = defaultdict(set)  # hash -> splits where it appears
    for s in splits:
        for f in files[s]:
            seen[pixel_hash(f)].add(s)
    cross = [h for h, where in seen.items() if len(where) > 1]
    print(f"\nImages hashed: {sum(len(v) for v in files.values())}, "
          f"duplicates between splits: {len(cross)}")

    # 3. Size on disk (every file in the output folder)
    total = sum(f.stat().st_size for f in args.data.rglob("*") if f.is_file())
    print(f"Size on disk: {total / 1e6:.1f} MB ({total} bytes)")

    # 4. Grid: one image per class (first one found, train first), with the class name
    cols = 4
    rows = (len(classes) + cols - 1) // cols
    grid = Image.new("L", (cols * CELL, rows * (CELL + CAPTION)), color=255)
    draw = ImageDraw.Draw(grid)
    for k, c in enumerate(classes):
        path = next(f for s in splits for f in files[s] if f.parent.name == c)
        with Image.open(path) as img:
            img.thumbnail((CELL, CELL))
            x, y = (k % cols) * CELL, (k // cols) * (CELL + CAPTION)
            grid.paste(img, (x + (CELL - img.width) // 2, y))
        draw.text((x + 4, y + CELL + 4), c, fill=0)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    grid.save(args.report)
    print(f"Grid of {len(classes)} classes saved to {args.report}")


if __name__ == "__main__":
    main()
