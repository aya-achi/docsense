"""Strict and soft measures of the fields found in the OCR text, without running the OCR again.

The strict measure is the one of prepare_sroie.py: the expected value is written as is.
The soft measure also accepts harmless differences:
- total: comma or point as separator, spaces inside the amount;
- company, address: punctuation and spaces ignored, then fuzzy similarity (a few wrong characters);
- date: same date written in another format.

Only the text columns of the private dataset are read, not the images.
The rules are chosen on train and validation. Test is measured with --final, once they are fixed.

Example:
    python scripts/measure_ocr.py            # train and validation, with examples
    python scripts/measure_ocr.py --final    # the three splits, no example
"""

import argparse
import json
import os
import random
import re
from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from prepare_sroie import FIELDS, is_found
from rapidfuzz import fuzz

THRESHOLD = 90  # minimum similarity (0-100) for company and address
MONTHS = ["JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE", "JULY", "AUGUST", "SEPTEMBER",
          "OCTOBER", "NOVEMBER", "DECEMBER"]
MONTH = "(" + "|".join(f"{m}|{m[:3]}" for m in MONTHS) + ")"
YEAR = r"(\d{4}|\d{2})(?!\d)"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="aya-achi/sroie-ocr", help="Hub dataset id (token read from HF_TOKEN)")
    p.add_argument("--final", action="store_true", help="also measure test, once the rules are fixed")
    p.add_argument("--examples", type=int, default=8, help="examples shown per field and per case")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("reports/ocr_coverage.json"))
    return p.parse_args(argv)


def load_split(repo_id, split):
    """Read the text columns of one split: the images stay on the Hub."""
    fs = HfFileSystem(token=os.environ.get("HF_TOKEN"))
    tables = []
    for path in sorted(fs.glob(f"datasets/{repo_id}/data/{split}-*.parquet")):
        with fs.open(path, block_size=64 * 1024) as f:
            tables.append(pq.read_table(f, columns=["key", "ocr_text", *FIELDS]))
    return pa.concat_tables(tables).to_pylist()


def amount_found(expected, text):
    """33.90 is found in "33,90" or "33. 90", 1193.00 in "1,193.00"; still not 9.00 in "19.00"."""
    digits = re.sub(r"[^\d.,]", "", expected)  # drops the currency and the spaces
    m = re.fullmatch(r"([\d.,]*?\d)(?:[.,](\d{1,2}))?", digits)
    if m is None:
        return False
    units = f"{int(re.sub(r'[.,]', '', m.group(1))):,}".replace(",", "[ .,]{0,2}")  # 1193 -> 1?193
    cents = rf"[ \t]?[.,][ \t]?{m.group(2)}" if m.group(2) else ""
    return re.search(rf"(?<!\d)(?<!\d[.,]){units}{cents}(?![.,]?\d)", text) is not None


def dates_in(text):
    """Every date written in the text. Day first (25/12/2018), month first only if day first is impossible."""
    text = text.upper()
    found = set()

    def add(year, month, day):
        try:
            found.add(date(int(year) + (2000 if len(year) == 2 else 0), int(month), int(day)))
        except ValueError:  # not a real date
            return False
        return True

    sep = r"\s?[/.-]\s?"
    for d, m, y in re.findall(rf"(?<!\d)(\d{{1,2}}){sep}(\d{{1,2}}){sep}{YEAR}", text):
        if not add(y, m, d):
            add(y, d, m)
    for y, m, d in re.findall(rf"(?<!\d)(\d{{4}}){sep}(\d{{1,2}}){sep}(\d{{1,2}})(?!\d)", text):
        add(y, m, d)
    gap = r"[\s/.,'-]{0,3}"
    month_number = {name: i for i, full in enumerate(MONTHS, 1) for name in (full, full[:3])}
    for d, m, y in re.findall(rf"(?<!\d)(\d{{1,2}}){gap}{MONTH}{gap}{YEAR}", text):
        add(y, str(month_number[m]), d)
    for m, d, y in re.findall(rf"\b{MONTH}{gap}(\d{{1,2}})[\s,]{{1,3}}{YEAR}", text):
        add(y, str(month_number[m]), d)
    return found


def compact(text):
    """Letters and digits only, in upper case."""
    return "".join(c for c in text.upper() if c.isalnum())


def similarity(expected, text):
    """Best similarity (0-100) between the expected value and a passage of the text."""
    expected, text = compact(expected), compact(text)
    # partial_ratio slides the shorter string along the longer one: it must be the expected value.
    if len(text) < len(expected):
        return fuzz.ratio(expected, text)
    return fuzz.partial_ratio(expected, text)


def is_found_soft(field, expected, text, threshold=THRESHOLD):
    if is_found(field, expected, text):
        return True
    if field == "total":
        return amount_found(expected, text)
    if field == "date":
        return bool(dates_in(expected) & dates_in(text))
    return similarity(expected, text) >= threshold


def measure(rows):
    """Strict and soft counts for each field, among the receipts where it is annotated."""
    result = {}
    for field in FIELDS:
        annotated = [r for r in rows if r[field].strip()]
        strict = sum(is_found(field, r[field], r["ocr_text"]) for r in annotated)
        soft = sum(is_found_soft(field, r[field], r["ocr_text"]) for r in annotated)
        result[field] = {"annotated": len(annotated), "strict": strict, "soft": soft,
                         "strict_percent": round(100 * strict / len(annotated), 1) if annotated else None,
                         "soft_percent": round(100 * soft / len(annotated), 1) if annotated else None}
    return result


def false_matches(rows, field, seed, threshold=THRESHOLD):
    """Look for each value in the text of ANOTHER receipt: how often do we "find" it by chance?

    Receipts with the same value (same shop, same day...) are not compared.
    Returns the number of matches and the number of comparisons.
    """
    others = rows[:]
    random.Random(seed).shuffle(others)
    pairs = [(a[field], b["ocr_text"]) for a, b in zip(rows, others, strict=True)
             if a[field].strip() and compact(a[field]) != compact(b[field])]
    return sum(is_found_soft(field, value, text, threshold) for value, text in pairs), len(pairs)


def threshold_table(rows, seed):
    """Effect of the similarity threshold: values found, and values found by chance."""
    print("\n| field | threshold | found | found in another receipt |\n|---|---|---|---|")
    table = []
    for field in ["company", "address"]:
        annotated = [r for r in rows if r[field].strip()]
        for threshold in [80, 85, 90, 95, 100]:
            found = sum(is_found_soft(field, r[field], r["ocr_text"], threshold) for r in annotated)
            wrong, compared = false_matches(rows, field, seed, threshold)
            table.append({"field": field, "threshold": threshold, "found": found, "annotated": len(annotated),
                          "false_matches": wrong, "compared": compared})
            print(f"| {field} | {threshold} | {found}/{len(annotated)} | {wrong}/{compared} |")
    return table


def show_examples(rows, n, seed):
    """Values accepted only by the soft measure, then values still not found."""
    rows = random.Random(seed).sample(rows, len(rows))
    for field in FIELDS:
        soft_only, missing = [], []
        for r in rows:
            if not r[field].strip() or is_found(field, r[field], r["ocr_text"]):
                continue
            (soft_only if is_found_soft(field, r[field], r["ocr_text"]) else missing).append(r)
        for title, group in [("accepted by the soft measure only", soft_only), ("still not found", missing)]:
            print(f"\n--- {field}: {title} ({len(group)})")
            for r in group[:n]:
                # the line of the receipt closest to the expected value, to judge by eye
                lines = [line for line in r["ocr_text"].splitlines() if line.strip()] or [""]
                closest = max(lines, key=lambda line, v=r[field]: fuzz.ratio(v.upper(), line.upper()))
                print(f"{r['key']} | expected: {r[field]!r} | closest OCR line: {closest!r}")


def main(argv=None):
    args = parse_args(argv)
    splits = ["train", "validation"] + (["test"] if args.final else [])
    data = {split: load_split(args.data, split) for split in splits}
    results = {split: measure(rows) for split, rows in data.items()}

    print("| split | field | annotated | strict | soft |\n|---|---|---|---|---|")
    for split, fields in results.items():
        for field, m in fields.items():
            print(f"| {split} | {field} | {m['annotated']} | {m['strict_percent']} % | {m['soft_percent']} % |")

    report = {"threshold": THRESHOLD, "coverage": results}
    if not args.final:
        # Everything used to choose the rules comes from train and validation.
        rows = data["train"] + data["validation"]
        report["thresholds"] = threshold_table(rows, args.seed)
        report["false_matches"] = {f: false_matches(rows, f, args.seed) for f in ["date", "total"]}
        print("\nFound in another receipt (matches, comparisons):", report["false_matches"])
        show_examples(rows, args.examples, args.seed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
