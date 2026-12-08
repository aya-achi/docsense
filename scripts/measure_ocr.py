"""Strict and soft measures of the fields found in the OCR text, without running the OCR again.

The rules are in src/docsense/extract/matching.py.
The strict measure: the expected value is written as is.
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
import random
from pathlib import Path

from docsense.extract.data import load_split
from docsense.extract.matching import (
    FIELDS,
    THRESHOLD,
    compact,
    find_soft,
    is_found,
    is_found_soft,
    show,
    what_was_read,
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="aya-achi/sroie-ocr", help="Hub dataset id (token read from HF_TOKEN)")
    p.add_argument("--final", action="store_true", help="also measure test, once the rules are fixed")
    p.add_argument("--examples", type=int, default=8, help="examples shown per field and per case")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("reports/ocr_coverage.json"))
    return p.parse_args(argv)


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
    Returns the (receipt, other receipt) pairs that match and the number of comparisons.
    """
    others = rows[:]
    random.Random(seed).shuffle(others)
    pairs = [(a, b) for a, b in zip(rows, others, strict=True)
             if a[field].strip() and compact(a[field])[0] != compact(b[field])[0]]
    return [(a, b) for a, b in pairs if is_found_soft(field, a[field], b["ocr_text"], threshold)], len(pairs)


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
                          "false_matches": len(wrong), "compared": compared})
            print(f"| {field} | {threshold} | {found}/{len(annotated)} | {len(wrong)}/{compared} |")
    return table


def show_false_matches(rows, field, seed):
    """List the values found by chance in another receipt, with the passage that matched."""
    matches, compared = false_matches(rows, field, seed)
    print(f"\n--- {field}: found in another receipt ({len(matches)}/{compared})")
    for a, b in matches:
        place = find_soft(field, a[field], b["ocr_text"])
        passage = show(b["ocr_text"], place) if place else "(strict match)"
        print(f"{a['key']} | value: {a[field]!r} | found in {b['key']} (its {field}: {b[field]!r}): {passage}")
    return {"matches": len(matches), "compared": compared}


def show_examples(rows, n, seed):
    """Values accepted only by the soft measure (with the accepted passage), then values not found."""
    rows = random.Random(seed).sample(rows, len(rows))
    for field in FIELDS:
        soft_only, missing = [], []
        for r in rows:
            text = r["ocr_text"]
            if not r[field].strip() or is_found(field, r[field], text):
                continue
            place = find_soft(field, r[field], text)
            start = f"{r['key']} | expected: {r[field]!r} | "
            if place:
                soft_only.append(start + f"accepted: {show(text, place)}")
            else:
                missing.append(start + what_was_read(field, r[field], text))
        for title, lines in [("accepted by the soft measure only", soft_only), ("still not found", missing)]:
            print(f"\n--- {field}: {title} ({len(lines)})", *lines[:n], sep="\n")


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
        report["false_matches"] = {f: show_false_matches(rows, f, args.seed) for f in FIELDS}
        show_examples(rows, args.examples, args.seed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
