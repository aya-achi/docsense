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


# Each rule below returns the exact place (start, end) of what it accepts in the OCR text, or None.


def find_amount(expected, text):
    """33.90 is found in "33,90" or "33. 90", 1193.00 in "1,193.00"; still not 9.00 in "19.00"."""
    digits = re.sub(r"[^\d.,]", "", expected)  # drops the currency and the spaces
    m = re.fullmatch(r"([\d.,]*?\d)(?:[.,](\d{1,2}))?", digits)
    if m is None:
        return None
    units = f"{int(re.sub(r'[.,]', '', m.group(1))):,}".replace(",", "[ .,]{0,2}")  # 1193 -> 1?193
    cents = rf"[ \t]?[.,][ \t]?{m.group(2)}" if m.group(2) else ""
    found = re.search(rf"(?<!\d)(?<!\d[.,]){units}{cents}(?![.,]?\d)", text)
    return found.span() if found else None


def dates_in(text):
    """Every date written in the text, with its place: {date: (start, end)}.

    Day first (25/12/2018), month first only if day first is impossible.
    """
    found = {}

    def add(year, month, day, match):
        try:
            value = date(int(year) + (2000 if len(year) == 2 else 0), int(month), int(day))
        except ValueError:  # not a real date
            return False
        found.setdefault(value, match.span())
        return True

    sep = r"\s?[/.-]\s?"
    for match in re.finditer(rf"(?<!\d)(\d{{1,2}}){sep}(\d{{1,2}}){sep}{YEAR}", text):
        d, m, y = match.groups()
        if not add(y, m, d, match):
            add(y, d, m, match)
    for match in re.finditer(rf"(?<!\d)(\d{{4}}){sep}(\d{{1,2}}){sep}(\d{{1,2}})(?!\d)", text):
        y, m, d = match.groups()
        add(y, m, d, match)
    gap = r"[\s/.,'-]{0,3}"
    month_number = {name: i for i, full in enumerate(MONTHS, 1) for name in (full, full[:3])}
    for match in re.finditer(rf"(?<!\d)(\d{{1,2}}){gap}{MONTH}{gap}{YEAR}", text, re.IGNORECASE):
        d, m, y = match.groups()
        add(y, month_number[m.upper()], d, match)
    for match in re.finditer(rf"\b{MONTH}{gap}(\d{{1,2}})[\s,]{{1,3}}{YEAR}", text, re.IGNORECASE):
        m, d, y = match.groups()
        add(y, month_number[m.upper()], d, match)
    return found


def find_date(expected, text):
    in_text = dates_in(text)
    return next((in_text[d] for d in dates_in(expected) if d in in_text), None)


def compact(text):
    """Letters and digits only, in upper case, and the position of each one in the original text."""
    kept = [(c, i) for i, char in enumerate(text) for c in char.upper() if c.isalnum()]
    return "".join(c for c, _ in kept), [i for _, i in kept]


def best_passage(expected, text):
    """Passage of the whole OCR text (line breaks ignored) most similar to the whole expected value.

    Returns the similarity (0-100) and the place of the passage.
    """
    expected, _ = compact(expected)
    text, positions = compact(text)
    if not expected or not text:
        return 0, None
    # partial_ratio slides the shorter string along the longer one. It must be the expected value:
    # otherwise a short OCR text found inside the expected value would score 100.
    if len(text) < len(expected):
        return fuzz.ratio(expected, text), (positions[0], positions[-1] + 1)
    a = fuzz.partial_ratio_alignment(expected, text)
    return a.score, (positions[a.dest_start], positions[a.dest_end - 1] + 1)


def find_soft(field, expected, text, threshold=THRESHOLD):
    """Place of the value accepted by the soft rule of the field, or None."""
    if field == "total":
        return find_amount(expected, text)
    if field == "date":
        return find_date(expected, text)
    score, place = best_passage(expected, text)
    return place if score >= threshold else None


def is_found_soft(field, expected, text, threshold=THRESHOLD):
    return is_found(field, expected, text) or find_soft(field, expected, text, threshold) is not None


def show(text, place, around=15):
    """The passage between >> and <<, with a few characters around it."""
    start, end = place
    return repr(f"{text[max(0, start - around):start]}>>{text[start:end]}<<{text[end:end + around]}")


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


def what_was_read(field, expected, text):
    """For a value that is not found: what the OCR text contains instead."""
    if field == "date":
        return f"dates read: {[show(text, place, around=0) for place in dates_in(text).values()]}"
    if field == "total":
        return f"amounts read: {re.findall(r'[0-9]+[ ]?[.,][ ]?[0-9]{2}(?![0-9])', text)}"
    score, place = best_passage(expected, text)
    return f"best passage ({score:.0f}): {show(text, place) if place else None}"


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
