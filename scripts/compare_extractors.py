"""Compare saved predictions (baselines and fine-tuned model), without running any model.

Every file is scored again with the same evaluate.py. On test, company and address are also given
separately for the shops seen in train or validation and for the new ones.

Example:
    python scripts/compare_extractors.py --split test --predictions \
        few_shot=outputs/llm_baseline/test/few_shot_predictions.jsonl \
        fine_tuned=outputs/extractor/final/test_predictions.jsonl
"""

import argparse
import json
from pathlib import Path

from docsense.extract.data import load_split
from docsense.extract.evaluate import evaluate
from docsense.extract.matching import FIELDS
from docsense.extract.shops import is_seen


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["validation", "test"], required=True)
    p.add_argument("--predictions", nargs="+", required=True, metavar="NAME=PATH")
    p.add_argument("--data", default="aya-achi/sroie-ocr", help="Hub dataset id (token read from HF_TOKEN)")
    p.add_argument("--out", type=Path, default=Path("outputs/comparison"))
    return p.parse_args(argv)


def read_predictions(path, rows):
    """Predictions in the order of the rows. The file must contain exactly the same receipts."""
    lines = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    by_key = {line["key"]: line["predicted"] for line in lines}
    if len(lines) != len(rows) or set(by_key) != {r["key"] for r in rows}:
        raise SystemExit(f"{path} does not contain the same receipts as the split.")
    return [by_key[r["key"]] for r in rows]


def percent(value):
    return "-" if value is None else f"{value:.1%}"


def table(header, lines):
    return "\n".join([f"| {' | '.join(header)} |", "|" + "---|" * len(header),
                      *(f"| {' | '.join(map(str, line))} |" for line in lines)])


def fields_of(predictions):
    """The regex rules only have date and total: a model is scored on its own fields."""
    keys = {key for p in predictions if p is not None for key in p}
    return [f for f in FIELDS if f in keys] or FIELDS


def main(argv=None):
    args = parse_args(argv)
    rows = load_split(args.data, args.split)
    predictions = {}
    for item in args.predictions:
        name, path = item.split("=", 1)
        predictions[name] = read_predictions(path, rows)

    results = {name: evaluate(rows, p, fields_of(p)) for name, p in predictions.items()}
    report = {"split": args.split, "results": results}
    text = [f"## {args.split} ({len(rows)} receipts): accuracy", table(
        ["model", *FIELDS, "4 fields correct", "valid JSON", "answers with missing keys"],
        [[name, *(percent(r["fields"].get(f, {}).get("accuracy")) for f in FIELDS),
          percent(r.get("all_fields_correct")),
          # The regex rules do not write JSON.
          *([percent(r["valid_json"]), r["missing_keys"]] if "all_fields_correct" in r else ["-", "-"])]
         for name, r in results.items()])]
    text += ["## Date and total: coverage and reliability", table(
        ["model", "field", "accuracy", "null", "accuracy when answered", "absent from the OCR text", "absent and wrong"],
        [[name, f, *(percent(r["fields"][f][k]) for k in
                     ["accuracy", "null_rate", "accuracy_when_answered", "absent_from_ocr", "absent_and_wrong"])]
         for f in ["date", "total"] for name, r in results.items()])]

    if args.split == "test":
        seen = is_seen(rows, load_split(args.data, "train") + load_split(args.data, "validation"))
        report["shops"], lines = {}, []
        for group, wanted in [("seen", True), ("new", False)]:
            index = [i for i, s in enumerate(seen) if s == wanted]
            report["shops"][group] = {"receipts": len(index), "results": {}}
            if not index:
                continue
            group_results = {name: evaluate([rows[i] for i in index], [p[i] for i in index])
                             for name, p in predictions.items() if fields_of(p) == FIELDS}
            report["shops"][group]["results"] = group_results
            lines += [[group, len(index), name, percent(r["fields"]["company"]["accuracy"]),
                       percent(r["fields"]["address"]["accuracy"])] for name, r in group_results.items()]
        text += ["## Shops seen in train or validation, and new shops",
                 table(["shops", "receipts", "model", "company", "address"], lines)]

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.split}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.out / f"{args.split}.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")
    print("\n\n".join(text))


if __name__ == "__main__":
    main()
