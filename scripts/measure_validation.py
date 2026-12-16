"""Effect of the Pydantic validation on saved predictions. No model is run.

The rules are chosen and tuned on validation only. Then they are applied once to test.

Example:
    python scripts/measure_validation.py --split validation
    python scripts/measure_validation.py --split test
"""

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from docsense.extract.data import load_split_cached
from docsense.extract.evaluate import evaluate, is_correct
from docsense.extract.matching import FIELDS
from docsense.validate.schema import check_receipt

MODELS = {  # where the predictions were saved by notebooks 04 and 05
    "few_shot": "outputs/outputs/llm_baseline/{split}/few_shot_predictions.jsonl",
    "fine_tuned": "outputs/finetune_test/outputs/extractor/final/{split}_predictions.jsonl",
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["validation", "test"], required=True)
    p.add_argument("--data", default="aya-achi/sroie-ocr", help="Hub dataset id (token read from HF_TOKEN)")
    p.add_argument("--out", type=Path, default=Path("outputs/validation"))
    p.add_argument("--examples", type=int, default=10, help="rejected values shown per field (validation only)")
    return p.parse_args(argv)


def percent(value):
    return "-" if value is None else f"{value:.1%}"


def measure(rows, predictions):
    """Metrics before and after the validation, and what the rules rejected."""
    checked = [check_receipt(p) for p in predictions]
    # After the validation, a rejected value is like no value: the receipt goes to a person. An accepted value is
    # kept as the LLM wrote it, so that "absent from the OCR text" is measured on the same text as before.
    after = [None if p is None else {f: getattr(c, f).raw if getattr(c, f).status == "ok" else "" for f in FIELDS}
             for p, c in zip(predictions, checked, strict=True)]
    # The standard form (ISO date, total without currency) must never change whether a value is right.
    changed = sum(is_correct(f, r[f], getattr(c, f).raw) != is_correct(f, r[f], getattr(c, f).value)
                  for r, c in zip(rows, checked, strict=True) for f in FIELDS if getattr(c, f).status == "ok")
    before_metrics, after_metrics = evaluate(rows, predictions), evaluate(rows, after)
    fields = {}
    for f in FIELDS:
        rejected = [(r, getattr(c, f)) for r, c in zip(rows, checked, strict=True) if getattr(c, f).status == "rejected"]
        right = sum(is_correct(f, r[f], c.raw) for r, c in rejected)
        fields[f] = {"rejected": len(rejected), "rejected_wrong": len(rejected) - right, "rejected_right": right,
                     "before": before_metrics["fields"][f], "after": after_metrics["fields"][f]}
    return {"receipts": len(rows), "standard_form_changes_correctness": changed, "needs_review": sum(c.needs_review for c in checked) / len(rows),
            "all_fields_correct": {"before": before_metrics["all_fields_correct"],
                                   "after": after_metrics["all_fields_correct"]},
            "fields": fields}, checked


def table(header, lines):
    return "\n".join([f"| {' | '.join(header)} |", "|" + "---|" * len(header),
                      *(f"| {' | '.join(map(str, line))} |" for line in lines)])


def report(split, results):
    text = [f"## {split}: rejected values", table(
        ["model", "field", "rejected", "of which wrong", "of which right"],
        [[m, f, r["fields"][f]["rejected"], r["fields"][f]["rejected_wrong"], r["fields"][f]["rejected_right"]]
         for m, r in results.items() for f in FIELDS])]
    lines = []
    for m, r in results.items():
        for f in FIELDS:
            b, a = r["fields"][f]["before"], r["fields"][f]["after"]
            lines.append([m, f, f"{percent(b['accuracy'])} -> {percent(a['accuracy'])}",
                          f"{percent(b['accuracy_when_answered'])} -> {percent(a['accuracy_when_answered'])}",
                          f"{percent(b['null_rate'])} -> {percent(a['null_rate'])}",
                          f"{percent(b['absent_and_wrong'])} -> {percent(a['absent_and_wrong'])}"])
    text += ["## Before -> after the validation", table(
        ["model", "field", "accuracy", "accuracy when answered", "no value", "absent from the OCR text and wrong"], lines)]
    text += ["## Receipts to review", table(
        ["model", "needs_review", "4 fields correct (before -> after)", "standard form changes correctness"],
        [[m, percent(r["needs_review"]),
          f"{percent(r['all_fields_correct']['before'])} -> {percent(r['all_fields_correct']['after'])}",
          r["standard_form_changes_correctness"]]
         for m, r in results.items()])]
    return "\n\n".join(text) + "\n"


def examples(rows, checked, n):
    lines = []
    for f in FIELDS:
        found = [(r, getattr(c, f)) for r, c in zip(rows, checked, strict=True) if getattr(c, f).status == "rejected"]
        lines.append(f"--- {f}: {len(found)} rejected")
        lines += [f"{r['key']} | raw: {c.raw!r} | reason: {c.reason} | expected: {r[f]!r} | "
                  f"{'right' if is_correct(f, r[f], c.raw) else 'wrong'}" for r, c in found[:n]]
    return "\n".join(lines)


def main(argv=None):
    args = parse_args(argv)
    load_dotenv(".env")  # HF_TOKEN, only needed the first time (the text is then kept in data/)
    if args.split == "test":
        if not (args.out / "validation.json").exists():
            raise SystemExit("Run --split validation first: the rules are tuned on validation.")
        if (args.out / "test.json").exists():
            raise SystemExit("The rules were already applied to test: it must be used only once.")
    rows = {r["key"]: r for r in load_split_cached(args.data, args.split)}
    results, text_examples = {}, []
    for model, pattern in MODELS.items():
        lines = [json.loads(line) for line in Path(pattern.format(split=args.split)).read_text("utf-8").splitlines()]
        if len(lines) != len(rows) or {line["key"] for line in lines} != set(rows):
            raise SystemExit(f"{model}: the predictions do not contain the receipts of the split.")
        split_rows = [rows[line["key"]] for line in lines]
        results[model], checked = measure(split_rows, [line["predicted"] for line in lines])
        text_examples += [f"===== {model}", examples(split_rows, checked, args.examples)]
    text = report(args.split, results)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.split}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (args.out / f"{args.split}.md").write_text(text, encoding="utf-8")
    print(text)
    if args.split == "validation":  # examples are read on validation only
        (args.out / "rejected_examples.txt").write_text("\n".join(text_examples), encoding="utf-8")
        print("\n".join(text_examples))


if __name__ == "__main__":
    main()
