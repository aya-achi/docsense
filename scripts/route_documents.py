"""Apply the ViT classifier to SROIE receipts and RVL-CDIP documents, and choose which classes are extracted.

1. predict: classes and confidences for one split (needs the images: run in Colab).
2. choose: accepted classes chosen on the validation predictions.
3. apply: the chosen classes applied to the test predictions, once.

Example:
    python scripts/route_documents.py predict --split validation
    python scripts/route_documents.py choose
    python scripts/route_documents.py predict --split test
    python scripts/route_documents.py apply
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from docsense.classify.routing import choose_accepted, errors

SOURCES = {"sroie": "aya-achi/sroie-ocr", "rvlcdip": "aya-achi/rvlcdip-subset"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["predict", "choose", "apply"])
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--model", default="aya-achi/docsense-classifier-vit")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--limit", type=int, default=None, help="quick checks only")
    p.add_argument("--out", type=Path, default=Path("outputs/routing"))
    return p.parse_args(argv)


def predict(args):
    """One line per document: source, key, true class (RVL-CDIP), predicted class, confidence."""
    import torch
    from datasets import load_dataset
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    if args.split == "test" and not (args.out / "rule.json").exists():
        raise SystemExit("Choose the rule on validation first: test is looked at only after.")
    token = os.environ.get("HF_TOKEN")
    processor = AutoImageProcessor.from_pretrained(args.model, token=token)
    model = AutoModelForImageClassification.from_pretrained(args.model, token=token).eval()
    names = model.config.id2label
    lines = []
    for source, repo in SOURCES.items():
        ds = load_dataset(repo, split=args.split, token=token)
        if args.limit:
            ds = ds.select(range(args.limit))
        true_names = ds.features["label"].names if "label" in ds.features else None
        for start in range(0, len(ds), args.batch_size):
            batch = ds[start:start + args.batch_size]
            images = [image.convert("RGB") for image in batch["image"]]  # gray copied on 3 channels, as in training
            with torch.inference_mode():
                probs = model(**processor(images, return_tensors="pt")).logits.softmax(-1)
            confidence, predicted = probs.max(-1)
            for i in range(len(images)):
                lines.append({"source": source, "key": batch["key"][i] if "key" in batch else f"{start + i}",
                              "true": true_names[batch["label"][i]] if true_names else "receipt",
                              "predicted": names[int(predicted[i])], "confidence": float(confidence[i])})
            print(f"  {source}: {min(start + args.batch_size, len(ds))}/{len(ds)}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.split}_predictions.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    print(f"Written to {path}")


def read(args, split):
    path = args.out / f"{split}_predictions.jsonl"
    if not path.exists():
        raise SystemExit(f"Run: predict --split {split}")
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    sroie = [line["predicted"] for line in lines if line["source"] == "sroie"]
    rvl = [(line["true"], line["predicted"]) for line in lines if line["source"] == "rvlcdip"]
    return lines, sroie, rvl


def describe(lines):
    """Predicted classes of the receipts, with their mean confidence."""
    receipts = [line for line in lines if line["source"] == "sroie"]
    counts = Counter(line["predicted"] for line in receipts)
    return [{"class": c, "receipts": n, "share": n / len(receipts),
             "mean_confidence": sum(x["confidence"] for x in receipts if x["predicted"] == c) / n}
            for c, n in counts.most_common()]


def choose(args):
    lines, sroie, rvl = read(args, "validation")
    accepted = choose_accepted(sroie, rvl)
    result = {"accepted": accepted, "receipt_classes": describe(lines), "validation": errors(sroie, rvl, accepted)}
    (args.out / "rule.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def apply(args):
    rule_path, test_path = args.out / "rule.json", args.out / "test_result.json"
    if not rule_path.exists():
        raise SystemExit("Run choose first: the rule is chosen on validation.")
    if test_path.exists():
        raise SystemExit("The rule was already applied to test: it must be used only once.")
    rule = json.loads(rule_path.read_text(encoding="utf-8"))
    lines, sroie, rvl = read(args, "test")
    result = {"accepted": rule["accepted"], "receipt_classes": describe(lines),
              "test": errors(sroie, rvl, set(rule["accepted"]))}
    test_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


def main(argv=None):
    args = parse_args(argv)
    {"predict": predict, "choose": choose, "apply": apply}[args.command](args)


if __name__ == "__main__":
    main()
