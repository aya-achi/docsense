"""Baseline of the extraction step: an instruct LLM without fine-tuning, and simple regex rules.

1. Validation: zero-shot, few-shot (2 train examples) and regex. The LLM variant with the best mean
   accuracy over the 4 fields is kept (zero-shot on a tie). Errors are listed for analysis.
2. Test: only the chosen variant and the regex rules, once.

Example:
    python scripts/run_llm_baseline.py --split validation
    python scripts/run_llm_baseline.py --split test
"""

import argparse
import json
import re
import time
from pathlib import Path

import mlflow
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

from docsense.extract import regex_baseline
from docsense.extract.data import load_split
from docsense.extract.evaluate import evaluate, is_correct, parse_answer, remove_thinking
from docsense.extract.matching import FIELDS, find_soft, is_found, show, what_was_read
from docsense.extract.prompt import build_messages, chat_prompt, pick_examples

MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"  # pinned commit, for reproducibility
VARIANTS = ["zero_shot", "few_shot"]  # simplest first: kept on a tie


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--data", default="aya-achi/sroie-ocr", help="Hub dataset id (token read from HF_TOKEN)")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--revision", default=REVISION)
    p.add_argument("--precision", choices=["fp16", "fp32"], default="fp16",
                   help="use fp32 if fp16 gives NaN, empty or repeated outputs")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--limit", type=int, default=None, help="number of validation receipts, for quick checks only")
    p.add_argument("--seed", type=int, default=42, help="choice of the few-shot examples")
    p.add_argument("--out", type=Path, default=Path("outputs/llm_baseline"))
    p.add_argument("--mlruns", type=Path, default=Path("mlruns"), help="local MLflow folder")
    return p.parse_args(argv)


class CheckFinite(LogitsProcessor):
    """Remember whether a NaN or infinite logit appeared during the generation."""

    def __init__(self):
        self.problem = False

    def __call__(self, input_ids, scores):
        self.problem = self.problem | ~torch.isfinite(scores).all()
        return scores


class Generator:
    """Answers batches of chat messages, always in the same way (greedy)."""

    def __init__(self, model, tokenizer, max_new_tokens, precision):
        self.model, self.tokenizer = model.eval(), tokenizer
        self.max_new_tokens, self.precision = max_new_tokens, precision
        # The model's own settings ask for sampling: replace them by greedy decoding.
        config = self.model.generation_config
        config.do_sample, config.temperature, config.top_p, config.top_k = False, None, None, None

    def __call__(self, batch):
        """Return [(answer, truncated)] for a list of chat messages."""
        prompts = [chat_prompt(self.tokenizer, messages) for messages in batch]
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        inputs = inputs.to(self.model.device)
        check = CheckFinite()
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                         pad_token_id=self.tokenizer.pad_token_id,
                                         logits_processor=LogitsProcessorList([check]))
        if bool(check.problem):
            hint = " Run again with --precision fp32." if self.precision == "fp16" else ""
            raise RuntimeError(f"NaN or infinite logits in {self.precision}: the outputs are not reliable.{hint}")
        new_tokens = output[:, inputs["input_ids"].shape[1]:]
        eos = self.model.generation_config.eos_token_id
        eos = torch.tensor(eos if isinstance(eos, list) else [eos], device=new_tokens.device)
        finished = torch.isin(new_tokens, eos).any(dim=1).tolist()
        answers = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        return [(a, not f) for a, f in zip(answers, finished, strict=True)]


def load_generator(args):
    """The base model, not quantized."""
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, padding_side="left")
    dtype = {"fp16": torch.float16, "fp32": torch.float32}[args.precision]
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=dtype)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    return Generator(model, tokenizer, args.max_new_tokens, args.precision)


def is_repeated(text):
    """The same piece of text (1 to 30 characters) at least 10 times in a row, e.g. "!!!!!!!!!!"."""
    return re.search(r"(.{1,30}?)\1{9}", text, flags=re.DOTALL) is not None


def run_llm(generator, rows, examples, batch_size):
    """Answers of the LLM for every receipt, checks on these answers, and seconds per receipt."""
    answers = []
    start = time.perf_counter()
    for i in range(0, len(rows), batch_size):
        answers += generator([build_messages(r["ocr_text"], examples) for r in rows[i:i + batch_size]])
        print(f"  {len(answers)}/{len(rows)}", flush=True)
    seconds = (time.perf_counter() - start) / len(rows)
    checks = {"empty": sum(not remove_thinking(a) for a, _ in answers),
              "repeated": sum(is_repeated(a) for a, _ in answers),
              "truncated": sum(t for _, t in answers)}
    if checks["empty"] or checks["repeated"]:
        print(f"WARNING: suspicious outputs {checks}. Compare with --precision fp32.")
    return [a for a, _ in answers], checks, round(seconds, 3)


def save_predictions(path, rows, predictions, outputs=None):
    with open(path, "w", encoding="utf-8") as f:
        for i, (row, prediction) in enumerate(zip(rows, predictions, strict=True)):
            line = {"key": row["key"], "expected": {x: row[x] for x in FIELDS}, "predicted": prediction}
            if outputs is not None:
                line["output"] = outputs[i]
            f.write(json.dumps(line, ensure_ascii=False) + "\n")


def error_report(rows, predictions, n=10):
    """Up to n wrong receipts per field, with the OCR text around the expected value."""
    lines = []
    for field in FIELDS:
        errors = []
        for row, prediction in zip(rows, predictions, strict=True):
            expected, text = row[field], row["ocr_text"]
            predicted = (prediction or {}).get(field, "")
            if not expected.strip() or is_correct(field, expected, predicted):
                continue
            place = find_soft(field, expected, text)
            presence = "yes" if is_found(field, expected, text) else "soft rule only" if place else "no"
            around = show(text, place, around=60) if place else what_was_read(field, expected, text)
            errors.append(f"{row['key']} | expected: {expected!r} | "
                          f"predicted: {'(invalid JSON)' if prediction is None else repr(predicted)}\n"
                          f"    in the OCR text: {presence} | {around}")
        lines += [f"\n--- {field}: {len(errors)} errors", *errors[:n]]
    return "\n".join(lines)


def setup_mlflow(folder, experiment="docsense-extraction"):
    """Same local storage as the classifier: runs in folder/mlflow.db, files in folder/artifacts."""
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{folder.as_posix()}/mlflow.db")
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(folder / "artifacts").as_uri())
    mlflow.set_experiment(experiment)


def log_run(name, params, metrics, files):
    """One MLflow run per variant and split."""
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        flat = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
        for field, values in metrics["fields"].items():
            flat.update({f"{field}_{k}": v for k, v in values.items() if v is not None})
        mlflow.log_metrics(flat)
        for path in files:
            mlflow.log_artifact(str(path))


def choose_variants(args):
    """Both variants on validation; on test, only the one chosen on the full validation split."""
    if args.split == "validation":
        return VARIANTS
    if args.limit:
        raise SystemExit("--limit is not allowed on test: it is evaluated once, entirely.")
    if (args.out / "test" / "metrics.json").exists():
        raise SystemExit("Test was already evaluated: it must be used only once.")
    path = args.out / "validation" / "metrics.json"
    if not path.exists():
        raise SystemExit("Run --split validation first: the variant is chosen on validation.")
    validation = json.loads(path.read_text(encoding="utf-8"))
    same = ["model", "revision", "precision", "max_new_tokens", "batch_size", "seed", "data"]
    changed = [k for k in same if validation["settings"][k] != getattr(args, k)]
    if changed or validation["settings"]["limit"]:
        raise SystemExit(f"Test must use the settings of a full validation run (different: {changed or 'limit'}).")
    return [validation["best_variant"]]


def main(argv=None):
    args = parse_args(argv)
    variants = choose_variants(args)
    out = args.out / args.split
    out.mkdir(parents=True, exist_ok=True)
    setup_mlflow(args.mlruns)

    rows = load_split(args.data, args.split)[:args.limit]
    examples = pick_examples(load_split(args.data, "train"), n=2, seed=args.seed)
    settings = {k: getattr(args, k) for k in ["model", "revision", "precision", "max_new_tokens", "batch_size",
                                              "seed", "data", "limit"]}
    settings["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    settings["few_shot_examples"] = [e["key"] for e in examples]
    report = {"split": args.split, "settings": settings, "results": {}}

    generator = load_generator(args)
    predictions = {}
    for variant in variants:
        print(f"[{args.split}] {variant}: {len(rows)} receipts in {args.precision}")
        outputs, checks, seconds = run_llm(generator, rows, examples if variant == "few_shot" else [],
                                           args.batch_size)
        predictions[variant] = [parse_answer(o) for o in outputs]
        metrics = evaluate(rows, predictions[variant])
        report["results"][variant] = {**metrics, "seconds_per_receipt": seconds, "checks": checks}
        path = out / f"{variant}_predictions.jsonl"
        save_predictions(path, rows, predictions[variant], outputs)
        log_run(f"{variant}-{args.split}", {**settings, "variant": variant, "split": args.split},
                {**report["results"][variant], **checks}, [path])

    start = time.perf_counter()
    regex = [regex_baseline.extract(r["ocr_text"]) for r in rows]
    seconds = (time.perf_counter() - start) / len(rows)
    metrics = evaluate(rows, regex, regex_baseline.FIELDS)
    del metrics["valid_json"], metrics["missing_keys"]  # the rules do not write JSON
    report["results"]["regex"] = {**metrics, "seconds_per_receipt": round(seconds, 6)}
    path = out / "regex_predictions.jsonl"
    save_predictions(path, rows, regex)
    log_run(f"regex-{args.split}", {"variant": "regex", "split": args.split}, report["results"]["regex"], [path])

    if args.split == "validation":
        # max keeps the first variant on a tie
        best = max(variants, key=lambda v: report["results"][v]["mean_accuracy"])
        report["best_variant"] = best
        errors = error_report(rows, predictions[best])
        (out / "errors.txt").write_text(errors, encoding="utf-8")
        print(f"Best variant on validation: {best}")
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Results written to {out}")


if __name__ == "__main__":
    main()
