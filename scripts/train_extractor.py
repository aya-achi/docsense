"""Fine-tune Qwen3-1.7B with QLoRA to extract the 4 fields from the OCR text.

1. train: evaluate the 4-bit base model on validation, train the LoRA adapter, keep the epoch with the best
   mean accuracy over the 4 fields on validation, reload it and check it.
2. test: evaluate the kept adapter on the test split, once, with the settings saved by "train".

Everything worth keeping is in <out>/final, which is also the content of the Hub repo.

Example:
    python scripts/train_extractor.py train --push-to-hub aya-achi/docsense-extractor-qwen3-lora
    python scripts/train_extractor.py test --push-to-hub aya-achi/docsense-extractor-qwen3-lora
"""

import argparse
import gc
import json
import math
import os
import time
from functools import partial
from pathlib import Path

import mlflow
import torch
from peft import (
    LoraConfig,
    PeftModel,
    get_peft_model,
    get_peft_model_state_dict,
    prepare_model_for_kbit_training,
)
from run_llm_baseline import (
    MODEL,
    REVISION,
    Generator,
    error_report,
    log_run,
    run_llm,
    save_predictions,
    setup_mlflow,
)
from safetensors.torch import load_file
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    set_seed,
)

from docsense.extract.data import load_split
from docsense.extract.evaluate import evaluate, parse_answer
from docsense.extract.matching import FIELDS
from docsense.extract.training import build_example, collate, target_fields

# Every linear layer of the attention (q, k, v, o) and of the MLP (gate, up, down).
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["train", "test"])
    p.add_argument("--data", default="aya-achi/sroie-ocr", help="Hub dataset id (token read from HF_TOKEN)")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--revision", default=REVISION)
    p.add_argument("--r", type=int, default=16, help="rank of the LoRA matrices")
    p.add_argument("--alpha", type=int, default=32, help="LoRA scale: the adapter is multiplied by alpha / r")
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=2, help="receipts on the GPU at the same time")
    p.add_argument("--accumulation", type=int, default=4, help="effective batch = batch size x accumulation")
    p.add_argument("--gradient-checkpointing", action="store_true", help="less GPU memory, slower training")
    p.add_argument("--eval-batch-size", type=int, default=8, help="generation, same as the baseline")
    p.add_argument("--max-new-tokens", type=int, default=256, help="generation, same as the baseline")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None,
                   help="quick checks only: the N longest train receipts and the first N of validation")
    p.add_argument("--no-4bit", action="store_true", help="plain LoRA without quantization (tests on CPU)")
    p.add_argument("--out", type=Path, default=Path("outputs/extractor"))
    p.add_argument("--mlruns", type=Path, default=Path("mlruns"), help="local MLflow folder")
    p.add_argument("--push-to-hub", metavar="REPO_ID", default=None,
                   help="push <out>/final to this PRIVATE model repo (token read from HF_TOKEN)")
    return p.parse_args(argv)


def load_base(args):
    """The frozen base model. Training and every evaluation load it in the same way."""
    if args.no_4bit:
        model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.float32)
    else:
        quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                          bnb_4bit_compute_dtype=torch.float16)  # no bf16 on a T4
        model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.float16,
                                                     quantization_config=quantization, device_map={"": 0})
    # Freezes every weight, and keeps the small layers that are not quantized in fp32 for stability.
    return prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)


def load_adapter(args, folder):
    """Base model + saved adapter. Fails if a weight of the adapter was not restored exactly."""
    model = PeftModel.from_pretrained(load_base(args), str(folder))
    saved = load_file(folder / "adapter_model.safetensors")
    loaded = get_peft_model_state_dict(model)
    if set(saved) != set(loaded):
        raise RuntimeError(f"{folder} was not fully restored. Different keys: {sorted(set(saved) ^ set(loaded))}")
    different = [k for k in saved if not torch.equal(saved[k], loaded[k].cpu())]
    if different:
        raise RuntimeError(f"{folder} was not restored correctly. Different weights: {different}")
    return model


def predict(model, tokenizer, rows, args):
    """Zero-shot prompt, same generation as the baseline. Returns the raw answers, predictions and metrics."""
    generator = Generator(model, tokenizer, args.max_new_tokens, "fp32" if args.no_4bit else "4-bit (fp16 compute)")
    outputs, checks, seconds = run_llm(generator, rows, [], args.eval_batch_size)
    predictions = [parse_answer(o) for o in outputs]
    metrics = {**evaluate(rows, predictions), "seconds_per_receipt": seconds, "checks": checks}
    return outputs, predictions, metrics


class ExtractionTrainer(Trainer):
    """At each epoch: validation loss, then real answers on validation, scored with evaluate.py."""

    def __init__(self, *args, predict_validation, **kwargs):
        super().__init__(*args, **kwargs)
        self.predict_validation = predict_validation
        self.history = []

    def evaluate(self, *args, **kwargs):
        metrics = super().evaluate(*args, **kwargs)
        _, _, m = self.predict_validation(self.model)
        scores = {"eval_mean_accuracy": m["mean_accuracy"], "eval_all_fields_correct": m["all_fields_correct"],
                  "eval_valid_json": m["valid_json"],
                  **{f"eval_{f}_accuracy": m["fields"][f]["accuracy"] for f in FIELDS}}
        self.log(scores)
        self.history.append({"epoch": self.state.epoch, "eval_loss": metrics["eval_loss"],
                             **{k.removeprefix("eval_"): v for k, v in scores.items()}})
        return {**metrics, **scores}


def describe_lengths(examples):
    """Nothing is truncated: the answer is at the end, so a cut example would lose what it must teach."""
    lengths = sorted(len(e["input_ids"]) for e in examples)
    result = {"median": lengths[len(lengths) // 2], "max": lengths[-1],
              "longer_than": {str(n): sum(x > n for x in lengths) for n in [1024, 1536, 2048]}}
    print(f"Tokens per example: {result} (no example is truncated)")
    return result


def check_same_metrics(reloaded, recorded):
    """The reloaded adapter must score the same as the best epoch seen during training."""
    different = {k: (recorded[k], reloaded[k]) for k in reloaded if reloaded[k] != recorded[k]}
    if different:
        raise RuntimeError(f"The reloaded adapter does not score as during training (recorded, reloaded): {different}")


def model_card(m):
    s = m["settings"]

    def row(name, r):
        values = [r["fields"][f]["accuracy"] for f in FIELDS] + [r["all_fields_correct"], r["valid_json"]]
        return f"| {name} | {r['receipts']} | " + " | ".join("-" if v is None else f"{v:.1%}" for v in values) + " |"

    rows = [row("validation, 4-bit base model without adapter", m["base_4bit_validation"]),
            row("validation, this adapter (best epoch)", m["validation"])]
    if "test" in m:
        rows.append(row("test, this adapter (evaluated once)", m["test"]))
    table = "\n".join(rows)
    note = "" if "test" in m else "\nThe test split has not been evaluated yet.\n"
    return f"""---
base_model: {s['model']}
library_name: peft
license: apache-2.0
tags:
- lora
- information-extraction
---

# DocSense extractor ({s['model']} + LoRA)

LoRA adapter that extracts `company`, `date`, `address` and `total` as JSON from the OCR text (Tesseract) of a
receipt. Base model: `{s['model']}`, revision `{s['revision']}`.

## Training

Data: `{s['data']}` (SROIE), {m['train_receipts']} train receipts. The target is `null` for a date or a total that
is not in the OCR text ({m['null_targets']['date']} dates and {m['null_targets']['total']} totals).

r: {s['r']}, alpha: {s['alpha']}, dropout: {s['dropout']}, epochs: {s['epochs']}, learning rate: {s['lr']},
effective batch size: {s['batch_size'] * s['accumulation']}, seed: {s['seed']}, 4-bit: {not s['no_4bit']}.
Trainable parameters: {m['trainable_parameters']:,}. Best epoch on validation: {m['best_epoch']:g}.
Training time, evaluations included: {m['train_minutes']} min on {m['device']}, peak GPU memory:
{m['max_gpu_memory_gb']} GB.

## Results

| split and model | receipts | company | date | address | total | 4 fields correct | valid JSON |
|---|---|---|---|---|---|---|---|
{table}
{note}
The epoch was chosen on validation, so the validation scores of the adapter are slightly optimistic.
"""


def check_hub(repo_id):
    """Before any long computation: the token can write, and the repo exists and is private."""
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN environment variable is not set.")
    api = HfApi(token=token)
    api.create_repo(repo_id, private=True, exist_ok=True)
    if not api.model_info(repo_id).private:
        raise SystemExit(f"{repo_id} is public: make it private first.")
    return api


def save_final(final, metrics, api, repo_id):
    """Write metrics.json and the model card, then push the whole folder."""
    (final / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (final / "README.md").write_text(model_card(metrics), encoding="utf-8")
    if api:
        api.upload_folder(repo_id=repo_id, folder_path=final, commit_message="Update adapter and results")
        print(f"Pushed to https://huggingface.co/{repo_id} (private)")


def train(args):
    if args.push_to_hub and args.limit:
        raise SystemExit("--limit is for quick checks: its adapter must not be pushed.")
    final = args.out / "final"
    if (final / "metrics.json").exists() and "test" in json.loads((final / "metrics.json").read_text("utf-8")):
        raise SystemExit(f"{final} was already evaluated on test: training again would allow a second test.")
    api = check_hub(args.push_to_hub) if args.push_to_hub else None
    if api and api.file_exists(args.push_to_hub, "test_predictions.jsonl"):
        raise SystemExit(f"{args.push_to_hub} already holds test results: use another repo for a new training.")
    set_seed(args.seed)
    final.mkdir(parents=True, exist_ok=True)
    setup_mlflow(args.mlruns)
    settings = {k: v for k, v in vars(args).items() if k not in ["command", "out", "mlruns", "push_to_hub"]}

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, padding_side="left")
    train_rows, val_rows = load_split(args.data, "train"), load_split(args.data, "validation")
    if args.limit:  # the longest receipts, to find a lack of memory before the real training
        train_rows = sorted(train_rows, key=lambda r: len(r["ocr_text"]))[-args.limit:]
        val_rows = val_rows[:args.limit]
    train_set = [build_example(tokenizer, r) for r in train_rows]
    val_set = [build_example(tokenizer, r) for r in val_rows]
    lengths = describe_lengths(train_set + val_set)
    targets = [target_fields(r) for r in train_rows]
    null_targets = {f: sum(not t[f] for t in targets) for f in FIELDS}
    print(f"Null targets in train, out of {len(train_rows)}: {null_targets}")

    model = load_base(args)
    print("[validation] base model without adapter")
    base_outputs, base_predictions, base_metrics = predict(model, tokenizer, val_rows, args)
    save_predictions(final / "base_4bit_validation_predictions.jsonl", val_rows, base_predictions, base_outputs)

    config = LoraConfig(task_type="CAUSAL_LM", r=args.r, lora_alpha=args.alpha, lora_dropout=args.dropout,
                        target_modules=TARGET_MODULES)
    model = get_peft_model(model, config, revision=args.revision)
    trainable, total = model.get_nb_trainable_parameters()
    print(f"Trainable parameters: {trainable:,} out of {total:,} ({trainable / total:.2%})")

    steps = math.ceil(math.ceil(len(train_set) / args.batch_size) / args.accumulation) * args.epochs
    training_args = TrainingArguments(
        output_dir=str(args.out / "checkpoints"),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        warmup_steps=int(0.1 * steps),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.accumulation,
        activation_checkpointing=args.gradient_checkpointing,
        activation_checkpointing_kwargs={"use_reentrant": False} if args.gradient_checkpointing else None,
        fp16=not args.no_4bit,  # the LoRA weights stay in fp32, the computation is in fp16
        eval_strategy="epoch",
        save_strategy="epoch",
        save_only_model=True,
        logging_steps=10 if not args.limit else 1,
        logging_nan_inf_filter=False,  # show a NaN loss instead of hiding it
        metric_for_best_model="mean_accuracy",  # the best epoch is tracked, we reload it ourselves
        greater_is_better=True,  # on a tie, the first epoch is kept
        prediction_loss_only=True,
        remove_unused_columns=False,
        seed=args.seed,
        report_to=["mlflow"],
    )
    trainer = ExtractionTrainer(
        model=model, args=training_args, train_dataset=train_set, eval_dataset=val_set,
        data_collator=partial(collate, pad_token_id=tokenizer.pad_token_id),
        predict_validation=lambda m: predict(m, tokenizer, val_rows, args),
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with mlflow.start_run(run_name="qlora-train"):
        mlflow.log_params({f"script_{k}": v for k, v in settings.items()})
        try:
            trainer.train()
        except torch.cuda.OutOfMemoryError as e:
            advice = ("reduce --batch-size and increase --accumulation" if args.gradient_checkpointing
                      else "run again with --gradient-checkpointing")
            raise SystemExit(f"Not enough GPU memory: {advice}. Longest example: {lengths['max']} tokens.") from e
    minutes = round((time.perf_counter() - start) / 60, 1)
    memory = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None

    best_checkpoint = Path(trainer.state.best_model_checkpoint)
    history = trainer.history
    best = max(history, key=lambda h: h["mean_accuracy"])  # first one on a tie, as in the Trainer
    losses = [{"epoch": h["epoch"], "loss": h["loss"]} for h in trainer.state.log_history if "loss" in h]
    del trainer, model  # free the GPU before loading the base model again
    gc.collect()
    torch.cuda.empty_cache()

    print(f"Best epoch: {best['epoch']:g}. Reloading {best_checkpoint}")
    model = load_adapter(args, best_checkpoint)
    outputs, predictions, metrics = predict(model, tokenizer, val_rows, args)
    check_same_metrics({"mean_accuracy": metrics["mean_accuracy"], "valid_json": metrics["valid_json"],
                        "all_fields_correct": metrics["all_fields_correct"],
                        **{f"{f}_accuracy": metrics["fields"][f]["accuracy"] for f in FIELDS}}, best)
    print("OK: the reloaded adapter has the same validation scores as during training")
    model.save_pretrained(str(final))
    save_predictions(final / "validation_predictions.jsonl", val_rows, predictions, outputs)
    (args.out / "errors.txt").write_text(error_report(val_rows, predictions), encoding="utf-8")

    result = {
        "settings": settings,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "train_receipts": len(train_rows),
        "tokens_per_example": lengths,
        "null_targets": null_targets,
        "trainable_parameters": trainable,
        "train_minutes": minutes,  # with the evaluation of each epoch
        "max_gpu_memory_gb": memory,
        "train_loss": losses,
        "history": history,
        "best_epoch": best["epoch"],
        "base_4bit_validation": base_metrics,
        "validation": metrics,
    }
    log_run("base-4bit-validation", settings, {**base_metrics, **base_metrics["checks"]}, [])
    log_run("qlora-validation", settings, {**metrics, **metrics["checks"]}, [])
    print(f"Training time: {minutes} min | peak GPU memory: {memory} GB | validation mean accuracy: "
          f"{base_metrics['mean_accuracy']:.4f} (4-bit base) -> {metrics['mean_accuracy']:.4f} (adapter)")
    save_final(final, result, api, args.push_to_hub)


def test(args):
    final = args.out / "final"
    if not (final / "metrics.json").exists():
        raise SystemExit("Run the train command first.")
    result = json.loads((final / "metrics.json").read_text(encoding="utf-8"))
    if "test" in result:
        raise SystemExit("Test was already evaluated: it must be used only once.")
    if result["settings"]["limit"]:
        raise SystemExit("This adapter comes from a quick check (--limit): it must not be evaluated on test.")
    vars(args).update(result["settings"])  # same model and same generation as on validation
    api = check_hub(args.push_to_hub) if args.push_to_hub else None
    setup_mlflow(args.mlruns)

    rows = load_split(args.data, "test")
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, padding_side="left")
    model = load_adapter(args, final)
    print(f"[test] {len(rows)} receipts")
    outputs, predictions, metrics = predict(model, tokenizer, rows, args)
    save_predictions(final / "test_predictions.jsonl", rows, predictions, outputs)
    result["test"] = metrics
    log_run("qlora-test", result["settings"], {**metrics, **metrics["checks"]}, [])
    save_final(final, result, api, args.push_to_hub)


def main(argv=None):
    args = parse_args(argv)
    {"train": train, "test": test}[args.command](args)


if __name__ == "__main__":
    main()
