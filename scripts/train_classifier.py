"""Fine-tune an ImageNet image classifier (ResNet-50 or ViT) on the RVL-CDIP subset.

- the best checkpoint is chosen on validation accuracy
- the test split is used once, at the very end
- parameters and metrics are tracked with MLflow (local folder)

Example:
    python scripts/train_classifier.py --model microsoft/resnet-50 --lr 2e-4 \
        --out outputs/resnet50 --push-to-hub aya-achi/docsense-classifier-resnet50
"""

import argparse
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no screen needed: we only save PNG files
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torchvision import transforms
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    Trainer,
    TrainingArguments,
    ViTImageProcessor,
    set_seed,
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Hugging Face model id")
    p.add_argument("--data", default="aya-achi/rvlcdip-subset", help="Hub dataset id or local ImageFolder dir")
    p.add_argument("--out", type=Path, default=Path("outputs/classifier"))
    p.add_argument("--epochs", type=float, default=5)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-train-samples", type=int, default=None, help="for quick checks only")
    p.add_argument("--max-eval-samples", type=int, default=None, help="for quick checks only (val and test)")
    p.add_argument("--max-steps", type=int, default=-1, help="for tests only")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--mlruns", type=Path, default=Path("mlruns"), help="local MLflow folder")
    p.add_argument("--push-to-hub", metavar="REPO_ID", default=None,
                   help="push the best model to this PRIVATE model repo (token read from HF_TOKEN)")
    return p.parse_args(argv)


def load_data(name):
    """Hub dataset id, or a local folder with train/val/test subfolders (ImageFolder)."""
    if Path(name).is_dir():
        return load_dataset("imagefolder", data_dir=name)
    return load_dataset(name, token=os.environ.get("HF_TOKEN"))


def size_of(processor):
    """Target (height, width) from the model's image processor."""
    size = processor.size
    if isinstance(size, int):
        return size, size

    def get(key):
        return size.get(key) if isinstance(size, dict) else getattr(size, key, None)

    if get("height"):
        return get("height"), get("width")
    return get("shortest_edge"), get("shortest_edge")


def build_transforms(processor):
    """The whole page is resized to the model size (no center crop, aspect ratio not kept)."""
    h, w = size_of(processor)
    normalize = transforms.Normalize(mean=processor.image_mean, std=processor.image_std)
    to_rgb = transforms.Lambda(lambda img: img.convert("RGB"))  # gray copied on 3 channels
    train_tf = transforms.Compose([
        to_rgb,
        transforms.Resize((h, w)),
        transforms.RandomRotation(3, fill=(255, 255, 255)),  # small tilt, white paper background
        transforms.RandomResizedCrop((h, w), scale=(0.9, 1.0), ratio=(0.9, 1.1)),  # light crop
        transforms.ToTensor(),
        normalize,
    ])
    eval_tf = transforms.Compose([to_rgb, transforms.Resize((h, w)), transforms.ToTensor(), normalize])
    return train_tf, eval_tf, (h, w)


def with_transform(ds, tf):
    def apply(batch):
        batch["pixel_values"] = [tf(img) for img in batch["image"]]
        return batch

    ds.set_transform(apply)
    return ds


def collate(examples):
    return {
        "pixel_values": torch.stack([e["pixel_values"] for e in examples]),
        "labels": torch.tensor([e["label"] for e in examples]),
    }


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, preds), "f1_macro": f1_score(labels, preds, average="macro")}


def save_confusion_matrix(cm, names, path, title):
    fig, ax = plt.subplots(figsize=(11, 11))
    ConfusionMatrixDisplay(cm, display_labels=names).plot(ax=ax, xticks_rotation=90, colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def model_card(results, names):
    t, v = results["test"], results["validation"]
    rows = "\n".join(
        f"| {n} | {results['test']['per_class'][n]['precision']:.3f} | "
        f"{results['test']['per_class'][n]['recall']:.3f} | {results['test']['per_class'][n]['f1-score']:.3f} |"
        for n in names
    )
    hp = results["hyperparameters"]
    return f"""---
base_model: {results['model']}
tags:
- image-classification
- document-classification
---

# DocSense document classifier ({results['model']})

Fine-tuned from `{results['model']}` (ImageNet head replaced by {len(names)} classes) on a
class-balanced subset of RVL-CDIP (`{results['data']}`).

## Preprocessing

Grayscale page converted to RGB (gray copied on 3 channels), whole page resized to
{hp['image_size'][0]}x{hp['image_size'][1]} without keeping the aspect ratio (no center crop),
normalized with the base model's mean and std. Training augmentation: rotation up to 3 degrees
(white fill) and a light random crop (90-100% of the area). No horizontal flip.

## Training

Epochs: {hp['epochs']}, learning rate: {hp['learning_rate']}, batch size: {hp['batch_size']},
seed: {hp['seed']}, fp16: {hp['fp16']}. Best checkpoint chosen on validation accuracy.
Training time: {results['train_time_seconds'] / 60:.1f} min on {results['device']}.

## Results

| split | samples | accuracy | F1 macro |
|---|---|---|---|
| validation (best checkpoint) | {v['num_samples']} | {v['accuracy']:.4f} | {v['f1_macro']:.4f} |
| test (evaluated once) | {t['num_samples']} | {t['accuracy']:.4f} | {t['f1_macro']:.4f} |

Majority-class baseline on test: {results['baseline_majority_test_accuracy']:.4f} accuracy.

### Per class (test)

| class | precision | recall | F1 |
|---|---|---|---|
{rows}

### Confusion matrix (test)

![Confusion matrix](confusion_matrix.png)

## Limits

The source dataset contains label noise (identical images with different labels), which limits
the reachable accuracy.
"""


def setup_mlflow(folder, experiment="docsense-classifier"):
    """Everything stays in one local folder: runs in folder/mlflow.db, files in folder/artifacts.

    MLflow 3 refuses the old plain-folder backend by default, so we use its SQLite backend.
    View the runs with: mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
    """
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{folder.as_posix()}/mlflow.db")
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(folder / "artifacts").as_uri())
    mlflow.set_experiment(experiment)


def load_checked(path, names):
    """Load a saved model and fail if a weight or a class name was not restored.

    from_pretrained converts the weight names stored on disk to the names used by the model.
    The Trainer's load_best_model_at_end does not (transformers 5.26), so we do not use it.
    """
    model, info = AutoModelForImageClassification.from_pretrained(path, output_loading_info=True)
    if info["missing_keys"] or info["unexpected_keys"]:
        raise RuntimeError(f"{path} was not fully restored.\n"
                           f"Missing keys: {sorted(info['missing_keys'])}\n"
                           f"Unexpected keys: {sorted(info['unexpected_keys'])}")
    if model.config.id2label != dict(enumerate(names)):
        raise RuntimeError(f"{path} has wrong class names: {model.config.id2label}, expected {names}")
    return model


def check_same_accuracy(reloaded, recorded, tolerance=0.001):
    """The reloaded best model must score the same as when it was evaluated during training."""
    if abs(reloaded - recorded) > tolerance:
        raise RuntimeError(f"Reloaded best model has validation accuracy {reloaded:.4f}, but {recorded:.4f} "
                           "was recorded during training: the checkpoint was not restored correctly.")


def push_to_hub(args, model, processor, results, names):
    from huggingface_hub import HfApi, ModelCard

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN environment variable is not set.")
    model.push_to_hub(args.push_to_hub, private=True, token=token)
    processor.push_to_hub(args.push_to_hub, private=True, token=token)
    api = HfApi(token=token)
    for name in ["confusion_matrix.png", "results.json"]:
        api.upload_file(path_or_fileobj=args.out / name, path_in_repo=name, repo_id=args.push_to_hub)
    ModelCard(model_card(results, names)).push_to_hub(args.push_to_hub, token=token)
    print(f"Pushed to https://huggingface.co/{args.push_to_hub} (private)")


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    ds = load_data(args.data)
    names = ds["train"].features["label"].names
    if args.max_train_samples:
        ds["train"] = ds["train"].shuffle(seed=args.seed).select(range(args.max_train_samples))
    if args.max_eval_samples:
        for split in ["validation", "test"]:
            ds[split] = ds[split].shuffle(seed=args.seed).select(range(args.max_eval_samples))

    # Majority-class baseline: always predict the most frequent train class.
    majority = Counter(ds["train"]["label"]).most_common(1)[0][0]
    test_labels = np.array(ds["test"]["label"])
    baseline = float(np.mean(test_labels == majority))
    print(f"Majority-class baseline on test: {baseline:.4f} (always '{names[majority]}')")

    processor = AutoImageProcessor.from_pretrained(args.model)
    train_tf, eval_tf, (h, w) = build_transforms(processor)
    train_ds = with_transform(ds["train"], train_tf)
    val_ds = with_transform(ds["validation"], eval_tf)
    test_ds = with_transform(ds["test"], eval_tf)

    model = AutoModelForImageClassification.from_pretrained(
        args.model,
        id2label=dict(enumerate(names)),  # also sets the number of classes
        label2id={n: i for i, n in enumerate(names)},
        ignore_mismatched_sizes=True,  # the ImageNet head (1000 classes) is replaced
    )

    fp16 = torch.cuda.is_available()
    steps_per_epoch = math.ceil(len(train_ds) / args.batch_size)
    total_steps = args.max_steps if args.max_steps > 0 else math.ceil(steps_per_epoch * args.epochs)
    # With --max-steps (tests), training stops before the end of an epoch: evaluate on steps.
    strategy = {"eval_strategy": "epoch", "save_strategy": "epoch", "logging_strategy": "epoch"}
    if args.max_steps > 0:
        strategy = {"eval_strategy": "steps", "save_strategy": "steps", "logging_strategy": "steps",
                    "eval_steps": args.max_steps, "save_steps": args.max_steps, "logging_steps": 1}
    training_args = TrainingArguments(
        output_dir=str(args.out / "checkpoints"),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        warmup_steps=int(0.1 * total_steps),
        weight_decay=0.01,
        metric_for_best_model="accuracy",  # the best checkpoint is tracked, we reload it ourselves
        greater_is_better=True,
        save_total_limit=2,
        fp16=fp16,
        seed=args.seed,
        dataloader_num_workers=args.num_workers,
        remove_unused_columns=False,  # keep the "image" column for our transform
        report_to=["mlflow"],
        **strategy,
    )

    setup_mlflow(args.mlruns)
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    with mlflow.start_run(run_name=args.model.split("/")[-1]):
        trainer = Trainer(model=model, args=training_args, train_dataset=train_ds, eval_dataset=val_ds,
                          data_collator=collate, compute_metrics=compute_metrics)
        start = time.time()
        trainer.train()
        train_time = time.time() - start

        # Reload the best checkpoint in a new Trainer, used for evaluation only.
        best_model = load_checked(trainer.state.best_model_checkpoint, names)
        eval_args = TrainingArguments(
            output_dir=training_args.output_dir,
            per_device_eval_batch_size=args.batch_size,
            fp16=fp16,
            dataloader_num_workers=args.num_workers,
            remove_unused_columns=False,
            report_to="none",  # the final metrics are logged to MLflow below
        )
        evaluator = Trainer(model=best_model, args=eval_args, data_collator=collate,
                            compute_metrics=compute_metrics)
        val = evaluator.evaluate(val_ds)
        check_same_accuracy(val["eval_accuracy"], trainer.state.best_metric)

        # Save the best model with an image processor that matches our evaluation preprocessing:
        # plain resize to (h, w) + the base model's normalization (no center crop).
        best_dir = args.out / "best_model"
        evaluator.save_model(str(best_dir))
        saved_processor = ViTImageProcessor(size={"height": h, "width": w},
                                            image_mean=processor.image_mean, image_std=processor.image_std)
        saved_processor.save_pretrained(str(best_dir))
        load_checked(best_dir, names)

        # Test: used once, at the very end, on the best checkpoint.
        pred = evaluator.predict(test_ds)
        y_true, y_pred = pred.label_ids, np.argmax(pred.predictions, axis=-1)
        labels = list(range(len(names)))
        report = classification_report(y_true, y_pred, labels=labels, target_names=names,
                                       output_dict=True, zero_division=0)
        print(classification_report(y_true, y_pred, labels=labels, target_names=names, zero_division=0))
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        save_confusion_matrix(cm, names, args.out / "confusion_matrix.png",
                              f"{args.model} - test (n={len(y_true)})")

        results = {
            "model": args.model,
            "data": args.data,
            "hyperparameters": {
                "epochs": args.epochs, "learning_rate": args.lr, "batch_size": args.batch_size,
                "seed": args.seed, "fp16": fp16, "warmup_steps": training_args.warmup_steps,
                "weight_decay": 0.01, "image_size": [h, w], "max_steps": args.max_steps,
                "max_train_samples": args.max_train_samples, "max_eval_samples": args.max_eval_samples,
            },
            "num_samples": {"train": len(train_ds), "validation": len(val_ds), "test": len(test_ds)},
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "validation_history": [
                {"epoch": e["epoch"], "accuracy": e["eval_accuracy"], "f1_macro": e["eval_f1_macro"]}
                for e in trainer.state.log_history if "eval_accuracy" in e
            ],
            "validation": {"num_samples": len(val_ds), "accuracy": val["eval_accuracy"],
                           "f1_macro": val["eval_f1_macro"]},
            "test": {"num_samples": len(test_ds), "accuracy": accuracy_score(y_true, y_pred),
                     "f1_macro": f1_score(y_true, y_pred, average="macro"),
                     "per_class": {n: report[n] for n in names},
                     "confusion_matrix": cm.tolist()},
            "baseline_majority_test_accuracy": baseline,
            "train_time_seconds": round(train_time, 1),
            "device": device,
        }
        (args.out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

        mlflow.log_metrics({
            "train_time_seconds": train_time,
            "final_val_accuracy": results["validation"]["accuracy"],
            "test_accuracy": results["test"]["accuracy"],
            "test_f1_macro": results["test"]["f1_macro"],
            "baseline_majority_test_accuracy": baseline,
        })
        mlflow.log_artifact(str(args.out / "confusion_matrix.png"))
        mlflow.log_artifact(str(args.out / "results.json"))

    print(f"Validation accuracy: {results['validation']['accuracy']:.4f} | "
          f"test accuracy: {results['test']['accuracy']:.4f} | "
          f"test F1 macro: {results['test']['f1_macro']:.4f} | baseline: {baseline:.4f} | "
          f"train time: {train_time / 60:.1f} min on {device}")

    if args.push_to_hub:
        push_to_hub(args, best_model, saved_processor, results, names)


if __name__ == "__main__":
    main()
