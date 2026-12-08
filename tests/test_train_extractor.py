"""Fine-tuning: examples, masking, training with plain LoRA on a tiny random model (no GPU, no download)."""

import json
from itertools import product

import compare_extractors
import pytest
import torch
import train_extractor
from safetensors.torch import load_file, save_file

from docsense.extract.evaluate import parse_answer
from docsense.extract.matching import FIELDS
from docsense.extract.prompt import build_messages, chat_prompt
from docsense.extract.shops import is_seen
from docsense.extract.training import IGNORE, build_example, collate, target_fields


def make_row(i=1, **changes):
    row = {"key": f"r{i}", "company": f"SHOP {i}", "date": "25/12/2018", "address": "12 MAIN ROAD",
           "total": "33.90", "ocr_text": f"SHOP {i}\n12 MAIN ROAD\nDATE 25-12-18\nTOTAL RM 33.90"}
    return {**row, **changes}


class CharTokenizer:
    """One token per character: every token can be read back."""

    eos_token_id = 0

    def __call__(self, text, add_special_tokens):
        assert not add_special_tokens
        return {"input_ids": [ord(c) for c in text]}

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert add_generation_prompt and not tokenize and not enable_thinking
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant><think></think>"


def test_target_keeps_readable_values():
    assert target_fields(make_row(total="RM33.90")) == {
        "company": "SHOP 1", "date": "25/12/2018", "address": "12 MAIN ROAD", "total": "33.90"}


def test_target_is_null_only_for_unreadable_date_and_total():
    target = target_fields(make_row(ocr_text="SHQP\nDATE 2S/l2\nTOTAL 38.90"))
    assert target == {"company": "SHOP 1", "date": "", "address": "12 MAIN ROAD", "total": ""}


def test_example_masks_the_prompt():
    row = make_row(date="", total="$33.90")
    example = build_example(CharTokenizer(), row)
    prompt = chat_prompt(CharTokenizer(), build_messages(row["ocr_text"]))
    n = len(prompt)
    assert "".join(map(chr, example["input_ids"][:n])) == prompt
    assert example["labels"][:n] == [IGNORE] * n
    assert example["labels"][n:] == example["input_ids"][n:]
    assert example["labels"][-1] == CharTokenizer.eos_token_id
    answer = "".join(map(chr, example["labels"][n:-1]))
    assert answer == '{"company": "SHOP 1", "date": null, "address": "12 MAIN ROAD", "total": "33.90"}'
    assert parse_answer(answer)["total"] == "33.90"


@pytest.mark.parametrize("annotated", list(product([True, False], repeat=4)))
@pytest.mark.parametrize("readable", [True, False])
def test_target_json_always_has_the_4_keys(annotated, readable):
    row = make_row()
    row.update({f: "" for f, keep in zip(FIELDS, annotated, strict=True) if not keep})
    if not readable:
        row["ocr_text"] = "nothing"
    labels = build_example(CharTokenizer(), row)["labels"]
    answer = "".join(chr(t) for t in labels if t != IGNORE and t != CharTokenizer.eos_token_id)
    assert list(json.loads(answer)) == FIELDS
    if not (annotated[3] and readable):
        assert answer.endswith('"total": null}')  # written in full, not left out


def test_collate_pads_on_the_right():
    batch = collate([{"input_ids": [5, 6, 7], "labels": [IGNORE, 6, 7]}, {"input_ids": [8], "labels": [8]}], 1)
    assert batch["input_ids"].tolist() == [[5, 6, 7], [8, 1, 1]]
    assert batch["labels"].tolist() == [[IGNORE, 6, 7], [8, IGNORE, IGNORE]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]


@pytest.fixture
def run(tiny_model, tmp_path, monkeypatch):
    data = {"train": range(6), "validation": range(6, 9), "test": range(10, 14)}
    monkeypatch.setattr(train_extractor, "load_split", lambda repo, split: [make_row(i) for i in data[split]])
    common = ["--no-4bit", "--model", str(tiny_model), "--revision", "main", "--max-new-tokens", "5",
              "--epochs", "2", "--accumulation", "2", "--out", str(tmp_path / "out"), "--mlruns", str(tmp_path / "ml")]
    return lambda command, *options: train_extractor.main([command, *common, *options])


def test_train_then_test_once(run, tmp_path):
    final = tmp_path / "out/final"
    with pytest.raises(SystemExit, match="train command first"):
        run("test")

    run("train", "--limit", "2", "--gradient-checkpointing")
    with pytest.raises(SystemExit, match="quick check"):
        run("test")
    with pytest.raises(SystemExit, match="must not be pushed"):
        run("train", "--limit", "2", "--push-to-hub", "someone/repo")

    run("train")
    metrics = json.loads((final / "metrics.json").read_text(encoding="utf-8"))
    assert [h["epoch"] for h in metrics["history"]] == [1, 2]
    assert metrics["best_epoch"] == 1  # the random model scores 0 everywhere: first epoch on a tie
    assert metrics["train_receipts"] == 6
    assert metrics["base_4bit_validation"]["receipts"] == metrics["validation"]["receipts"] == 3
    assert "has not been evaluated" in (final / "README.md").read_text(encoding="utf-8")
    weights = load_file(final / "adapter_model.safetensors")
    # 7 layers (4 attention, 3 MLP) with 2 matrices each. B starts at 0: not 0 any more means it was trained.
    assert len(weights) == 14
    assert all(w.abs().sum() > 0 for name, w in weights.items() if "lora_B" in name)
    config = json.loads((final / "adapter_config.json").read_text(encoding="utf-8"))
    assert (config["r"], config["lora_alpha"], config["revision"]) == (16, 32, "main")

    run("test")
    metrics = json.loads((final / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["test"]["receipts"] == 4
    assert len((final / "test_predictions.jsonl").read_text(encoding="utf-8").splitlines()) == 4
    assert "evaluated once" in (final / "README.md").read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="only once"):
        run("test")
    with pytest.raises(SystemExit, match="second test"):
        run("train")


def test_incomplete_adapter_is_refused(run, tmp_path, tiny_model):
    run("train", "--limit", "2")
    final = tmp_path / "out/final"
    args = train_extractor.parse_args(["test", "--no-4bit", "--model", str(tiny_model), "--revision", "main"])
    train_extractor.load_adapter(args, final)
    weights = load_file(final / "adapter_model.safetensors")
    weights.pop(next(iter(weights)))
    save_file({k: v.contiguous() for k, v in weights.items()}, final / "adapter_model.safetensors")
    with pytest.raises(RuntimeError, match="not fully restored"):
        train_extractor.load_adapter(args, final)


def test_only_the_adapter_is_trainable(tiny_model):
    args = train_extractor.parse_args(["train", "--no-4bit", "--model", str(tiny_model), "--revision", "main"])
    model = train_extractor.load_base(args)
    assert not any(p.requires_grad for p in model.parameters())
    assert all(p.dtype == torch.float32 for p in model.parameters())


def test_different_scores_after_reload_are_refused():
    train_extractor.check_same_metrics({"mean_accuracy": 0.5}, {"mean_accuracy": 0.5, "eval_loss": 1})
    with pytest.raises(RuntimeError, match="does not score"):
        train_extractor.check_same_metrics({"mean_accuracy": 0.4}, {"mean_accuracy": 0.5})


def test_seen_shops():
    known = [make_row(company="MR. D.I.Y. (M) SDN BHD"), make_row(company="")]
    rows = [make_row(company=c) for c in ["Mr DIY (M) Sdn. Bhd.", "MR. D.I.Y. SDN BHD", ""]]
    assert is_seen(rows, known) == [True, False, False]


def test_compare_on_test(tmp_path, monkeypatch):
    # Shops 1 and 2 are known (train and validation), shop 3 is new.
    data = {"train": [make_row(1)], "validation": [make_row(2)],
            "test": [make_row(11, company="SHOP 1"), make_row(12, company="SHOP 2"), make_row(13, company="SHOP 3")]}
    monkeypatch.setattr(compare_extractors, "load_split", lambda repo, split: data[split])

    def write(name, predictions):
        lines = [json.dumps({"key": r["key"], "predicted": p}) for r, p in zip(data["test"], predictions, strict=True)]
        (tmp_path / name).write_text("\n".join(reversed(lines)), encoding="utf-8")  # the order must not matter
        return f"{name}={tmp_path / name}"

    good = {"company": "SHOP 1", "date": "25/12/2018", "address": "12 MAIN ROAD", "total": "33.90"}
    model = write("llm", [good, {**good, "company": "SHOP 2", "total": ""}, {**good, "total": "99.99"}])
    lines = (tmp_path / "llm").read_text(encoding="utf-8")
    assert lines.count('"total": ""') == 1
    (tmp_path / "llm").write_text(lines.replace(', "total": ""', ""), encoding="utf-8")  # absent key = null
    regex = write("regex", [{"date": "25/12/2018", "total": "33.90"}] * 3)
    compare_extractors.main(["--split", "test", "--out", str(tmp_path / "cmp"), "--predictions", model, regex])

    report = json.loads((tmp_path / "cmp/test.json").read_text(encoding="utf-8"))
    total = report["results"]["llm"]["fields"]["total"]
    assert (total["accuracy"], total["null_rate"]) == (0.3333, 0.3333)
    assert (total["accuracy_when_answered"], total["absent_from_ocr"]) == (0.5, 0.5)
    assert report["results"]["llm"]["missing_keys"] == 1
    assert set(report["results"]["regex"]["fields"]) == {"date", "total"}
    seen, new = report["shops"]["seen"], report["shops"]["new"]
    assert (seen["receipts"], new["receipts"]) == (2, 1)
    assert seen["results"]["llm"]["fields"]["company"]["accuracy"] == 1
    assert new["results"]["llm"]["fields"]["company"]["accuracy"] == 0
    assert "regex" not in seen["results"]

    data["test"].append(make_row(14))
    with pytest.raises(SystemExit, match="same receipts"):
        compare_extractors.main(["--split", "test", "--out", str(tmp_path / "cmp"), "--predictions", model])
