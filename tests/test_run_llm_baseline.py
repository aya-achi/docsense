"""Baseline script with a tiny random model built here, or a fake generator (nothing is downloaded)."""

import json
from argparse import Namespace

import pytest
import run_llm_baseline
import torch
from run_llm_baseline import Generator, is_repeated, main
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

TEXT = "{shop}\n12 MAIN ROAD\nDATE 25/12/2018\nTOTAL 33.90"


def make_row(i):
    shop = f"SHOP NUMBER {i}"
    return {"key": f"r{i}", "ocr_text": TEXT.format(shop=shop), "company": shop, "date": "25/12/2018",
            "address": "12 MAIN ROAD", "total": "33.90"}


@pytest.fixture
def tiny_model(tmp_path):
    """Same architecture as Qwen3-1.7B, very small, with random weights."""
    words = ["<unk>", "<pad>", "<eos>", "<think>", "</think>", "user", "system", "assistant", "TOTAL", "DATE"]
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>")
    fast.chat_template = ("{% for m in messages %}{{ m.role }} {{ m.content }} {% endfor %}assistant "
                          "{% if not enable_thinking %}<think> </think> {% endif %}")
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(words), hidden_size=16, intermediate_size=32,
                                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                         head_dim=8, pad_token_id=1, eos_token_id=2, bos_token_id=None))
    # Qwen3 asks for sampling by default: the script must turn it off.
    model.generation_config.update(do_sample=True, temperature=0.6, top_p=0.95, top_k=20)
    fast.save_pretrained(tmp_path)
    model.save_pretrained(tmp_path)
    return tmp_path


def generator_args(path):
    return Namespace(model=str(path), revision="main", precision="fp32", max_new_tokens=5)


def test_generation_is_deterministic(tiny_model):
    generator = Generator(generator_args(tiny_model))
    batch = [[{"role": "user", "content": "TOTAL DATE"}], [{"role": "user", "content": "DATE"}]]
    answers = generator(batch)
    assert len(answers) == 2
    assert all(generator(batch) == answers for _ in range(5))


def test_nan_logits_stop_the_run(tiny_model):
    generator = Generator(generator_args(tiny_model))
    generator.model.lm_head.weight.data.fill_(float("nan"))
    with pytest.raises(RuntimeError, match="--precision fp32"):
        generator([[{"role": "user", "content": "TOTAL"}]])


def test_is_repeated():
    assert is_repeated("!" * 50)
    assert is_repeated("total total total " * 10)
    assert not is_repeated(json.dumps(make_row(1), indent=4))


class FakeGenerator:
    """Answers correctly, except that zero-shot always forgets the total."""

    calls = 0

    def __init__(self, args):
        pass

    def __call__(self, batch):
        FakeGenerator.calls += len(batch)
        answers = []
        for messages in batch:
            shop = messages[-1]["content"].splitlines()[1]
            few_shot = len(messages) > 2
            answer = {"company": shop, "date": "2018-12-25", "address": "12 Main Road",
                      "total": "33.9" if few_shot else None}
            answers.append((f"<think>\n\n</think>\n\n{json.dumps(answer)}", False))
        return answers


def test_protocol(tmp_path, monkeypatch):
    data = {"train": range(10), "validation": range(10, 15), "test": range(20, 24)}
    monkeypatch.setattr(run_llm_baseline, "load_split", lambda repo, split: [make_row(i) for i in data[split]])
    monkeypatch.setattr(run_llm_baseline, "Generator", FakeGenerator)
    common = ["--out", str(tmp_path / "out"), "--mlruns", str(tmp_path / "mlruns"), "--batch-size", "2"]

    with pytest.raises(SystemExit, match="validation first"):
        main(["--split", "test", *common])

    main(["--split", "validation", "--limit", "3", *common])
    with pytest.raises(SystemExit, match="full validation run"):
        main(["--split", "test", *common])

    main(["--split", "validation", *common])
    report = json.loads((tmp_path / "out/validation/metrics.json").read_text(encoding="utf-8"))
    assert report["best_variant"] == "few_shot"
    assert report["settings"]["precision"] == "fp16"
    assert report["results"]["zero_shot"]["fields"]["total"]["accuracy"] == 0
    assert report["results"]["regex"]["fields"]["total"]["accuracy"] == 1
    assert report["results"]["few_shot"]["checks"] == {"empty": 0, "repeated": 0, "truncated": 0}

    with pytest.raises(SystemExit, match="precision"):
        main(["--split", "test", "--precision", "fp32", *common])

    FakeGenerator.calls = 0
    main(["--split", "test", *common])
    assert FakeGenerator.calls == 4  # only the chosen variant
    test = json.loads((tmp_path / "out/test/metrics.json").read_text(encoding="utf-8"))
    assert set(test["results"]) == {"few_shot", "regex"}
    assert test["results"]["few_shot"]["all_fields_correct"] == 1
    assert not (tmp_path / "out/test/errors.txt").exists()
    assert len((tmp_path / "out/test/few_shot_predictions.jsonl").read_text(encoding="utf-8").splitlines()) == 4

    with pytest.raises(SystemExit, match="only once"):
        main(["--split", "test", *common])


def test_error_report():
    rows = [make_row(1), make_row(2)]
    predictions = [None, {"company": "SHOP NUMBER 2", "date": "25/12/2018", "address": "12 MAIN ROAD", "total": "3"}]
    report = run_llm_baseline.error_report(rows, predictions)
    assert "--- total: 2 errors" in report
    assert "--- company: 1 errors" in report
    assert "(invalid JSON)" in report
    assert ">>33.90<<" in report
