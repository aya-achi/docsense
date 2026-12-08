"""Baseline script with a tiny random model built here, or a fake generator (nothing is downloaded)."""

import json
from argparse import Namespace

import pytest
import run_llm_baseline
from run_llm_baseline import is_repeated, load_generator, main

TEXT = "{shop}\n12 MAIN ROAD\nDATE 25/12/2018\nTOTAL 33.90"


def make_row(i):
    shop = f"SHOP NUMBER {i}"
    return {"key": f"r{i}", "ocr_text": TEXT.format(shop=shop), "company": shop, "date": "25/12/2018",
            "address": "12 MAIN ROAD", "total": "33.90"}


def generator_args(path, precision="fp32"):
    return Namespace(model=str(path), revision="main", precision=precision, max_new_tokens=5)


def test_generation_is_deterministic(tiny_model):
    generator = load_generator(generator_args(tiny_model))
    batch = [[{"role": "user", "content": "TOTAL DATE"}], [{"role": "user", "content": "DATE"}]]
    answers = generator(batch)
    assert len(answers) == 2
    assert all(generator(batch) == answers for _ in range(5))


def test_nan_logits_stop_the_run(tiny_model):
    generator = load_generator(generator_args(tiny_model, "fp16"))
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
    monkeypatch.setattr(run_llm_baseline, "load_generator", FakeGenerator)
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
