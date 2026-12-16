"""Deployment preparation: same prompt for transformers and llama.cpp, routing rule (no model, no download)."""

import json
import sys
import types

import deploy_prep
import pytest
import route_documents
import run_llm_baseline

from docsense.classify.routing import choose_accepted, errors, route
from docsense.extract import llamacpp
from docsense.extract.prompt import build_messages, chat_prompt

ROW = {"key": "r1", "company": "SHOP", "date": "25/12/2018", "address": "12 MAIN ROAD", "total": "33.90",
       "ocr_text": "SHOP\n12 MAIN ROAD\nDATE 25/12/2018\nTOTAL 33.90"}


class FakeTokenizer:
    """Chat template as in Qwen3 with thinking turned off; one token per character."""

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and not enable_thinking
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return text + "<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __call__(self, text, add_special_tokens):
        assert not add_special_tokens
        return {"input_ids": [ord(c) for c in text]}


class FakeLlama:
    """Records what it receives. Answers with the expected JSON of the receipt."""

    def __init__(self, model_path=None, **kwargs):
        self.kwargs, self.prompts, self.calls = kwargs, [], []

    def tokenize(self, text, add_bos, special):
        assert not add_bos and special
        return [ord(c) for c in text.decode("utf-8")]

    def create_completion(self, prompt, **kwargs):
        self.prompts.append(prompt)
        self.calls.append(kwargs)
        answer = {"company": "SHOP", "date": "25/12/2018", "address": "12 MAIN ROAD", "total": "33.90"}
        return {"choices": [{"text": json.dumps(answer), "finish_reason": "stop"}]}


def test_same_prompt_function_for_both_libraries():
    assert run_llm_baseline.chat_prompt is llamacpp.chat_prompt is chat_prompt


def test_llamacpp_gets_the_training_prompt_as_raw_text():
    llm = FakeLlama()
    answer, truncated, _ = llamacpp.LlamaCppGenerator(llm, FakeTokenizer())(ROW["ocr_text"])
    assert llm.prompts == [chat_prompt(FakeTokenizer(), build_messages(ROW["ocr_text"]))]
    assert llm.prompts[0].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert llm.calls[0] == {"max_tokens": 256, "seed": 42, **llamacpp.GREEDY}
    assert llm.calls[0]["temperature"] == 0 and llm.calls[0]["top_k"] == 1 and llm.calls[0]["repeat_penalty"] == 1
    assert json.loads(answer)["total"] == "33.90" and not truncated


def test_cut_answer_is_marked():
    llm = FakeLlama()
    llm.create_completion = lambda prompt, **kw: {"choices": [{"text": "{", "finish_reason": "length"}]}
    assert llamacpp.LlamaCppGenerator(llm, FakeTokenizer())(ROW["ocr_text"])[1]


def test_different_prompt_tokens_stop_the_run():
    assert llamacpp.check_prompts(FakeTokenizer(), FakeLlama(), [ROW]) == 1
    llm = FakeLlama()
    llm.tokenize = lambda text, add_bos, special: [1] + [ord(c) for c in text.decode("utf-8")]  # a BOS added
    with pytest.raises(RuntimeError, match="different prompt tokens from position 0"):
        llamacpp.check_prompts(FakeTokenizer(), llm, [ROW])


# --- routing

def test_route():
    assert route("invoice", {"invoice", "form"}) == "extract"
    assert route("letter", {"invoice", "form"}) == "review"


def test_errors_do_not_count_real_invoices():
    rvl = [("letter", "invoice"), ("form", "form"), ("invoice", "invoice"), ("invoice", "letter")]
    e = errors(["invoice", "form", "letter"], rvl, {"invoice"})
    assert (e["receipts_flagged"], e["receipts_flagged_rate"]) == (2, 2 / 3)
    assert (e["other_documents"], e["other_documents_extracted"]) == (2, 1)  # the letter read as an invoice
    assert (e["invoices"], e["invoices_extracted"]) == (2, 1)


def test_choose_accepted():
    receipts = ["invoice"] * 6 + ["form"] * 3 + ["letter"]
    rvl = [("form", "form")] * 10 + [("letter", "letter")] * 10 + [("invoice", "invoice")] * 10
    # invoice: no other document gets in. form: 30% of receipts kept, 50% of other documents let in: not worth it.
    assert choose_accepted(receipts, rvl) == ["invoice"]
    assert choose_accepted(receipts, [("letter", "letter")] * 10) == ["form", "invoice"]  # no cost: all receipt classes
    assert choose_accepted(["invoice"], [("invoice", "invoice")] * 3 + [("form", "form")]) == ["invoice"]


def test_routing_rule_on_test_once(tmp_path):
    out = ["--out", str(tmp_path)]

    def write(split, lines):
        (tmp_path / f"{split}_predictions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), "utf-8")

    doc = lambda source, true, predicted: {"source": source, "key": "k", "true": true, "predicted": predicted,
                                           "confidence": 0.9}
    write("validation", [doc("sroie", "receipt", "invoice"), doc("rvlcdip", "letter", "letter")])
    with pytest.raises(SystemExit, match="choose first"):
        route_documents.main(["apply", *out])
    with pytest.raises(SystemExit, match="validation first"):
        route_documents.main(["predict", "--split", "test", *out])
    route_documents.main(["choose", *out])
    rule = json.loads((tmp_path / "rule.json").read_text(encoding="utf-8"))
    assert rule["accepted"] == ["invoice"]
    assert rule["receipt_classes"] == [{"class": "invoice", "receipts": 1, "share": 1, "mean_confidence": 0.9}]
    write("test", [doc("sroie", "receipt", "form"), doc("rvlcdip", "letter", "invoice")])
    route_documents.main(["apply", *out])
    test = json.loads((tmp_path / "test_result.json").read_text(encoding="utf-8"))["test"]
    assert (test["receipts_flagged"], test["other_documents_extracted"]) == (1, 1)
    with pytest.raises(SystemExit, match="only once"):
        route_documents.main(["apply", *out])


# --- GGUF evaluation with a fake llama-cpp-python

@pytest.fixture
def fake_llama(monkeypatch):
    monkeypatch.setitem(sys.modules, "llama_cpp", types.SimpleNamespace(Llama=FakeLlama))
    monkeypatch.setattr(deploy_prep, "load_tokenizer", FakeTokenizer)
    rows = [{**ROW, "key": f"r{i}"} for i in range(3)]
    monkeypatch.setattr(deploy_prep, "load_split_cached", lambda repo, split: rows)


def run(tmp_path, *options):
    deploy_prep.main([*options, "--out", str(tmp_path)])


def test_evaluate_choose_and_test_once(tmp_path, fake_llama):
    for name, size in [("q8_0", 200), ("q4_k_m", 100)]:
        (tmp_path / "gguf").mkdir(exist_ok=True)
        (tmp_path / "gguf" / f"model-{name}.gguf").write_bytes(b"0" * size)
    with pytest.raises(SystemExit, match="choose first"):
        run(tmp_path, "evaluate", "--name", "q8_0", "--split", "test")
    run(tmp_path, "evaluate", "--name", "q8_0", "--limit", "2")
    with pytest.raises(SystemExit, match="one full validation run"):
        run(tmp_path, "choose")
    run(tmp_path, "evaluate", "--name", "q8_0")
    assert len((tmp_path / "q8_0/validation_cpu.jsonl").read_text("utf-8").splitlines()) == 3
    run(tmp_path, "evaluate", "--name", "q8_0")  # a finished run is not generated again
    assert len((tmp_path / "q8_0/validation_cpu.jsonl").read_text("utf-8").splitlines()) == 3
    metrics = json.loads((tmp_path / "q8_0/validation_cpu_metrics.json").read_text("utf-8"))
    assert metrics["mean_accuracy"] == 1 and metrics["pydantic"]["needs_review"] == 0
    run(tmp_path, "evaluate", "--name", "q4_k_m")
    run(tmp_path, "choose")
    assert json.loads((tmp_path / "choice.json").read_text("utf-8"))["chosen"] == "q4_k_m"  # tie: smaller file
    with pytest.raises(SystemExit, match="Only the chosen level"):
        run(tmp_path, "evaluate", "--name", "q8_0", "--split", "test")
    with pytest.raises(SystemExit, match="not allowed on test"):
        run(tmp_path, "evaluate", "--name", "q4_k_m", "--split", "test", "--limit", "2")
    run(tmp_path, "evaluate", "--name", "q4_k_m", "--split", "test")
    with pytest.raises(SystemExit, match="only once"):
        run(tmp_path, "evaluate", "--name", "q4_k_m", "--split", "test")

    choice = json.loads((tmp_path / "choice.json").read_text("utf-8"))
    test = json.loads((tmp_path / "q4_k_m/test_cpu_metrics.json").read_text("utf-8"))
    card = deploy_prep.model_card(choice, metrics, test, {"seconds_per_receipt": 1.5, "receipts": 3, "where": "CPU"})
    assert "Q4_K_M" in card and "| test (evaluated once) | 3 | 100.0%" in card and "1.5 s per receipt" in card


def test_cpu_and_gpu_answers_compared(tmp_path, fake_llama):
    (tmp_path / "gguf").mkdir()
    (tmp_path / "gguf" / "model-q8_0.gguf").write_bytes(b"0")
    run(tmp_path, "evaluate", "--name", "q8_0", "--limit", "2", "--device", "cpu")
    run(tmp_path, "evaluate", "--name", "q8_0", "--limit", "2", "--device", "gpu")
    path = tmp_path / "q8_0/validation_gpu_first2.jsonl"
    lines = path.read_text("utf-8").splitlines()
    path.write_text(lines[0] + "\n" + lines[1].replace("SHOP", "SH0P") + "\n", encoding="utf-8")
    run(tmp_path, "devices", "--name", "q8_0", "--limit", "2")
    result = json.loads((tmp_path / "q8_0/devices.json").read_text("utf-8"))
    assert result["receipts"] == 2 and [d["key"] for d in result["different"]] == ["r1"]
