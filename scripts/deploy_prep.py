"""Prepare the extractor for a CPU service: merge the LoRA adapter, convert it to GGUF, evaluate it.

Commands:
    merge     base model (fp16) + adapter -> one model; evaluated on validation with transformers (GPU)
    quantize  F16 GGUF -> Q8_0 and Q4_K_M GGUF, with the quantizer of llama-cpp-python
    evaluate  one GGUF on a split with llama-cpp-python (CPU or GPU); the predictions are saved one by one, so a
              stopped run continues where it stopped
    choose    quantization level chosen on validation
    devices   compare the CPU and GPU answers of the same receipts
    push      publish the chosen GGUF to a PRIVATE repo, with a model card written from the results

Example:
    python scripts/deploy_prep.py merge
    python scripts/deploy_prep.py evaluate --name q8_0 --split validation --device cpu
"""

import argparse
import json
import os
from pathlib import Path

from measure_validation import measure
from run_llm_baseline import MODEL, REVISION

from docsense.extract.data import load_split_cached
from docsense.extract.evaluate import evaluate, parse_answer
from docsense.extract.matching import FIELDS

ADAPTER = "aya-achi/docsense-extractor-qwen3-lora"
LEVELS = {"q8_0": 7, "q4_k_m": 15}  # llama.cpp file types (LLAMA_FTYPE_MOSTLY_Q8_0, LLAMA_FTYPE_MOSTLY_Q4_K_M)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["merge", "quantize", "evaluate", "choose", "devices", "push"])
    p.add_argument("--name", help="quantization level, for evaluate and devices", choices=sorted(LEVELS))
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    p.add_argument("--limit", type=int, default=None, help="first N receipts only (speed or device checks)")
    p.add_argument("--data", default="aya-achi/sroie-ocr")
    p.add_argument("--out", type=Path, default=Path("outputs/deploy"))
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--n-ctx", type=int, default=2048, help="longest training example: 1,253 tokens, + 256 to answer")
    p.add_argument("--repo", default="aya-achi/docsense-extractor-qwen3-gguf")
    return p.parse_args(argv)


def run_name(args):
    suffix = f"_first{args.limit}" if args.limit else ""
    return f"{args.split}_{args.device}{suffix}"


def load_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION)


def scores(rows, lines):
    """Accuracy (evaluate.py) and effect of the Pydantic validation, from saved answers."""
    predictions = [parse_answer(line["output"]) for line in lines]
    seconds = [line["seconds"] for line in lines]
    pydantic, _ = measure(rows, predictions)
    return {**evaluate(rows, predictions), "seconds_per_receipt": sum(seconds) / len(seconds),
            "truncated": sum(line["truncated"] for line in lines), "pydantic": pydantic}


def merge(args):
    """Merge in fp16. The adapter was trained on the 4-bit base: the merged model is close, not identical."""
    import torch
    from huggingface_hub import HfApi
    from peft import PeftModel
    from run_llm_baseline import Generator, run_llm
    from transformers import AutoModelForCausalLM

    token = os.environ.get("HF_TOKEN")
    adapter_commit = HfApi(token=token).model_info(ADAPTER).sha
    base = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float16)
    model = PeftModel.from_pretrained(base, ADAPTER, revision=adapter_commit, token=token).merge_and_unload()
    folder = args.out / "merged"
    model.save_pretrained(folder)
    tokenizer = load_tokenizer()
    tokenizer.save_pretrained(folder)

    rows = load_split_cached(args.data, "validation")
    tokenizer.padding_side = "left"
    generator = Generator(model.to("cuda"), tokenizer, args.max_new_tokens, "fp16")
    outputs, checks, seconds = run_llm(generator, rows, [], 8)
    lines = [{"key": r["key"], "output": o, "truncated": None, "seconds": seconds}
             for r, o in zip(rows, outputs, strict=True)]
    save_lines(args.out / "merged_fp16" / "validation.jsonl", lines)
    # run_llm counts the cut answers for the whole batch, not per receipt.
    result = {**scores(rows, [{**line, "truncated": False} for line in lines]), "truncated": checks["truncated"],
              "checks": checks, "adapter_commit": adapter_commit}
    write_json(args.out / "merged_fp16" / "validation_metrics.json", result)
    print(f"Merged fp16 on validation: mean accuracy {result['mean_accuracy']:.4f}")


def quantize(args):
    import ctypes

    import llama_cpp

    source = args.out / "gguf" / "model-f16.gguf"
    if not source.exists():
        raise SystemExit(f"Convert the merged model first: {source}")
    for name, file_type in LEVELS.items():
        params = llama_cpp.llama_model_quantize_default_params()
        params.ftype = file_type
        target = args.out / "gguf" / f"model-{name}.gguf"
        if llama_cpp.llama_model_quantize(str(source).encode(), str(target).encode(), ctypes.byref(params)) != 0:
            raise RuntimeError(f"Quantization to {name} failed")
        print(f"{target}: {target.stat().st_size / 1e9:.2f} GB")


def save_lines(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines), encoding="utf-8")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_test_allowed(args):
    if args.split != "test":
        return
    if args.limit:
        raise SystemExit("--limit is not allowed on test: it is evaluated once, entirely.")
    choice = args.out / "choice.json"
    if not choice.exists():
        raise SystemExit("Run choose first: the quantization level is chosen on validation.")
    if read_json(choice)["chosen"] != args.name:
        raise SystemExit(f"Only the chosen level ({read_json(choice)['chosen']}) is evaluated on test.")
    done = [p.name for p in (args.out / args.name).glob("test_*_metrics.json")]
    if done:
        raise SystemExit(f"Test was already evaluated ({done}): it must be used only once.")


def evaluate_gguf(args):
    from llama_cpp import Llama

    from docsense.extract.llamacpp import LlamaCppGenerator, check_prompts

    check_test_allowed(args)
    gguf = args.out / "gguf" / f"model-{args.name}.gguf"
    rows = load_split_cached(args.data, args.split)[:args.limit]
    tokenizer = load_tokenizer()
    # By default llama-cpp-python uses half of the CPU cores: only 1 of the 2 cores of Colab.
    threads = os.cpu_count()
    llm = Llama(model_path=str(gguf), n_ctx=args.n_ctx, n_gpu_layers=-1 if args.device == "gpu" else 0, seed=42,
                n_threads=threads, verbose=False)
    print(f"Same prompt tokens for transformers and llama.cpp: {check_prompts(tokenizer, llm, rows)} receipts")

    path = args.out / args.name / f"{run_name(args)}.jsonl"
    done = {}
    if path.exists():  # continue a stopped run
        done = {line["key"]: line for line in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
    generate = LlamaCppGenerator(llm, tokenizer, args.max_new_tokens)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for i, row in enumerate(rows):
            if row["key"] in done:
                continue
            output, truncated, seconds = generate(row["ocr_text"])
            line = {"key": row["key"], "output": output, "truncated": truncated, "seconds": seconds}
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
            f.flush()
            done[row["key"]] = line
            print(f"  {i + 1}/{len(rows)} {seconds:.1f} s", flush=True)
    result = {**scores(rows, [done[r["key"]] for r in rows]), "gguf": gguf.name,
              "gguf_bytes": gguf.stat().st_size, "device": args.device, "threads": threads, "split": args.split, "limit": args.limit}
    write_json(args.out / args.name / f"{run_name(args)}_metrics.json", result)
    print(f"{args.name} {run_name(args)}: mean accuracy {result['mean_accuracy']:.4f}, "
          f"{result['seconds_per_receipt']:.1f} s per receipt")


def choose(args):
    """Best mean accuracy on validation; on a tie, the smaller file. Every level must use the same device."""
    found = {}
    for name in LEVELS:
        runs = sorted((args.out / name).glob("validation_*_metrics.json"))
        runs = [r for r in runs if "first" not in r.name]
        if len(runs) != 1:
            raise SystemExit(f"{name}: one full validation run expected, found {[r.name for r in runs]}")
        found[name] = read_json(runs[0])
    if len({m["device"] for m in found.values()}) != 1:
        raise SystemExit("The levels were evaluated on different devices: they cannot be compared.")
    chosen = max(found, key=lambda n: (found[n]["mean_accuracy"], -found[n]["gguf_bytes"]))
    write_json(args.out / "choice.json", {"chosen": chosen, "validation": {
        n: {"mean_accuracy": m["mean_accuracy"], "gguf_bytes": m["gguf_bytes"], "device": m["device"]}
        for n, m in found.items()}})
    print(f"Chosen on validation: {chosen}")


def devices(args):
    """Same receipts on CPU and on GPU: are the answers identical?"""
    name = f"validation_{{}}_first{args.limit}" if args.limit else "validation_{}"
    cpu, gpu = (read_lines(args.out / args.name / f"{name.format(d)}.jsonl") for d in ["cpu", "gpu"])
    keys = [k for k in cpu if k in gpu]
    different = [{"key": k, "cpu": cpu[k]["output"], "gpu": gpu[k]["output"]} for k in keys
                 if cpu[k]["output"] != gpu[k]["output"]]
    write_json(args.out / args.name / "devices.json", {"receipts": len(keys), "different": different})
    print(f"{len(keys) - len(different)} identical answers out of {len(keys)}")
    for d in different:
        print(json.dumps(d, ensure_ascii=False))


def read_lines(path):
    return {line["key"]: line for line in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def model_card(choice, validation, test, speed):
    chosen = choice["chosen"]

    def row(name, m):
        values = [m["fields"][f]["accuracy"] for f in FIELDS] + [m["all_fields_correct"], m["valid_json"]]
        return f"| {name} | {m['receipts']} | " + " | ".join(f"{v:.1%}" for v in values) + " |"

    levels = "\n".join(f"| {n} | {v['gguf_bytes'] / 1e9:.2f} GB | {v['mean_accuracy']:.1%} | {v['device']} |"
                       for n, v in choice["validation"].items())
    return f"""---
base_model: {MODEL}
license: apache-2.0
tags:
- gguf
- information-extraction
---

# DocSense extractor (GGUF, {chosen.upper()})

`{MODEL}` (revision `{REVISION}`) with the LoRA adapter `{ADAPTER}` merged in fp16, converted to GGUF and quantized
to {chosen.upper()}. It extracts `company`, `date`, `address` and `total` as JSON from the OCR text of a receipt.

The prompt must be the one of the training: chat template of the `{MODEL}` tokenizer with thinking turned off, given to
llama.cpp as raw text. Greedy decoding, at most 256 new tokens.

## Quantization level, chosen on validation (mean accuracy over the 4 fields)

| level | size | mean accuracy | device |
|---|---|---|---|
{levels}

## Results

| split | receipts | company | date | address | total | 4 fields correct | valid JSON |
|---|---|---|---|---|---|---|---|
{row("validation", validation)}
{row("test (evaluated once)", test)}

Speed on CPU: {speed['seconds_per_receipt']:.1f} s per receipt ({speed['receipts']} receipts, {speed['where']}).
"""


def push(args):
    from huggingface_hub import HfApi

    choice = read_json(args.out / "choice.json")
    chosen = choice["chosen"]
    tests = sorted((args.out / chosen).glob("test_*_metrics.json"))
    if len(tests) != 1:
        raise SystemExit("Evaluate the chosen level on test first.")
    test = read_json(tests[0])
    validation = read_json(next(r for r in sorted((args.out / chosen).glob("validation_*_metrics.json"))
                                if "first" not in r.name))
    cpu = [read_json(p) for p in sorted((args.out / chosen).glob("*_cpu*_metrics.json"))]
    speed_run = max(cpu, key=lambda m: m["receipts"])
    speed = {"seconds_per_receipt": speed_run["seconds_per_receipt"], "receipts": speed_run["receipts"],
             "where": "Colab CPU"}
    folder = args.out / "hub"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "README.md").write_text(model_card(choice, validation, test, speed), encoding="utf-8")
    write_json(folder / "metrics.json", {"choice": choice, "validation": validation, "test": test, "speed": speed})
    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    api.create_repo(args.repo, private=True, exist_ok=True)
    if not api.model_info(args.repo).private:
        raise SystemExit(f"{args.repo} is public: make it private first.")
    api.upload_file(path_or_fileobj=args.out / "gguf" / f"model-{chosen}.gguf",
                    path_in_repo=f"docsense-extractor-{chosen}.gguf", repo_id=args.repo)
    api.upload_folder(repo_id=args.repo, folder_path=folder)
    print(f"Pushed to https://huggingface.co/{args.repo} (private)")


def main(argv=None):
    args = parse_args(argv)
    if args.command in ["evaluate", "devices"] and not args.name:
        raise SystemExit("--name is needed")
    {"merge": merge, "quantize": quantize, "evaluate": evaluate_gguf, "choose": choose, "devices": devices,
     "push": push}[args.command](args)


if __name__ == "__main__":
    main()
