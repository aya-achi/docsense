# LLM extraction baseline (no fine-tuning)

Step 3 of the DocSense AI pipeline, first part: extract `company`, `date`, `address` and `total` from the
OCR text of a receipt, with an instruct LLM **as it is**. The results are the reference for the
fine-tuned model: without them we could not say what the fine-tuning brings.

Data: private dataset `aya-achi/sroie-ocr` (Tesseract 5.3.4 text, train 552 / validation 61 / test 361,
see [ocr.md](ocr.md)).

## Model

`Qwen/Qwen3-1.7B`, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, Apache-2.0, 4.06 GB of weights.

| candidate | license | weights | verdict |
|---|---|---|---|
| Qwen2.5-1.5B-Instruct | Apache-2.0 | 3.09 GB | first plan; older (2024) |
| **Qwen3-1.7B** | Apache-2.0 | 4.06 GB | **chosen** |
| Qwen3.5-2B | Apache-2.0 | 4.55 GB | image + text model with hybrid attention, no default LoRA targets in PEFT 0.22 |
| MiniCPM5-2B | Apache-2.0 | 5.03 GB | 2.5B parameters, above the target size |
| Aion-1.0-Instruct-2.3B | MIT | 4.58 GB | needs external code, not in transformers 5.26 |

Reasons: target size (1.5 to 2B parameters), permissive license, classic text-only architecture supported
by transformers 5.26 and PEFT 0.22 without external code. The choice uses these technical criteria
only: the models were **not** compared on our receipts, and the test split played no role.

The model has a "thinking" mode, which writes a reasoning before the answer. It is turned off
(`enable_thinking=False`): the template then adds an empty `<think></think>` block.

## Prompt

`src/docsense/extract/prompt.py` holds the single format, reused as is for the fine-tuning: a system
message with the instructions, then the OCR text. The answer is a JSON object with exactly the keys
`company`, `date`, `address`, `total`.

- The company is the **seller**, never the customer: some documents show both.
- Names of people unrelated to the seller must be ignored. The name found on many SROIE images is
  **not quoted**: that would be a trick for this dataset, useless on other receipts.

Two variants, compared on validation only:

- **zero-shot**: instructions and OCR text;
- **few-shot**: the same, with 2 examples shown before as a question and its answer. They are drawn from
  train (seed 42), from different companies, among the receipts whose 4 values are written in the
  OCR text: an answer absent from its text would teach the model to invent.

## Regex baseline

Date and total only, without AI (`regex_baseline.py`): first date that is not in the future, and largest
amount of the `TOTAL` lines (subtotals excluded), else largest amount of the text. If simple rules do
as well as the LLM on a field, the LLM is not useful for it.

## Protocol

1. **Validation**: zero-shot, few-shot and regex. The LLM variant with the best mean accuracy over the 4
   fields is kept, and zero-shot on a tie. Errors are read on validation only.
2. **Test**, once: the chosen variant and the regex rules. The script refuses to run on test before a full
   validation run, with other settings, or twice.

Generation is deterministic (greedy: always the most probable token), with at most 256 new tokens. Answers cut
by this limit are counted. Each variant is an MLflow run (experiment `docsense-extraction`).

**Precision.** The model runs in fp16 on the T4, which halves the memory. Some models are unstable in fp16, so
the script stops if a logit is NaN or infinite and counts empty or repeated answers. In that case, use
`--precision fp32`. The precision is written in `metrics.json`.

## Metrics

`src/docsense/extract/evaluate.py`, reused as is for the fine-tuned model.

- **Valid JSON**: share of answers with one JSON object, exactly the 4 keys, and values that are strings, numbers or
  null. A `<think>` block or text around the object is ignored. An invalid answer is wrong for
  every field.
- **Accuracy per field**, among the receipts where the field is annotated:

| field | correct if |
|---|---|
| total | same number (tolerance 0.005): `RM 33,90` = `33.90` |
| date | same calendar day, whatever the format: `25/12/2018` = `2018-12-25` |
| company, address | same letters and digits; case, spaces and punctuation are ignored; `53200` is not `63200` |

There is no fuzzy similarity here, unlike the soft OCR measure: a wrong postal code is an error.

- **All fields correct**: share of the fully annotated receipts where the 4 fields are right.
- **Accuracy when the value is in the OCR text** (strict rule of step 4): separates the errors of the LLM from
  those of the OCR.
- **Absent from the OCR text** (hallucination): share of the predicted values that are not in the OCR text, even
  with the soft rule. Some are right, when the model fixes an OCR error, so the share that is
  **absent and wrong** is given too.

## Reminder: what the OCR allows

Share of the receipts where the expected value is in the OCR text (step 4, test split):

| field | strict (a model that copies) | soft (a model that fixes small errors) |
|---|---|---|
| company | 57.1% | 80.3% |
| date | 72.3% | 74.0% |
| address | 32.1% | 85.6% |
| total | 73.4% | 79.5% |

The accuracy of the LLM should be read against these numbers, not against 100%. The soft bound is optimistic
for the address.

## Reproduce

Runs in Google Colab on a T4 GPU with `notebooks/04_llm_baseline.ipynb`.

```bash
export HF_TOKEN=...
python scripts/run_llm_baseline.py --split validation
python scripts/run_llm_baseline.py --split test
```

Local tests without any model download: `pytest tests/test_extract.py tests/test_run_llm_baseline.py`.

## Results

_To be filled in with the numbers from the Colab run (`metrics.json`)._

Precision: _to be filled in_. Variant chosen on validation: _to be filled in_.

### Validation (61 receipts)

| variant | valid JSON | company | date | address | total | mean | all fields | s / receipt |
|---|---|---|---|---|---|---|---|---|
| zero-shot | | | | | | | | |
| few-shot | | | | | | | | |
| regex | - | - | | - | | - | - | |

### Test (361 receipts, evaluated once)

| variant | valid JSON | company | date | address | total | mean | all fields | s / receipt |
|---|---|---|---|---|---|---|---|---|
| chosen variant | | | | | | | | |
| regex | - | - | | - | | - | - | |

| field (chosen variant, test) | accuracy | accuracy when in the OCR text | absent from the OCR text | absent and wrong |
|---|---|---|---|---|
| company | | | | |
| date | | | | |
| address | | | | |
| total | | | | |

### Error analysis (validation)

_To be filled in._

## Limits

- Validation has 61 receipts: one receipt is worth about 1.6 points. A small gap between zero-shot and
  few-shot proves little.
- Only one pair of few-shot examples is tried: another pair could give another result.
- Exact comparison is severe: one missing word in an address makes it wrong. Annotations can also
  contain mistakes.
- An ambiguous date such as `03/04/2018` is read day first, for the annotation and for the prediction.
