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

- **Valid JSON**: share of answers with one JSON object, no other key than the 4 expected ones, and values that are strings, numbers or
  null. A `<think>` block or text around the object is ignored. An invalid answer is wrong for
  every field.
- **Missing keys**: number of valid answers where at least one of the 4 keys is absent. An absent key is scored like null.
  This rule was added at the fine-tuning step: before, such an answer was invalid. No baseline answer is
  concerned (checked on the raw answers), so no number below changes.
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
- **Null rate and accuracy when answered**: added for the fine-tuning and computed for the baselines from the saved
  predictions, see [finetuning.md](finetuning.md).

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

Colab, Tesla T4, precision **fp16**, batches of 8. No NaN, and no empty, repeated or truncated answer.
**Variant chosen on validation: few-shot** (examples X00016469672 and X51008164525, from train).

### Validation (61 receipts)

| variant | valid JSON | company | date | address | total | all 4 fields correct | s / receipt |
|---|---|---|---|---|---|---|---|
| zero-shot | 98.4% | 49.2% | 62.3% | 34.4% | 52.5% | 13.1% | 0.788 |
| **few-shot** | 98.4% | 49.2% | 63.9% | 52.5% | 65.6% | 21.3% | 1.032 |
| regex | - | - | 63.9% | - | 65.6% | - | 0.000291 |

The mean accuracy over the 4 fields, used to choose the variant, is 49.6% for zero-shot and 57.8% for
few-shot. **The regex rules must not be compared with this mean**: they only cover date and total, the
two fields where the LLM does best. The comparison is made field by field.

Few-shot on validation, next to what the OCR allows (step 4, validation split):

| field | accuracy | value in the OCR text (strict / soft) | accuracy when in the OCR text (strict) | absent from the OCR text | absent and wrong |
|---|---|---|---|---|---|
| company | 49.2% | 54.1% / 85.2% | 84.8% (33 receipts) | 0.0% | 0.0% |
| date | 63.9% | 65.6% / 68.9% | 92.5% (40 receipts) | 3.4% | 3.4% |
| address | 52.5% | 44.3% / 86.9% | 100% (27 receipts) | 1.7% | 1.7% |
| total | 65.6% | 73.8% / 82.0% | 77.8% (45 receipts) | 12.1% | 8.6% |

The last two columns are shares of the 58 predicted values. For comparison, the regex rules reach 92.5% on
date and 80.0% on total when the value is in the OCR text.

### Test (361 receipts, evaluated once)

**Order of the steps.** The test was run in Colab after the variant had been chosen on validation, but **before
the error analysis of the validation was finished**. This is not the order planned above. No choice was
made afterwards: the prompt, the settings, the variant and the evaluation rules are those of the
validation run. The result is therefore kept as final and the test was not run again.

| variant | valid JSON | company | date | address | total | all 4 fields correct | s / receipt |
|---|---|---|---|---|---|---|---|
| **few-shot** | 99.4% | 45.2% | 70.1% | 44.3% | 65.4% | 20.2% | 1.039 |
| regex | - | - | 70.9% | - | 64.3% | - | 0.000584 |

Precision fp16, no empty, repeated or truncated answer; 2 invalid JSON out of 361. The mean accuracy of few-shot
over the 4 fields is 56.2% (57.8% on validation).

| variant | field | accuracy | accuracy when in the OCR text (strict) | absent from the OCR text | absent and wrong |
|---|---|---|---|---|---|
| few-shot | company | 45.2% | 77.2% (206 receipts) | 0.6% | 0.6% |
| few-shot | date | 70.1% | 94.3% (261 receipts) | 4.6% | 3.8% |
| few-shot | address | 44.3% | 91.4% (116 receipts) | 0.9% | 0.9% |
| few-shot | total | 65.4% | 80.8% (265 receipts) | 7.0% | 6.1% |
| regex | date | 70.9% | 95.8% (261 receipts) | 0.0% | 0.0% |
| regex | total | 64.3% | 80.4% (265 receipts) | 0.0% | 0.0% |

The last two columns are shares of the predicted values. The regex rules copy a passage of the text, so they
cannot invent a value.

**Few-shot against the OCR bounds of step 4** (test split):

| field | strict bound | LLM accuracy | soft bound | reading |
|---|---|---|---|---|
| company | 57.1% | 45.2% | 80.3% | below the strict bound: readable names are still missed |
| date | 72.3% | 70.1% | 74.0% | almost at the ceiling: the OCR is the limit |
| address | 32.1% | 44.3% | 85.6% | above the strict bound, far from the soft one |
| total | 73.4% | 65.4% | 79.5% | below the strict bound: a wrong amount is chosen |

- The LLM can be above the strict bound: the evaluation ignores punctuation, which the strict OCR measure does
  not. This is the main reason to expect for the address.
- The soft bound accepts up to a few wrong characters, while the evaluation requires exact letters and digits. The
  space between the two is therefore **not entirely reachable**, above all for the address.
- On date and total, the LLM and the regex rules are within about one point of each other, as on validation.
- The test confirms the validation: date limited by the OCR, room for progress on company, address and total.

### Error analysis (validation, few-shot)

- **Without fine-tuning, the LLM only equals the regex rules on date and total** (63.9% and 65.6% for both).
  Its benefit at this stage is company and address, which the rules do not extract.
- **The date is already close to the ceiling of the OCR**: 92.5% when it is readable, and 63.9% overall for
  a soft bound of 68.9%. Fine-tuning can bring little here.
- **The room for progress is on company, address and total**, for different reasons:
  - *annotation conventions* (company): the model adds the branch (`DOMINO'S PIZZA PERMAS JAYA` for
    `DOMINO'S PIZZA`) or the registration number, or drops `S/B` (`KING'S CONFECTIONERY`). Fine-tuning can
    teach these conventions;
  - *choice of the right amount* (total): the value is in the OCR text, but the model returns another amount;
  - *copy of the OCR errors* (company and address): `SANYO` for `SANYU`, `63200` for `53200`. The address
    is correct for all 27 receipts where it is readable, so **all its errors are on receipts where the
    OCR text differs from the annotation**. A wrong letter can be fixed, but a wrong digit cannot be guessed,
    except by remembering a shop seen in train.
- **Hallucinations are mostly on the total**: 12.1% of the predicted totals are not in the OCR text (8.6% are
  also wrong), against 3.4% or less for the other fields.
- **When the date is unreadable, the model rarely answers null**: it returns a time (`18:09`, `19:15`) or some
  text (`Date Ot`). These values are copied from the receipt, so the hallucination rate does not
  count them. The accuracy does.

Checks made on the raw answers, without generating again:

- A date followed by a time (`22/12/2017 14:03`) is counted as correct. In zero-shot, 12 answers have this form:
  11 are correct and the other one has a wrong day.
- The only invalid JSON (X51005705804, both variants) is a **real error of the model**, not of the
  extraction: it copied `AX\s` from the OCR text without escaping the backslash, which JSON forbids. The
  rule is not relaxed: a service reading this answer would fail too.

## To measure with the fine-tuned model: memorised shops

The same shops appear on several receipts, and some can be in both train and test. A fine-tuned model could
return the right company or address because it **remembers the shop**, not because it reads the text
better: it would turn `63200` into `53200` for a shop seen in train, but not for a new one.

The next step must therefore give the accuracy on company and address **separately** for the test receipts whose
shop is in train and for those whose shop is not, for the baseline and for the fine-tuned model. A gain
only on known shops would be memorisation. The gain on new shops is the one that counts for real use.

## Limits

- Validation has 61 receipts: one receipt is worth about 1.6 points. A small gap between zero-shot and
  few-shot proves little.
- Only one pair of few-shot examples is tried: another pair could give another result.
- Exact comparison is severe: one missing word in an address makes it wrong. Annotations can also
  contain mistakes.
- An ambiguous date such as `03/04/2018` is read day first, for the annotation and for the prediction.
