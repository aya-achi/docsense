# Fine-tuning Qwen3-1.7B with QLoRA

Step 3 of the DocSense AI pipeline, second part: train the LLM of the [baseline](llm_baseline.md) to extract `company`,
`date`, `address` and `total` from the OCR text. Same model and revision, same data
(`aya-achi/sroie-ocr`: train 552 / validation 61 / test 361), same prompt and same evaluation.

## QLoRA in simple words

Training a whole LLM means storing, for each of its weights, the weight, its gradient and the state of the optimizer. This
is too much for a free T4 GPU (16 GB). QLoRA uses two ideas:

1. **LoRA: freeze the model and train small added matrices.** Next to each large matrix `W`, we add two small
   ones, `A` and `B`. The layer computes `W x + (alpha / r) B A x`. `W` does not change, only `A` and `B` learn. `r` (the
   rank) is their small dimension. `B` starts at zero, so the training starts exactly from the base model.
2. **Q for quantization: store the frozen model in 4 bits** instead of 16. Each weight is rounded to one of 16 values. The
   NF4 format places these values where the weights of a neural network usually are (around zero).
   The weights are converted back to fp16 when a layer computes.

The result of the training is an **adapter**: a small file with `A` and `B`, used on top of the public base model.

## Training examples

`src/docsense/extract/training.py`

- **Input**: the zero-shot prompt of the baseline, thinking turned off. A fine-tuned model no longer needs examples in
  its prompt, which makes it shorter.
- **Target**: the JSON with the 4 keys always in the same order, then the end-of-answer token, so that the model
  learns to stop.
- **The 4 keys are always written**, with an explicit `null` when there is no value. If the trained model leaves a key out, the
  evaluation scores it like null and counts the answer in `missing_keys`.
- **Masked prompt**: the labels of the prompt are `-100`, a value ignored by the loss. The model is trained to
  write the answer, not to write receipts.
- **Length**: no example is truncated. The answer is at the end, so a cut example would lose what it must teach. The batches
  are padded to their longest example, and the script prints the lengths in tokens.

### Null for what cannot be read

When a **date** or a **total** is not in the OCR text, even with the soft rule of [ocr.md](ocr.md), the target is `null`
instead of the annotation. Otherwise we would train the model to give a number it cannot read, which
means to invent. **Company** and **address** always keep the annotation: wrong letters can often be
corrected from the context. The script counts the null targets.

The currency is removed from the target of the total (`$8.20` becomes `8.20`), as the prompt asks. The evaluation
compares numbers, so this does not change the scores.

The **evaluation is not changed**: on validation and test, the expected value is always the annotation, and `null` is
counted as wrong.

## Coverage and reliability

Accuracy alone treats "I do not know" and a wrong amount as the same error. In a real service they are very different: an
empty field is filled in by a person, a wrong one is accepted without being noticed. For date and
total we therefore also measure:

- **null rate**: share of receipts without an answer (null or invalid JSON). Coverage is 1 minus this rate;
- **accuracy when answered**: share of correct values among the given ones (null excluded);
- **hallucination rate**: share of the given values that are not in the OCR text, even with the soft rule.

A model can always look more reliable by answering less, so these numbers must be **read together**. With the
null targets, we expect more null answers and a better accuracy when the model answers. The results will say if this
is true.

Baselines, computed from the saved predictions without running the models again:

| split | model | field | accuracy | null | accuracy when answered | absent from the OCR text |
|---|---|---|---|---|---|---|
| validation | zero-shot | date | 62.3% | 4.9% | 65.5% | 1.7% |
| validation | few-shot | date | 63.9% | 4.9% | 67.2% | 3.4% |
| validation | regex | date | 63.9% | 29.5% | 90.7% | 0.0% |
| validation | zero-shot | total | 52.5% | 4.9% | 55.2% | 13.8% |
| validation | few-shot | total | 65.6% | 4.9% | 69.0% | 12.1% |
| validation | regex | total | 65.6% | 4.9% | 69.0% | 0.0% |
| test | few-shot | date | 70.1% | 4.4% | 73.3% | 4.6% |
| test | regex | date | 70.9% | 23.5% | 92.8% | 0.0% |
| test | few-shot | total | 65.4% | 4.7% | 68.6% | 7.0% |
| test | regex | total | 64.3% | 5.0% | 67.6% | 0.0% |

The date shows why this matters: on test, the LLM and the regex rules have almost the same accuracy, but the rules
stay silent on 23.5% of the receipts and are right 92.8% of the time when they answer. The LLM almost always answers, and
is right 73.3% of the time.

## Settings

`scripts/train_extractor.py`. These are **common starting values, not optimized**: no search was made.

| setting | value | why |
|---|---|---|
| quantization | 4 bits, NF4, computation in fp16 | the T4 has no hardware support for bf16 |
| layers with LoRA | `q, k, v, o` (attention) and `gate, up, down` (MLP) | all the linear layers of each block |
| r | 16 | enough for a narrow task, few parameters for 552 examples |
| alpha | 32 | scale of 2 (alpha / r), a common choice |
| dropout | 0.05 | light regularization |
| learning rate | 2e-4 | higher than for a full fine-tuning: only small new matrices learn |
| schedule | 10% warm-up, then linear decrease | avoids large steps at the start |
| effective batch | 8 = 2 receipts x 4 accumulations | the gradients of 4 small batches are added before each update, to save memory |
| epochs | 5 | the best one is kept |
| seed | 42 | |

- **fp16**: the LoRA weights and the layers that are not quantized stay in fp32, because very small updates would be lost
  in fp16. Only the computation is in fp16. A NaN loss is shown, not hidden.
- **Memory**: if the T4 is too small, `--gradient-checkpointing` is used first. It computes part of the intermediate values
  again instead of storing them: slower, with the same result in principle. The receipts are never shortened.
- **No TRL**: the `Trainer` of transformers and PEFT are enough. Masking the prompt takes one line, and everything
  stays visible. `bitsandbytes` does the 4-bit part.

## Protocol

1. **4-bit base model without adapter**, zero-shot, on validation. It separates two effects:
   - fp16 zero-shot (baseline) against 4-bit zero-shot: effect of the **quantization**;
   - 4-bit zero-shot against 4-bit with adapter: effect of the **fine-tuning**.
2. **Training.** After each epoch: validation loss, and real answers on the 61 validation receipts, scored with
   `evaluate.py`. The epoch with the best mean accuracy over the 4 fields is kept (the first one on a tie). The loss alone is
   not enough: it is measured token by token, while we want whole correct fields.
3. **Checked reload.** The base model is loaded again with the best adapter. The script stops if a weight is
   missing or different, or if the validation scores are not exactly those seen during the training.
4. **Test, once**, with the generation of the baseline (greedy, 256 new tokens at most, batches of 8) and the saved
   settings. The script refuses a second test, and a test of a quick check.

The adapter, `metrics.json`, the predictions and a model card written from the real results are pushed to the **private**
repo `aya-achi/docsense-extractor-qwen3-lora`, first after the training, then after the test.

### Comparisons

- The baseline is not run again: `scripts/compare_extractors.py` scores the saved predictions with the same
  `evaluate.py`.
- Zero-shot was only run on validation. On test, the fine-tuned model is compared with few-shot and regex.

### Shops seen or new

A test receipt is **seen** if its annotated company is also the company of a train or validation receipt (letters
and digits only, upper case). Company and address are given separately for both groups, for the baseline and for the
fine-tuned model. A gain only on the seen shops would be memorisation. The gain on new shops is the one that counts.

The baseline was not trained on these shops, so its own gap between the two groups shows whether one group is simply easier
to read.

## Reference: baseline and OCR bounds (test)

| field | regex | few-shot LLM | strict OCR bound | soft OCR bound |
|---|---|---|---|---|
| company | - | 45.2% | 57.1% | 80.3% |
| date | 70.9% | 70.1% | 72.3% | 74.0% |
| address | - | 44.3% | 32.1% | 85.6% |
| total | 64.3% | 65.4% | 73.4% | 79.5% |

All 4 fields correct: 20.2% (few-shot). The soft bounds are not entirely reachable (see [llm_baseline.md](llm_baseline.md)).

## Reproduce

Notebook `notebooks/05_finetune_extractor.ipynb` (Colab, T4), or on a machine with a GPU:

```bash
python scripts/train_extractor.py train
python scripts/train_extractor.py test   # once
```

## Results

Colab, Tesla T4, with `--gradient-checkpointing` (needed for the memory). Numbers read from `metrics.json` and from
`compare_extractors.py`; the test percentages were also counted again from the raw predictions.

### Training

| device | trainable parameters | tokens per example (median / longest) | null targets in train (date / total) | best epoch | time | peak GPU memory |
|---|---|---|---|---|---|---|
| Tesla T4 | 17,432,576 | 600 / 1,253 | 135 / 126 out of 552 | 3 | 44.5 min | 8.13 GB |

The time includes the generation on validation after each epoch. No example is truncated.

| epoch | validation loss | company | date | address | total | mean | 4 fields correct |
|---|---|---|---|---|---|---|---|
| 1 | 0.2118 | 65.6% | 63.9% | 54.1% | 68.9% | 63.1% | 34.4% |
| 2 | 0.1779 | 72.1% | 65.6% | 55.7% | 73.8% | 66.8% | 37.7% |
| **3** | 0.1826 | 77.0% | 65.6% | 60.7% | 70.5% | **68.4%** | 37.7% |
| 4 | 0.1961 | 77.0% | 67.2% | 57.4% | 72.1% | 68.4% | 37.7% |
| 5 | 0.2158 | 75.4% | 67.2% | 57.4% | 73.8% | 68.4% | 39.3% |

Epochs 3, 4 and 5 have the same mean: the first one is kept. The validation loss is lowest at epoch 2 and then
increases, while the accuracy does not drop: the loss measures every token, the accuracy whole fields. The
training loss keeps going down (0.009 at the end of epoch 5): the model starts to learn the train receipts by heart.

### Validation (61 receipts)

| model | valid JSON | company | date | address | total | 4 fields correct |
|---|---|---|---|---|---|---|
| zero-shot, fp16 | 98.4% | 49.2% | 62.3% | 34.4% | 52.5% | 13.1% |
| few-shot, fp16 | 98.4% | 49.2% | 63.9% | 52.5% | 65.6% | 21.3% |
| zero-shot, 4 bits, no adapter | 98.4% | 45.9% | 63.9% | 41.0% | 57.4% | 19.7% |
| fine-tuned, 4 bits (epoch 3) | 100% | 77.0% | 65.6% | 60.7% | 70.5% | 37.7% |

The 4 bits alone do not make the model worse on these 61 receipts: zero-shot is lower on company, higher on address
and total. With one receipt worth 1.6 points, this is not a measurable effect. The gain comes from the fine-tuning.

### Test (361 receipts, evaluated once)

| model | valid JSON | company | date | address | total | 4 fields correct |
|---|---|---|---|---|---|---|
| regex | - | - | 70.9% | - | 64.3% | - |
| few-shot, fp16 | 99.4% | 45.2% | 70.1% | 44.3% | 65.4% | 20.2% |
| **fine-tuned, 4 bits** | 99.4% | **72.6%** | **72.3%** | **58.7%** | **71.2%** | **35.5%** |

2 invalid JSON out of 361 for each LLM, no answer with a missing key, 1 answer of the fine-tuned model cut at
256 tokens. 1.72 s per receipt for the fine-tuned model in 4 bits, against 1.04 s for the baseline in fp16.

| model | field | accuracy | null | accuracy when answered | absent from the OCR text | absent and wrong |
|---|---|---|---|---|---|---|
| regex | date | 70.9% | 23.5% | 92.8% | 0.0% | 0.0% |
| few-shot | date | 70.1% | 4.4% | 73.3% | 4.6% | 3.8% |
| fine-tuned | date | 72.3% | 22.2% | 92.9% | 2.5% | 1.8% |
| regex | total | 64.3% | 5.0% | 67.6% | 0.0% | 0.0% |
| few-shot | total | 65.4% | 4.7% | 68.6% | 7.0% | 6.1% |
| fine-tuned | total | 71.2% | 18.6% | 87.4% | 2.4% | 1.0% |

| shops | receipts | model | company | address |
|---|---|---|---|---|
| seen | 259 | few-shot | 47.9% | 48.6% |
| seen | 259 | fine-tuned | 80.7% | 66.4% |
| new | 102 | few-shot | 38.2% | 33.3% |
| new | 102 | fine-tuned | 52.0% | 39.2% |

### Analysis (test)

- **The date reaches exactly the strict OCR bound: 72.3%** (261 receipts out of 361). It is the same number, not
  exactly the same receipts: 254 correct dates are written in the OCR text, 7 are not. The date is now limited by the OCR, not by the model.
- **Company (72.6%) and address (58.7%) are above the strict bound** (57.1% and 32.1%). The model corrects OCR errors
  and has learned the conventions of the SROIE annotations: branch name left out, `S/B` kept, line breaks and
  punctuation. 18.1% of the predicted companies and 15.9% of the addresses are not in the OCR text, even with the soft rule:
  some are corrections, some come from shops seen in train (see below).
- **The total now beats the regex rules**: 71.2% against 64.3% (257 receipts against 232). Before the fine-tuning, the
  LLM and the rules were within one point.
- **Reliability**: when the model gives a total, it is right 87.4% of the time, against 68.6% for few-shot. Wrong
  totals absent from the OCR text go from 6.1% to 1.0% of the given totals (21 to 3 receipts): **6 times less**.
  The price is coverage: no total on 18.6% of the receipts, against 4.7%. The same holds for the date (92.9% when answered,
  22.2% null). In 22.8% of the train receipts the target total was null: **the null targets taught the model to abstain**
  when it cannot read, instead of inventing.
- **Memorisation**: the gain is much larger on the shops already seen.
  - seen shops (259): company +32.8 points (47.9% to 80.7%), address +17.8 points (48.6% to 66.4%);
  - new shops (102): company +13.7 points (38.2% to 52.0%, 14 receipts), address only +5.9 points (33.3% to 39.2%, 6 receipts).
    With 102 receipts, one receipt is worth about 1 point: the gain on the address of new shops is too small to
    conclude.
  - The baseline was not trained on these shops and is already 10 to 15 points lower on the new ones: they are also
    harder to read. Part of the gap is therefore not memorisation.
  - **On shops never seen, the numbers to expect are those of the "new" rows**: about 52% on company and 39% on address,
    not 72.6% and 58.7%.

## Limits

- The epoch is chosen on 61 receipts, and one receipt is worth about 1.6 points: the validation score of the kept epoch is slightly
  optimistic. Only the test gives a fair comparison.
- One training with one seed and one set of hyperparameters: another run could give slightly different results.
- The fine-tuned model runs in 4 bits and the baseline in fp16. The quantization effect is measured on validation
  only, not on test.
- The fine-tuned model is slower: 1.72 s per receipt in 4 bits, against 1.04 s for the baseline in fp16 (Tesla T4).
- "Seen" depends on the annotations: the same shop written in two ways, or with a typing error, is counted as new.
- The rule that decides the null targets is the soft OCR rule, with its own mistakes: an amount can be in the text by
  chance, for example as the price of an item.
