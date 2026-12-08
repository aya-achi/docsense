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

_To be filled in with the numbers from the Colab run._

### Training

| device | trainable parameters | longest example (tokens) | null targets (date / total) | best epoch | time | peak GPU memory |
|---|---|---|---|---|---|---|
| | | | | | | |

| epoch | validation loss | company | date | address | total | mean | 4 fields correct |
|---|---|---|---|---|---|---|---|
| | | | | | | | |

### Validation (61 receipts)

| model | valid JSON | company | date | address | total | 4 fields correct |
|---|---|---|---|---|---|---|
| zero-shot, fp16 | 98.4% | 49.2% | 62.3% | 34.4% | 52.5% | 13.1% |
| few-shot, fp16 | 98.4% | 49.2% | 63.9% | 52.5% | 65.6% | 21.3% |
| zero-shot, 4 bits, no adapter | | | | | | |
| fine-tuned, 4 bits | | | | | | |

### Test (361 receipts, evaluated once)

| model | valid JSON | company | date | address | total | 4 fields correct |
|---|---|---|---|---|---|---|
| regex | - | - | 70.9% | - | 64.3% | - |
| few-shot, fp16 | 99.4% | 45.2% | 70.1% | 44.3% | 65.4% | 20.2% |
| fine-tuned, 4 bits | | | | | | |

| fine-tuned (test) | accuracy | null | accuracy when answered | absent from the OCR text | absent and wrong |
|---|---|---|---|---|---|
| date | | | | | |
| total | | | | | |

| shops | receipts | model | company | address |
|---|---|---|---|---|
| seen | | few-shot | | |
| seen | | fine-tuned | | |
| new | | few-shot | | |
| new | | fine-tuned | | |

## Limits

- The epoch is chosen on 61 receipts, and one receipt is worth about 1.6 points: the validation score of the kept epoch is slightly
  optimistic. Only the test gives a fair comparison.
- One training with one seed and one set of hyperparameters: another run could give slightly different results.
- The fine-tuned model runs in 4 bits and the baseline in fp16. The quantization effect is measured on validation
  only, not on test.
- "Seen" depends on the annotations: the same shop written in two ways, or with a typing error, is counted as new.
- The rule that decides the null targets is the soft OCR rule, with its own mistakes: an amount can be in the text by
  chance, for example as the price of an item.
