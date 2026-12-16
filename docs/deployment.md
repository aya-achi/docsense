# Deployment preparation (no GPU)

Step 5 of the DocSense AI pipeline, first part: make the pipeline run on a machine without GPU. Two questions:

1. **Routing**: the classifier was trained on RVL-CDIP, which has no "receipt" class. Which of its predictions should
   send a document to the extraction?
2. **LLM on CPU**: the fine-tuned model (Qwen3-1.7B + LoRA) is turned into one GGUF file run by llama.cpp. How much
   accuracy does this cost, and how fast is it?

Everything heavy runs in `notebooks/06_deploy_prep.ipynb` (Colab). Code: `src/docsense/classify/routing.py`,
`scripts/route_documents.py`, `src/docsense/extract/llamacpp.py`, `scripts/deploy_prep.py`.

## 1. Routing with the classifier

The ViT (`aya-achi/docsense-classifier-vit`) predicts one of the 16 RVL-CDIP classes. A document whose class is
**accepted** goes to the extraction; any other is **sent to a person**, with the predicted class and its confidence.
Nothing is dropped without a trace.

Two errors are possible, measured on two sources:

- **receipt sent to a person**: SROIE images, all receipts;
- **other document extracted**: RVL-CDIP documents of every class except `invoice`. The `invoice` class holds real invoices,
  which the pipeline is also meant to read: they may be extracted, and are never counted as errors.

SROIE alone could not choose a rule: it only has receipts, so "accept everything" would look perfect.

**Rule, chosen on validation only.** The candidate classes are those predicted for at least one receipt, added one by one
from the most frequent. The kept set has the smallest **sum of the two error rates**: both errors weigh the same. A class
predicted for no receipt could only let other documents through, so it is never a candidate. On a tie, the smaller set is
kept. The rule is then applied once to the test splits of both sources.

Equal weights are a choice: a service where a missed receipt costs more than a manual check would weigh them differently.

## 2. LLM on CPU

### Merge

The adapter is merged into the base model in **fp16**, at the pinned revision (`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`).
The adapter was trained on the **4-bit** base, so the merged model is close to the evaluated one, not identical. The
merged model is evaluated on validation with transformers (GPU) before any conversion: this separates the effect of the
merge from the effect of the GGUF quantization.

### Conversion and quantization

- `convert_hf_to_gguf.py` writes an F16 GGUF. It comes from llama.cpp commit `f5e6915c28f10330885fcb9243a93ae98d3115ab`,
  the one inside `llama-cpp-python==0.3.38`, so that the file format matches the library that reads it.
- The F16 file is quantized with the quantizer of llama-cpp-python into two levels:
  - **Q8_0**: 8 bits per weight, close to the original;
  - **Q4_K_M**: about 4 to 5 bits per weight; the "K" formats store a scale per small block of weights, and "M" keeps
    some sensitive tensors at a higher precision.

### Same prompt as the training

The prompt is built by `chat_prompt` (chat template of the Hugging Face tokenizer, thinking turned off) and given to
llama.cpp as **raw text**: llama.cpp applies no chat template of its own. Before any run, the script checks that
transformers and llama.cpp cut each prompt of the split into **the same token ids** (no BOS added, special tokens such as
`<|im_start|>` recognised). It stops at the first difference.

Generation is greedy, as for the other models: temperature 0, top-k 1, no repetition penalty, at most 256 new tokens.
llama-cpp-python samples by default (temperature 0.8, top-k 40) and stops after 16 tokens, so every setting is written
explicitly. It also uses half of the CPU cores by default; the script uses all of them.

### Protocol

1. Mini-run on the CPU, 5 validation receipts per level: speed, and an estimate of the test time.
2. If the test on the CPU would take more than one hour, the accuracy is measured with llama-cpp-python compiled for CUDA
   (same GGUF files, all layers on the GPU), and the speed on the CPU on 10 receipts. On these 10 receipts the CPU and GPU
   answers are compared, and any difference is reported.
3. Validation (61 receipts) for both levels: size, time per receipt, accuracy (`evaluate.py`), effect of the Pydantic
   validation. Compared with the 4-bit adapter and with the merged fp16 model.
4. **Level chosen on validation**: best mean accuracy over the 4 fields; on a tie, the smaller file.
5. The chosen level is evaluated **once** on test: it is the deployed model. The answers are saved one by one, so a
   stopped run continues where it stopped; a second test is refused.
6. The chosen GGUF is pushed to the private repo `aya-achi/docsense-extractor-qwen3-gguf` with a model card written from
   the results.

## Results

_To be filled in with the numbers from the Colab run._

### Routing

| split | receipts sent to a person | other documents extracted | invoices extracted | accepted classes |
|---|---|---|---|---|
| validation | | | | |
| test | | | | |

### LLM (validation, 61 receipts)

| model | size | device | s / receipt (CPU) | company | date | address | total | 4 fields correct |
|---|---|---|---|---|---|---|---|---|
| adapter, 4 bits (step 6) | - | T4 | - | 77.0% | 65.6% | 60.7% | 70.5% | 37.7% |
| merged, fp16 | | T4 | - | | | | | |
| GGUF Q8_0 | | | | | | | | |
| GGUF Q4_K_M | | | | | | | | |

### LLM (test, 361 receipts, chosen level, evaluated once)

| model | company | date | address | total | 4 fields correct |
|---|---|---|---|---|---|
| adapter, 4 bits (step 6) | 72.6% | 72.3% | 58.7% | 71.2% | 35.5% |
| GGUF, chosen level | | | | | |

## Limits

- The speed is measured on the CPU of Colab (2 cores); a server will be faster or slower.
- If the accuracy is measured on the GPU, it is the accuracy of the same GGUF file with other arithmetic: the CPU/GPU
  comparison covers 10 receipts only.
- The routing rule depends on the classes of RVL-CDIP and on the way the ViT sees a receipt (the whole page squeezed
  to 224x224, see [classifier.md](classifier.md)).
- The other documents come from RVL-CDIP (scanned office documents from the 1990s): real non-receipt uploads may look different.
