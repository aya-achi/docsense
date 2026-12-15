# DocSense AI

Turns a picture of an invoice or receipt into structured JSON (company, date, address, total).

## Pipeline

1. **Classification**: fine-tuned ViT/ResNet identifies the document type
2. **OCR**: Tesseract extracts the text
3. **LLM extraction**: Qwen3-1.7B fine-tuned with QLoRA returns the fields as JSON
4. **Validation**: Pydantic schema and simple rules
5. **API**: FastAPI service in Docker, with MLflow for experiment tracking

## Results

Measured on test splits used once. Details in [docs/](docs/).

**Classification** (RVL-CDIP subset, 16 classes): ViT test accuracy 78.2%, against 69.9% for ResNet-50
([classifier.md](docs/classifier.md)).

**Extraction** (SROIE, 361 test receipts, from the Tesseract text):

| model | company | date | address | total | 4 fields correct |
|---|---|---|---|---|---|
| regex rules | - | 70.9% | - | 64.3% | - |
| Qwen3-1.7B, few-shot, no fine-tuning | 45.2% | 70.1% | 44.3% | 65.4% | 20.2% |
| Qwen3-1.7B + QLoRA | 72.6% | 72.3% | 58.7% | 71.2% | 35.5% |

- The date reaches the limit set by the OCR (72.3% of the dates are readable in the text).
- When the fine-tuned model gives a total, it is right 87.4% of the time (68.6% before), and it leaves 18.6% of the totals
  empty instead of inventing them.
- On shops absent from the training data, company falls to 52.0% and address to 39.2%: expect these numbers on new
  receipts ([finetuning.md](docs/finetuning.md)).

## Installation

Requires Python 3.11 and the [Tesseract](https://github.com/tesseract-ocr/tesseract) binary.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env
python scripts/check_env.py
pytest
```
