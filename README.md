# DocSense AI

Turns a picture of an invoice or receipt into structured JSON (company, date, address, total).

## Pipeline

1. **Classification**: fine-tuned ViT/ResNet identifies the document type
2. **OCR**: Tesseract extracts the text
3. **LLM extraction**: Qwen2.5-1.5B-Instruct fine-tuned with QLoRA returns the fields as JSON
4. **Validation**: Pydantic schema and simple rules
5. **API**: FastAPI service in Docker, with MLflow for experiment tracking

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
