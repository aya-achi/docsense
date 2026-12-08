"""The single prompt format, used for the baseline and for the fine-tuning."""

import json
import random

from docsense.extract.matching import FIELDS, is_found

SYSTEM = """You extract information from the text of a receipt or an invoice. \
The text was read by an OCR program and may contain reading errors.

Answer with one JSON object and nothing else. It has exactly these keys:
- "company": name of the seller, the business that issued the document. It is never the customer.
- "date": date of the document, as it is written.
- "address": address of the seller, on one line.
- "total": final amount of the document, without the currency. It is not the subtotal, the cash \
given or the change.

Every value is a string, or null if the information is not in the text. \
Ignore names of people that have nothing to do with the seller, for example a name written at the \
top of the page."""


def format_answer(fields):
    """The expected answer: a JSON object with the keys always in the same order."""
    return json.dumps({f: fields[f] or None for f in FIELDS}, ensure_ascii=False)


def build_messages(ocr_text, examples=()):
    """Chat messages for one receipt. Each example is shown as an earlier question and its answer."""
    messages = [{"role": "system", "content": SYSTEM}]
    for example in examples:
        messages.append({"role": "user", "content": f"OCR text:\n{example['ocr_text']}"})
        messages.append({"role": "assistant", "content": format_answer(example)})
    messages.append({"role": "user", "content": f"OCR text:\n{ocr_text}"})
    return messages


def chat_prompt(tokenizer, messages):
    """Text given to the model, up to the place where it starts to answer. Thinking is turned off."""
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)


def pick_examples(train_rows, n=2, seed=42):
    """Few-shot examples: random TRAIN receipts whose 4 values are written in the OCR text.

    An example whose answer is not in its text would teach the model to invent values.
    The examples come from different companies.
    """
    rows = random.Random(seed).sample(train_rows, len(train_rows))
    examples, companies = [], set()
    for row in rows:
        readable = all(row[f].strip() and is_found(f, row[f], row["ocr_text"]) for f in FIELDS)
        if readable and row["company"] not in companies:
            examples.append(row)
            companies.add(row["company"])
        if len(examples) == n:
            return examples
    raise ValueError(f"Only {len(examples)} usable examples in train, {n} needed.")
