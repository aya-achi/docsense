"""Training examples for the fine-tuning: prompt, target answer, and labels with the prompt masked."""

import re

import torch

from docsense.extract.matching import FIELDS, is_found_soft
from docsense.extract.prompt import build_messages, chat_prompt, format_answer

IGNORE = -100  # label ignored by the loss


def target_fields(row):
    """The 4 values the model must learn to answer ("" becomes null in the JSON).

    - date and total: null when the value is not in the OCR text, even with the soft rule. Asking for a
      number that cannot be read would teach the model to invent.
    - company and address: always the annotation, because wrong letters can be corrected.
    - total: without the currency, as the prompt asks.
    """
    target = {f: row[f].strip() for f in FIELDS}
    for field in ["date", "total"]:
        if target[field] and not is_found_soft(field, target[field], row["ocr_text"]):
            target[field] = ""
    target["total"] = re.sub(r"[^\d.,]", "", target["total"]).strip(".,")
    return target


def build_example(tokenizer, row):
    """Token ids of "prompt + answer + end of answer", and labels where the prompt is masked."""
    # Same zero-shot prompt as at generation time. The prompt and the answer are tokenized separately, so
    # that the prompt has exactly the tokens the model will see when it generates.
    prompt = tokenizer(chat_prompt(tokenizer, build_messages(row["ocr_text"])),
                       add_special_tokens=False)["input_ids"]
    answer = tokenizer(format_answer(target_fields(row)), add_special_tokens=False)["input_ids"]
    answer = answer + [tokenizer.eos_token_id]  # the model must also learn when to stop
    return {"input_ids": prompt + answer, "labels": [IGNORE] * len(prompt) + answer}


def collate(examples, pad_token_id):
    """Pad a batch on the right. The padding is hidden from the attention and from the loss."""
    length = max(len(e["input_ids"]) for e in examples)

    def pad(values, filler):
        return values + [filler] * (length - len(values))

    return {
        "input_ids": torch.tensor([pad(e["input_ids"], pad_token_id) for e in examples]),
        "labels": torch.tensor([pad(e["labels"], IGNORE) for e in examples]),
        "attention_mask": torch.tensor([pad([1] * len(e["input_ids"]), 0) for e in examples]),
    }
