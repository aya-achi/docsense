"""Compare extracted fields with the expected ones. Used for the baselines and the fine-tuned model."""

import json
import re
from datetime import date

from docsense.extract.matching import (
    FIELDS,
    compact,
    dates_in,
    is_found,
    is_found_soft,
    split_amount,
)


def remove_thinking(output):
    """Drop a <think>...</think> block, even empty, or cut before its end."""
    return re.sub(r"<think>.*?(</think>|$)", "", output, flags=re.DOTALL).strip()


def parse_answer(output):
    """Return the fields of the first JSON object of the answer, or None if it is not valid.

    Valid: no other key than the 4 expected ones, and each value is a string, a number or null.
    Text around the object (such as a ```json block) is accepted. A key that the model did not write
    stays absent from the result: evaluate() scores it as null and counts it.
    """
    output = remove_thinking(output)
    start = output.find("{")
    if start == -1:
        return None
    try:
        answer, _ = json.JSONDecoder().raw_decode(output, start)
    except json.JSONDecodeError:
        return None
    if not set(answer) <= set(FIELDS):
        return None
    if any(isinstance(v, (bool, dict, list)) for v in answer.values()):
        return None
    return {f: "" if answer[f] is None else str(answer[f]).strip() for f in FIELDS if f in answer}


def parse_amount(text):
    """ "RM 33,90" -> 33.9, "1,193.00" -> 1193.0, or None."""
    amount = split_amount(text.strip(" .,"))
    return None if amount is None else float(f"{amount[0]}.{amount[1] or 0}")


def parse_date(text):
    """The date written in the text, or None if there is not exactly one."""
    dates = list(dates_in(text))
    if len(dates) == 1:
        return dates[0]
    digits = text.strip()
    if not dates and re.fullmatch(r"\d{8}", digits):  # 20180304, then 04032018
        for y, m, d in [(digits[:4], digits[4:6], digits[6:]), (digits[4:], digits[2:4], digits[:2])]:
            if 1990 <= int(y) <= 2100:
                try:
                    return date(int(y), int(m), int(d))
                except ValueError:
                    continue
    return None


def is_correct(field, expected, predicted):
    if not predicted:
        return False
    if field == "total":
        a, b = parse_amount(expected), parse_amount(predicted)
        return a is not None and b is not None and abs(a - b) < 0.005
    if field == "date":
        a, b = parse_date(expected), parse_date(predicted)
        return a is not None and a == b
    # Letters and digits must be exactly the same: 53200 is not 63200.
    return compact(expected)[0] == compact(predicted)[0]


def rate(count, total):
    """Exact share. Rounding is done only when it is displayed: rounding twice can change a digit."""
    return count / total if total else None


def evaluate(rows, predictions, fields=FIELDS):
    """Metrics of a list of predictions (dict of fields, or None when the JSON is not valid).

    missing_keys is the number of valid answers where at least one key is absent. An absent key is
    scored exactly like null.

    For each field, among the receipts where it is annotated:
    - accuracy: share of correct values (an invalid JSON is wrong for every field);
    - accuracy_in_ocr: same, only where the expected value is written in the OCR text (strict rule),
      which separates the errors of the model from the errors of the OCR;
    - null_rate: share of the receipts without any predicted value (null or invalid JSON);
    - accuracy_when_answered: share of correct values among the predicted ones (null excluded);
    - absent_from_ocr: share of the predicted values that are not in the OCR text, even with the
      soft rule; absent_and_wrong: those that are also wrong (a correct one fixes an OCR error).
    """
    result = {"receipts": len(rows), "valid_json": rate(sum(p is not None for p in predictions), len(rows)),
              "missing_keys": sum(p is not None and any(f not in p for f in fields) for p in predictions),
              "fields": {}}
    for field in fields:
        pairs = [(r[field], (p or {}).get(field, ""), r["ocr_text"])
                 for r, p in zip(rows, predictions, strict=True) if r[field].strip()]
        correct = [is_correct(field, expected, predicted) for expected, predicted, _ in pairs]
        in_ocr = [is_found(field, expected, text) for expected, _, text in pairs]
        given = sum(bool(predicted) for _, predicted, _ in pairs)
        absent = [bool(predicted) and not is_found_soft(field, predicted, text) for _, predicted, text in pairs]
        absent_wrong = sum(a and not c for a, c in zip(absent, correct, strict=True))
        result["fields"][field] = {
            "annotated": len(pairs),
            "accuracy": rate(sum(correct), len(pairs)),
            "in_ocr": sum(in_ocr),
            "accuracy_in_ocr": rate(sum(c and i for c, i in zip(correct, in_ocr, strict=True)), sum(in_ocr)),
            "predicted": given,
            "null_rate": rate(len(pairs) - given, len(pairs)),
            "accuracy_when_answered": rate(sum(correct), given),
            "absent_from_ocr": rate(sum(absent), given),
            "absent_and_wrong": rate(absent_wrong, given),
        }
    accuracies = [m["accuracy"] for m in result["fields"].values() if m["accuracy"] is not None]
    result["mean_accuracy"] = sum(accuracies) / len(accuracies)
    if list(fields) == FIELDS:
        complete = [(r, p) for r, p in zip(rows, predictions, strict=True) if all(r[f].strip() for f in FIELDS)]
        perfect = sum(p is not None and all(is_correct(f, r[f], p.get(f, "")) for f in FIELDS) for r, p in complete)
        result["fully_annotated"] = len(complete)
        result["all_fields_correct"] = rate(perfect, len(complete))
    return result
