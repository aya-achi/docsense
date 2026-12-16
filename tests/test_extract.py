"""Prompt, evaluation and regex baseline, on hand-written receipts."""

import json

import pytest

from docsense.extract.evaluate import evaluate, is_correct, parse_answer
from docsense.extract.matching import FIELDS
from docsense.extract.prompt import SYSTEM, build_messages, format_answer, pick_examples
from docsense.extract.regex_baseline import extract

GOOD = {"company": "BOOK STORE", "date": "25/12/2018", "address": "12 MAIN ROAD, 53200 KL", "total": "33.90"}
TEXT = "BOOK STORE\n12 MAIN ROAD,\n53200 KL\nDATE 25/12/2018\nTOTAL 33.90"


def row(key="r", text=TEXT, **fields):
    return {"key": key, "ocr_text": text, **GOOD, **fields}


# --- answer of the model

@pytest.mark.parametrize("output", [
    json.dumps(GOOD),
    f"```json\n{json.dumps(GOOD, indent=2)}\n```",
    f"Here is the result: {json.dumps(GOOD)} I hope it helps.",
    f"<think>\n\n</think>\n\n{json.dumps(GOOD)}",
    f"<think>The answer could be {{\"company\": 1}}</think>{json.dumps(GOOD)}",
])
def test_valid_answers(output):
    assert parse_answer(output) == GOOD


@pytest.mark.parametrize("output", [
    "", "no json", "{", '{"company": "A"', "[1, 2]",
    json.dumps({**GOOD, "phone": "1"}),
    json.dumps({**GOOD, "total": {"value": 1}}),
    "<think>" + json.dumps(GOOD),  # cut before the end of the thinking
    json.dumps(GOOD).replace("MAIN", r"MA\s"),  # backslash copied from the OCR text, not escaped
])
def test_invalid_answers(output):
    assert parse_answer(output) is None


def test_missing_key_is_scored_as_null_and_counted():
    without_total = {f: v for f, v in GOOD.items() if f != "total"}
    missing = parse_answer(json.dumps(without_total))
    null = parse_answer(json.dumps({**GOOD, "total": None}))
    assert missing == without_total
    assert null == {**GOOD, "total": ""}
    a, b = evaluate([row()], [missing]), evaluate([row()], [null])
    assert (a.pop("missing_keys"), b.pop("missing_keys")) == (1, 0)
    assert a == b  # every other metric is the same
    assert (a["valid_json"], a["all_fields_correct"], a["fields"]["total"]["null_rate"]) == (1, 0, 1)
    assert evaluate([row()], [None])["missing_keys"] == 0  # an invalid JSON is counted elsewhere


def test_null_and_numbers():
    answer = parse_answer(json.dumps({**GOOD, "address": None, "total": 33.9}))
    assert answer["address"] == ""
    assert is_correct("total", "33.90", answer["total"])


# --- comparison of the values

@pytest.mark.parametrize(("field", "expected", "predicted", "correct"), [
    ("total", "33.90", "RM 33,90", True),
    ("total", "RM33.90", "33.9", True),
    ("total", "1,193.00", "1193", True),
    ("total", "33.90", "33.91", False),
    ("total", "33.90", "", False),
    ("total", "33.90", "unknown", False),
    ("date", "25/12/2018", "2018-12-25", True),
    ("date", "25/12/2018", "25.12.18", True),
    ("date", "25/12/2018", "25 Dec 2018", True),
    ("date", "22/12/2017", "22/12/2017 14:03", True),  # the time is ignored
    ("date", "02/02/2017", "02/02/2017 7:31:08 PM", True),
    ("date", "23-03-18", "18:09", False),  # a time alone is not a date
    ("date", "20180304", "04/03/2018", True),
    ("date", "25032018", "25/03/2018", True),
    ("date", "25/12/2018", "26/12/2018", False),
    ("date", "25/12/2018", "25/12/2018 or 26/12/2018", False),
    ("company", "T.A.S LEISURE SDN BHD", "Tas Leisure Sdn. Bhd.", True),
    ("company", "SANYU STATIONERY SHOP", "SANYO STATIONERY SHOP", False),
    ("address", "NO 290, JALAN AIR PANAS, 53200, KL.", "no 290 jalan air panas 53200 kl", True),
    ("address", "NO 290, JALAN AIR PANAS, 53200, KL.", "NO 290, JALAN AIR PANAS, 63200, KL.", False),
])
def test_is_correct(field, expected, predicted, correct):
    assert is_correct(field, expected, predicted) is correct


def test_evaluate():
    rows = [row("1"), row("2"), row("3", text=TEXT.replace("33.90", "38.90")), row("4", address="")]
    predictions = [
        GOOD,
        None,  # invalid JSON: wrong everywhere
        GOOD,  # the total is correct although the OCR misread it
        {**GOOD, "company": "INVENTED NAME LTD"},
    ]
    m = evaluate(rows, predictions)
    assert m["valid_json"] == 0.75
    assert m["fields"]["total"]["accuracy"] == 0.75
    assert m["fields"]["total"]["in_ocr"] == 3
    assert m["fields"]["total"]["accuracy_in_ocr"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["fields"]["total"]["absent_from_ocr"] == pytest.approx(1 / 3, abs=1e-4)
    assert m["fields"]["total"]["absent_and_wrong"] == 0
    assert m["fields"]["company"]["accuracy"] == 0.5
    assert m["fields"]["company"]["absent_and_wrong"] == pytest.approx(1 / 3, abs=1e-4)
    assert m["fields"]["company"]["null_rate"] == 0.25  # the invalid JSON
    assert m["fields"]["company"]["accuracy_when_answered"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["fields"]["address"]["annotated"] == 3
    assert (m["fully_annotated"], m["all_fields_correct"]) == (3, pytest.approx(2 / 3, abs=1e-4))


# --- prompt

def test_zero_shot_prompt():
    messages = build_messages(TEXT)
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[1]["content"].endswith(TEXT)
    assert all(f'"{f}"' in SYSTEM for f in FIELDS)
    assert "never the customer" in SYSTEM
    assert "woon" not in SYSTEM.lower()  # general rule, no name taken from the dataset


def test_few_shot_prompt():
    examples = [row("a"), row("b", company="OTHER SHOP")]
    messages = build_messages("NEW RECEIPT", examples)
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert messages[0] == build_messages("NEW RECEIPT")[0]
    assert messages[-1] == build_messages("NEW RECEIPT")[-1]
    assert parse_answer(messages[2]["content"]) == GOOD


def test_answer_format():
    assert format_answer(row(address="")) == ('{"company": "BOOK STORE", "date": "25/12/2018", '
                                              '"address": null, "total": "33.90"}')


def test_examples_are_readable_and_different():
    rows = [row("missing", total="99.99"), row("no-address", address=""), row("a"), row("same-shop"),
            row("b", text=TEXT.replace("BOOK", "SHOE"), company="SHOE STORE")]
    examples = pick_examples(rows)
    assert {e["company"] for e in examples} == {"BOOK STORE", "SHOE STORE"}
    assert not {"missing", "no-address"} & {e["key"] for e in examples}
    assert pick_examples(rows) == examples
    with pytest.raises(ValueError, match="usable examples"):
        pick_examples(rows[:3])


# --- regex baseline

@pytest.mark.parametrize(("text", "expected_date", "expected_total"), [
    (TEXT, "25/12/2018", "33.90"),
    ("WA10 - 24/72\n19. 04-18 17:39\nSUBTOTAL 99.00\nTotal Incl. GST RM 15,40\nCASH 50.00", "19. 04-18", "15,40"),
    ("ITEM 5.00\nAMOUNT 1,193.00\nCHANGE 0.50", "", "1,193.00"),  # no TOTAL line: largest amount
    ("nothing here", "", ""),
])
def test_regex_baseline(text, expected_date, expected_total):
    result = extract(text)
    assert result["date"] == expected_date
    assert result["total"].replace(" ", "") == expected_total


def test_rates_are_not_rounded_before_display():
    # 163 / 361 = 45.15...%: rounded to 4 digits first (0.4515), it would be displayed 45.1% instead of 45.2%.
    rows = [row(key=str(i)) for i in range(361)]
    predictions = [GOOD] * 163 + [{**GOOD, "company": "OTHER"}] * 198
    accuracy = evaluate(rows, predictions)["fields"]["company"]["accuracy"]
    assert accuracy == 163 / 361
    assert f"{accuracy:.1%}" == "45.2%"
