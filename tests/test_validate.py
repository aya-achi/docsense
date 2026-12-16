"""Pydantic validation of the LLM fields, and its measure on saved predictions (no model, no download)."""

import json
from datetime import date

import measure_validation
import pytest

from docsense.validate.schema import CheckedReceipt, check_field, check_receipt

TODAY = date(2026, 12, 16)


@pytest.mark.parametrize(("raw", "iso"), [
    ("22/12/2017 14:03", "2017-12-22"),  # the time is ignored
    ("02/02/2017 7:31:08 PM", "2017-02-02"),
    ("14/MAY/2017", "2017-05-14"),
    ("11 Apr 2018", "2018-04-11"),
    ("25.12.18", "2018-12-25"),  # two-digit year: 20xx
    ("28-03- 18 18:05", "2018-03-28"),
    ("20180304", "2018-03-04"),
    ("2018-12-25", "2018-12-25"),
    ("03/04/2018", "2018-04-03"),  # day first: Malaysian receipts
    ("12/25/2018", "2018-12-25"),  # month first only when day first is impossible
])
def test_dates_accepted_in_iso(raw, iso):
    field = check_field("date", raw, TODAY)
    assert (field.status, field.value, field.raw) == ("ok", iso, raw)


@pytest.mark.parametrize(("raw", "reason"), [
    ("19/88/2017", "no valid calendar date"),
    ("2020-02-31", "no valid calendar date"),
    ("18:09", "no valid calendar date"),  # a time alone is not a date
    ("20:19: 60", "no valid calendar date"),
    ("Date Ot", "no valid calendar date"),
    ("25/12/2018 or 26/12/2018", "several dates"),
    ("31/12/1999", "out of the range"),
    ("01/01/2027", "out of the range"),  # after the reference day
])
def test_dates_rejected(raw, reason):
    field = check_field("date", raw, TODAY)
    assert (field.status, field.value) == ("rejected", None)
    assert reason in field.reason


@pytest.mark.parametrize(("raw", "value"), [
    ("RM 33,90", "33.90"), ("33.9", "33.90"), ("1,193.00", "1193.00"), ("$8.20", "8.20"), ("12", "12.00"),
    (" rm7.70 ", "7.70"),
])
def test_totals_accepted_without_currency(raw, value):
    assert check_field("total", raw).value == value


@pytest.mark.parametrize(("raw", "reason"), [
    ("27. a", "not an amount"), ("-5.00", "negative"), ("0.00", "zero"), ("33.905", "at most 2 decimals"),
    ("33.90 or 34.00", "not an amount"), ("RM", "not an amount"),
])
def test_totals_rejected(raw, reason):
    field = check_field("total", raw)
    assert field.status == "rejected"
    assert reason in field.reason


def test_text_fields():
    assert check_field("company", "  MR. D.I.Y.\n (M)   SDN BHD ").value == "MR. D.I.Y. (M) SDN BHD"
    assert check_field("address", "- . -").status == "rejected"


@pytest.mark.parametrize("raw", [None, "", "   \n"])
def test_empty_fields_are_absent(raw):
    field = check_field("company", raw)
    assert (field.status, field.value, field.reason) == ("absent", None, None)


def test_receipt_and_needs_review():
    good = {"company": "SHOP", "date": "25/12/2018", "address": "12 MAIN ROAD", "total": "RM 33,90"}
    receipt = check_receipt(good, TODAY)
    assert isinstance(receipt, CheckedReceipt)
    assert not receipt.needs_review
    assert receipt.model_dump()["needs_review"] is False
    assert receipt.date.value == "2018-12-25"
    assert check_receipt({**good, "total": "27. a"}, TODAY).needs_review  # rejected
    assert check_receipt({k: v for k, v in good.items() if k != "address"}, TODAY).needs_review  # missing key
    invalid = check_receipt(None, TODAY)  # answer that was not valid JSON
    assert invalid.needs_review and invalid.company.status == "absent"


def make_row(i, **changes):
    row = {"key": f"r{i}", "company": "SHOP", "date": "25/12/2018", "address": "12 MAIN ROAD", "total": "33.90",
           "ocr_text": "SHOP\n12 MAIN ROAD\nDATE 25/12/2018 18:09\nTOTAL RM 33.90"}
    return {**row, **changes}


def test_measure():
    rows = [make_row(i) for i in range(4)]
    good = {"company": "SHOP", "date": "25/12/2018", "address": "12 MAIN ROAD", "total": "RM 33.90"}
    predictions = [good, {**good, "date": "18:09"}, {**good, "total": "-33.90"}, None]
    result, _ = measure_validation.measure(rows, predictions)
    date_field, total = result["fields"]["date"], result["fields"]["total"]
    assert (date_field["rejected"], date_field["rejected_wrong"], date_field["rejected_right"]) == (1, 1, 0)
    assert (total["rejected"], total["rejected_right"]) == (1, 1)  # "-33.90" reads as 33.90: a right value is lost
    assert date_field["before"]["accuracy_when_answered"] == 2 / 3
    assert date_field["after"]["accuracy_when_answered"] == 1
    assert total["after"]["accuracy"] == 2 / 4  # receipt 2 rejected, receipt 3 invalid JSON
    assert result["needs_review"] == 3 / 4
    assert result["standard_form_changes_correctness"] == 0


def test_test_split_only_once(tmp_path, monkeypatch):
    rows = [make_row(i) for i in range(3)]
    monkeypatch.setattr(measure_validation, "load_split_cached", lambda repo, split: rows)
    lines = "".join(json.dumps({"key": r["key"], "predicted": {f: r[f] for f in ["company", "date", "address", "total"]}})
                    + "\n" for r in rows)
    for name in ["few_shot", "fine_tuned"]:
        for split in ["validation", "test"]:
            (tmp_path / f"{name}_{split}.jsonl").write_text(lines, encoding="utf-8")
    monkeypatch.setattr(measure_validation, "MODELS", {n: str(tmp_path / f"{n}_{{split}}.jsonl")
                                                       for n in ["few_shot", "fine_tuned"]})
    out = ["--out", str(tmp_path / "out")]
    with pytest.raises(SystemExit, match="validation first"):
        measure_validation.main(["--split", "test", *out])
    measure_validation.main(["--split", "validation", *out])
    assert (tmp_path / "out/rejected_examples.txt").exists()
    measure_validation.main(["--split", "test", *out])
    assert json.loads((tmp_path / "out/test.json").read_text(encoding="utf-8"))["fine_tuned"]["needs_review"] == 0
    with pytest.raises(SystemExit, match="only once"):
        measure_validation.main(["--split", "test", *out])


def test_split_is_downloaded_once(tmp_path, monkeypatch):
    from docsense.extract import data

    calls = []
    monkeypatch.setattr(data, "load_split", lambda repo, split: calls.append(split) or [make_row(1)])
    first = data.load_split_cached("repo", "test", tmp_path)
    second = data.load_split_cached("repo", "test", tmp_path)
    assert first == second == [make_row(1)]
    assert calls == ["test"]
