"""Soft measure on hand-written texts (nothing is downloaded)."""

import json

import measure_ocr
import pytest
from measure_ocr import false_matches, main, measure

from docsense.extract.matching import dates_in, find_soft, is_found_soft, show


def row(key, text, company="", date="", address="", total=""):
    return {"key": key, "ocr_text": text, "company": company, "date": date, "address": address, "total": total}


@pytest.mark.parametrize(("expected", "text", "found"), [
    ("33.90", "TOTAL 33,90", True),
    ("33.90", "TOTAL 33. 90", True),
    ("RM 33.90", "TOTAL 33.90", True),
    ("1193.00", "TOTAL 1,193.00", True),
    ("1,193.00", "TOTAL 1193,00", True),
    ("80.90", "TOTAL 60.90 8091", False),  # misread digits are not accepted
    ("9.00", "TOTAL 19,00", False),
    ("193.00", "TOTAL 1,193.00", False),
    ("9.00", "QTY 2 9,00", True),
    ("9.00", "TOTAL 9,001", False),
    ("0.50", "TOTAL 0,50", True),
    ("n/a", "TOTAL 9.00", False),
])
def test_total(expected, text, found):
    assert is_found_soft("total", expected, text) is found


@pytest.mark.parametrize("text", [
    "25/12/2018", "25-12-2018", "25.12.18", "25 / 12 / 2018 8:13 PM", "2018-12-25", "12/25/2018",
    "25 DEC 2018", "25-Dec-18", "25DEC2018", "December 25, 2018",
])
def test_same_date_in_other_formats(text):
    assert is_found_soft("date", "25/12/2018", f"DATE: {text}")


@pytest.mark.parametrize("text", ["26/12/2018", "25/12/2017", "TEL 03-87686092", "45/45/2018"])
def test_other_dates_are_refused(text):
    assert not is_found_soft("date", "25/12/2018", text)


def test_day_comes_first():
    assert {str(d) for d in dates_in("03/04/2018")} == {"2018-04-03"}
    assert dates_in("125/12/2018") == {}


@pytest.mark.parametrize(("expected", "text", "found"), [
    ("T.A.S LEISURE SDN BHD", "TAS LEISURE SDN. BHD.", True),
    ("INDAH GIFT & HOME DECO", "tan woon yann\nINDAH GIFT & HOME DEC0", True),  # one wrong character
    ("INDAH GIFT & HOME DECO", "BOOK TA .K (TAMAN DAYA) SDN BHD", False),
    ("INDAH GIFT & HOME DECO", "I", False),  # a very short text must not match
    ("INDAH GIFT & HOME DECO", "", False),
])
def test_company(expected, text, found):
    assert is_found_soft("company", expected, text) is found


AIK_HUAT = "AIK HUAT HARDWARE ENTERPRISE (SETIA ALAM) SDN BHD"


@pytest.mark.parametrize("text", [
    "AIK HUAT HARDWARE",  # shorter than the expected value
    "AIK HUAT HARDWARE\nNO. 17-G, JALAN SETIA INDAH (X) U13/X\nTAX INVOICE\nTOTAL 24.00 CASH 30.00",
])
def test_a_part_of_the_company_is_not_enough(text):
    assert not is_found_soft("company", AIK_HUAT, text)


def test_company_on_several_lines():
    text = "tan woon yann\nAIK HUAT HARDWARE\nENTERPRISE (SETIA\nALAM) SDN BHD\nTAX INVOICE"
    start, end = find_soft("company", AIK_HUAT, text)
    assert text[start:end] == "AIK HUAT HARDWARE\nENTERPRISE (SETIA\nALAM) SDN BHD"


@pytest.mark.parametrize(("field", "expected", "text", "passage"), [
    ("date", "19-04-18", "WA10 - 24/72\n19. 04-18 17:39", "19. 04-18"),
    ("date", "25/12/2018", "DATE 25 Dec 2018 8:13", "25 Dec 2018"),
    ("total", "33.90", "CHANGE 6.00\nTOTAL 33, 90 CASH", "33, 90"),
    ("company", "SANYU STATIONERY SHOP", "X\nSANYO STATIONERY SHOP\nNO. 31G", "SANYO STATIONERY SHOP"),
])
def test_exact_passage(field, expected, text, passage):
    start, end = find_soft(field, expected, text)
    assert text[start:end] == passage
    assert f">>{passage}<<" in show(text, (start, end))


def test_measure_and_false_matches():
    rows = [row("1", "BOOK STORE 33,90", company="BOOK STORE", total="33.90"),
            row("2", "GARDEN CENTER 12.00", company="GARDEN CENTER", total="12.00")]
    m = measure(rows)
    assert (m["total"]["strict"], m["total"]["soft"]) == (1, 2)
    assert m["address"]["annotated"] == 0
    assert false_matches(rows, "company", seed=1)[0] == []


def test_test_split_is_read_only_with_final(tmp_path, monkeypatch, capsys):
    loaded = []

    def fake_load(repo_id, split):
        loaded.append(split)
        return [row(f"{split}{i}", "BOOK STORE 25-12-2018 33,90", "BOOK STORE", "25/12/2018", "", "33.90")
                for i in range(3)]

    monkeypatch.setattr(measure_ocr, "load_split", fake_load)
    out = tmp_path / "coverage.json"
    main(["--out", str(out)])
    assert loaded == ["train", "validation"]
    loaded.clear()
    capsys.readouterr()
    main(["--final", "--out", str(out)])
    assert loaded == ["train", "validation", "test"]
    assert "expected:" not in capsys.readouterr().out  # no receipt is shown
    test = json.loads(out.read_text(encoding="utf-8"))["coverage"]["test"]
    assert (test["total"]["strict_percent"], test["total"]["soft_percent"]) == (0.0, 100.0)
