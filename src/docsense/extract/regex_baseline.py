"""Baseline without AI: date and total extracted with simple rules."""

import re
from datetime import date

from docsense.extract.evaluate import parse_amount
from docsense.extract.matching import dates_in

FIELDS = ["date", "total"]
AMOUNT = r"(?<!\d)(?<!\d[.,])\d{1,3}(?:,?\d{3})*[ \t]?[.,][ \t]?\d{2}(?![.,]?\d)"
NOT_THE_TOTAL = r"SUB|EXCL|QTY|QUANTITY|ITEM|DISCOUNT"


def extract_date(text):
    """First date of the text that is not in the future (a misread code can look like a date)."""
    places = [place for d, place in dates_in(text).items() if date(2000, 1, 1) <= d <= date.today()]
    if not places:
        return ""
    start, end = min(places)
    return text[start:end]


def extract_total(text):
    """Largest amount of the TOTAL lines (subtotals excluded), else largest amount of the text."""
    lines = [line for line in text.upper().splitlines()
             if "TOTAL" in line and not re.search(NOT_THE_TOTAL, line)]
    amounts = re.findall(AMOUNT, "\n".join(lines)) or re.findall(AMOUNT, text)
    return max(amounts, key=parse_amount, default="")


def extract(text):
    return {"date": extract_date(text), "total": extract_total(text)}
