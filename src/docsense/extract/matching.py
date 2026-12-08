"""Is an expected value written in the OCR text? Strict and soft rules (see docs/ocr.md)."""

import re
from datetime import date

from rapidfuzz import fuzz

FIELDS = ["company", "date", "address", "total"]
THRESHOLD = 90  # minimum similarity (0-100) for company and address
MONTHS = ["JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE", "JULY", "AUGUST", "SEPTEMBER",
          "OCTOBER", "NOVEMBER", "DECEMBER"]
MONTH = "(" + "|".join(f"{m}|{m[:3]}" for m in MONTHS) + ")"
YEAR = r"(\d{4}|\d{2})(?!\d)"


def normalize(text):
    """Upper case; any run of spaces, tabs or line breaks becomes one space."""
    return " ".join(text.upper().split())


def is_found(field, expected, text):
    """Is the expected value written in the OCR text, after normalization?"""
    expected, text = normalize(expected), normalize(text)
    if field == "total":
        # The amount must stand alone: no 9.00 inside 19.00 or 9.001, no 193.00 inside 1,193.00.
        return re.search(rf"(?<!\d)(?<!\d[.,]){re.escape(expected)}(?![.,]?\d)", text) is not None
    return expected in text


def split_amount(text):
    """Units and cents of an amount: "RM 1,193.50" -> (1193, "50"), or None."""
    digits = re.sub(r"[^\d.,]", "", text)  # drops the currency and the spaces
    m = re.fullmatch(r"([\d.,]*?\d)(?:[.,](\d{1,2}))?", digits)
    return (int(re.sub(r"[.,]", "", m.group(1))), m.group(2)) if m else None


# Each rule below returns the exact place (start, end) of what it accepts in the OCR text, or None.


def find_amount(expected, text):
    """33.90 is found in "33,90" or "33. 90", 1193.00 in "1,193.00"; still not 9.00 in "19.00"."""
    amount = split_amount(expected)
    if amount is None:
        return None
    units = f"{amount[0]:,}".replace(",", "[ .,]{0,2}")  # 1193 -> 1?193
    cents = rf"[ \t]?[.,][ \t]?{amount[1]}" if amount[1] else ""
    found = re.search(rf"(?<!\d)(?<!\d[.,]){units}{cents}(?![.,]?\d)", text)
    return found.span() if found else None


def dates_in(text):
    """Every date written in the text, with its place: {date: (start, end)}.

    Day first (25/12/2018), month first only if day first is impossible.
    """
    found = {}

    def add(year, month, day, match):
        try:
            value = date(int(year) + (2000 if len(year) == 2 else 0), int(month), int(day))
        except ValueError:  # not a real date
            return False
        found.setdefault(value, match.span())
        return True

    sep = r"\s?[/.-]\s?"
    for match in re.finditer(rf"(?<!\d)(\d{{1,2}}){sep}(\d{{1,2}}){sep}{YEAR}", text):
        d, m, y = match.groups()
        if not add(y, m, d, match):
            add(y, d, m, match)
    for match in re.finditer(rf"(?<!\d)(\d{{4}}){sep}(\d{{1,2}}){sep}(\d{{1,2}})(?!\d)", text):
        y, m, d = match.groups()
        add(y, m, d, match)
    gap = r"[\s/.,'-]{0,3}"
    month_number = {name: i for i, full in enumerate(MONTHS, 1) for name in (full, full[:3])}
    for match in re.finditer(rf"(?<!\d)(\d{{1,2}}){gap}{MONTH}{gap}{YEAR}", text, re.IGNORECASE):
        d, m, y = match.groups()
        add(y, month_number[m.upper()], d, match)
    for match in re.finditer(rf"\b{MONTH}{gap}(\d{{1,2}})[\s,]{{1,3}}{YEAR}", text, re.IGNORECASE):
        m, d, y = match.groups()
        add(y, month_number[m.upper()], d, match)
    return found


def find_date(expected, text):
    in_text = dates_in(text)
    return next((in_text[d] for d in dates_in(expected) if d in in_text), None)


def compact(text):
    """Letters and digits only, in upper case, and the position of each one in the original text."""
    kept = [(c, i) for i, char in enumerate(text) for c in char.upper() if c.isalnum()]
    return "".join(c for c, _ in kept), [i for _, i in kept]


def best_passage(expected, text):
    """Passage of the whole OCR text (line breaks ignored) most similar to the whole expected value.

    Returns the similarity (0-100) and the place of the passage.
    """
    expected, _ = compact(expected)
    text, positions = compact(text)
    if not expected or not text:
        return 0, None
    # partial_ratio slides the shorter string along the longer one. It must be the expected value:
    # otherwise a short OCR text found inside the expected value would score 100.
    if len(text) < len(expected):
        return fuzz.ratio(expected, text), (positions[0], positions[-1] + 1)
    a = fuzz.partial_ratio_alignment(expected, text)
    return a.score, (positions[a.dest_start], positions[a.dest_end - 1] + 1)


def find_soft(field, expected, text, threshold=THRESHOLD):
    """Place of the value accepted by the soft rule of the field, or None."""
    if field == "total":
        return find_amount(expected, text)
    if field == "date":
        return find_date(expected, text)
    score, place = best_passage(expected, text)
    return place if score >= threshold else None


def is_found_soft(field, expected, text, threshold=THRESHOLD):
    return is_found(field, expected, text) or find_soft(field, expected, text, threshold) is not None


def show(text, place, around=15):
    """The passage between >> and <<, with a few characters around it."""
    start, end = place
    return repr(f"{text[max(0, start - around):start]}>>{text[start:end]}<<{text[end:end + around]}")


def what_was_read(field, expected, text):
    """For a value that is not found: what the OCR text contains instead."""
    if field == "date":
        return f"dates read: {[show(text, place, around=0) for place in dates_in(text).values()]}"
    if field == "total":
        return f"amounts read: {re.findall(r'[0-9]+[ ]?[.,][ ]?[0-9]{2}(?![0-9])', text)}"
    score, place = best_passage(expected, text)
    return f"best passage ({score:.0f}): {show(text, place) if place else None}"
