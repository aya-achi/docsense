"""Check the fields extracted by the LLM. A value is accepted or rejected, never corrected.

Each field gets a status:
- ok: the value follows the rules, it is returned in a standard form (date in ISO format, total without currency);
- absent: the LLM gave no value (null, empty or missing key, or an answer that is not valid JSON);
- rejected: the LLM gave a value that breaks a rule; the reason is kept.
"""

import re
from datetime import date
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    TypeAdapter,
    ValidationError,
    ValidationInfo,
    computed_field,
)

from docsense.extract.evaluate import parse_date
from docsense.extract.matching import FIELDS, dates_in

FIRST_DAY = date(2000, 1, 1)  # a receipt printed by a cash register, and two-digit years are read 20xx
# An optional currency, units (1,193 or 1193) and at most 2 decimals after "." or ",".
AMOUNT = re.compile(r"(?:RM|MYR|\$)?\s*(\d{1,3}(?:,\d{3})+|\d+)(?:[.,](\d{1,2}))?", re.IGNORECASE)


def clean_text(value: str) -> str:
    """Company and address: spaces normalized, and at least one letter or digit."""
    value = " ".join(value.split())
    if not any(c.isalnum() for c in value):
        raise ValueError("no letter or digit")
    return value


def clean_date(value: str, info: ValidationInfo) -> str:
    """Exactly one real calendar date, day before month (Malaysian receipts), returned as YYYY-MM-DD.

    A time written after the date is ignored. A time alone, or text without a date, is rejected.
    """
    found = parse_date(value)
    if found is None:
        raise ValueError("several dates" if len(dates_in(value)) > 1 else "no valid calendar date")
    today = (info.context or {}).get("today", date.today())
    if not FIRST_DAY <= found <= today:
        raise ValueError(f"date out of the range {FIRST_DAY} to {today}")
    return found.isoformat()


def clean_total(value: str) -> str:
    """A positive amount with at most 2 decimals, returned without currency: "RM 33,90" -> "33.90"."""
    value = value.strip()
    if value.startswith("-"):
        raise ValueError("negative amount")
    match = AMOUNT.fullmatch(value)
    if match is None:
        raise ValueError("not an amount with at most 2 decimals")
    units, cents = match.groups()
    amount = Decimal(f"{units.replace(',', '')}.{cents or 0}")
    if amount <= 0:
        raise ValueError("amount is zero")
    return f"{amount:.2f}"


RULES = {
    "company": TypeAdapter(Annotated[str, AfterValidator(clean_text)]),
    "date": TypeAdapter(Annotated[str, AfterValidator(clean_date)]),
    "address": TypeAdapter(Annotated[str, AfterValidator(clean_text)]),
    "total": TypeAdapter(Annotated[str, AfterValidator(clean_total)]),
}


class CheckedField(BaseModel):
    value: str | None  # the validated value, None if absent or rejected
    raw: str | None  # what the LLM wrote
    status: Literal["ok", "absent", "rejected"]
    reason: str | None = None  # why it was rejected


class CheckedReceipt(BaseModel):
    company: CheckedField
    date: CheckedField
    address: CheckedField
    total: CheckedField

    @computed_field
    @property
    def needs_review(self) -> bool:
        """A person must look at the receipt if one field is not ok."""
        return any(getattr(self, f).status != "ok" for f in FIELDS)


def check_field(field, raw, today=None):
    if raw is None or not str(raw).strip():
        return CheckedField(value=None, raw=raw, status="absent")
    context = {"today": today} if today else None
    try:
        value = RULES[field].validate_python(str(raw), context=context)
    except ValidationError as e:
        reason = e.errors()[0]["msg"].removeprefix("Value error, ")
        return CheckedField(value=None, raw=raw, status="rejected", reason=reason)
    return CheckedField(value=value, raw=raw, status="ok")


def check_receipt(answer, today=None):
    """answer: the fields read from the LLM answer (parse_answer), or None if it was not valid JSON."""
    answer = answer or {}
    return CheckedReceipt(**{f: check_field(f, answer.get(f), today) for f in FIELDS})
