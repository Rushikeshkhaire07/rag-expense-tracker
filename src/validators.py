"""Input validation and INR currency formatting helpers."""

from __future__ import annotations

import math
from datetime import date, datetime
from typing import Any

from src.config import (
    CURRENCY_SYMBOL,
    DEFAULT_CATEGORIES,
    MAX_AMOUNT,
    MAX_NOTE_LENGTH,
    MAX_TAG_LENGTH,
)


def format_inr(amount: float | int) -> str:
    """Format a number using Indian numbering system with the ₹ symbol.

    Example: 125450.5 -> '₹1,25,450.50', -500 -> '-₹500.00'
    """
    value = float(amount)
    sign = "-" if value < 0 else ""
    abs_val = abs(value)
    whole_str, frac_str = f"{abs_val:.2f}".split(".")

    if len(whole_str) > 3:
        last_three = whole_str[-3:]
        rest = whole_str[:-3]
        groups = []
        while len(rest) > 2:
            groups.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.insert(0, rest)
        formatted_whole = ",".join(groups) + "," + last_three
    else:
        formatted_whole = whole_str

    return f"{sign}{CURRENCY_SYMBOL}{formatted_whole}.{frac_str}"


def validate_amount(raw_amount: Any) -> float:
    """Validate and normalize an expense amount to 2 decimal places."""
    if raw_amount is None or (isinstance(raw_amount, str) and not raw_amount.strip()):
        raise ValueError("Amount is required.")

    if isinstance(raw_amount, str):
        cleaned = raw_amount.strip().replace(CURRENCY_SYMBOL, "").replace(",", "")
        try:
            value = float(cleaned)
        except ValueError as exc:
            raise ValueError("Amount must be a valid number.") from exc
    else:
        try:
            value = float(raw_amount)
        except (TypeError, ValueError) as exc:
            raise ValueError("Amount must be a valid number.") from exc

    if not math.isfinite(value):
        raise ValueError("Amount must be a finite number.")
    if value <= 0:
        raise ValueError(f"Amount must be greater than {CURRENCY_SYMBOL}0.")
    if value > MAX_AMOUNT:
        raise ValueError(
            f"Amount exceeds maximum allowed value ({format_inr(MAX_AMOUNT)})."
        )

    return round(value, 2)


def validate_category(category: Any) -> str:
    """Validate expense category text."""
    if not isinstance(category, str) or not category.strip():
        raise ValueError("Category is required.")
    cleaned = category.strip()
    if len(cleaned) > 60:
        raise ValueError("Category must be 60 characters or fewer.")
    return cleaned


def validate_date(raw_date: Any) -> str:
    """Validate and return an ISO date string (YYYY-MM-DD)."""
    if raw_date is None:
        raise ValueError("Date is required.")
    if isinstance(raw_date, datetime):
        return raw_date.date().isoformat()
    if isinstance(raw_date, date):
        return raw_date.isoformat()
    if isinstance(raw_date, str):
        cleaned = raw_date.strip()
        if not cleaned:
            raise ValueError("Date is required.")
        try:
            parsed = date.fromisoformat(cleaned)
        except ValueError as exc:
            raise ValueError("Date must be in YYYY-MM-DD format.") from exc
        return parsed.isoformat()
    raise ValueError("Date must be a valid date or YYYY-MM-DD string.")


def validate_note(note: Any, *, required: bool = False) -> str:
    """Clean and validate an expense note."""
    if note is None:
        cleaned = ""
    elif isinstance(note, str):
        cleaned = " ".join(note.split())
    else:
        raise ValueError("Note must be text.")

    if required and not cleaned:
        raise ValueError("Note is required.")
    if len(cleaned) > MAX_NOTE_LENGTH:
        raise ValueError(f"Note must be {MAX_NOTE_LENGTH} characters or fewer.")
    return cleaned


def validate_tag(tag: Any) -> str:
    """Clean and validate an optional expense tag."""
    if tag is None:
        return ""
    if not isinstance(tag, str):
        raise ValueError("Tag must be text.")
    cleaned = tag.strip().lstrip("#").lower()
    if len(cleaned) > MAX_TAG_LENGTH:
        raise ValueError(f"Tag must be {MAX_TAG_LENGTH} characters or fewer.")
    return cleaned


def validate_expense_payload(
    amount: Any,
    category: Any,
    expense_date: Any,
    note: Any = "",
    tag: Any = "",
    receipt_text: Any = "",
    receipt_path: Any = "",
) -> dict[str, Any]:
    """Validate all fields for creating or updating an expense."""
    clean_receipt_text = (
        str(receipt_text).strip() if receipt_text is not None else ""
    )
    clean_receipt_path = (
        str(receipt_path).strip() if receipt_path is not None else ""
    )
    return {
        "amount": validate_amount(amount),
        "category": validate_category(category),
        "expense_date": validate_date(expense_date),
        "note": validate_note(note, required=False),
        "tag": validate_tag(tag),
        "receipt_text": clean_receipt_text,
        "receipt_path": clean_receipt_path,
    }


def get_category_options(existing_categories: list[str] | None = None) -> list[str]:
    """Merge default categories with any custom categories already in the DB."""
    merged = list(DEFAULT_CATEGORIES)
    if existing_categories:
        seen = {c.lower() for c in merged}
        for cat in existing_categories:
            if cat and cat.lower() not in seen:
                merged.append(cat)
                seen.add(cat.lower())
    return merged
