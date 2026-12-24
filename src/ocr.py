"""Phase 4: Receipt OCR with Tesseract and structured field extraction."""

from __future__ import annotations

import io
import os
import re
import shutil
import uuid
from datetime import date, datetime
from pathlib import Path
from typing import Any

from src.config import (
    ALLOWED_RECEIPT_EXTENSIONS,
    RECEIPTS_DIR,
    TESSERACT_CMD,
)

COMMON_WINDOWS_TESSERACT_PATHS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
]


class UnreadableReceiptError(ValueError):
    """Raised when an uploaded receipt image is invalid, corrupt, or unreadable."""


class OCRUnavailableError(RuntimeError):
    """Raised when pytesseract, Pillow, or the Tesseract binary is missing."""


def _configure_tesseract(pytesseract_mod: Any) -> str | None:
    """Point pytesseract at the Tesseract binary if found."""
    if TESSERACT_CMD and Path(TESSERACT_CMD).exists():
        pytesseract_mod.pytesseract.tesseract_cmd = TESSERACT_CMD
        return TESSERACT_CMD

    on_path = shutil.which("tesseract")
    if on_path:
        pytesseract_mod.pytesseract.tesseract_cmd = on_path
        return on_path

    if os.name == "nt":
        for candidate in COMMON_WINDOWS_TESSERACT_PATHS:
            if Path(candidate).exists():
                pytesseract_mod.pytesseract.tesseract_cmd = candidate
                return candidate
    return None


def check_tesseract_available() -> tuple[bool, str]:
    """Return (is_ready, status_message) for Tesseract OCR."""
    try:
        import pytesseract
    except ImportError:
        return (False, "pytesseract is not installed (`pip install pytesseract Pillow`).")

    binary = _configure_tesseract(pytesseract)
    if not binary:
        return (
            False,
            "Tesseract binary not found. Install Tesseract OCR and add it to PATH "
            "(or set TESSERACT_CMD env var).",
        )
    try:
        version = pytesseract.get_tesseract_version()
        return (True, f"Tesseract ready (v{version})")
    except Exception as exc:
        return (False, f"Tesseract error: {exc}")


def preprocess_receipt_image(image_bytes: bytes) -> Any:
    """Load and enhance a receipt image for cleaner OCR accuracy."""
    try:
        from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError
    except ImportError as exc:
        raise OCRUnavailableError(
            "Pillow is not installed (`pip install Pillow`)."
        ) from exc

    if not image_bytes:
        raise UnreadableReceiptError("Uploaded file is empty.")

    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise UnreadableReceiptError(
            "Could not read the uploaded image. Please upload a valid PNG, JPG, JPEG, or WEBP receipt."
        ) from exc

    # Convert to grayscale, upscale small receipts, boost contrast, gently sharpen.
    img = ImageOps.exif_transpose(img).convert("L")
    width, height = img.size
    if width < 80 or height < 80:
        raise UnreadableReceiptError(
            "Image resolution is too small to read reliably. Upload a clearer receipt photo."
        )
    if width < 1000:
        scale = min(3.0, 1200.0 / max(width, 1))
        img = img.resize((int(width * scale), int(height * scale)))

    img = ImageOps.autocontrast(img)
    img = img.filter(ImageFilter.SHARPEN)
    return img


def extract_text_from_receipt(image_bytes: bytes) -> str:
    """Run Tesseract OCR on receipt image bytes and reject unreadable outputs."""
    try:
        import pytesseract
    except ImportError as exc:
        raise OCRUnavailableError(
            "pytesseract is not installed (`pip install pytesseract Pillow`)."
        ) from exc

    binary = _configure_tesseract(pytesseract)
    if not binary:
        raise OCRUnavailableError(
            "Tesseract OCR binary was not found on your system. Install Tesseract OCR "
            "(see README.md) or enter the expense manually."
        )

    processed = preprocess_receipt_image(image_bytes)
    try:
        raw_text = pytesseract.image_to_string(processed, config="--psm 6")
    except Exception as exc:
        raise UnreadableReceiptError(f"OCR failed while reading the receipt: {exc}") from exc

    cleaned = raw_text.strip()
    alnum_count = sum(1 for ch in cleaned if ch.isalnum())
    if alnum_count < 6:
        raise UnreadableReceiptError(
            "Receipt text appears unreadable or blank. Try a sharper, well-lit photo "
            "or enter the expense details manually."
        )
    return cleaned


_TOTAL_PRIORITY_PATTERNS = [
    re.compile(r"grand\s*total", re.IGNORECASE),
    re.compile(r"net\s*(?:payable|total|amount|amt)", re.IGNORECASE),
    re.compile(r"total\s*(?:payable|amount|amt|due|inr|rs)", re.IGNORECASE),
    re.compile(r"amount\s*paid", re.IGNORECASE),
    re.compile(r"bill\s*amount", re.IGNORECASE),
    re.compile(r"balance\s*due", re.IGNORECASE),
    re.compile(r"\btotal\b", re.IGNORECASE),
]

_IGNORE_TOTAL_WORDS = (
    "sub total",
    "subtotal",
    "sub-total",
    "cgst",
    "sgst",
    "igst",
    "gst",
    "tax",
    "vat",
    "discount",
    "savings",
    "change",
    "qty",
    "items",
)

_MONEY_RE = re.compile(
    r"(?:₹|rs\.?|inr)?\s*([0-9]{1,3}(?:,[0-9]{2,3})*(?:\.[0-9]{1,2})?|[0-9]+(?:\.[0-9]{1,2})?)",
    re.IGNORECASE,
)

_DATE_PATTERNS = [
    (re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"), "%Y-%m-%d"),
    (re.compile(r"\b(\d{2})[/\-.](\d{2})[/\-.](\d{4})\b"), "%d/%m/%Y"),
    (re.compile(r"\b(\d{2})[/\-.](\d{2})[/\-.](\d{2})\b"), "%d/%m/%y"),
    (
        re.compile(
            r"\b(\d{1,2})\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*[\s,]+(\d{4})\b",
            re.IGNORECASE,
        ),
        "%d %b %Y",
    ),
    (
        re.compile(
            r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\s+(\d{1,2})[\s,]+(\d{4})\b",
            re.IGNORECASE,
        ),
        "%b %d %Y",
    ),
]

_CATEGORY_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("Groceries", ("dmart", "bigbasket", "blinkit", "zepto", "instamart", "supermarket", "mart", "kirana", "vegetables", "grocery", "reliance fresh", "more retail")),
    ("Food & Dining", ("swiggy", "zomato", "restaurant", "cafe", "coffee", "starbucks", "bakery", "darshini", "biryani", "pizza", "burger", "barbeque", "kitchen", "hotel", "dining", "chai")),
    ("Healthcare", ("apollo", "medplus", "pharmacy", "chemist", "hospital", "clinic", "diagnostic", "pathology", "tablet", "medicine", "doctor", "dental")),
    ("Transport", ("uber", "ola", "rapido", "metro", "petrol", "diesel", "indian oil", "hpcl", "bpcl", "shell", "fuel", "parking", "toll", "auto")),
    ("Travel", ("indigo", "air india", "vistara", "makemytrip", "irctc", "railway", "train", "flight", "airport", "redbus", "oyo")),
    ("Utilities & Bills", ("bescom", "electricity", "water bill", "broadband", "fibernet", "airtel", "jio", "vi ", "recharge", "gas", "indane", "bharatgas", "power")),
    ("Subscriptions", ("netflix", "spotify", "amazon prime", "hotstar", "youtube premium", "icloud", "subscription", "membership")),
    ("Shopping", ("amazon", "flipkart", "myntra", "ajio", "zudio", "westside", "decathlon", "croma", "ikea", "nykaa", "apparel", "store")),
    ("Entertainment", ("pvr", "inox", "bookmyshow", "cinema", "movie", "multiplex", "concert", "theatre")),
    ("Education", ("udemy", "coursera", "book", "tuition", "college", "academy", "stationery", "exam fee")),
]

_SKIP_VENDOR_PATTERNS = re.compile(
    r"^(tax\s*invoice|invoice|receipt|cash\s*memo|bill\s*of\s*supply|gstin|phone|tel|date|time|table|order|welcome|thank)",
    re.IGNORECASE,
)


def _extract_amount(lines: list[str]) -> tuple[float | None, list[str]]:
    warnings: list[str] = []

    # Pass 1: priority "total" lines
    for pat in _TOTAL_PRIORITY_PATTERNS:
        candidates: list[float] = []
        for line in lines:
            low = line.lower()
            if not pat.search(line):
                continue
            if pat.pattern == r"\btotal\b" and any(w in low for w in _IGNORE_TOTAL_WORDS):
                continue
            # Ignore phone numbers or invoice numbers without decimal/currency cues
            for m in _MONEY_RE.finditer(line):
                raw = m.group(1).replace(",", "")
                try:
                    val = float(raw)
                except ValueError:
                    continue
                if 1.0 <= val <= 1_000_000.0:
                    candidates.append(round(val, 2))
        if candidates:
            return (max(candidates), warnings)

    # Pass 2: fallback — largest explicit currency-prefixed number (₹ / Rs / INR)
    currency_nums: list[float] = []
    explicit_re = re.compile(
        r"(?:₹|rs\.?|inr)\s*([0-9]{1,3}(?:,[0-9]{2,3})*(?:\.[0-9]{1,2})?|[0-9]+(?:\.[0-9]{1,2})?)",
        re.IGNORECASE,
    )
    for line in lines:
        for m in explicit_re.finditer(line):
            try:
                val = float(m.group(1).replace(",", ""))
            except ValueError:
                continue
            if 1.0 <= val <= 1_000_000.0:
                currency_nums.append(round(val, 2))
    if currency_nums:
        warnings.append("Total label not found — picked the largest ₹/Rs amount. Please confirm.")
        return (max(currency_nums), warnings)

    warnings.append("Could not detect total amount reliably. Please enter it manually.")
    return (None, warnings)


def _extract_date(text: str) -> tuple[str | None, list[str]]:
    warnings: list[str] = []
    for regex, fmt in _DATE_PATTERNS:
        match = regex.search(text)
        if not match:
            continue
        if fmt == "%Y-%m-%d":
            candidate = f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
        elif fmt in ("%d/%m/%Y", "%d/%m/%y"):
            candidate = f"{match.group(1)}/{match.group(2)}/{match.group(3)}"
        elif fmt == "%d %b %Y":
            mon = match.group(2)[:3].title()
            candidate = f"{match.group(1)} {mon} {match.group(3)}"
        else:
            mon = match.group(1)[:3].title()
            candidate = f"{mon} {match.group(2)} {match.group(3)}"
        try:
            parsed = datetime.strptime(candidate, fmt).date()
            if 2015 <= parsed.year <= date.today().year + 1:
                return (parsed.isoformat(), warnings)
        except ValueError:
            continue

    warnings.append("Could not detect receipt date — defaulted to today. Please confirm.")
    return (None, warnings)


def _extract_vendor_note(lines: list[str]) -> str:
    for line in lines[:6]:
        cleaned = " ".join(line.split()).strip(" -:*#|")
        if len(cleaned) < 3:
            continue
        if _SKIP_VENDOR_PATTERNS.match(cleaned):
            continue
        # Skip mostly numeric lines (phone/PIN/bill ID)
        alpha = sum(1 for c in cleaned if c.isalpha())
        if alpha < 3:
            continue
        return cleaned[:120]
    return ""


def _suggest_category(text: str) -> str:
    low = text.lower()
    for category, keywords in _CATEGORY_KEYWORDS:
        if any(kw in low for kw in keywords):
            return category
    return "Other"


def parse_receipt_fields(ocr_text: str) -> dict[str, Any]:
    """Extract editable expense field suggestions from raw OCR text."""
    if not (ocr_text or "").strip():
        raise UnreadableReceiptError("OCR produced empty text from the receipt.")

    lines = [line.strip() for line in ocr_text.splitlines() if line.strip()]
    amount, amt_warnings = _extract_amount(lines)
    detected_date, date_warnings = _extract_date(ocr_text)
    vendor = _extract_vendor_note(lines)
    category = _suggest_category(ocr_text)

    warnings = amt_warnings + date_warnings
    if not vendor:
        warnings.append("Could not identify merchant name — please add a short note.")

    return {
        "amount": amount,
        "expense_date": detected_date or date.today().isoformat(),
        "date_detected": detected_date is not None,
        "category": category,
        "note": f"Receipt: {vendor}" if vendor else "",
        "tag": "receipt",
        "warnings": warnings,
    }


def save_receipt_image(image_bytes: bytes, original_filename: str) -> str:
    """Persist uploaded receipt image inside data/receipts/ and return its relative path."""
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    ext = Path(original_filename).suffix.lower().lstrip(".")
    if ext not in ALLOWED_RECEIPT_EXTENSIONS:
        ext = "png"
    filename = f"receipt_{uuid.uuid4().hex[:12]}.{ext}"
    dest = RECEIPTS_DIR / filename
    dest.write_bytes(image_bytes)
    return str(dest)
