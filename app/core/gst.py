"""GST (India) reference data and field validators for e-invoicing.

Implements the format rules from the GST e-invoice schema (INV-01):

  - GSTIN: 15 characters — 2-digit state code, 10-character PAN, entity
    number, default ``Z``, and a mod-36 check character.
  - State codes: the enumerated list published by GSTN.
  - Pincode: 6 digits, first digit non-zero.
  - HSN/SAC: 4 to 8 digits.
  - Dates: the IRP expects ``DD/MM/YYYY``; the API stores ``YYYY-MM-DD``.
"""

from __future__ import annotations

import hashlib
import re
from datetime import date

# ── Reference data ─────────────────────────────────────────────────────────

GST_STATE_CODES: dict[str, str] = {
    "01": "Jammu and Kashmir",
    "02": "Himachal Pradesh",
    "03": "Punjab",
    "04": "Chandigarh",
    "05": "Uttarakhand",
    "06": "Haryana",
    "07": "Delhi",
    "08": "Rajasthan",
    "09": "Uttar Pradesh",
    "10": "Bihar",
    "11": "Sikkim",
    "12": "Arunachal Pradesh",
    "13": "Nagaland",
    "14": "Manipur",
    "15": "Mizoram",
    "16": "Tripura",
    "17": "Meghalaya",
    "18": "Assam",
    "19": "West Bengal",
    "20": "Jharkhand",
    "21": "Odisha",
    "22": "Chhattisgarh",
    "23": "Madhya Pradesh",
    "24": "Gujarat",
    "26": "Dadra and Nagar Haveli and Daman and Diu",
    "27": "Maharashtra",
    "29": "Karnataka",
    "30": "Goa",
    "31": "Lakshadweep",
    "32": "Kerala",
    "33": "Tamil Nadu",
    "34": "Puducherry",
    "35": "Andaman and Nicobar Islands",
    "36": "Telangana",
    "37": "Andhra Pradesh",
    "38": "Ladakh",
    "96": "Other Country",
    "97": "Other Territory",
}

EXPORT_STATE_CODE = "96"
EXPORT_PINCODE = "999999"
UNREGISTERED_GSTIN = "URP"

# Maximum lengths from the e-invoice schema.
MAX_DOCUMENT_NUMBER_LENGTH = 16
MAX_ITEM_DESCRIPTION_LENGTH = 300
MAX_LEGAL_NAME_LENGTH = 100
MAX_ADDRESS_LENGTH = 100
MAX_LOCATION_LENGTH = 50
MAX_LINE_ITEMS = 1000
IRN_LENGTH = 64

_GSTIN_RE = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
_PINCODE_RE = re.compile(r"^[1-9][0-9]{5}$")
_HSN_RE = re.compile(r"^[0-9]{4,8}$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_BASE36 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


# ── GSTIN ──────────────────────────────────────────────────────────────────


def gstin_check_character(first_fourteen: str) -> str:
    """Computes the mod-36 check character for the first 14 GSTIN characters.

    Each character is converted to its base-36 value and multiplied by an
    alternating factor of 1 and 2.  The digits of each product (in base 36)
    are summed, and the check character is ``(36 - sum % 36) % 36``.

    Args:
        first_fourteen: The GSTIN without its final check character.

    Returns:
        The single check character.
    """
    total = 0
    factor = 1
    for char in first_fourteen:
        code = _BASE36.index(char)
        product = code * factor
        total += product // 36 + product % 36
        factor = 2 if factor == 1 else 1
    return _BASE36[(36 - total % 36) % 36]


def validate_gstin(value: str) -> str:
    """Validates a GSTIN's format and check character.

    Args:
        value: Raw GSTIN, any case, surrounding whitespace allowed.

    Returns:
        The normalised (upper-case, stripped) GSTIN.

    Raises:
        ValueError: When the format or check character is invalid.
    """
    gstin = value.strip().upper()
    if not _GSTIN_RE.match(gstin):
        raise ValueError(
            "GSTIN must be 15 characters: 2-digit state code, 10-character PAN, "
            "entity number, 'Z', and a check character."
        )
    if gstin[:2] not in GST_STATE_CODES:
        raise ValueError(f"GSTIN state code '{gstin[:2]}' is not a valid GST state code.")
    if gstin_check_character(gstin[:14]) != gstin[14]:
        raise ValueError("GSTIN check character is invalid.")
    return gstin


def gstin_state_code(gstin: str) -> str:
    """Returns the 2-digit state code embedded in a GSTIN."""
    return gstin[:2]


# ── Other field validators ─────────────────────────────────────────────────


def validate_state_code(value: str) -> str:
    """Validates a 2-digit GST state code.

    Raises:
        ValueError: When the code is not in the GSTN enumerated list.
    """
    code = value.strip()
    if code not in GST_STATE_CODES:
        raise ValueError(f"'{code}' is not a valid GST state code.")
    return code


def validate_pincode(value: str) -> str:
    """Validates an Indian 6-digit pincode.

    Raises:
        ValueError: When the pincode is not 6 digits starting with 1-9.
    """
    pin = value.strip()
    if pin != EXPORT_PINCODE and not _PINCODE_RE.match(pin):
        raise ValueError("Pincode must be 6 digits and cannot start with 0.")
    return pin


def validate_hsn_code(value: str) -> str:
    """Validates an HSN (goods) or SAC (services) code.

    Raises:
        ValueError: When the code is not 4 to 8 digits.
    """
    hsn = value.strip()
    if not _HSN_RE.match(hsn):
        raise ValueError("HSN/SAC code must be 4 to 8 digits.")
    return hsn


def validate_iso_date(value: str, field_name: str) -> str:
    """Ensures a string is a real calendar date in ``YYYY-MM-DD`` format.

    Args:
        value: The string to validate.
        field_name: Used in the error message.

    Returns:
        The validated date string unchanged.

    Raises:
        ValueError: When the string is not a valid ISO-8601 date.
    """
    if not _ISO_DATE_RE.match(value):
        raise ValueError(f"{field_name} must be in YYYY-MM-DD format.")
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field_name} is not a valid calendar date.") from exc
    return value


def to_irp_date(iso_date: str) -> str:
    """Converts ``YYYY-MM-DD`` to the ``DD/MM/YYYY`` format used by the IRP."""
    parsed = date.fromisoformat(iso_date)
    return parsed.strftime("%d/%m/%Y")


def yes_no(flag: bool) -> str:
    """Renders a boolean as the schema's ``"Y"`` / ``"N"`` string."""
    return "Y" if flag else "N"


def financial_year(iso_date: str) -> str:
    """The Indian financial year an invoice date falls in, as ``YYYY-YY``.

    The year runs 1 April to 31 March, so 2026-03-31 is ``2025-26`` and
    2026-04-01 is ``2026-27``.  The IRP uses this string as one of the four
    inputs to the IRN hash.

    Args:
        iso_date: Issue date in ``YYYY-MM-DD`` form.

    Returns:
        The financial year, e.g. ``"2026-27"``.
    """
    parsed = date.fromisoformat(iso_date)
    start = parsed.year if parsed.month >= 4 else parsed.year - 1
    return f"{start}-{str(start + 1)[-2:]}"


def compute_irn(supplier_gstin: str, fin_year: str, document_type: str, document_number: str) -> str:
    """The IRN the IRP will assign to a document, computed locally.

    The IRN is not issued arbitrarily: it is the SHA-256 of the supplier's
    GSTIN, the financial year, the document type and the document number,
    concatenated.  Computing it here has two uses — the mock IRP can return a
    realistic value, and after a ``2150 Duplicate IRN`` rejection the real IRN
    can be derived and looked up instead of being lost.

    Args:
        supplier_gstin: The seller's 15-character GSTIN.
        fin_year: Financial year as ``YYYY-YY`` (see :func:`financial_year`).
        document_type: ``INV`` / ``CRN`` / ``DBN``.
        document_number: The invoice number as sent to the IRP.

    Returns:
        A 64-character lowercase hex string.
    """
    material = f"{supplier_gstin}{fin_year}{document_type}{document_number}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()
