"""Strict input loading: unknown or missing fields are errors, never silently ignored."""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .calendars import BusinessCalendar
from .engine import QUOTE_TYPES, PricingRequest
from .errors import BondEngineError, InvalidRequestError, InvalidTermsError
from .models import BondTerms

_TERM_FIELDS = {
    "bond_id", "issue_date", "maturity_date", "coupon_rate", "frequency", "day_count",
    "business_day_convention", "calendar", "eom", "first_coupon_date", "redemption",
    "zero_coupon", "zero_yield_frequency", "amortization", "calls", "puts",
}
_REQUEST_FIELDS = {"settlement_date", "quote", "notional"}
_REQUIRED = {"bond_id", "issue_date", "maturity_date", "coupon_rate", "settlement_date", "quote"}


def parse_bond(raw: dict) -> PricingRequest:
    if not isinstance(raw, dict):
        raise InvalidTermsError("each bond must be a JSON object")
    bid = raw.get("bond_id", "<unknown>")
    missing = _REQUIRED - raw.keys()
    if missing:
        raise InvalidTermsError(f"[{bid}] missing required field(s): {sorted(missing)}")
    unknown = raw.keys() - _TERM_FIELDS - _REQUEST_FIELDS
    if unknown:
        raise InvalidTermsError(f"[{bid}] unknown field(s): {sorted(unknown)}")
    kwargs = {k: v for k, v in raw.items() if k in _TERM_FIELDS}
    for fld in ("amortization", "calls", "puts"):
        if fld in kwargs:
            kwargs[fld] = tuple((d, v) for d, v in kwargs[fld])
    terms = BondTerms(**kwargs)
    q = raw["quote"]
    if not isinstance(q, dict) or set(q) != {"type", "value"} or q["type"] not in QUOTE_TYPES:
        raise InvalidRequestError(f"[{bid}] quote must be {{'type': one of {QUOTE_TYPES}, 'value': number}}")
    try:
        settle = date.fromisoformat(raw["settlement_date"])
    except ValueError:
        raise InvalidRequestError(f"[{bid}] settlement_date must be ISO YYYY-MM-DD") from None
    notional = Decimal(str(raw["notional"])) if raw.get("notional") is not None else None
    return PricingRequest(terms, settle, q["type"], float(q["value"]), notional)


def load_bonds(path: "str | Path") -> Tuple[Dict[str, BusinessCalendar], List[PricingRequest]]:
    try:
        with open(path) as fh:
            doc = json.load(fh, parse_float=Decimal)
    except (OSError, json.JSONDecodeError) as exc:
        raise BondEngineError(f"cannot read {path}: {exc}") from None
    if not isinstance(doc, dict) or "bonds" not in doc:
        raise BondEngineError(f"{path}: top level must be an object with a 'bonds' array")
    unknown = doc.keys() - {"calendars", "bonds"}
    if unknown:
        raise BondEngineError(f"{path}: unknown top-level key(s) {sorted(unknown)}")
    cals = {
        name: BusinessCalendar.from_iso(name, dates)
        for name, dates in (doc.get("calendars") or {}).items()
    }
    return cals, [parse_bond(b) for b in doc["bonds"]]


def load_orders(path: "str | Path") -> Tuple[List[float], List[float]]:
    """CSV with columns price,quantity."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    try:
        return [float(r["price"]) for r in rows], [float(r["quantity"]) for r in rows]
    except (KeyError, ValueError) as exc:
        raise BondEngineError(f"{path}: expected numeric columns price,quantity ({exc})") from None
