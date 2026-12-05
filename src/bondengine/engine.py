"""High-level pricing API: one request in, one fully-populated result dict out."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Dict, Mapping, Optional

from . import pricing
from .calendars import WEEKENDS_ONLY, BusinessCalendar
from .curve import ZeroCurve, price_from_curve, solve_z_spread
from .elasticity import price_yield_elasticity
from .errors import ConvergenceError, InvalidRequestError
from .models import BondTerms
from .schedule import CompiledBond, compile_bond

QUOTE_TYPES = ("yield", "clean_price", "dirty_price", "z_spread")


def round_half_up(x: float, places: int) -> Decimal:
    """Market-convention rounding on the decimal representation (no binary-float surprises)."""
    return Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class PricingRequest:
    terms: BondTerms
    settle: date
    quote_type: str
    quote_value: float
    notional: Optional[Decimal] = None


class PricingEngine:
    def __init__(
        self,
        calendars: Optional[Mapping[str, BusinessCalendar]] = None,
        curve: Optional[ZeroCurve] = None,
    ):
        self.calendars = dict(calendars or {})
        self.curve = curve

    def calendar_for(self, name: str) -> BusinessCalendar:
        if name == "WEEKENDS":
            return WEEKENDS_ONLY
        try:
            return self.calendars[name]
        except KeyError:
            raise InvalidRequestError(f"calendar {name!r} is not defined in the input") from None

    def compile(self, terms: BondTerms, settle: date) -> CompiledBond:
        return compile_bond(terms, settle, self.calendar_for(terms.calendar))

    # ------------------------------------------------------------------ main entry
    def price(self, req: PricingRequest, with_cash_flows: bool = False) -> Dict[str, Any]:
        if req.quote_type not in QUOTE_TYPES:
            raise InvalidRequestError(f"quote type must be one of {QUOTE_TYPES}")
        cb = self.compile(req.terms, req.settle)
        v = req.quote_value
        if req.quote_type == "yield":
            y = v
        elif req.quote_type == "clean_price":
            y = pricing.yield_from_price(cb, clean=v)
        elif req.quote_type == "dirty_price":
            y = pricing.yield_from_price(cb, dirty=v)
        else:
            if self.curve is None:
                raise InvalidRequestError("z_spread quotes need a curve (provide --curve)")
            dirty = price_from_curve(cb, self.curve, v)
            y = pricing.yield_from_price(cb, dirty=dirty)
        a = pricing.analytics(cb, y)
        out: Dict[str, Any] = {
            "bond_id": req.terms.bond_id,
            "settlement_date": req.settle.isoformat(),
            "quote_type": req.quote_type,
            "quote_value": v,
            "yield": a.yield_,
            "clean_price": a.clean,
            "dirty_price": a.dirty,
            "accrued_interest": a.accrued,
            "next_coupon_date": cb.next_coupon.isoformat(),
            "macaulay_duration": a.macaulay_duration,
            "modified_duration": a.modified_duration,
            "dv01": a.dv01,
            "convexity": a.convexity,
            "price_yield_elasticity": price_yield_elasticity(cb, y),
        }
        if req.terms.calls or req.terms.puts:
            try:
                w = pricing.yield_to_worst(cb, a.clean)
                out["yield_to_worst"] = w["worst"]
                out["worst_exit"] = {"kind": w["worst_kind"], "date": w["worst_date"].isoformat()}
                out["yield_to_exits"] = {
                    k: val for k, val in w.items() if k in ("to_maturity", "to_call", "to_put")
                }
            except ConvergenceError as exc:
                # e.g. a deep-premium bond with a call days away: yield-to-call is below the
                # supported domain. The rest of the result is still valid; report why this part is not.
                out["yield_to_worst"] = None
                out["yield_to_worst_error"] = str(exc)
        if self.curve is not None:
            out["z_spread"] = solve_z_spread(cb, self.curve, a.clean)
        if req.notional is not None:
            out["consideration"] = str(round_half_up(a.dirty * float(req.notional) / 100.0, 2))
        out["clean_price_6dp"] = str(round_half_up(a.clean, 6))
        if with_cash_flows:
            out["cash_flows"] = [
                {"pay_date": d.isoformat(), "amount": amt, "tau_periods": t}
                for d, amt, t in zip(cb.maturity.pay_dates, cb.maturity.amount, cb.maturity.tau)
            ]
        return out
