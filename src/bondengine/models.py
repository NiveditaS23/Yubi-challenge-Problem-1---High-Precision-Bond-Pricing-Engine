"""Term-sheet model. Immutable, hashable, validated at construction."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any, Optional, Tuple

from .calendars import BusinessDayConvention
from .daycount import DayCount
from .errors import InvalidTermsError

VALID_FREQUENCIES = (1, 2, 4, 12)


def to_decimal(x: Any, name: str = "value") -> Decimal:
    """Exact decimal from int/str/Decimal; floats go through repr() so 0.0825 stays 0.0825."""
    if isinstance(x, bool):
        raise InvalidTermsError(f"{name}: bool is not a number")
    try:
        d = x if isinstance(x, Decimal) else Decimal(repr(x) if isinstance(x, float) else str(x))
    except (InvalidOperation, ValueError):
        raise InvalidTermsError(f"{name}: cannot parse {x!r} as a number") from None
    if not d.is_finite():
        raise InvalidTermsError(f"{name}: must be finite, got {x!r}")
    return d


def _as_date(x: Any, name: str) -> date:
    if isinstance(x, date):
        return x
    try:
        return date.fromisoformat(str(x))
    except ValueError:
        raise InvalidTermsError(f"{name}: expected ISO date YYYY-MM-DD, got {x!r}") from None


@dataclass(frozen=True)
class BondTerms:
    """Term sheet of a fixed-rate, zero-coupon or amortizing bond with optional calls/puts.

    Prices and amounts are per 100 of original face value. ``coupon_rate`` is an annual
    decimal (0.0825 == 8.25%).
    """

    bond_id: str
    issue_date: date
    maturity_date: date
    coupon_rate: Decimal
    frequency: int = 2
    day_count: DayCount = DayCount.ACT_ACT_ICMA
    business_day_convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    calendar: str = "WEEKENDS"
    eom: bool = True
    first_coupon_date: Optional[date] = None
    redemption: Decimal = Decimal(100)
    zero_coupon: bool = False
    zero_yield_frequency: int = 1
    amortization: Tuple[Tuple[date, Decimal], ...] = ()  # (date, fraction of ORIGINAL face)
    calls: Tuple[Tuple[date, Decimal], ...] = ()  # (date, call price per 100)
    puts: Tuple[Tuple[date, Decimal], ...] = ()

    def __post_init__(self) -> None:
        s = object.__setattr__
        s(self, "bond_id", str(self.bond_id))
        s(self, "issue_date", _as_date(self.issue_date, "issue_date"))
        s(self, "maturity_date", _as_date(self.maturity_date, "maturity_date"))
        s(self, "coupon_rate", to_decimal(self.coupon_rate, "coupon_rate"))
        s(self, "redemption", to_decimal(self.redemption, "redemption"))
        s(self, "day_count", DayCount.parse(self.day_count))
        s(self, "business_day_convention", BusinessDayConvention.parse(self.business_day_convention))
        if self.first_coupon_date is not None:
            s(self, "first_coupon_date", _as_date(self.first_coupon_date, "first_coupon_date"))
        for fld in ("amortization", "calls", "puts"):
            pairs = tuple(
                (_as_date(d, f"{fld}.date"), to_decimal(v, f"{fld}.value")) for d, v in getattr(self, fld)
            )
            s(self, fld, pairs)
        self._validate()

    # ------------------------------------------------------------------ validation
    def _validate(self) -> None:
        err = lambda m: InvalidTermsError(f"[{self.bond_id}] {m}")  # noqa: E731
        if not self.bond_id:
            raise InvalidTermsError("bond_id must be non-empty")
        if self.issue_date >= self.maturity_date:
            raise err("issue_date must be before maturity_date")
        if not (Decimal(0) <= self.coupon_rate <= Decimal(1)):
            raise err("coupon_rate must be within [0, 1] (annual decimal, e.g. 0.0825)")
        if self.redemption <= 0:
            raise err("redemption must be positive")
        if self.frequency not in VALID_FREQUENCIES:
            raise err(f"frequency must be one of {VALID_FREQUENCIES}")
        if self.zero_yield_frequency not in VALID_FREQUENCIES:
            raise err(f"zero_yield_frequency must be one of {VALID_FREQUENCIES}")
        if self.zero_coupon:
            if self.coupon_rate != 0:
                raise err("zero_coupon bonds must have coupon_rate == 0")
            if self.amortization or self.calls or self.puts or self.first_coupon_date:
                raise err("zero_coupon bonds cannot have amortization, options or first_coupon_date")
            if self.day_count is DayCount.ACT_ACT_ICMA:
                raise err("ACT/ACT ICMA needs periodic coupons; use ACT/365F, ACT/ACT ISDA, ... for zeros")
        if self.first_coupon_date is not None and not (
            self.issue_date < self.first_coupon_date <= self.maturity_date
        ):
            raise err("first_coupon_date must lie in (issue_date, maturity_date]")
        self._check_dated("amortization", lo_excl=True, hi_excl=True)
        self._check_dated("calls", lo_excl=True, hi_excl=True)
        self._check_dated("puts", lo_excl=True, hi_excl=True)
        total = Decimal(0)
        for _, frac in self.amortization:
            if not (Decimal(0) < frac <= Decimal(1)):
                raise err("amortization fractions must be in (0, 1]")
            total += frac
        if total >= 1:
            raise err("amortization fractions must sum to < 1 (the remainder redeems at maturity)")
        for fld in ("calls", "puts"):
            for _, px in getattr(self, fld):
                if px <= 0:
                    raise err(f"{fld} prices must be positive")

    def _check_dated(self, fld: str, lo_excl: bool, hi_excl: bool) -> None:
        prev = None
        for d, _ in getattr(self, fld):
            if not (self.issue_date < d < self.maturity_date):
                raise InvalidTermsError(f"[{self.bond_id}] {fld} date {d} must lie strictly inside (issue, maturity)")
            if prev is not None and d <= prev:
                raise InvalidTermsError(f"[{self.bond_id}] {fld} dates must be strictly increasing")
            prev = d

    @property
    def comp_frequency(self) -> int:
        """Compounding frequency used by the yield convention."""
        return self.zero_yield_frequency if self.zero_coupon else self.frequency
