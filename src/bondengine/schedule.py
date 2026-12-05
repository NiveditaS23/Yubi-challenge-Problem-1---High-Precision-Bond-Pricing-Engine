"""Schedule generation and cash-flow compilation (exact rational arithmetic).

Pipeline:  BondTerms --build_schedule--> Schedule (dates, per-period exact amounts)
           Schedule + settlement --compile_bond--> CompiledBond (tau/amount per exit scenario)

Date rules
----------
* Regular coupon dates are generated *backwards* from maturity (or forwards from an explicit
  ``first_coupon_date``), always as ``anchor +/- k*step`` months (never iteratively), so
  there is no drift. End-of-month rule applies when the anchor is an end-of-month date.
* Accrual periods are unadjusted. The business-day convention only moves *payment* dates.
  With a business-day settlement date both choices give identical priced cash flows.
* A stub first period (short or long) is allowed. ACT/ACT ICMA measures it against the
  notional regular-period grid extended backwards from the first regular date.

Yield convention (street / ICMA)
--------------------------------
For settlement S inside period j, with f compounding periods per year:
    tau_1 = f * yf(S, end_j)             (fraction of a regular period to the next cash flow)
    tau_k = tau_1 + (k - j)
    dirty(y) = sum_k CF_k * (1 + y/f)^(-tau_k)
When only one cash flow remains and tau <= 1, simple interest is used: 1/(1 + tau*y/f).
Accrued = outstanding_j * rate * 100 * yf(start_j, S).
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from functools import lru_cache
from typing import Dict, Optional, Tuple

from .calendars import WEEKENDS_ONLY, BusinessCalendar
from .daycount import DayCount, _is_eom, month_days, year_fraction
from .errors import InvalidRequestError, InvalidTermsError
from .models import BondTerms

def _shift(anchor: date, months: int, eom: bool) -> date:
    total = anchor.year * 12 + (anchor.month - 1) + months
    y, m0 = divmod(total, 12)
    m = m0 + 1
    last = month_days(y, m)
    return date(y, m, last if eom else min(anchor.day, last))


@dataclass(frozen=True)
class Schedule:
    terms: BondTerms
    calendar: BusinessCalendar
    grid: Tuple[date, ...]  # notional regular dates covering issue..maturity
    starts: Tuple[date, ...]
    ends: Tuple[date, ...]
    pay_dates: Tuple[date, ...]
    year_fractions: tuple  # float, or Fraction when built with exact=True
    out_before: tuple  # outstanding fraction of original face at period start
    coupons: tuple  # per 100 original face
    interim_principal: tuple  # per 100, repaid at period end (0 for last)
    final_amount: object  # last coupon + remaining principal * redemption
    comp_freq: int
    exact: bool = False

    @property
    def n(self) -> int:
        return len(self.ends)


def _grid(terms: BondTerms) -> Tuple[date, ...]:
    if terms.zero_coupon:
        return (terms.issue_date, terms.maturity_date)
    step = 12 // terms.frequency
    mat, iss = terms.maturity_date, terms.issue_date
    if terms.first_coupon_date is None:
        eom = terms.eom and _is_eom(mat)
        dates = [mat]
        k = 1
        while True:
            d = _shift(mat, -k * step, eom)
            dates.append(d)
            if d <= iss:
                break
            k += 1
        return tuple(sorted(dates))
    fc = terms.first_coupon_date
    eom = terms.eom and _is_eom(fc)
    fwd, k = [fc], 1
    while fwd[-1] < mat:
        fwd.append(_shift(fc, k * step, eom))
        k += 1
    if fwd[-1] != mat:
        raise InvalidTermsError(
            f"[{terms.bond_id}] first_coupon_date {fc} is not consistent with maturity {mat} "
            f"at frequency {terms.frequency}"
        )
    back, k = [], 1
    while True:
        d = _shift(fc, -k * step, eom)
        back.append(d)
        if d <= iss:
            break
        k += 1
    return tuple(sorted(back + fwd))


@lru_cache(maxsize=8192)
def build_schedule(
    terms: BondTerms, cal: BusinessCalendar = WEEKENDS_ONLY, exact: bool = False
) -> Schedule:
    """Fast path (exact=False): float arithmetic. Verification path (exact=True): Fractions."""
    num = Fraction if exact else float
    hundred = num(100)
    grid = _grid(terms)
    # Coupon dates are the grid dates after issue -- except that with an explicit first coupon
    # date, quasi-coupon dates before it exist only to measure a (long) stub in ACT/ACT ICMA;
    # they are NOT payment dates.
    fc = terms.first_coupon_date
    bounds = [terms.issue_date] + [
        g for g in grid if g > terms.issue_date and (fc is None or g >= fc)
    ]
    starts, ends = tuple(bounds[:-1]), tuple(bounds[1:])
    n = len(ends)
    ends_set = set(ends[:-1])

    for fld in ("amortization", "calls", "puts"):
        for d, _ in getattr(terms, fld):
            if d not in ends_set:
                raise InvalidTermsError(
                    f"[{terms.bond_id}] {fld} date {d} must coincide with a coupon (period-end) date"
                )
    amort = {d: num(v) for d, v in terms.amortization}

    rate = num(terms.coupon_rate)
    yfs, out_before, coupons, interim = [], [], [], []
    out = num(1)
    for i in range(n):
        yf = year_fraction(
            terms.day_count, starts[i], ends[i],
            grid=grid, freq=terms.frequency, termination=terms.maturity_date, exact=exact,
        )
        yfs.append(yf)
        out_before.append(out)
        coupons.append(out * rate * hundred * yf)
        a = amort.get(ends[i], num(0)) if i < n - 1 else num(0)
        interim.append(a * hundred)
        out -= a
    final_amount = coupons[-1] + out_before[-1] * num(terms.redemption)
    pay = tuple(cal.adjust(e, terms.business_day_convention) for e in ends)
    return Schedule(
        terms, cal, grid, starts, ends, pay, tuple(yfs), tuple(out_before),
        tuple(coupons), tuple(interim), final_amount, terms.comp_frequency, exact,
    )


# ---------------------------------------------------------------------------- compiled bond
@dataclass(frozen=True)
class Scenario:
    """One exit path (to maturity, to a call date, to a put date)."""

    kind: str  # "maturity" | "call" | "put"
    date: date
    tau: Tuple[float, ...]  # periods from settlement to each cash flow
    amount: Tuple[float, ...]  # per 100 original face
    pay_dates: Tuple[date, ...]
    tau_exact: Optional[Tuple[Fraction, ...]] = None  # only when compiled with exact=True
    amount_exact: Optional[Tuple[Fraction, ...]] = None

    @property
    def single_cf(self) -> bool:
        return len(self.tau) == 1


@dataclass(frozen=True)
class CompiledBond:
    terms: BondTerms
    settle: date
    comp_freq: int
    accrued: float
    next_coupon: date
    scenarios: Tuple[Scenario, ...]  # [0] is always maturity
    accrued_exact: Optional[Fraction] = None

    @property
    def maturity(self) -> Scenario:
        return self.scenarios[0]

    def of_kind(self, kind: str) -> Tuple[Scenario, ...]:
        return tuple(s for s in self.scenarios if s.kind == kind)


def compile_bond(
    terms: BondTerms, settle: date, cal: BusinessCalendar = WEEKENDS_ONLY, exact: bool = False
) -> CompiledBond:
    if settle < terms.issue_date:
        raise InvalidRequestError(f"[{terms.bond_id}] settlement {settle} is before issue {terms.issue_date}")
    if settle >= terms.maturity_date:
        raise InvalidRequestError(f"[{terms.bond_id}] settlement {settle} is on/after maturity {terms.maturity_date}")
    num = Fraction if exact else float
    hundred = num(100)
    sch = build_schedule(terms, cal, exact)
    f = sch.comp_freq
    j = bisect_right(sch.ends, settle)  # first period whose end is strictly after settle
    kw = dict(grid=sch.grid, freq=terms.frequency, termination=terms.maturity_date, exact=exact)
    tau1 = f * year_fraction(terms.day_count, settle, sch.ends[j], **kw)
    acc = (
        sch.out_before[j] * num(terms.coupon_rate) * hundred
        * year_fraction(terms.day_count, sch.starts[j], settle, **kw)
    )

    def build(kind: str, m: int, last_amount, d: date) -> Scenario:
        taus = tuple(tau1 + (k - j) for k in range(j, m + 1))
        amts = tuple(
            [sch.coupons[k] + sch.interim_principal[k] for k in range(j, m)] + [last_amount]
        )
        if exact:
            return Scenario(
                kind, d, tuple(float(t) for t in taus), tuple(float(a) for a in amts),
                sch.pay_dates[j : m + 1], taus, amts,
            )
        return Scenario(kind, d, taus, amts, sch.pay_dates[j : m + 1])

    scenarios = [build("maturity", sch.n - 1, sch.final_amount, terms.maturity_date)]
    if terms.calls or terms.puts:
        idx = {e: i for i, e in enumerate(sch.ends)}
        for kind, opts in (("call", terms.calls), ("put", terms.puts)):
            for d, px in opts:
                if d <= settle:
                    continue
                m = idx[d]
                scenarios.append(
                    build(kind, m, sch.coupons[m] + sch.out_before[m] * num(px), d)
                )
    return CompiledBond(
        terms, settle, f, float(acc), sch.ends[j], tuple(scenarios), acc if exact else None
    )
