"""Deterministic (seeded) generator of random but *valid* term sheets.

Used for out-of-sample property tests and for the benchmark universe. Nothing here knows
any expected price: the tests assert mathematical invariants, not remembered numbers.
"""
from __future__ import annotations

import math
import random
from dataclasses import replace
from datetime import date, timedelta
from typing import List, Tuple

from .calendars import BusinessDayConvention
from .daycount import DayCount, _is_eom
from .models import BondTerms
from .schedule import _shift, build_schedule

_ALL_DC = list(DayCount)
_ZERO_DC = [DayCount.ACT_365F, DayCount.ACT_360, DayCount.ACT_ACT_ISDA, DayCount.THIRTY_360_US]
_BDC = list(BusinessDayConvention)


def random_terms(rng: random.Random, idx: int, as_of: date, allow_options: bool = True) -> BondTerms:
    t_days = rng.randint(30, 365 * 30)
    maturity = as_of + timedelta(days=t_days)
    issue = as_of - timedelta(days=rng.randint(1, 365 * 8))
    eom = rng.random() < 0.5
    bdc = rng.choice(_BDC)
    common = dict(bond_id=f"SYN{idx:06d}", business_day_convention=bdc, eom=eom)

    if rng.random() < 0.05:  # zero-coupon
        return BondTerms(
            issue_date=issue, maturity_date=maturity, coupon_rate="0", zero_coupon=True,
            day_count=rng.choice(_ZERO_DC), zero_yield_frequency=rng.choice([1, 2]), **common,
        )

    freq = rng.choice([1, 2, 2, 2, 4, 12])
    step = 12 // freq
    coupon = f"{rng.uniform(0.0, 0.14):.4f}"
    dc = rng.choice(_ALL_DC)
    fc = None
    if rng.random() < 0.15:  # stub first period; maturity derived so the schedule is consistent
        fc = issue + timedelta(days=rng.randint(15, int(step * 30.4 * 1.6)))
        eom_fc = eom and _is_eom(fc)
        m = max(1, math.ceil((maturity - fc).days / (step * 30.4375)))
        maturity = _shift(fc, m * step, eom_fc)
        while maturity <= as_of:
            m += 1
            maturity = _shift(fc, m * step, eom_fc)
    terms = BondTerms(
        issue_date=issue, maturity_date=maturity, coupon_rate=coupon, frequency=freq,
        day_count=dc, first_coupon_date=fc, **common,
    )
    if not allow_options:
        return terms

    interior = list(build_schedule(terms).ends[:-1])
    future = [e for e in interior if e > as_of]
    amort, calls, puts = (), (), ()
    if rng.random() < 0.10 and len(interior) >= 4:
        picks = sorted(rng.sample(interior, min(len(interior), rng.choice([2, 3]))))
        amort = tuple((d, f"{rng.uniform(0.05, 0.2):.2f}") for d in picks)
    if rng.random() < 0.10 and len(future) >= 2:
        picks = sorted(rng.sample(future, min(len(future), rng.choice([1, 2, 3]))))
        calls = tuple((d, 100 + rng.choice([0, 1, 2, 3])) for d in picks)
    if rng.random() < 0.03 and len(future) >= 2:
        puts = ((rng.choice(future), 100),)
    return replace(terms, amortization=amort, calls=calls, puts=puts)


def random_universe(
    n: int, seed: int = 0, as_of: date = date(2026, 12, 4), allow_options: bool = True
) -> List[Tuple[BondTerms, date, float]]:
    """(terms, settlement_date, quoted_yield) triples; settlement == as_of for all."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        terms = random_terms(rng, i, as_of, allow_options)
        out.append((terms, as_of, rng.uniform(0.01, 0.14)))
    return out
