"""Exact reference implementation (60-digit Decimal on exact rational cash flows).

Used only for verification: the production kernels must agree with it to ~1e-12 relative.
Cash flows and tau come from the same exact ``Fraction`` schedule as the fast path, so the
comparison isolates *numerical* error (float rounding, vectorisation, solver tolerance).
"""
from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction

from .schedule import CompiledBond, Scenario

PREC = 60


def _need(sc: Scenario) -> None:
    if sc.tau_exact is None:
        raise ValueError("reference pricing needs a bond compiled with exact=True")


def _d(fr: Fraction) -> Decimal:
    return Decimal(fr.numerator) / Decimal(fr.denominator)


def dirty_price_exact(sc: Scenario, f: int, y: Decimal) -> Decimal:
    _need(sc)
    with localcontext() as ctx:
        ctx.prec = PREC
        y = Decimal(y)
        if sc.single_cf and sc.tau_exact[0] <= 1:
            return _d(sc.amount_exact[0]) / (1 + _d(sc.tau_exact[0]) * y / f)
        b = 1 + y / f
        total = Decimal(0)
        for a, t in zip(sc.amount_exact, sc.tau_exact):
            total += _d(a) * b ** (-_d(t))
        return +total


def clean_price_exact(cb: CompiledBond, y: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PREC
        return dirty_price_exact(cb.maturity, cb.comp_freq, y) - _d(cb.accrued_exact)


def solve_yield_exact(sc: Scenario, f: int, target_dirty: Decimal) -> Decimal:
    """Bisection to 1e-40 (slow but trivially correct; P is strictly decreasing)."""
    with localcontext() as ctx:
        ctx.prec = PREC
        lo, hi = Decimal(-f) * Decimal("0.999999999"), Decimal(1)
        while dirty_price_exact(sc, f, hi) > target_dirty:
            hi *= 2
        for _ in range(100):
            mid = (lo + hi) / 2
            if dirty_price_exact(sc, f, mid) > target_dirty:
                lo = mid
            else:
                hi = mid
        return +((lo + hi) / 2)
