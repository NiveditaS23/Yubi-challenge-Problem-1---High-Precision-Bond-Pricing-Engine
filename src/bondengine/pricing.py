"""Scalar pricing kernel: price <-> yield, risk measures, yield-to-worst.

Pure Python floats, no dependencies. This is the *specification* the vectorised engine
(`batch.py`) must agree with, and it is itself checked against an exact Decimal reference
(`reference.py`).

Dirty price for yield y (per 100 face), f = compounding frequency:
    P(y) = sum_k A_k (1 + y/f)^(-tau_k)
    simple-interest special case (one cash flow left, tau <= 1):  P(y) = A / (1 + tau*y/f)
P is strictly decreasing and convex in y on (-f, inf), so a safeguarded Newton iteration
converges globally (see `solve_yield`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from .errors import ConvergenceError, InvalidRequestError
from .schedule import CompiledBond, Scenario

_TOL_REL = 1e-14


def _check_yield(y: float, f: int) -> None:
    if not math.isfinite(y) or y <= -f:
        raise InvalidRequestError(f"yield {y!r} is outside the valid domain (> {-f})")


def _simple(sc: Scenario) -> bool:
    return sc.single_cf and sc.tau[0] <= 1.0


def dirty_price(sc: Scenario, f: int, y: float) -> float:
    _check_yield(y, f)
    if _simple(sc):
        return sc.amount[0] / (1.0 + sc.tau[0] * y / f)
    b = 1.0 + y / f
    total = 0.0
    for a, t in zip(sc.amount, sc.tau):
        total += a * b ** (-t)
    return total


def price_derivs(sc: Scenario, f: int, y: float) -> Tuple[float, float, float]:
    """(P, dP/dy, d2P/dy2)."""
    _check_yield(y, f)
    if _simple(sc):
        x = sc.tau[0] / f
        d = 1.0 + x * y
        a = sc.amount[0]
        return a / d, -a * x / (d * d), 2.0 * a * x * x / (d ** 3)
    b = 1.0 + y / f
    p = d1 = d2 = 0.0
    for a, t in zip(sc.amount, sc.tau):
        df = a * b ** (-t)
        p += df
        d1 -= df * t / f / b
        d2 += df * t * (t + 1.0) / (f * f) / (b * b)
    return p, d1, d2


def yield_floor(sc: Scenario, f: int) -> float:
    """Lowest yield the solver will consider.

    (1 + y/f) must stay positive, and (1 + y/f)^(-tau_max) must not overflow a double
    (tau_max can be 360 for a 30y monthly bond), so the floor is the larger of the theoretical
    limit -f and the point where the longest discount factor reaches ~1e250.
    """
    tmax = max(sc.tau)
    b_min = max(1e-9, 10.0 ** (-250.0 / tmax))
    return f * (b_min - 1.0)


def _initial_guess(sc: Scenario, f: int, target: float) -> float:
    total = sum(sc.amount)
    t_mean = sum(a * t for a, t in zip(sc.amount, sc.tau)) / total
    ratio = total / target
    if t_mean <= 0 or ratio <= 0:
        return 0.05
    return f * (ratio ** (1.0 / t_mean) - 1.0)


def solve_yield(
    sc: Scenario, f: int, target_dirty: float, y0: Optional[float] = None, max_iter: int = 100
) -> float:
    """Yield y with P(y) == target_dirty. Safeguarded Newton on a maintained bracket."""
    if not math.isfinite(target_dirty) or target_dirty <= 0:
        raise InvalidRequestError(f"price must be positive and finite, got {target_dirty!r}")
    lo = yield_floor(sc, f)
    if dirty_price(sc, f, lo) <= target_dirty:
        raise ConvergenceError("price is too high: implied yield would be below the supported floor")
    hi = 1.0
    while dirty_price(sc, f, hi) > target_dirty:
        hi *= 2.0
        if hi > 1e9:
            raise ConvergenceError("price is too low: no finite yield reproduces it")
    y = y0 if (y0 is not None and lo < y0 < hi) else _initial_guess(sc, f, target_dirty)
    y = min(max(y, lo + 1e-12), hi - 1e-12)
    for _ in range(max_iter):
        p, d1, _ = price_derivs(sc, f, y)
        g = p - target_dirty
        if abs(g) <= _TOL_REL * target_dirty:
            return y
        if g > 0:  # price above target -> yield too low (P is decreasing)
            lo = y
        else:
            hi = y
        y_new = y - g / d1 if d1 != 0.0 else 0.5 * (lo + hi)
        if not (lo < y_new < hi):
            y_new = 0.5 * (lo + hi)
        if abs(y_new - y) <= 1e-16 * (1.0 + abs(y)) or (hi - lo) <= 1e-15:
            return y_new
        y = y_new
    raise ConvergenceError(f"yield solver did not converge in {max_iter} iterations")


@dataclass(frozen=True)
class Analytics:
    yield_: float
    dirty: float
    clean: float
    accrued: float
    macaulay_duration: float  # years
    modified_duration: float  # years
    dv01: float  # price change (per 100 face) for a +1bp yield move, as a positive number
    convexity: float


def analytics(cb: CompiledBond, y: float, sc: Optional[Scenario] = None) -> Analytics:
    sc = sc or cb.maturity
    f = cb.comp_freq
    p, d1, d2 = price_derivs(sc, f, y)
    if _simple(sc):
        mac = sc.tau[0] / f
    else:
        b = 1.0 + y / f
        mac = sum(a * b ** (-t) * (t / f) for a, t in zip(sc.amount, sc.tau)) / p
    return Analytics(
        yield_=y, dirty=p, clean=p - cb.accrued, accrued=cb.accrued,
        macaulay_duration=mac, modified_duration=-d1 / p,
        dv01=-d1 * 1e-4, convexity=d2 / p,
    )


def price_from_yield(cb: CompiledBond, y: float) -> Dict[str, float]:
    d = dirty_price(cb.maturity, cb.comp_freq, y)
    return {"dirty": d, "clean": d - cb.accrued, "accrued": cb.accrued}


def yield_from_price(
    cb: CompiledBond, *, clean: Optional[float] = None, dirty: Optional[float] = None,
    sc: Optional[Scenario] = None, y0: Optional[float] = None,
) -> float:
    if (clean is None) == (dirty is None):
        raise InvalidRequestError("provide exactly one of clean= or dirty=")
    target = dirty if dirty is not None else clean + cb.accrued
    return solve_yield(sc or cb.maturity, cb.comp_freq, target, y0)


def yield_to_worst(cb: CompiledBond, clean: float) -> Dict[str, object]:
    """Yield at each exit (maturity + calls, plus puts reported separately); worst = lowest
    yield among maturity and calls (puts favour the holder, so they never define 'worst')."""
    target = clean + cb.accrued
    f = cb.comp_freq
    out: Dict[str, object] = {"to_maturity": solve_yield(cb.maturity, f, target)}
    worst_kind, worst_date, worst = "maturity", cb.maturity.date, out["to_maturity"]
    for sc in cb.scenarios[1:]:
        y = solve_yield(sc, f, target)
        out.setdefault(f"to_{sc.kind}", {})[sc.date.isoformat()] = y
        if sc.kind == "call" and y < worst:
            worst_kind, worst_date, worst = "call", sc.date, y
    out.update(worst=worst, worst_kind=worst_kind, worst_date=worst_date)
    return out


def price_to_worst(cb: CompiledBond, y: float) -> Tuple[float, Scenario]:
    """Lowest dirty price over maturity and call exits at yield y."""
    best_p, best = dirty_price(cb.maturity, cb.comp_freq, y), cb.maturity
    for sc in cb.scenarios[1:]:
        if sc.kind != "call":
            continue
        p = dirty_price(sc, cb.comp_freq, y)
        if p < best_p:
            best_p, best = p, sc
    return best_p, best
