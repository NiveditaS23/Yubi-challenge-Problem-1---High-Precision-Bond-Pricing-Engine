"""Market data: zero-rate curve, curve-based pricing and z-spread.

Curve model: continuously-compounded zero rates at pillar dates, log-linear interpolation of
the discount factor (i.e. piecewise-constant forwards), flat zero rate beyond both ends.
Time is ACT/365F from the curve's ``as_of`` date. Cash flows are discounted on their
*adjusted payment dates* (the real cash timing).
"""
from __future__ import annotations

import csv
import math
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Optional, Sequence, Tuple

from .errors import BondEngineError, ConvergenceError, InvalidRequestError
from .schedule import CompiledBond, Scenario


@dataclass(frozen=True)
class ZeroCurve:
    as_of: date
    times: Tuple[float, ...]  # strictly increasing, > 0
    zero_rates: Tuple[float, ...]  # continuously compounded

    def __post_init__(self) -> None:
        if not self.times or len(self.times) != len(self.zero_rates):
            raise BondEngineError("curve needs >= 1 pillar and equal-length times/rates")
        if any(t <= 0 for t in self.times) or any(b <= a for a, b in zip(self.times, self.times[1:])):
            raise BondEngineError("curve pillar times must be positive and strictly increasing")
        if not all(math.isfinite(r) for r in self.zero_rates):
            raise BondEngineError("curve rates must be finite")

    @classmethod
    def from_points(cls, as_of: date, points: Sequence[Tuple[date, float]]) -> "ZeroCurve":
        pts = sorted(points)
        times = tuple((d - as_of).days / 365.0 for d, _ in pts)
        return cls(as_of, times, tuple(float(r) for _, r in pts))

    @classmethod
    def from_csv(cls, path: "str | Path", as_of: date) -> "ZeroCurve":
        with open(path, newline="") as fh:
            rows = list(csv.DictReader(fh))
        try:
            pts = [(date.fromisoformat(r["date"]), float(r["zero_rate"])) for r in rows]
        except (KeyError, ValueError) as exc:
            raise BondEngineError(f"{path}: expected columns date,zero_rate ({exc})") from None
        return cls.from_points(as_of, pts)

    def log_df(self, t: float) -> float:
        if t <= 0.0:
            return 0.0
        ts, zs = self.times, self.zero_rates
        if t <= ts[0]:
            return -zs[0] * t
        if t >= ts[-1]:
            return -zs[-1] * t
        i = bisect_right(ts, t) - 1
        l0, l1 = -zs[i] * ts[i], -zs[i + 1] * ts[i + 1]
        return l0 + (l1 - l0) * (t - ts[i]) / (ts[i + 1] - ts[i])

    def discount_factor(self, t: float) -> float:
        return math.exp(self.log_df(t))

    def zero_rate(self, t: float) -> float:
        return -self.log_df(t) / t if t > 0 else self.zero_rates[0]


def _t(curve: ZeroCurve, d: date) -> float:
    return (d - curve.as_of).days / 365.0


def price_from_curve(
    cb: CompiledBond, curve: ZeroCurve, spread: float = 0.0, sc: Optional[Scenario] = None
) -> float:
    """Dirty price at settlement: sum A_k * DF(t_k)/DF(t_settle) * exp(-spread*(t_k - t_settle))."""
    sc = sc or cb.maturity
    t0 = _t(curve, cb.settle)
    base = curve.log_df(t0)
    total = 0.0
    for a, d in zip(sc.amount, sc.pay_dates):
        t = _t(curve, d)
        total += a * math.exp(curve.log_df(t) - base - spread * (t - t0))
    return total


def solve_z_spread(
    cb: CompiledBond, curve: ZeroCurve, clean: float, sc: Optional[Scenario] = None,
    max_iter: int = 100,
) -> float:
    """Constant continuously-compounded spread s with P(curve + s) == clean + accrued."""
    sc = sc or cb.maturity
    target = clean + cb.accrued
    if target <= 0 or not math.isfinite(target):
        raise InvalidRequestError("price must be positive and finite")
    t0 = _t(curve, cb.settle)
    lo, hi = -0.5, 5.0
    if price_from_curve(cb, curve, lo, sc) < target or price_from_curve(cb, curve, hi, sc) > target:
        raise ConvergenceError("z-spread outside [-50%, +500%]")
    s = 0.0
    for _ in range(max_iter):
        p = price_from_curve(cb, curve, s, sc)
        g = p - target
        if abs(g) <= 1e-13 * target:
            return s
        if g > 0:
            lo = s
        else:
            hi = s
        dp = -sum(
            a * (_t(curve, d) - t0) * math.exp(curve.log_df(_t(curve, d)) - curve.log_df(t0) - s * (_t(curve, d) - t0))
            for a, d in zip(sc.amount, sc.pay_dates)
        )
        s_new = s - g / dp if dp != 0 else 0.5 * (lo + hi)
        if not (lo < s_new < hi):
            s_new = 0.5 * (lo + hi)
        if abs(s_new - s) < 1e-16:
            return s_new
        s = s_new
    raise ConvergenceError("z-spread solver did not converge")
