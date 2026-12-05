"""Day-count conventions.

All year fractions are exact ``fractions.Fraction`` values: every supported convention is a
ratio of integers, so no rounding happens until a value is deliberately converted to float
for the fast numeric kernel (see ``schedule.py``).

30U/360        US (NASD) 30/360 incl. end-of-February rules      (Excel basis 0)
30E/360        Eurobond basis                                     (Excel basis 4)
30E/360 ISDA   ISDA 2006 30E/360 (needs the termination date)
ACT/360        actual days / 360
ACT/365F       actual days / 365 fixed                            (Excel basis 3)
ACT/ACT ISDA   365/366 split by calendar year
ACT/ACT ICMA   actual days / (days in coupon period * frequency)  (Excel basis 1 for bonds)
"""
from __future__ import annotations

import calendar
import enum
from bisect import bisect_right
from datetime import date
from fractions import Fraction
from typing import Optional, Sequence

from .errors import BondEngineError


class DayCount(enum.Enum):
    THIRTY_360_US = "30U/360"
    THIRTY_E_360 = "30E/360"
    THIRTY_E_360_ISDA = "30E/360 ISDA"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"

    @classmethod
    def parse(cls, text: "str | DayCount") -> "DayCount":
        if isinstance(text, DayCount):
            return text
        key = " ".join(str(text).upper().replace("_", " ").split())
        try:
            if key in _ALIASES:
                return _ALIASES[key]
            return cls[key.replace(" ", "_")]  # also accept enum member names
        except KeyError:
            raise BondEngineError(
                f"unknown day-count convention {text!r}; supported: "
                + ", ".join(m.value for m in cls)
            ) from None


_ALIASES = {m.value: m for m in DayCount}
_ALIASES.update(
    {
        "30/360": DayCount.THIRTY_360_US,
        "30/360 US": DayCount.THIRTY_360_US,
        "EUROBOND": DayCount.THIRTY_E_360,
        "ACTUAL/360": DayCount.ACT_360,
        "A/360": DayCount.ACT_360,
        "ACT/365": DayCount.ACT_365F,
        "ACTUAL/365": DayCount.ACT_365F,
        "ACT/365 FIXED": DayCount.ACT_365F,
        "A/365F": DayCount.ACT_365F,
        "ACT/ACT": DayCount.ACT_ACT_ICMA,  # bond-market usage of plain "ACT/ACT"
        "ACT/ACT ISMA": DayCount.ACT_ACT_ICMA,
        "ACTUAL/ACTUAL": DayCount.ACT_ACT_ICMA,
    }
)


_MDAYS = (0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def month_days(y: int, m: int) -> int:
    """Days in month (fast replacement for calendar.monthrange)."""
    return 29 if (m == 2 and calendar.isleap(y)) else _MDAYS[m]


def _last_day(d: date) -> int:
    return month_days(d.year, d.month)


def _is_eom(d: date) -> bool:
    return d.day == _last_day(d)


def _is_last_feb(d: date) -> bool:
    return d.month == 2 and _is_eom(d)


def days_30_360(d1: date, d2: date, dc: DayCount, termination: Optional[date] = None) -> int:
    """Day count between d1 and d2 under a 30/360-family rule."""
    dd1, dd2 = d1.day, d2.day
    if dc is DayCount.THIRTY_360_US:
        if _is_last_feb(d1) and _is_last_feb(d2):
            dd2 = 30
        if _is_last_feb(d1):
            dd1 = 30
        if dd2 == 31 and dd1 >= 30:
            dd2 = 30
        if dd1 == 31:
            dd1 = 30
    elif dc is DayCount.THIRTY_E_360:
        dd1 = min(dd1, 30)
        dd2 = min(dd2, 30)
    elif dc is DayCount.THIRTY_E_360_ISDA:
        if _is_eom(d1):
            dd1 = 30
        # the termination date is exempt only when it falls in February
        if _is_eom(d2) and not (termination is not None and d2 == termination and d2.month == 2):
            dd2 = 30
    else:
        raise BondEngineError(f"{dc} is not a 30/360-family convention")
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


def _ratio(num: int, den: int, exact: bool):
    return Fraction(num, den) if exact else num / den


def _act_act_isda(d1: date, d2: date, exact: bool):
    if d1.year == d2.year:
        return _ratio((d2 - d1).days, 366 if calendar.isleap(d1.year) else 365, exact)
    first = _ratio((date(d1.year + 1, 1, 1) - d1).days, 366 if calendar.isleap(d1.year) else 365, exact)
    last = _ratio((d2 - date(d2.year, 1, 1)).days, 366 if calendar.isleap(d2.year) else 365, exact)
    return first + (d2.year - d1.year - 1) + last


def _act_act_icma(d1: date, d2: date, grid: Sequence[date], freq: int, exact: bool):
    """Sum of overlap_days / (cell_days * freq) over the notional regular-period grid."""
    if d1 < grid[0] or d2 > grid[-1]:
        raise BondEngineError(f"ACT/ACT ICMA grid {grid[0]}..{grid[-1]} does not cover {d1}..{d2}")
    total = Fraction(0) if exact else 0.0
    i = max(bisect_right(grid, d1) - 1, 0)
    while i < len(grid) - 1 and grid[i] < d2:
        a, b = grid[i], grid[i + 1]
        lo, hi = max(a, d1), min(b, d2)
        if hi > lo:
            total += _ratio((hi - lo).days, (b - a).days * freq, exact)
        i += 1
    return total


def year_fraction(
    dc: DayCount,
    d1: date,
    d2: date,
    *,
    grid: Optional[Sequence[date]] = None,
    freq: Optional[int] = None,
    termination: Optional[date] = None,
    exact: bool = True,
):
    """Year fraction from d1 to d2 (requires d1 <= d2).

    ``exact=True`` returns a ``Fraction`` (used for the verification path); ``exact=False``
    returns the correctly-rounded-per-term float used on the fast path.
    """
    if d2 < d1:
        raise BondEngineError(f"year_fraction requires d1 <= d2, got {d1} > {d2}")
    if d1 == d2:
        return Fraction(0) if exact else 0.0
    if dc is DayCount.ACT_365F:
        return _ratio((d2 - d1).days, 365, exact)
    if dc is DayCount.ACT_360:
        return _ratio((d2 - d1).days, 360, exact)
    if dc is DayCount.ACT_ACT_ISDA:
        return _act_act_isda(d1, d2, exact)
    if dc is DayCount.ACT_ACT_ICMA:
        if grid is None or freq is None:
            raise BondEngineError("ACT/ACT ICMA needs the regular-period grid and coupon frequency")
        return _act_act_icma(d1, d2, grid, freq, exact)
    return _ratio(days_30_360(d1, d2, dc, termination), 360, exact)
