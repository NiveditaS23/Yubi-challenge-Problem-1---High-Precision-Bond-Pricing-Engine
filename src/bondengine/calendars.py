"""Business-day calendars and adjustment conventions.

No country calendar is hard-coded: holidays are *data* supplied with the input file
(``calendars`` block), so the engine stays market-agnostic.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass
from datetime import date, timedelta
from typing import FrozenSet, Iterable

from .errors import BondEngineError


class BusinessDayConvention(enum.Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"

    @classmethod
    def parse(cls, text: "str | BusinessDayConvention") -> "BusinessDayConvention":
        if isinstance(text, BusinessDayConvention):
            return text
        key = str(text).upper().replace(" ", "_").replace("-", "_")
        try:
            return cls(key)
        except ValueError:
            raise BondEngineError(
                f"unknown business-day convention {text!r}; supported: "
                + ", ".join(m.value for m in cls)
            ) from None


@dataclass(frozen=True)
class BusinessCalendar:
    """Weekend set (Monday=0) plus an explicit holiday set. Hashable, hence cache-friendly."""

    name: str = "WEEKENDS"
    holidays: FrozenSet[date] = frozenset()
    weekend: FrozenSet[int] = frozenset({5, 6})

    @classmethod
    def from_iso(cls, name: str, iso_dates: Iterable[str], weekend=(5, 6)) -> "BusinessCalendar":
        try:
            hol = frozenset(date.fromisoformat(s) for s in iso_dates)
        except ValueError as exc:
            raise BondEngineError(f"calendar {name!r}: bad holiday date ({exc})") from None
        return cls(name, hol, frozenset(weekend))

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self.weekend and d not in self.holidays

    def _roll(self, d: date, step: int) -> date:
        for _ in range(400):  # guards against a degenerate all-holiday calendar
            if self.is_business_day(d):
                return d
            d += timedelta(days=step)
        raise BondEngineError(f"calendar {self.name!r} has no business day near {d}")

    def adjust(self, d: date, bdc: BusinessDayConvention) -> date:
        if bdc is BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d
        if bdc is BusinessDayConvention.FOLLOWING:
            return self._roll(d, +1)
        if bdc is BusinessDayConvention.PRECEDING:
            return self._roll(d, -1)
        if bdc is BusinessDayConvention.MODIFIED_FOLLOWING:
            r = self._roll(d, +1)
            return r if r.month == d.month else self._roll(d, -1)
        r = self._roll(d, -1)  # MODIFIED_PRECEDING
        return r if r.month == d.month else self._roll(d, +1)


WEEKENDS_ONLY = BusinessCalendar()
