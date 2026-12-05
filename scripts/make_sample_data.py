"""Regenerates data/sample_*.{json,csv}. Deterministic (fixed seed); run: python scripts/make_sample_data.py

The bonds are illustrative instruments (not real securities) chosen to exercise every
convention the engine supports: each one targets a different edge case.
"""
import csv
import json
import math
import random
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
SETTLE = "2026-12-07"


def bond(bond_id, issue, maturity, coupon, quote, freq=2, dc="ACT/ACT ICMA", bdc="MODIFIED_FOLLOWING",
         settle=SETTLE, notional=10_000_000, **extra):
    d = {"bond_id": bond_id, "issue_date": issue, "maturity_date": maturity, "coupon_rate": coupon,
         "frequency": freq, "day_count": dc, "business_day_convention": bdc, "calendar": "IN-SAMPLE",
         "settlement_date": settle, "quote": quote, "notional": notional}
    d.update(extra)
    return d


Y = lambda v: {"type": "yield", "value": v}
C = lambda v: {"type": "clean_price", "value": v}

BONDS = [
    bond("SAMPLE-GSEC-2036", "2026-06-15", "2036-06-15", 0.0710, Y(0.0695), dc="30U/360", bdc="FOLLOWING"),
    bond("SAMPLE-CORP-2029-QUARTERLY", "2024-09-30", "2029-09-30", 0.0925, C(100.35), freq=4, dc="ACT/365F"),
    bond("SAMPLE-CORP-2031-ANNUAL", "2026-03-20", "2031-03-20", 0.0880, Y(0.0905), freq=1),
    bond("SAMPLE-ZERO-2028", "2026-06-01", "2028-12-01", 0, Y(0.081), dc="ACT/365F", zero_coupon=True),
    bond("SAMPLE-ZERO-SHORT-2027", "2026-09-15", "2027-03-15", 0, Y(0.072), dc="ACT/365F", zero_coupon=True),
    bond("SAMPLE-AMORT-2030", "2025-09-30", "2030-09-30", 0.0950, C(99.2), dc="30E/360",
         amortization=[["2028-03-31", 0.25], ["2029-03-31", 0.25], ["2030-03-31", 0.25]]),
    bond("SAMPLE-CALLABLE-2036", "2021-12-15", "2036-12-15", 0.0850, C(103.5), dc="30U/360",
         calls=[["2029-12-15", 101], ["2031-12-15", 100]]),
    bond("SAMPLE-PUTABLE-2033", "2023-06-15", "2033-06-15", 0.0775, Y(0.0820), puts=[["2030-06-15", 100]]),
    bond("SAMPLE-LONG-STUB-2031", "2026-09-10", "2031-03-15", 0.0800, Y(0.0830), eom=False,
         first_coupon_date="2027-03-15"),
    bond("SAMPLE-SHORT-STUB-2030", "2026-11-20", "2030-03-31", 0.0800, Y(0.0765), first_coupon_date="2027-03-31"),
    bond("SAMPLE-MONTHLY-2029", "2026-03-05", "2029-03-05", 0.1200, C(101.2), freq=12, dc="30E/360"),
    bond("SAMPLE-FEB-EOM-2031", "2026-02-28", "2031-02-28", 0.0690, Y(0.0700), dc="30E/360 ISDA"),
    bond("SAMPLE-LONG-2056-ANNUAL", "2026-07-01", "2056-07-01", 0.0725, Y(0.0735), freq=1, dc="ACT/ACT ISDA"),
    bond("SAMPLE-DEEP-DISCOUNT-2033", "2026-04-30", "2033-04-30", 0.0100, Y(0.0900), dc="ACT/360"),
    bond("SAMPLE-ON-COUPON-DATE", "2024-12-15", "2029-12-15", 0.0800, Y(0.0800), settle="2026-12-15"),
    bond("SAMPLE-LAST-PERIOD-2027", "2025-02-15", "2027-02-15", 0.0850, C(100.40)),
    bond("SAMPLE-ZSPREAD-2032", "2025-05-15", "2032-05-15", 0.0900, {"type": "z_spread", "value": 0.0125}, dc="30U/360"),
    bond("SAMPLE-DIRTY-2028", "2025-08-10", "2028-08-10", 0.0880, {"type": "dirty_price", "value": 101.7}, freq=4, dc="ACT/365F"),
]

# Illustrative fixed-date public holidays (Republic Day, Independence Day, Gandhi Jayanti, Christmas)
HOL = [f"{y}-{md}" for y in range(2026, 2057) for md in ("01-26", "08-15", "10-02", "12-25")]

doc = {"calendars": {"IN-SAMPLE": HOL}, "bonds": BONDS}
(DATA / "sample_bonds.json").write_text(json.dumps(doc, indent=1) + "\n")

curve = [("2027-03-07", 0.0640), ("2027-06-07", 0.0655), ("2027-12-07", 0.0670), ("2028-12-07", 0.0690),
         ("2029-12-07", 0.0700), ("2031-12-07", 0.0710), ("2033-12-07", 0.0715), ("2036-12-07", 0.0720),
         ("2046-12-07", 0.0730), ("2056-12-07", 0.0735)]
with open(DATA / "sample_curve.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["date", "zero_rate"])
    w.writerows(curve)

# Demand observations for SAMPLE-CORP-2031-ANNUAL: constant elasticity -6.5 plus log-normal noise
rng = random.Random(20261207)
with open(DATA / "sample_orders.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["price", "quantity"])
    for _ in range(60):
        p = round(rng.uniform(96.5, 100.5), 3)
        q = 2_000_000 * (p / 98.5) ** -6.5 * math.exp(rng.gauss(0, 0.10))
        w.writerow([p, int(round(q, -2))])
print("wrote", [p.name for p in sorted(DATA.glob("sample_*"))])
