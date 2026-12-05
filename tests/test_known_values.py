"""Published reference values (Microsoft Excel documentation examples for PRICE, YIELD,
ACCRINT, DURATION, MDURATION) and closed-form identities."""
import unittest
from datetime import date

from bondengine import pricing
from bondengine.models import BondTerms
from bondengine.schedule import compile_bond


def bond(issue, maturity, rate, freq=2, dc="30U/360", **kw):
    return BondTerms("K", date.fromisoformat(issue), date.fromisoformat(maturity), rate, freq, dc, **kw)


class ExcelReferenceValues(unittest.TestCase):
    def test_price(self):
        # PRICE(2008-02-15, 2017-11-15, 5.75%, 6.5%, 100, 2, 0) = 94.63436162
        cb = compile_bond(bond("2007-11-15", "2017-11-15", "0.0575"), date(2008, 2, 15))
        self.assertAlmostEqual(pricing.price_from_yield(cb, 0.065)["clean"], 94.63436162, places=8)

    def test_yield(self):
        # YIELD(2008-02-15, 2016-11-15, 5.75%, 95.04287, 100, 2, 0) = 6.5%  (price given to 5dp)
        cb = compile_bond(bond("2007-11-15", "2016-11-15", "0.0575"), date(2008, 2, 15))
        self.assertAlmostEqual(pricing.yield_from_price(cb, clean=95.04287), 0.065, places=7)

    def test_accrued_interest(self):
        # ACCRINT(issue 2008-03-01, first 2008-08-31, settle 2008-05-01, 10%, par 1000, 2, 0) = 16.666667
        cb = compile_bond(bond("2008-03-01", "2013-08-31", "0.10", first_coupon_date="2008-08-31"), date(2008, 5, 1))
        self.assertAlmostEqual(cb.accrued * 10, 16.666667, places=6)

    def test_duration_and_modified_duration(self):
        # DURATION(2008-01-01, 2016-01-01, 8%, 9%, 2, 1) = 5.993775 ; MDURATION = 5.735669
        cb = compile_bond(bond("2005-07-01", "2016-01-01", "0.08", dc="ACT/ACT ICMA"), date(2008, 1, 1))
        a = pricing.analytics(cb, 0.09)
        self.assertAlmostEqual(a.macaulay_duration, 5.993775, places=6)
        self.assertAlmostEqual(a.modified_duration, 5.735669, places=5)  # Excel docs truncate to 6dp


class ClosedForms(unittest.TestCase):
    def test_par_bond_on_coupon_date_prices_at_100(self):
        for freq in (1, 2, 4, 12):
            for dc in ("30U/360", "30E/360", "ACT/ACT ICMA"):
                cb = compile_bond(bond("2024-03-15", "2031-03-15", "0.0825", freq, dc), date(2026, 3, 15))
                self.assertAlmostEqual(pricing.price_from_yield(cb, 0.0825)["clean"], 100.0, places=10, msg=f"{freq} {dc}")

    def test_zero_coupon_compound_and_simple_regimes(self):
        long = BondTerms("Z", date(2026, 1, 1), date(2028, 1, 1), 0, zero_coupon=True, day_count="ACT/365F")
        cb = compile_bond(long, date(2026, 1, 1))
        self.assertAlmostEqual(pricing.dirty_price(cb.maturity, 1, 0.08), 100 / 1.08**2, places=10)
        short = BondTerms("Z", date(2026, 9, 15), date(2027, 3, 15), 0, zero_coupon=True, day_count="ACT/365F")
        cb = compile_bond(short, date(2026, 12, 7))
        self.assertAlmostEqual(pricing.dirty_price(cb.maturity, 1, 0.072), 100 / (1 + 0.072 * 98 / 365), places=10)
        self.assertEqual(cb.accrued, 0.0)

    def test_last_period_uses_simple_interest(self):
        t = bond("2025-02-15", "2027-02-15", "0.085", dc="ACT/ACT ICMA")
        cb = compile_bond(t, date(2026, 12, 7))
        tau = cb.maturity.tau[0]
        self.assertTrue(cb.maturity.single_cf and tau < 1)
        expected = (100 + 4.25) / (1 + tau * 0.06 / 2)
        self.assertAlmostEqual(pricing.dirty_price(cb.maturity, 2, 0.06), expected, places=10)

    def test_known_first_period_exponent(self):
        # settlement mid-period: tau_1 = 0.5 for 30U/360 (Excel PRICE example), 20 flows
        cb = compile_bond(bond("2007-11-15", "2017-11-15", "0.0575"), date(2008, 2, 15))
        self.assertEqual(cb.maturity.tau[:3], (0.5, 1.5, 2.5))
        self.assertEqual(len(cb.maturity.tau), 20)
        self.assertAlmostEqual(cb.accrued, 1.4375)


if __name__ == "__main__":
    unittest.main()
