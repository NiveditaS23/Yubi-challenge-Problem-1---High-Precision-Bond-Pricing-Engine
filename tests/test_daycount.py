import random
import unittest
from datetime import date, timedelta
from fractions import Fraction

from bondengine.daycount import DayCount, days_30_360, year_fraction
from bondengine.errors import BondEngineError


class DayCountKnownValues(unittest.TestCase):
    def test_act_act_isda_isda_document_example(self):
        # 2003-11-01 -> 2004-05-01 = 61/365 + 121/366 (ISDA 2006 definitions, 4.16(b))
        yf = year_fraction(DayCount.ACT_ACT_ISDA, date(2003, 11, 1), date(2004, 5, 1))
        self.assertEqual(yf, Fraction(61, 365) + Fraction(121, 366))

    def test_act_act_isda_multi_year(self):
        yf = year_fraction(DayCount.ACT_ACT_ISDA, date(2019, 7, 1), date(2022, 7, 1))
        self.assertEqual(yf, Fraction(184, 365) + 2 + Fraction(181, 365))

    def test_simple_actual_conventions(self):
        d1, d2 = date(2026, 1, 31), date(2026, 7, 31)
        self.assertEqual(year_fraction(DayCount.ACT_360, d1, d2), Fraction(181, 360))
        self.assertEqual(year_fraction(DayCount.ACT_365F, d1, d2), Fraction(181, 365))

    def test_30u_360_end_of_february_rules(self):
        # both last day of Feb -> 30/30 ; 2007-02-28 -> 2007-03-31 : d1->30, d2->30
        self.assertEqual(days_30_360(date(2007, 2, 28), date(2007, 3, 31), DayCount.THIRTY_360_US), 30)
        self.assertEqual(days_30_360(date(2008, 2, 29), date(2008, 8, 31), DayCount.THIRTY_360_US), 180)
        self.assertEqual(days_30_360(date(2007, 2, 28), date(2008, 2, 29), DayCount.THIRTY_360_US), 360)

    def test_30e_360(self):
        self.assertEqual(days_30_360(date(2008, 1, 31), date(2008, 3, 31), DayCount.THIRTY_E_360), 60)
        # unlike 30U, d1=30 & d2=31 -> d2 becomes 30 under 30E too
        self.assertEqual(days_30_360(date(2008, 1, 30), date(2008, 3, 31), DayCount.THIRTY_E_360), 60)
        # 30E: d1 = 28th stays 28 (no Feb rule)
        self.assertEqual(days_30_360(date(2007, 2, 28), date(2007, 3, 31), DayCount.THIRTY_E_360), 32)

    def test_30e_360_isda_termination_date_exemption(self):
        d1, d2 = date(2007, 8, 31), date(2008, 2, 29)
        with_term = days_30_360(d1, d2, DayCount.THIRTY_E_360_ISDA, termination=d2)
        without = days_30_360(d1, d2, DayCount.THIRTY_E_360_ISDA, termination=None)
        self.assertEqual(with_term, 179)  # February termination date is NOT rolled to 30
        self.assertEqual(without, 180)

    def test_icma_regular_and_partial_periods(self):
        grid = [date(2007, 11, 15), date(2008, 5, 15), date(2008, 11, 15)]
        full = year_fraction(DayCount.ACT_ACT_ICMA, grid[0], grid[1], grid=grid, freq=2)
        self.assertEqual(full, Fraction(1, 2))
        part = year_fraction(DayCount.ACT_ACT_ICMA, date(2007, 11, 15), date(2008, 2, 15), grid=grid, freq=2)
        self.assertEqual(part, Fraction(92, 182 * 2))

    def test_icma_across_two_cells_sums_overlaps(self):
        grid = [date(2026, 9, 15), date(2027, 3, 15), date(2027, 9, 15)]
        yf = year_fraction(DayCount.ACT_ACT_ICMA, date(2026, 12, 1), date(2027, 6, 1), grid=grid, freq=2)
        self.assertEqual(yf, Fraction(104, 181 * 2) + Fraction(78, 184 * 2))

    def test_zero_length_and_invalid_order(self):
        for dc in DayCount:
            self.assertEqual(year_fraction(dc, date(2026, 1, 1), date(2026, 1, 1), grid=[date(2025, 1, 1), date(2027, 1, 1)], freq=1), 0)
        with self.assertRaises(BondEngineError):
            year_fraction(DayCount.ACT_360, date(2026, 2, 1), date(2026, 1, 1))

    def test_icma_requires_grid_that_covers_the_interval(self):
        with self.assertRaises(BondEngineError):
            year_fraction(DayCount.ACT_ACT_ICMA, date(2026, 1, 1), date(2026, 6, 1))
        with self.assertRaises(BondEngineError):
            year_fraction(DayCount.ACT_ACT_ICMA, date(2026, 1, 1), date(2028, 1, 1),
                          grid=[date(2026, 1, 1), date(2027, 1, 1)], freq=1)

    def test_parse_aliases_and_errors(self):
        self.assertIs(DayCount.parse("30/360"), DayCount.THIRTY_360_US)
        self.assertIs(DayCount.parse("act/365"), DayCount.ACT_365F)
        self.assertIs(DayCount.parse("ACT_ACT_ICMA"), DayCount.ACT_ACT_ICMA)
        self.assertIs(DayCount.parse("act/act"), DayCount.ACT_ACT_ICMA)
        self.assertIs(DayCount.parse(DayCount.ACT_360), DayCount.ACT_360)
        with self.assertRaises(BondEngineError):
            DayCount.parse("ACT/366")


class DayCountProperties(unittest.TestCase):
    def test_float_path_matches_exact_path_and_is_additive(self):
        rng = random.Random(11)
        for _ in range(600):
            d1 = date(2000, 1, 1) + timedelta(days=rng.randint(0, 9000))
            d3 = d1 + timedelta(days=rng.randint(2, 4000))
            d2 = d1 + (d3 - d1) // 2
            grid = [date(1999, 1, 1) + timedelta(days=182 * i) for i in range(120)]
            for dc in DayCount:
                kw = dict(grid=grid, freq=2)
                ex = year_fraction(dc, d1, d3, exact=True, **kw)
                fl = year_fraction(dc, d1, d3, exact=False, **kw)
                self.assertAlmostEqual(float(ex), fl, delta=1e-12, msg=f"{dc} {d1} {d3}")
                self.assertGreater(ex, 0)
                if dc in (DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ICMA, DayCount.ACT_ACT_ISDA):
                    # actual-based conventions are exactly additive over a split point
                    self.assertEqual(
                        year_fraction(dc, d1, d2, **kw) + year_fraction(dc, d2, d3, **kw), ex
                    )


if __name__ == "__main__":
    unittest.main()
