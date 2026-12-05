import unittest
from datetime import date
from decimal import Decimal
from fractions import Fraction

from bondengine.calendars import BusinessCalendar, BusinessDayConvention as B
from bondengine.daycount import DayCount
from bondengine.errors import BondEngineError, InvalidRequestError, InvalidTermsError
from bondengine.models import BondTerms
from bondengine.schedule import build_schedule, compile_bond

CAL = BusinessCalendar.from_iso("T", ["2026-12-25"])


class Calendars(unittest.TestCase):
    def test_weekend_adjustments(self):
        sat = date(2026, 12, 5)
        self.assertEqual(sat.weekday(), 5)
        self.assertEqual(CAL.adjust(sat, B.FOLLOWING), date(2026, 12, 7))
        self.assertEqual(CAL.adjust(sat, B.PRECEDING), date(2026, 12, 4))
        self.assertEqual(CAL.adjust(sat, B.UNADJUSTED), sat)
        self.assertEqual(CAL.adjust(date(2026, 12, 7), B.FOLLOWING), date(2026, 12, 7))

    def test_modified_conventions_do_not_cross_month_end(self):
        sat = date(2026, 5, 30)
        self.assertEqual(sat.weekday(), 5)
        self.assertEqual(CAL.adjust(sat, B.FOLLOWING), date(2026, 6, 1))
        self.assertEqual(CAL.adjust(sat, B.MODIFIED_FOLLOWING), date(2026, 5, 29))
        sat2 = date(2026, 8, 1)
        self.assertEqual(sat2.weekday(), 5)
        self.assertEqual(CAL.adjust(sat2, B.PRECEDING), date(2026, 7, 31))
        self.assertEqual(CAL.adjust(sat2, B.MODIFIED_PRECEDING), date(2026, 8, 3))

    def test_holidays_and_holiday_weekend_runs(self):
        self.assertEqual(CAL.adjust(date(2026, 12, 25), B.FOLLOWING), date(2026, 12, 28))
        cal = BusinessCalendar.from_iso("X", ["2026-12-24", "2026-12-25"])  # Thu+Fri holidays
        self.assertEqual(cal.adjust(date(2026, 12, 24), B.FOLLOWING), date(2026, 12, 28))
        self.assertEqual(cal.adjust(date(2026, 12, 25), B.PRECEDING), date(2026, 12, 23))

    def test_bad_input(self):
        with self.assertRaises(BondEngineError):
            BusinessCalendar.from_iso("bad", ["2026-13-01"])
        with self.assertRaises(BondEngineError):
            B.parse("SOMETIMES")
        everyday = BusinessCalendar("never", weekend=frozenset(range(7)))
        with self.assertRaises(BondEngineError):
            everyday.adjust(date(2026, 1, 1), B.FOLLOWING)


def T(**kw):
    base = dict(bond_id="T", issue_date=date(2024, 1, 15), maturity_date=date(2029, 1, 15),
                coupon_rate="0.08", frequency=2, day_count="30U/360")
    base.update(kw)
    return BondTerms(**base)


class Schedules(unittest.TestCase):
    def test_regular_semiannual_dates_are_backward_from_maturity(self):
        s = build_schedule(T(maturity_date=date(2029, 11, 15), issue_date=date(2019, 11, 15)))
        self.assertEqual(s.n, 20)
        self.assertEqual(s.ends[-1], date(2029, 11, 15))
        self.assertEqual(s.ends[0], date(2020, 5, 15))
        self.assertEqual(s.starts[0], date(2019, 11, 15))

    def test_end_of_month_rule(self):
        eom = build_schedule(T(issue_date=date(2026, 2, 28), maturity_date=date(2030, 2, 28), eom=True))
        self.assertIn(date(2029, 8, 31), eom.ends)
        self.assertIn(date(2028, 2, 29), eom.ends)  # leap-year February end
        no = build_schedule(T(issue_date=date(2026, 2, 28), maturity_date=date(2030, 2, 28), eom=False))
        self.assertIn(date(2029, 8, 28), no.ends)

    def test_short_first_stub_icma_uses_quasi_period(self):
        t = T(issue_date=date(2026, 11, 20), maturity_date=date(2030, 3, 31), first_coupon_date=date(2027, 3, 31),
              day_count="ACT/ACT ICMA")
        s = build_schedule(t, exact=True)
        self.assertEqual(s.ends[0], date(2027, 3, 31))
        self.assertEqual(s.grid[0], date(2026, 9, 30))  # quasi coupon date before issue
        self.assertEqual(s.year_fractions[0], Fraction(131, 182 * 2))
        self.assertEqual(s.year_fractions[1], Fraction(1, 2))

    def test_long_first_stub_spans_two_quasi_periods(self):
        t = T(issue_date=date(2026, 9, 10), maturity_date=date(2031, 3, 15), first_coupon_date=date(2027, 3, 15),
              day_count="ACT/ACT ICMA", eom=False)
        s = build_schedule(t, exact=True)
        # 2026-09-10..09-15 is 5 of the 184 days of the quasi period 2026-03-15..09-15; the second
        # quasi period 2026-09-15..2027-03-15 is covered in full.  Crucially the quasi date
        # 2026-09-15 is NOT a payment date: there is exactly one first (long) coupon.
        self.assertEqual(s.ends[0], date(2027, 3, 15))
        self.assertEqual(s.year_fractions[0], Fraction(5, 184 * 2) + Fraction(1, 2))
        self.assertEqual(s.n, 9)  # the long stub + 8 regular semi-annual periods (Mar-2027 .. Mar-2031)

    def test_inconsistent_first_coupon_is_rejected(self):
        with self.assertRaises(InvalidTermsError):
            build_schedule(T(first_coupon_date=date(2024, 4, 1)))

    def test_options_and_amortization_must_sit_on_coupon_dates(self):
        for fld, val in (("amortization", [[date(2025, 3, 1), "0.1"]]), ("calls", [[date(2025, 3, 1), 101]]),
                         ("puts", [[date(2025, 3, 1), 100]])):
            with self.assertRaises(InvalidTermsError, msg=fld):
                build_schedule(T(**{fld: val}))

    def test_principal_is_conserved_exactly(self):
        t = T(amortization=[[date(2025, 7, 15), "0.2"], [date(2026, 7, 15), "0.3"]], redemption=100)
        s = build_schedule(t, exact=True)
        total = sum(s.interim_principal) + s.out_before[-1] * 100
        self.assertEqual(total, 100)
        self.assertEqual(s.out_before[-1], Fraction(1, 2))

    def test_amortizing_coupons_are_on_outstanding_balance(self):
        t = T(amortization=[[date(2025, 7, 15), "0.5"]], coupon_rate="0.10")
        s = build_schedule(t, exact=True)
        i = s.ends.index(date(2025, 7, 15))
        self.assertEqual(s.coupons[i], Fraction(5))      # 100 * 10% * 1/2
        self.assertEqual(s.coupons[i + 1], Fraction(5, 2))  # half the balance

    def test_payment_dates_adjust_but_accrual_dates_do_not(self):
        t = T(issue_date=date(2026, 3, 1), maturity_date=date(2028, 8, 29), business_day_convention="FOLLOWING")
        s = build_schedule(t, CAL)
        self.assertEqual(s.ends[-1], date(2028, 8, 29))  # a Tuesday: unchanged
        t2 = T(issue_date=date(2026, 3, 1), maturity_date=date(2028, 9, 2), business_day_convention="FOLLOWING")
        s2 = build_schedule(t2, CAL)
        self.assertEqual(date(2028, 9, 2).weekday(), 5)
        self.assertEqual(s2.ends[-1], date(2028, 9, 2))
        self.assertEqual(s2.pay_dates[-1], date(2028, 9, 4))

    def test_compile_boundaries(self):
        t = T()
        with self.assertRaises(InvalidRequestError):
            compile_bond(t, date(2023, 12, 31))
        with self.assertRaises(InvalidRequestError):
            compile_bond(t, t.maturity_date)
        c = compile_bond(t, date(2026, 7, 15))  # exactly on a coupon date
        self.assertEqual(c.accrued, 0.0)
        self.assertEqual(c.maturity.tau[0], 1.0)
        self.assertEqual(c.next_coupon, date(2027, 1, 15))

    def test_settlement_on_issue_date_has_zero_accrued(self):
        c = compile_bond(T(), date(2024, 1, 15))
        self.assertEqual(c.accrued, 0.0)
        self.assertEqual(len(c.maturity.tau), 10)

    def test_exact_and_float_compilation_agree(self):
        t = T(issue_date=date(2026, 9, 10), maturity_date=date(2031, 3, 15), first_coupon_date=date(2027, 3, 15),
              day_count="ACT/ACT ICMA", eom=False)
        a = compile_bond(t, date(2026, 12, 7), exact=False)
        b = compile_bond(t, date(2026, 12, 7), exact=True)
        for x, y in zip(a.maturity.amount, b.maturity.amount):
            self.assertAlmostEqual(x, y, delta=1e-12)
        self.assertAlmostEqual(a.accrued, b.accrued, delta=1e-12)
        self.assertIsNone(a.maturity.tau_exact)
        self.assertIsNotNone(b.maturity.tau_exact)

    def test_call_and_put_scenarios_are_truncated(self):
        t = T(calls=[[date(2026, 1, 15), 102]], puts=[[date(2027, 1, 15), 100]])
        c = compile_bond(t, date(2025, 3, 3))
        kinds = [s.kind for s in c.scenarios]
        self.assertEqual(kinds, ["maturity", "call", "put"])
        call = c.of_kind("call")[0]
        self.assertEqual(call.pay_dates[-1], date(2026, 1, 15))
        self.assertAlmostEqual(call.amount[-1], 4.0 + 102.0)  # last coupon + call price
        # a call date already passed at settlement is dropped
        c2 = compile_bond(t, date(2026, 6, 1))
        self.assertEqual([s.kind for s in c2.scenarios], ["maturity", "put"])


if __name__ == "__main__":
    unittest.main()
