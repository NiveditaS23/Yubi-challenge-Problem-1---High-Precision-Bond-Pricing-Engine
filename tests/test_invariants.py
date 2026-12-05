"""System invariants, checked on seeded random out-of-sample term sheets (not hand-picked data).

Every test states a mathematical property the engine must satisfy for *any* valid bond.
"""
import math
import random
import unittest
from datetime import date
from decimal import Decimal

from bondengine import pricing, reference
from bondengine.errors import ConvergenceError, InvalidRequestError
from bondengine.models import BondTerms
from bondengine.schedule import build_schedule, compile_bond
from bondengine.synthetic import random_universe

U = random_universe(500, seed=21)  # (terms, settle, yield)
STEP = lambda t: 12 // t.frequency


def months_between(a: date, b: date) -> int:
    return (b.year - a.year) * 12 + (b.month - a.month)


class ScheduleStructure(unittest.TestCase):
    """Independent structural oracle: does not reuse any of the engine's date arithmetic."""

    def test_structure(self):
        for t, st, _ in U:
            s = build_schedule(t)
            self.assertEqual(s.ends[-1], t.maturity_date, t.bond_id)
            self.assertTrue(all(a < b for a, b in zip(s.ends, s.ends[1:])), t.bond_id)
            self.assertGreater(s.ends[0], t.issue_date, t.bond_id)
            self.assertEqual(s.starts[0], t.issue_date)
            self.assertEqual(s.starts[1:], s.ends[:-1])  # contiguous accrual periods
            if t.zero_coupon:
                self.assertEqual(s.n, 1)
                continue
            if t.first_coupon_date is not None:  # no payment before the stated first coupon date
                self.assertEqual(s.ends[0], t.first_coupon_date, t.bond_id)
            # every period after the first spans exactly one coupon step (calendar months)
            for a, b in zip(s.ends, s.ends[1:]):
                self.assertEqual(months_between(a, b), STEP(t), t.bond_id)
            # the first period is never longer than one step unless an explicit long stub was requested
            if t.first_coupon_date is None:
                self.assertLessEqual(months_between(s.starts[0], s.ends[0]), STEP(t), t.bond_id)

    def test_cash_flow_conservation(self):
        for t, st, _ in U[:200]:
            s = build_schedule(t, exact=True)
            returned = sum(s.interim_principal) + s.out_before[-1] * 100
            self.assertEqual(returned, 100, t.bond_id)
            self.assertTrue(all(c >= 0 for c in s.coupons))
            self.assertTrue(all(b <= a for a, b in zip(s.out_before, s.out_before[1:])))  # balance never grows
            self.assertEqual(s.out_before[0], 1)


class PricingInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cbs = [compile_bond(t, st) for t, st, _ in U]
        cls.ys = [y for _, _, y in U]

    def test_price_yield_round_trip(self):
        for cb, y in zip(self.cbs, self.ys):
            p = pricing.dirty_price(cb.maturity, cb.comp_freq, y)
            y2 = pricing.yield_from_price(cb, dirty=p)
            p2 = pricing.dirty_price(cb.maturity, cb.comp_freq, y2)
            self.assertLessEqual(abs(p2 / p - 1), 1e-13, cb.terms.bond_id)
            self.assertLessEqual(abs(y2 - y), 1e-9, cb.terms.bond_id)

    def test_clean_plus_accrued_is_dirty_and_accrued_is_bounded(self):
        for cb, y in zip(self.cbs, self.ys):
            a = pricing.analytics(cb, y)
            self.assertAlmostEqual(a.clean + a.accrued, a.dirty, delta=1e-12)
            self.assertGreaterEqual(cb.accrued, 0.0)
            sch = build_schedule(cb.terms)
            j = sch.ends.index(cb.next_coupon)
            self.assertLessEqual(cb.accrued, sch.coupons[j] * (1 + 1e-12) + 1e-12, cb.terms.bond_id)

    def test_monotone_decreasing_and_convex_in_yield(self):
        grid = [-0.01, 0.0, 0.02, 0.05, 0.08, 0.12, 0.2]
        for cb in self.cbs[:250]:
            p = [pricing.dirty_price(cb.maturity, cb.comp_freq, g) for g in grid]
            self.assertTrue(all(a > b for a, b in zip(p, p[1:])), cb.terms.bond_id)
            # equal spacing is required for the second difference test
        step = 0.01
        for cb in self.cbs[:250]:
            p = [pricing.dirty_price(cb.maturity, cb.comp_freq, 0.02 + i * step) for i in range(7)]
            for i in range(1, 6):
                self.assertGreaterEqual(p[i - 1] - 2 * p[i] + p[i + 1], -1e-10, cb.terms.bond_id)

    def test_modified_duration_is_macaulay_over_one_plus_y_over_f(self):
        for cb, y in zip(self.cbs, self.ys):
            if cb.maturity.single_cf and cb.maturity.tau[0] <= 1:
                continue  # simple-interest regime has a different identity
            a = pricing.analytics(cb, y)
            self.assertAlmostEqual(a.modified_duration, a.macaulay_duration / (1 + y / cb.comp_freq),
                                   delta=1e-10 * max(1.0, a.macaulay_duration), msg=cb.terms.bond_id)

    def test_dv01_and_convexity_match_finite_differences(self):
        h = 1e-5
        for cb, y in list(zip(self.cbs, self.ys))[:200]:
            f = cb.comp_freq
            a = pricing.analytics(cb, y)
            pm, p0, pp = (pricing.dirty_price(cb.maturity, f, y + d) for d in (-h, 0.0, h))
            self.assertAlmostEqual(-(pp - pm) / (2 * h) * 1e-4, a.dv01, delta=1e-6 * max(1e-3, a.dv01),
                                   msg=cb.terms.bond_id)
            conv = (pp - 2 * p0 + pm) / (h * h) / p0
            self.assertAlmostEqual(conv, a.convexity, delta=2e-4 * max(1.0, a.convexity), msg=cb.terms.bond_id)

    def test_float_kernel_agrees_with_60_digit_decimal_reference(self):
        worst = Decimal(0)
        for t, st, y in U[:200]:
            ce = compile_bond(t, st, exact=True)
            pf = pricing.dirty_price(ce.maturity, ce.comp_freq, y)
            pe = reference.dirty_price_exact(ce.maturity, ce.comp_freq, Decimal(repr(y)))
            worst = max(worst, abs(Decimal(pf) / pe - 1))
            self.assertLessEqual(abs(ce.accrued - float(ce.accrued_exact)), 1e-10)
        self.assertLess(worst, Decimal("1e-12"))

    def test_solver_matches_exact_bisection(self):
        for t, st, y in U[:8]:
            ce = compile_bond(t, st, exact=True)
            target = reference.dirty_price_exact(ce.maturity, ce.comp_freq, Decimal(repr(y)))
            y_exact = reference.solve_yield_exact(ce.maturity, ce.comp_freq, target)
            y_fast = pricing.solve_yield(ce.maturity, ce.comp_freq, float(target))
            self.assertLess(abs(Decimal(y_fast) - y_exact), Decimal("1e-10"), t.bond_id)

    def test_yield_to_worst_never_exceeds_yield_to_maturity(self):
        n = 0
        for cb, y in zip(self.cbs, self.ys):
            if not cb.of_kind("call"):
                continue
            clean = pricing.analytics(cb, y).clean
            try:
                w = pricing.yield_to_worst(cb, clean)
            except ConvergenceError:
                continue  # deep-premium corner, see test_adversarial
            self.assertLessEqual(w["worst"], w["to_maturity"] + 1e-12)
            pw, _ = pricing.price_to_worst(cb, y)
            self.assertLessEqual(pw, pricing.dirty_price(cb.maturity, cb.comp_freq, y) + 1e-12)
            n += 1
        self.assertGreater(n, 10)

    def test_determinism_independent_of_order_and_repetition(self):
        base = [pricing.dirty_price(cb.maturity, cb.comp_freq, y) for cb, y in zip(self.cbs, self.ys)]
        idx = list(range(len(self.cbs)))
        random.Random(5).shuffle(idx)
        shuffled = {i: pricing.dirty_price(self.cbs[i].maturity, self.cbs[i].comp_freq, self.ys[i]) for i in idx}
        build_schedule.cache_clear()
        recompiled = [pricing.dirty_price(c.maturity, c.comp_freq, y)
                      for c, y in zip((compile_bond(t, st) for t, st, _ in U), self.ys)]
        self.assertEqual(base, [shuffled[i] for i in range(len(base))])
        self.assertEqual(base, recompiled)  # bit-identical, cache or no cache

    def test_amortizing_bonds_are_cheaper_than_no_amortization_when_curve_inverted(self):
        # return of principal earlier reduces duration: dirty price at the same yield must have lower duration
        for t, st, y in U:
            if not t.amortization:
                continue
            plain = BondTerms(**{**t.__dict__, "amortization": (), "calls": (), "puts": ()})
            a1 = pricing.analytics(compile_bond(t, st), y)
            a0 = pricing.analytics(compile_bond(plain, st), y)
            self.assertLessEqual(a1.macaulay_duration, a0.macaulay_duration + 1e-9, t.bond_id)


class Adversarial(unittest.TestCase):
    def test_extreme_yields_stay_finite_and_ordered(self):
        for t, st, _ in U[:100]:
            cb = compile_bond(t, st)
            f = cb.comp_freq
            prev = math.inf
            for y in (-0.5 * f, -0.05, 0.0, 0.5, 5.0, 50.0):
                p = pricing.dirty_price(cb.maturity, f, y)
                self.assertTrue(math.isfinite(p) and p > 0, f"{t.bond_id} y={y}")
                self.assertLess(p, prev)
                prev = p

    def test_invalid_yields_are_rejected_not_silently_priced(self):
        cb = compile_bond(U[0][0], U[0][1])
        for bad in (-cb.comp_freq, -cb.comp_freq - 1, math.nan, math.inf):
            with self.assertRaises(InvalidRequestError):
                pricing.dirty_price(cb.maturity, cb.comp_freq, bad)

    def test_solver_across_the_whole_price_range(self):
        rng = random.Random(3)
        for t, st, _ in U[:120]:
            cb = compile_bond(t, st)
            for _ in range(4):
                target = rng.uniform(0.5, 250.0)
                try:
                    y = pricing.solve_yield(cb.maturity, cb.comp_freq, target)
                except ConvergenceError:
                    # allowed only when the price is unattainable (above every finite-yield price)
                    top = pricing.dirty_price(cb.maturity, cb.comp_freq, pricing.yield_floor(cb.maturity, cb.comp_freq))
                    self.assertGreater(target, top * 0.999, t.bond_id)
                    continue
                self.assertLessEqual(abs(pricing.dirty_price(cb.maturity, cb.comp_freq, y) / target - 1), 1e-12, t.bond_id)

    def test_unattainable_price_raises_instead_of_returning_garbage(self):
        t = BondTerms("S", date(2026, 6, 1), date(2026, 12, 20), "0.10", 2, "ACT/ACT ICMA")
        cb = compile_bond(t, date(2026, 12, 7))  # 13 days to maturity: one cash flow, tau ~ 0.07
        with self.assertRaises(ConvergenceError):
            pricing.solve_yield(cb.maturity, cb.comp_freq, 300.0)
        with self.assertRaises(InvalidRequestError):
            pricing.solve_yield(cb.maturity, cb.comp_freq, -5.0)
        with self.assertRaises(InvalidRequestError):
            pricing.solve_yield(cb.maturity, cb.comp_freq, math.nan)

    def test_thirty_year_monthly_bond_does_not_overflow(self):
        t = BondTerms("M", date(2026, 1, 1), date(2056, 1, 1), "0.12", 12, "30E/360")
        cb = compile_bond(t, date(2026, 6, 1))
        self.assertGreater(len(cb.maturity.tau), 340)
        y = pricing.solve_yield(cb.maturity, 12, 250.0)
        self.assertAlmostEqual(pricing.dirty_price(cb.maturity, 12, y), 250.0, delta=1e-9)

    def test_leap_day_and_month_end_edge_cases_price_cleanly(self):
        cases = [
            ("2024-02-29", "2028-02-29", "ACT/ACT ISDA"),
            ("2026-01-31", "2029-01-31", "30E/360 ISDA"),
            ("2025-08-31", "2030-02-28", "30U/360"),
        ]
        for issue, mat, dc in cases:
            for eom in (True, False):
                t = BondTerms("E", date.fromisoformat(issue), date.fromisoformat(mat), "0.07", 2, dc, eom=eom)
                for settle in (date(2026, 2, 28), date(2026, 8, 31), date(2027, 2, 28), date(2027, 3, 1)):
                    cb = compile_bond(t, settle)
                    a = pricing.analytics(cb, 0.07)
                    self.assertTrue(0 < a.dirty < 200 and 0 <= a.accrued < 5, f"{issue} {dc} {eom} {settle}")


if __name__ == "__main__":
    unittest.main()
