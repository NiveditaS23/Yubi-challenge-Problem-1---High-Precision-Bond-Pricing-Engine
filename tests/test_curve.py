import math
import unittest
from datetime import date

from bondengine import pricing
from bondengine.curve import ZeroCurve, price_from_curve, solve_z_spread
from bondengine.errors import BondEngineError, ConvergenceError, InvalidRequestError
from bondengine.models import BondTerms
from bondengine.schedule import compile_bond

AS_OF = date(2026, 12, 7)
CURVE = ZeroCurve.from_points(AS_OF, [(date(2027, 12, 7), 0.06), (date(2029, 12, 7), 0.07), (date(2036, 12, 7), 0.08)])
BOND = compile_bond(BondTerms("C", date(2025, 5, 15), date(2032, 5, 15), "0.09", 2, "30U/360"), AS_OF)


class Curve(unittest.TestCase):
    def test_discount_factor_properties(self):
        self.assertEqual(CURVE.discount_factor(0.0), 1.0)
        for t, z in zip(CURVE.times, CURVE.zero_rates):
            self.assertAlmostEqual(CURVE.discount_factor(t), math.exp(-z * t), places=14)
        ts = [0.1 * i for i in range(1, 200)]
        dfs = [CURVE.discount_factor(t) for t in ts]
        self.assertTrue(all(a > b for a, b in zip(dfs, dfs[1:])))  # positive rates -> decreasing DF

    def test_log_linear_interpolation_and_flat_extrapolation(self):
        t0, t1 = CURVE.times[0], CURVE.times[1]
        mid = 0.5 * (t0 + t1)
        self.assertAlmostEqual(CURVE.log_df(mid), 0.5 * (CURVE.log_df(t0) + CURVE.log_df(t1)), places=14)
        self.assertAlmostEqual(CURVE.zero_rate(0.01), 0.06, places=12)   # flat before first pillar
        self.assertAlmostEqual(CURVE.zero_rate(50.0), 0.08, places=12)   # flat after last pillar

    def test_flat_curve_prices_by_continuous_discounting(self):
        flat = ZeroCurve.from_points(AS_OF, [(date(2027, 1, 1), 0.05), (date(2040, 1, 1), 0.05)])
        sc = BOND.maturity
        t0 = 0.0
        expect = sum(a * math.exp(-0.05 * ((d - AS_OF).days / 365.0)) for a, d in zip(sc.amount, sc.pay_dates))
        self.assertAlmostEqual(price_from_curve(BOND, flat), expect, places=10)

    def test_z_spread_round_trip_and_monotonicity(self):
        prev = math.inf
        for s in (-0.02, -0.005, 0.0, 0.004, 0.03, 0.12):
            p = price_from_curve(BOND, CURVE, s)
            self.assertLess(p, prev)
            prev = p
            clean = p - BOND.accrued
            self.assertAlmostEqual(solve_z_spread(BOND, CURVE, clean), s, places=11)

    def test_z_spread_out_of_range_raises(self):
        with self.assertRaises(ConvergenceError):
            solve_z_spread(BOND, CURVE, 1e6)      # unattainably high price
        with self.assertRaises(InvalidRequestError):
            solve_z_spread(BOND, CURVE, -1e3)     # non-positive dirty price

    def test_invalid_curves_rejected(self):
        with self.assertRaises(BondEngineError):
            ZeroCurve(AS_OF, (1.0, 1.0), (0.05, 0.05))
        with self.assertRaises(BondEngineError):
            ZeroCurve(AS_OF, (), ())
        with self.assertRaises(BondEngineError):
            ZeroCurve(AS_OF, (-1.0,), (0.05,))
        with self.assertRaises(BondEngineError):
            ZeroCurve(AS_OF, (1.0,), (float("nan"),))


if __name__ == "__main__":
    unittest.main()
