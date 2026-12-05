import unittest
from datetime import date

import numpy as np

from bondengine import pricing
from bondengine.batch import BatchEngine, _Rows
from bondengine.errors import InvalidRequestError
from bondengine.models import BondTerms
from bondengine.schedule import compile_bond
from bondengine.synthetic import random_universe

U = random_universe(600, seed=33)
CBS = [compile_bond(t, s) for t, s, _ in U]
YS = np.array([y for _, _, y in U])


class BatchParity(unittest.TestCase):
    def test_dirty_matches_scalar_kernel_for_every_bond(self):
        be = BatchEngine(CBS)
        vec = be.dirty(YS)
        sca = np.array([pricing.dirty_price(c.maturity, c.comp_freq, y) for c, y in zip(CBS, YS)])
        self.assertLessEqual(float(np.max(np.abs(vec / sca - 1))), 1e-13)
        np.testing.assert_allclose(be.clean(YS), vec - np.array([c.accrued for c in CBS]), rtol=0, atol=1e-12)

    def test_analytics_match_scalar(self):
        be = BatchEngine(CBS)
        a = be.analytics(YS)
        for i in range(0, len(CBS), 7):
            s = pricing.analytics(CBS[i], float(YS[i]))
            for k, v in (("macaulay_duration", s.macaulay_duration), ("modified_duration", s.modified_duration),
                         ("dv01", s.dv01), ("convexity", s.convexity), ("dirty", s.dirty), ("clean", s.clean)):
                self.assertAlmostEqual(float(a[k][i]), v, delta=1e-10 * max(1.0, abs(v)), msg=f"{k} {i}")

    def test_solve_yield_recovers_inputs_and_matches_scalar(self):
        be = BatchEngine(CBS)
        p = be.dirty(YS)
        y, conv, iters = be.solve_yield(p)
        self.assertTrue(conv.all())
        self.assertLess(iters, 40)
        self.assertLess(float(np.max(np.abs(y - YS))), 1e-9)
        for i in range(0, len(CBS), 25):
            ys = pricing.solve_yield(CBS[i].maturity, CBS[i].comp_freq, float(p[i]))
            self.assertAlmostEqual(float(y[i]), ys, delta=1e-10)

    def test_price_to_worst_matches_scalar(self):
        be = BatchEngine(CBS, include_calls=True)
        w = be.price_to_worst_dirty(YS)
        mat = be.dirty(YS)
        self.assertTrue(np.all(w <= mat + 1e-12))
        n_call = 0
        for i, c in enumerate(CBS):
            self.assertAlmostEqual(float(w[i]), pricing.price_to_worst(c, float(YS[i]))[0], delta=1e-10)
            n_call += bool(c.of_kind("call"))
        self.assertGreater(n_call, 10)

    def test_price_is_independent_of_batch_composition_bitwise(self):
        """A bond must price to the identical bit pattern alone, in a small book or in a big one."""
        be_all = BatchEngine(CBS).dirty(YS)
        rng = np.random.default_rng(0)
        for _ in range(5):
            pick = rng.choice(len(CBS), size=37, replace=False)
            sub = BatchEngine([CBS[i] for i in pick]).dirty(YS[pick])
            self.assertTrue(np.array_equal(sub, be_all[pick]))
        i = 17
        self.assertEqual(float(BatchEngine([CBS[i]]).dirty(YS[i:i + 1])[0]), float(be_all[i]))

    def test_chunking_and_length_sorting_preserve_row_order(self):
        scs = [c.maturity for c in CBS]
        f = [c.comp_freq for c in CBS]
        small = _Rows(scs, f, chunk=7).eval(YS)
        big = _Rows(scs, f, chunk=100000).eval(YS)
        np.testing.assert_array_equal(small, big)

    def test_domain_and_input_validation(self):
        be = BatchEngine(CBS[:5])
        with self.assertRaises(InvalidRequestError):
            be.dirty(np.array([0.05, 0.05, -5.0, 0.05, 0.05]))
        with self.assertRaises(InvalidRequestError):
            be.dirty(np.array([0.05, np.nan, 0.05, 0.05, 0.05]))
        with self.assertRaises(InvalidRequestError):
            be.solve_yield(np.array([100.0, 100.0, -1.0, 100.0, 100.0]))
        with self.assertRaises(InvalidRequestError):
            be.solve_yield(np.array([100.0, 100.0]))

    def test_single_bond_and_mixed_regimes(self):
        short = compile_bond(BondTerms("S", date(2025, 2, 15), date(2027, 2, 15), "0.085", 2, "ACT/ACT ICMA"), date(2026, 12, 7))
        long_ = compile_bond(BondTerms("L", date(2026, 1, 1), date(2056, 1, 1), "0.12", 12, "30E/360"), date(2026, 6, 1))
        be = BatchEngine([short, long_, short])
        y = np.array([0.06, 0.07, 0.06])
        out = be.dirty(y)
        self.assertEqual(out[0], out[2])
        self.assertAlmostEqual(out[0], pricing.dirty_price(short.maturity, 2, 0.06), places=12)
        self.assertAlmostEqual(out[1], pricing.dirty_price(long_.maturity, 12, 0.07), places=10)
        sol, conv, _ = be.solve_yield(out)
        self.assertTrue(conv.all())
        np.testing.assert_allclose(sol, y, atol=1e-10)

    def test_repeated_evaluation_is_bit_identical(self):
        be = BatchEngine(CBS)
        a, b = be.dirty(YS), BatchEngine(CBS).dirty(YS)
        self.assertTrue(np.array_equal(a, b))


if __name__ == "__main__":
    unittest.main()
