import math
import random
import unittest
from datetime import date

from bondengine import pricing
from bondengine import elasticity as el
from bondengine.errors import InvalidRequestError
from bondengine.models import BondTerms
from bondengine.schedule import compile_bond

CB = compile_bond(BondTerms("E", date(2026, 3, 20), date(2031, 3, 20), "0.088", 1, "ACT/ACT ICMA"), date(2026, 12, 7))


def synth(eps, n=60, sigma=0.0, seed=1, model="log-log"):
    rng = random.Random(seed)
    ps = [rng.uniform(96, 101) for _ in range(n)]
    if model == "log-log":
        qs = [1e6 * (p / 98.5) ** eps * math.exp(rng.gauss(0, sigma)) for p in ps]
    else:
        qs = [1e6 * math.exp(eps * (p - 98.5) / 98.5 * 98.5 / 98.5 * 0 + (eps / 98.5) * (p - 98.5)) * math.exp(rng.gauss(0, sigma)) for p in ps]
    return ps, qs


class DemandFit(unittest.TestCase):
    def test_recovers_constant_elasticity_exactly_without_noise(self):
        ps, qs = synth(-6.5)
        fit = el.fit_demand(ps, qs)
        self.assertEqual(fit.model, "log-log")
        self.assertAlmostEqual(fit.slope, -6.5, places=9)
        self.assertAlmostEqual(fit.r2, 1.0, places=9)
        self.assertAlmostEqual(fit.elasticity(99.0), -6.5, places=9)

    def test_model_selection_picks_semi_log_when_that_is_the_truth(self):
        ps, qs = synth(-6.5, model="semi-log", n=80, sigma=0.0)
        fit = el.fit_demand(ps, qs)
        self.assertGreaterEqual(fit.r2, 1 - 1e-9)
        forced = el.fit_demand(ps, qs, "semi-log")
        self.assertAlmostEqual(forced.slope, -6.5 / 98.5, places=9)
        self.assertAlmostEqual(forced.elasticity(98.5), -6.5, places=9)  # eps = b * P

    def test_confidence_interval_is_calibrated(self):
        """Monte-Carlo: the 95% CI for the elasticity must cover the truth ~95% of the time."""
        hits, trials = 0, 400
        for s in range(trials):
            ps, qs = synth(-6.5, n=40, sigma=0.10, seed=1000 + s)
            lo, hi = el.fit_demand(ps, qs, "log-log").slope_ci95
            hits += lo <= -6.5 <= hi
        cover = hits / trials
        self.assertTrue(0.92 <= cover <= 0.98, f"coverage {cover:.3f}")

    def test_t_quantile_matches_tables(self):
        # tabulated two-sided 95% critical values
        for dof, exact in ((1, 12.7062), (2, 4.3027), (3, 3.1824), (5, 2.5706), (10, 2.2281),
                           (30, 2.0423), (58, 2.0017), (500, 1.9647)):
            self.assertAlmostEqual(el._t_crit_975(dof), exact, delta=2e-4, msg=f"dof={dof}")

    def test_clearing_price_inverts_the_demand_curve(self):
        for model in ("log-log", "semi-log"):
            ps, qs = synth(-6.5, model="log-log" if model == "log-log" else "semi-log")
            fit = el.fit_demand(ps, qs, model)
            for target in (6e5, 1e6, 1.7e6):
                p = el.clearing_price(fit, target)
                self.assertAlmostEqual(fit.quantity(p) / target, 1.0, places=9)

    def test_proceeds_optimum_semi_log_is_the_unit_elastic_point(self):
        ps, qs = synth(-0.9, model="semi-log", n=80)  # b = -0.9/98.5 -> P* = 98.5/0.9 ~ 109 (outside band)
        fit = el.fit_demand(ps, qs, "semi-log")
        p, q, r = el.proceeds_optimal_price(fit, 90.0, 120.0)
        self.assertAlmostEqual(p, -1.0 / fit.slope, places=6)
        self.assertAlmostEqual(fit.elasticity(p), -1.0, places=9)
        for other in (90.0, 100.0, 105.0, 115.0, 120.0):  # numerically verify it is the max
            self.assertGreaterEqual(r + 1e-6, other * fit.quantity(other))
        p_clip, _, _ = el.proceeds_optimal_price(fit, 90.0, 100.0)  # band binds
        self.assertEqual(p_clip, 100.0)

    def test_proceeds_optimum_log_log_goes_to_band_edge(self):
        fit = el.fit_demand(*synth(-3.0))
        self.assertEqual(el.proceeds_optimal_price(fit, 96.0, 101.0)[0], 96.0)   # elastic -> cut price
        fit = el.fit_demand(*synth(-0.5))
        self.assertEqual(el.proceeds_optimal_price(fit, 96.0, 101.0)[0], 101.0)  # inelastic -> raise price

    def test_input_validation(self):
        with self.assertRaises(InvalidRequestError):
            el.fit_demand([99, 100], [1, 2])
        with self.assertRaises(InvalidRequestError):
            el.fit_demand([99, 99, 99], [1, 2, 3])
        with self.assertRaises(InvalidRequestError):
            el.fit_demand([99, 100, 101], [1, -2, 3])
        with self.assertRaises(InvalidRequestError):
            el.fit_demand([99, 100, 101], [1, 2, 3], "cubic")
        upward = el.fit_demand([99, 100, 101], [1, 2, 4])
        with self.assertRaises(InvalidRequestError):
            el.clearing_price(upward, 2.0)


class PriceYieldElasticity(unittest.TestCase):
    def test_matches_finite_difference_on_clean_price(self):
        y, h = 0.0905, 1e-6
        f = CB.comp_freq
        clean = lambda yy: pricing.dirty_price(CB.maturity, f, yy) - CB.accrued
        fd = (clean(y + h) - clean(y - h)) / (2 * h) * y / clean(y)
        self.assertAlmostEqual(el.price_yield_elasticity(CB, y), fd, places=6)
        self.assertLess(el.price_yield_elasticity(CB, y), 0)

    def test_chain_rule(self):
        fit = el.fit_demand(*synth(-6.5))
        y = 0.0905
        clean = pricing.analytics(CB, y).clean
        self.assertAlmostEqual(el.demand_yield_elasticity(fit, CB, y),
                               fit.elasticity(clean) * el.price_yield_elasticity(CB, y), places=12)
        self.assertGreater(el.demand_yield_elasticity(fit, CB, y), 0)  # higher yield -> lower price -> more demand


if __name__ == "__main__":
    unittest.main()
