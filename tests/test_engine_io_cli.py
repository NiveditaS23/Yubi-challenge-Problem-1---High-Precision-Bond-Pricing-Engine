import contextlib
import io
import json
import os
import tempfile
import unittest
from datetime import date
from decimal import Decimal
from pathlib import Path

from bondengine import cli
from bondengine.engine import PricingEngine, PricingRequest, round_half_up
from bondengine.errors import BondEngineError, InvalidRequestError, InvalidTermsError
from bondengine.io import load_bonds, load_orders, parse_bond
from bondengine.models import BondTerms, to_decimal
from bondengine.synthetic import random_universe

DATA = Path(__file__).resolve().parents[1] / "data"


def terms(**kw):
    base = dict(bond_id="V", issue_date="2024-01-15", maturity_date="2029-01-15", coupon_rate="0.08")
    base.update(kw)
    return BondTerms(**base)


class TermSheetValidation(unittest.TestCase):
    def test_invalid_term_sheets_are_rejected(self):
        bad = [
            dict(maturity_date="2023-01-15"), dict(issue_date="2029-01-15"),
            dict(coupon_rate="-0.01"), dict(coupon_rate="1.5"), dict(coupon_rate="NaN"),
            dict(frequency=3), dict(frequency=0), dict(redemption="0"),
            dict(zero_coupon=True), dict(zero_coupon=True, coupon_rate="0"),
            dict(first_coupon_date="2024-01-15"), dict(first_coupon_date="2030-01-01"),
            dict(amortization=[["2025-01-15", "0.6"], ["2026-01-15", "0.5"]]),
            dict(amortization=[["2025-01-15", "0"]]), dict(amortization=[["2030-01-15", "0.1"]]),
            dict(amortization=[["2026-01-15", "0.1"], ["2025-01-15", "0.1"]]),
            dict(calls=[["2025-01-15", "-1"]]), dict(calls=[["2029-01-15", "100"]]),
            dict(issue_date="not-a-date"), dict(day_count="ACT/999"), dict(business_day_convention="MAYBE"),
            dict(bond_id=""),
        ]
        for kw in bad:
            with self.assertRaises(BondEngineError, msg=str(kw)):
                terms(**kw)

    def test_exact_decimal_parsing(self):
        self.assertEqual(to_decimal(0.0825), Decimal("0.0825"))  # no binary-float residue
        self.assertEqual(terms(coupon_rate=0.0825).coupon_rate, Decimal("0.0825"))
        with self.assertRaises(InvalidTermsError):
            to_decimal(True)
        with self.assertRaises(InvalidTermsError):
            to_decimal("abc")

    def test_terms_are_hashable_and_immutable(self):
        a, b = terms(), terms()
        self.assertEqual(hash(a), hash(b))
        with self.assertRaises(Exception):
            a.coupon_rate = Decimal(1)


class EngineApi(unittest.TestCase):
    def setUp(self):
        self.eng = PricingEngine()
        self.t = terms(day_count="30U/360")

    def test_quote_types_are_mutually_consistent(self):
        s = date(2026, 12, 7)
        a = self.eng.price(PricingRequest(self.t, s, "yield", 0.0725))
        b = self.eng.price(PricingRequest(self.t, s, "clean_price", a["clean_price"]))
        c = self.eng.price(PricingRequest(self.t, s, "dirty_price", a["dirty_price"]))
        self.assertAlmostEqual(b["yield"], 0.0725, places=12)
        self.assertAlmostEqual(c["yield"], 0.0725, places=12)

    def test_requests_that_cannot_be_priced_fail_loudly(self):
        s = date(2026, 12, 7)
        with self.assertRaises(InvalidRequestError):
            self.eng.price(PricingRequest(self.t, s, "z_spread", 0.01))  # no curve
        with self.assertRaises(InvalidRequestError):
            self.eng.price(PricingRequest(self.t, s, "bogus", 0.01))
        with self.assertRaises(InvalidRequestError):
            self.eng.price(PricingRequest(self.t, date(2029, 1, 15), "yield", 0.05))  # settle == maturity
        with self.assertRaises(InvalidRequestError):
            self.eng.price(PricingRequest(terms(calendar="NOPE"), s, "yield", 0.05))

    def test_market_rounding_is_half_up_on_the_decimal_representation(self):
        self.assertEqual(round_half_up(2.675, 2), Decimal("2.68"))  # python round() gives 2.67
        self.assertEqual(round_half_up(0.125, 2), Decimal("0.13"))
        r = self.eng.price(PricingRequest(self.t, date(2026, 12, 7), "yield", 0.0725, notional=Decimal("1000000")))
        self.assertEqual(Decimal(r["consideration"]), Decimal(r["consideration"]).quantize(Decimal("0.01")))

    def test_cash_flow_report(self):
        r = self.eng.price(PricingRequest(self.t, date(2026, 12, 7), "yield", 0.07), with_cash_flows=True)
        flows = r["cash_flows"]
        self.assertEqual(len(flows), 5)  # 2027-01-15 .. 2029-01-15 semi-annual: 5 payments
        self.assertAlmostEqual(flows[-1]["amount"], 104.0)

    def test_deep_premium_callable_degrades_gracefully(self):
        """Regression: yield-to-call below the supported domain must not discard the whole result."""
        t, s, q = random_universe(352, 7)[351]
        r = PricingEngine().price(PricingRequest(t, s, "yield", q))
        self.assertIsNone(r["yield_to_worst"])
        self.assertIn("yield_to_worst_error", r)
        self.assertGreater(r["dirty_price"], 100)  # the rest of the analytics is intact


class Loading(unittest.TestCase):
    def test_bundled_samples_load_and_price(self):
        cals, reqs = load_bonds(DATA / "sample_bonds.json")
        self.assertEqual(len(reqs), 18)
        self.assertIn("IN-SAMPLE", cals)
        px, qty = load_orders(DATA / "sample_orders.csv")
        self.assertEqual(len(px), len(qty))
        self.assertEqual(len(px), 60)

    def test_strict_parsing(self):
        good = dict(bond_id="X", issue_date="2024-01-15", maturity_date="2029-01-15", coupon_rate=0.08,
                    settlement_date="2026-12-07", quote={"type": "yield", "value": 0.07})
        parse_bond(good)
        for mut in (
            {"typo_field": 1}, {"quote": {"type": "yield"}}, {"quote": {"type": "bogus", "value": 1}},
            {"settlement_date": "07/12/2026"}, {"quote": "0.07"},
        ):
            with self.assertRaises(BondEngineError, msg=str(mut)):
                parse_bond({**good, **mut})
        for missing in ("bond_id", "issue_date", "maturity_date", "coupon_rate", "settlement_date", "quote"):
            d = dict(good)
            d.pop(missing)
            with self.assertRaises(BondEngineError, msg=missing):
                parse_bond(d)

    def test_json_floats_stay_exact_decimals(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "b.json"
            p.write_text(json.dumps({"bonds": [dict(bond_id="X", issue_date="2024-01-15", maturity_date="2029-01-15",
                                                   coupon_rate=0.0825, settlement_date="2026-12-07",
                                                   quote={"type": "yield", "value": 0.07})]}))
            _, reqs = load_bonds(p)
            self.assertEqual(reqs[0].terms.coupon_rate, Decimal("0.0825"))
            p.write_text("{not json")
            with self.assertRaises(BondEngineError):
                load_bonds(p)
            p.write_text('{"bonds": [], "extra": 1}')
            with self.assertRaises(BondEngineError):
                load_bonds(p)
            with self.assertRaises(BondEngineError):
                load_bonds(Path(d) / "missing.json")


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(argv))
    return code, out.getvalue(), err.getvalue()


class CommandLine(unittest.TestCase):
    def test_demo_runs_end_to_end_and_all_invariants_pass(self):
        with tempfile.TemporaryDirectory() as d:
            code, out, _ = run_cli("demo", "--bench-n", "400", "--out", d)
            self.assertEqual(code, 0, out)
            self.assertIn("ALL INVARIANT CHECKS PASSED", out)
            self.assertNotIn("[FAIL]", out)
            res = json.loads((Path(d) / "results.json").read_text())
            self.assertEqual(len(res), 18)
            bench = json.loads((Path(d) / "benchmark.json").read_text())
            self.assertTrue(bench["bitwise_deterministic"])
            self.assertEqual(bench["yield_solve"]["converged_fraction"], 1.0)

    def test_price_command_with_curve_and_error_reporting(self):
        with tempfile.TemporaryDirectory() as d:
            code, out, _ = run_cli("price", "--bonds", str(DATA / "sample_bonds.json"),
                                   "--curve", str(DATA / "sample_curve.csv"))
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertEqual(len(payload["results"]), 18)
            self.assertEqual(payload["errors"], [])
            # without a curve, only the z-spread bond fails -- and it is reported, not fatal
            code, out, _ = run_cli("price", "--bonds", str(DATA / "sample_bonds.json"))
            self.assertEqual(code, 2)
            payload = json.loads(out)
            self.assertEqual(len(payload["results"]), 17)
            self.assertEqual([e["bond_id"] for e in payload["errors"]], ["SAMPLE-ZSPREAD-2032"])

    def test_elasticity_command(self):
        code, out, _ = run_cli("elasticity", "--bonds", str(DATA / "sample_bonds.json"),
                               "--bond-id", "SAMPLE-CORP-2031-ANNUAL", "--orders", str(DATA / "sample_orders.csv"),
                               "--target-qty", "1500000")
        self.assertEqual(code, 0)
        res = json.loads(out)
        self.assertLess(res["elasticity_at_quote"], -1)
        self.assertIn("clearing", res)

    def test_bad_input_gives_exit_code_2_and_a_message(self):
        code, _, err = run_cli("price", "--bonds", "/nonexistent.json")
        self.assertEqual(code, 2)
        self.assertIn("error:", err)
        code, _, err = run_cli("elasticity", "--bonds", str(DATA / "sample_bonds.json"), "--bond-id", "NOPE",
                               "--orders", str(DATA / "sample_orders.csv"))
        self.assertEqual(code, 2)

    def test_benchmark_command(self):
        code, out, _ = run_cli("benchmark", "--n", "300")
        self.assertEqual(code, 0)
        self.assertIn("bit-identical across runs = True", out)


if __name__ == "__main__":
    unittest.main()
