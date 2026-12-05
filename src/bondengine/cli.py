"""Command-line interface.

    python -m bondengine demo        # end-to-end run on the bundled sample data (default)
    python -m bondengine price       --bonds FILE [--curve CSV] [--out FILE]
    python -m bondengine benchmark   [--n N]
    python -m bondengine elasticity  --bonds FILE --bond-id ID --orders CSV
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from . import elasticity as el
from . import pricing, reference
from .batch import BatchEngine
from .benchmark import format_report, run_benchmark
from .curve import ZeroCurve
from .engine import PricingEngine, PricingRequest
from .errors import BondEngineError
from .io import load_bonds, load_orders
from .schedule import compile_bond

DEFAULT_DATA = Path(os.environ.get("BONDENGINE_DATA", Path(__file__).resolve().parents[2] / "data"))
DEMO_ELASTICITY_BOND = "SAMPLE-CORP-2031-ANNUAL"


def _json_default(o: Any):
    if isinstance(o, (date, Decimal)):
        return str(o)
    raise TypeError(type(o))


def _table(results: List[Dict[str, Any]]) -> str:
    hdr = f"{'bond_id':<26}{'yield %':>9}{'clean':>11}{'accrued':>10}{'dirty':>11}{'mod.dur':>9}{'dv01':>9}{'convex':>9}"
    lines = [hdr, "-" * len(hdr)]
    for r in results:
        lines.append(
            f"{r['bond_id']:<26}{r['yield']*100:>9.4f}{r['clean_price']:>11.4f}{r['accrued_interest']:>10.4f}"
            f"{r['dirty_price']:>11.4f}{r['modified_duration']:>9.3f}{r['dv01']:>9.5f}{r['convexity']:>9.2f}"
        )
    return "\n".join(lines)


def _load_engine(bonds_path: Path, curve_path: Optional[Path], curve_date: Optional[date]):
    cals, reqs = load_bonds(bonds_path)
    curve = None
    if curve_path is not None:
        as_of = curve_date or min(r.settle for r in reqs)
        curve = ZeroCurve.from_csv(curve_path, as_of)
    return PricingEngine(cals, curve), reqs


# ---------------------------------------------------------------------------- invariants
def _self_checks(engine: PricingEngine, reqs: Sequence[PricingRequest], results: List[Dict[str, Any]]):
    """Cheap runtime proof of the core invariants on whatever data was just priced."""
    checks: Dict[str, bool] = {}
    cbs = [engine.compile(r.terms, r.settle) for r in reqs]
    ys = np.array([r["yield"] for r in results])

    rt = 0.0
    for cb, r in zip(cbs, results):  # price -> yield -> price round trip
        y2 = pricing.yield_from_price(cb, dirty=r["dirty_price"])
        rt = max(rt, abs(pricing.dirty_price(cb.maturity, cb.comp_freq, y2) / r["dirty_price"] - 1))
    checks[f"price->yield->price round trip  (max rel {rt:.1e} <= 1e-12)"] = rt <= 1e-12

    checks["clean + accrued == dirty (all bonds)"] = all(
        abs(r["clean_price"] + r["accrued_interest"] - r["dirty_price"]) <= 1e-9 for r in results
    )
    checks["0 <= accrued < regular coupon-size bound (non-negative, finite)"] = all(
        0.0 <= r["accrued_interest"] < 100.0 for r in results
    )
    be = BatchEngine(cbs)
    par = float(np.max(np.abs(be.dirty(ys) / np.array([r["dirty_price"] for r in results]) - 1)))
    checks[f"vectorised == scalar kernel     (max rel {par:.1e} <= 1e-12)"] = par <= 1e-12

    worst = Decimal(0)
    for r in reqs_with(engine, reqs, results):
        worst = max(worst, r)
    checks[f"float == 60-digit Decimal       (max rel {float(worst):.1e} <= 1e-12)"] = worst <= Decimal("1e-12")

    mono = True
    for cb in cbs:  # strictly decreasing, convex in yield
        grid = [0.01, 0.03, 0.05, 0.07, 0.09, 0.11]
        p = [pricing.dirty_price(cb.maturity, cb.comp_freq, g) for g in grid]
        mono &= all(a > b for a, b in zip(p, p[1:]))
        sec = [p[i - 1] - 2 * p[i] + p[i + 1] for i in range(1, len(p) - 1)]
        mono &= all(s >= -1e-12 for s in sec)
    checks["price strictly decreasing & convex in yield"] = mono
    return checks


def reqs_with(engine, reqs, results):
    for rq, res in zip(reqs, results):
        ce = compile_bond(rq.terms, rq.settle, engine.calendar_for(rq.terms.calendar), exact=True)
        y = res["yield"]
        pf = pricing.dirty_price(ce.maturity, ce.comp_freq, y)
        pe = reference.dirty_price_exact(ce.maturity, ce.comp_freq, Decimal(repr(y)))
        yield abs(Decimal(pf) / pe - 1)


# ---------------------------------------------------------------------------- commands
def cmd_demo(a) -> int:
    data = Path(a.data_dir)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    engine, reqs = _load_engine(data / "sample_bonds.json", data / "sample_curve.csv", None)
    print(f"== 1/5 Pricing {len(reqs)} sample bonds from {data / 'sample_bonds.json'}")
    results = [engine.price(r, with_cash_flows=False) for r in reqs]
    print(_table(results))
    callable_ = [r for r in results if "yield_to_worst" in r]
    for r in callable_:
        print(f"   {r['bond_id']}: yield-to-worst {r['yield_to_worst']*100:.4f}% via {r['worst_exit']['kind']} on {r['worst_exit']['date']}")
    zs = [(r["bond_id"], r["z_spread"] * 1e4) for r in results[:4]]
    print("   z-spread vs sample curve (bp): " + ", ".join(f"{b}={z:.1f}" for b, z in zs))

    print("\n== 2/5 Universe repricing: parallel yield shifts (vectorised) vs first-order DV01 estimate")
    cbs = [engine.compile(r.terms, r.settle) for r in reqs]
    be = BatchEngine(cbs)
    y0 = np.array([r["yield"] for r in results])
    base = be.dirty(y0)
    for bp in (-100, -25, 25, 100):
        full = be.dirty(y0 + bp / 1e4) - base
        approx = -np.array([r["dv01"] for r in results]) * bp
        gap = np.max(np.abs(full - approx))
        print(f"   {bp:+5d} bp: universe PV change {full.sum():+10.4f} (full) vs {approx.sum():+10.4f} (DV01); max per-bond convexity gap {gap:.4f}")

    print("\n== 3/5 Price elasticity of demand (orders -> demand curve -> pricing decisions)")
    px, qty = load_orders(data / "sample_orders.csv")
    fit = el.fit_demand(px, qty)
    target = next((r for r in reqs if r.terms.bond_id == DEMO_ELASTICITY_BOND), reqs[0])
    res_t = next(r for r in results if r["bond_id"] == target.terms.bond_id)
    cb_t = engine.compile(target.terms, target.settle)
    p_now = res_t["clean_price"]
    lo, hi = el.fit_demand(px, qty).elasticity_ci95(p_now)
    print(f"   fit: {fit.model}, n={fit.n}, R^2={fit.r2:.3f}, elasticity at clean {p_now:.3f} = {fit.elasticity(p_now):.2f}  (95% CI {lo:.2f} .. {hi:.2f})")
    print(f"   price-yield elasticity of {target.terms.bond_id} = {el.price_yield_elasticity(cb_t, res_t['yield']):.3f};"
          f"  demand elasticity wrt yield = {el.demand_yield_elasticity(fit, cb_t, res_t['yield']):.2f}")
    tq = float(np.median(qty))
    pc = el.clearing_price(fit, tq)
    yc = pricing.yield_from_price(cb_t, clean=pc)
    print(f"   price that clears size {tq:,.0f}: clean {pc:.4f} = yield {yc*100:.4f}%")
    pbest, qbest, rev = el.proceeds_optimal_price(fit, min(px), max(px))
    print(f"   proceeds-maximising price inside observed band [{min(px):.2f}, {max(px):.2f}]: {pbest:.4f} (qty {qbest:,.0f}, proceeds {rev/100:,.0f} per face unit)")

    print("\n== 4/5 Invariant self-checks on the data just priced")
    checks = _self_checks(engine, reqs, results)
    for name, ok in checks.items():
        print(f"   [{'PASS' if ok else 'FAIL'}] {name}")

    print(f"\n== 5/5 Benchmark (seeded synthetic universe, n={a.bench_n:,})")
    bench = run_benchmark(n=a.bench_n)
    print("   " + format_report(bench).replace("\n", "\n   "))

    (out / "results.json").write_text(json.dumps(results, indent=2, default=_json_default))
    (out / "benchmark.json").write_text(json.dumps(bench, indent=2, default=_json_default))
    print(f"\nwrote {out / 'results.json'} and {out / 'benchmark.json'}")
    ok = all(checks.values())
    print("RESULT:", "ALL INVARIANT CHECKS PASSED" if ok else "INVARIANT CHECK FAILURE")
    return 0 if ok else 1


def cmd_price(a) -> int:
    engine, reqs = _load_engine(Path(a.bonds), Path(a.curve) if a.curve else None,
                                date.fromisoformat(a.curve_date) if a.curve_date else None)
    results, errors = [], []
    for r in reqs:
        try:
            results.append(engine.price(r, with_cash_flows=a.cash_flows))
        except BondEngineError as exc:
            errors.append({"bond_id": r.terms.bond_id, "error": str(exc)})
    payload = {"results": results, "errors": errors}
    text = json.dumps(payload, indent=2, default=_json_default)
    if a.out:
        Path(a.out).write_text(text)
        print(f"priced {len(results)} bonds, {len(errors)} errors -> {a.out}")
    else:
        print(text)
    return 0 if not errors else 2


def cmd_benchmark(a) -> int:
    res = run_benchmark(n=a.n)
    print(format_report(res))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2, default=_json_default))
    return 0


def cmd_elasticity(a) -> int:
    engine, reqs = _load_engine(Path(a.bonds), None, None)
    req = next((r for r in reqs if r.terms.bond_id == a.bond_id), None)
    if req is None:
        raise BondEngineError(f"bond {a.bond_id!r} not found in {a.bonds}")
    px, qty = load_orders(a.orders)
    fit = el.fit_demand(px, qty, a.model)
    res = engine.price(req)
    cb = engine.compile(req.terms, req.settle)
    out = {
        "fit": fit.__dict__,
        "elasticity_at_quote": fit.elasticity(res["clean_price"]),
        "price_yield_elasticity": el.price_yield_elasticity(cb, res["yield"]),
        "demand_yield_elasticity": el.demand_yield_elasticity(fit, cb, res["yield"]),
    }
    if a.target_qty:
        pc = el.clearing_price(fit, a.target_qty)
        out["clearing"] = {"clean_price": pc, "yield": pricing.yield_from_price(cb, clean=pc)}
    print(json.dumps(out, indent=2, default=_json_default))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bondengine", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd")
    d = sub.add_parser("demo", help="end-to-end run on bundled sample data")
    d.add_argument("--data-dir", default=str(DEFAULT_DATA))
    d.add_argument("--out", default="out")
    d.add_argument("--bench-n", type=int, default=20000)
    d.set_defaults(fn=cmd_demo)
    pr = sub.add_parser("price", help="price bonds from a JSON file")
    pr.add_argument("--bonds", required=True)
    pr.add_argument("--curve")
    pr.add_argument("--curve-date")
    pr.add_argument("--out")
    pr.add_argument("--cash-flows", action="store_true")
    pr.set_defaults(fn=cmd_price)
    b = sub.add_parser("benchmark", help="seeded throughput/latency benchmark")
    b.add_argument("--n", type=int, default=20000)
    b.add_argument("--out")
    b.set_defaults(fn=cmd_benchmark)
    e = sub.add_parser("elasticity", help="fit a demand curve from orders")
    e.add_argument("--bonds", required=True)
    e.add_argument("--bond-id", required=True)
    e.add_argument("--orders", required=True)
    e.add_argument("--model", default="auto", choices=["auto", "log-log", "semi-log"])
    e.add_argument("--target-qty", type=float)
    e.set_defaults(fn=cmd_elasticity)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd is None:
        args = parser.parse_args(["demo", *(argv or [])])
    try:
        return args.fn(args)
    except BondEngineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
