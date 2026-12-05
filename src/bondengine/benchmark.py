"""Reproducible benchmark. Every input is generated from a fixed seed; nothing is cached on disk."""
from __future__ import annotations

import platform
import random
import statistics
import time
from datetime import date
from decimal import Decimal
from typing import Any, Dict, List

import numpy as np

from . import pricing, reference
from .batch import BatchEngine
from .engine import PricingEngine, PricingRequest
from .schedule import build_schedule, compile_bond
from .synthetic import random_universe


def _pct(xs: List[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q / 100.0 * (len(xs) - 1))))]


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def environment() -> Dict[str, Any]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "cpu": _cpu_model(),
        "logical_cpus": __import__("os").cpu_count(),
        "threads_used": 1,
    }


def run_benchmark(
    n: int = 20000, seed: int = 7, scalar_sample: int = 4000, latency_samples: int = 2000,
    microbatch: int = 1000, microbatch_reps: int = 200, ticks: int = 15,
) -> Dict[str, Any]:
    res: Dict[str, Any] = {"environment": environment(), "parameters": {
        "universe_size": n, "seed": seed, "settlement": "2026-12-04", "market_ticks": ticks,
        "universe": "random valid term sheets: all 7 day-counts, 5 BDCs, freq 1/2/4/12, "
                    "5% zero-coupon, 15% stub first period, 10% amortizing, 10% callable, 3% putable, "
                    "maturities 1 month-30 years, quoted yields 1%-14%",
    }}
    universe = random_universe(n, seed)
    build_schedule.cache_clear()

    t = time.perf_counter()
    compiled = [compile_bond(tm, st) for tm, st, _ in universe]
    t_compile = time.perf_counter() - t
    res["compile"] = {"seconds": t_compile, "bonds_per_sec": n / t_compile}

    y_true = np.array([q for _, _, q in universe])
    t = time.perf_counter()
    be = BatchEngine(compiled, include_calls=True)
    res["engine_build_seconds"] = time.perf_counter() - t

    # ---- vectorised repricing under random market ticks
    rng = np.random.default_rng(seed)
    tick_times = []
    for _ in range(ticks):
        y = np.clip(y_true + rng.normal(0, 0.002, n), 0.0, 0.2)
        t = time.perf_counter()
        be.dirty(y)
        tick_times.append(time.perf_counter() - t)
    res["vector_reprice"] = {
        "prices_per_sec_median": n / statistics.median(tick_times),
        "tick_seconds_p50": _pct(tick_times, 50), "tick_seconds_p99": _pct(tick_times, 99),
    }

    # ---- scalar pure-python baseline on a sample
    m = min(scalar_sample, n)
    t = time.perf_counter()
    scalar = [pricing.dirty_price(c.maturity, c.comp_freq, float(yy)) for c, yy in zip(compiled[:m], y_true[:m])]
    t_scalar = time.perf_counter() - t
    vec = be.dirty(y_true)
    rate_scalar = m / t_scalar
    res["scalar_baseline"] = {
        "prices_per_sec": rate_scalar,
        "vector_speedup_x": res["vector_reprice"]["prices_per_sec_median"] / rate_scalar,
        "max_rel_diff_vector_vs_scalar": float(np.max(np.abs(vec[:m] / np.array(scalar) - 1.0))),
    }

    # ---- vectorised yield solve (prices generated from known yields -> accuracy is measurable)
    t = time.perf_counter()
    y_sol, conv, iters = be.solve_yield(vec)
    t_solve = time.perf_counter() - t
    res["yield_solve"] = {
        "yields_per_sec": n / t_solve, "iterations": iters, "converged_fraction": float(conv.mean()),
        "max_abs_yield_error": float(np.max(np.abs(y_sol - y_true))),
        "max_abs_price_error_per_100": float(np.max(np.abs(be.dirty(y_sol) - vec))),
    }
    t = time.perf_counter()
    for c, p in zip(compiled[:m], vec[:m]):
        pricing.solve_yield(c.maturity, c.comp_freq, float(p))
    res["yield_solve"]["scalar_yields_per_sec"] = m / (time.perf_counter() - t)

    # ---- micro-batch latency (pre-compiled books of `microbatch` bonds)
    sub = BatchEngine(compiled[:microbatch])
    ys = y_true[:microbatch]
    lat = []
    for _ in range(microbatch_reps):
        t = time.perf_counter()
        sub.dirty(ys)
        lat.append((time.perf_counter() - t) * 1e3)
    res["microbatch_latency_ms"] = {
        "batch_size": microbatch, "p50": _pct(lat, 50), "p95": _pct(lat, 95), "p99": _pct(lat, 99),
    }

    # ---- single-request end-to-end latency (compile + price + full analytics), cold schedule cache
    eng = PricingEngine()
    build_schedule.cache_clear()
    lat, failed = [], 0
    for tm, st, q in universe[:latency_samples]:
        t = time.perf_counter()
        try:
            eng.price(PricingRequest(tm, st, "yield", q))
        except Exception:
            failed += 1
            continue
        lat.append((time.perf_counter() - t) * 1e3)
    res["single_request_latency_ms"] = {
        "samples": len(lat), "failed": failed, "p50": _pct(lat, 50), "p95": _pct(lat, 95), "p99": _pct(lat, 99),
        "note": "cold schedule cache; includes schedule build, price, risk, YTW where applicable",
    }

    # ---- exact-arithmetic parity (float kernel vs 60-digit Decimal on exact rational cash flows)
    worst = Decimal(0)
    for tm, st, q in universe[: min(500, n)]:
        ce = compile_bond(tm, st, exact=True)
        pf = pricing.dirty_price(ce.maturity, ce.comp_freq, q)
        pe = reference.dirty_price_exact(ce.maturity, ce.comp_freq, Decimal(repr(q)))
        worst = max(worst, abs(Decimal(pf) / pe - 1))
    res["exact_parity"] = {"bonds_checked": min(500, n), "max_rel_diff_vs_decimal": float(worst)}

    # ---- determinism: two full independent evaluations are bit-identical
    a = BatchEngine(compiled).dirty(y_true)
    b = BatchEngine(compiled).dirty(y_true)
    res["bitwise_deterministic"] = bool(np.array_equal(a, b))
    return res


def format_report(r: Dict[str, Any]) -> str:
    e, p = r["environment"], r["parameters"]
    v, s, ys = r["vector_reprice"], r["scalar_baseline"], r["yield_solve"]
    mb, sr = r["microbatch_latency_ms"], r["single_request_latency_ms"]
    return "\n".join([
        f"environment : python {e['python']}, numpy {e['numpy']}, {e['cpu']} ({e['logical_cpus']} logical cpu, 1 thread used)",
        f"universe    : {p['universe_size']:,} bonds, seed {p['seed']}, settlement {p['settlement']}",
        f"compile     : {r['compile']['bonds_per_sec']:>12,.0f} bonds/s   (dates + cash flows, once per bond)",
        f"reprice     : {v['prices_per_sec_median']:>12,.0f} prices/s  (vectorised; tick p50 {v['tick_seconds_p50']*1e3:.1f} ms, p99 {v['tick_seconds_p99']*1e3:.1f} ms)",
        f"scalar base : {s['prices_per_sec']:>12,.0f} prices/s  -> vector speed-up {s['vector_speedup_x']:.1f}x",
        f"yield solve : {ys['yields_per_sec']:>12,.0f} yields/s  ({ys['iterations']} Newton iters, converged {ys['converged_fraction']*100:.2f}%, "
        f"max |dy| {ys['max_abs_yield_error']:.1e}, max |dP| {ys['max_abs_price_error_per_100']:.1e})",
        f"micro-batch : {mb['batch_size']} bonds  p50 {mb['p50']:.3f} ms  p95 {mb['p95']:.3f} ms  p99 {mb['p99']:.3f} ms",
        f"1 request   : p50 {sr['p50']:.3f} ms  p95 {sr['p95']:.3f} ms  p99 {sr['p99']:.3f} ms  (cold, full analytics; {sr['samples']} ok, {sr['failed']} failed)",
        f"parity      : vector vs scalar {s['max_rel_diff_vector_vs_scalar']:.1e}; float vs 60-digit Decimal {r['exact_parity']['max_rel_diff_vs_decimal']:.1e} (rel)",
        f"determinism : bit-identical across runs = {r['bitwise_deterministic']}",
    ])
