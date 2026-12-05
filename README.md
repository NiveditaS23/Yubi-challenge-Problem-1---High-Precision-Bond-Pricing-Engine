# Yubi Challenge — Problem 1: High-Precision Bond Pricing Engine

A deterministic, high-throughput bond pricing engine: term sheet + market quote in,
price / accrued / yield / risk / curve spread / demand elasticity out.

* Real conventions: 7 day-counts, 5 business-day rules, end-of-month rule, short & long stubs,
  zero-coupon, amortizing, callable/putable (yield-to-worst), holiday calendars supplied as data.
* **Deterministic:** same input → same bits, independent of call order, caching, or which other
  bonds are in the batch (tested bit-for-bit).
* **Verified three ways:** published reference values, mathematical invariants on seeded random
  out-of-sample bonds, and a 60-digit exact-arithmetic oracle.
* **Fast:** compile term sheets once, reprice the whole universe with vectorised numpy.

## Run it (one command)

```bash
make run          # docker build + run: sample data -> pricing -> invariant checks -> benchmark (~20 s run)
```

No Docker? (Python 3.12 + `pip install -r requirements.lock`)

```bash
make run-local    # same demo
make test-local   # 96 tests, ~12 s
make bench        # 100k-bond benchmark (Docker);  or: PYTHONPATH=src python -m bondengine benchmark --n 100000
```

`make run` exits non-zero if any invariant check fails and writes `out/results.json` and
`out/benchmark.json`.

### Price your own (out-of-sample) data

```bash
PYTHONPATH=src python -m bondengine price --bonds my_bonds.json [--curve curve.csv --curve-date 2026-12-07] [--cash-flows] [--out res.json]
PYTHONPATH=src python -m bondengine elasticity --bonds my_bonds.json --bond-id X --orders orders.csv [--target-qty 1500000]
```

Input is strict: unknown or missing fields are errors (never silently ignored); one bad bond is
reported in `errors` and does not stop the others (exit code 2).

```jsonc
{
  "calendars": { "MY-CAL": ["2026-12-25", "2027-01-26"] },        // optional; weekends always apply
  "bonds": [{
    "bond_id": "X", "issue_date": "2025-03-15", "maturity_date": "2032-03-15",
    "coupon_rate": 0.0825,                       // annual decimal; JSON numbers are parsed as exact decimals
    "frequency": 2,                              // 1, 2, 4, 12   (ignored for zero_coupon)
    "day_count": "ACT/ACT ICMA",                 // 30U/360 | 30E/360 | 30E/360 ISDA | ACT/360 | ACT/365F | ACT/ACT ISDA | ACT/ACT ICMA
    "business_day_convention": "MODIFIED_FOLLOWING",  // UNADJUSTED | FOLLOWING | MODIFIED_FOLLOWING | PRECEDING | MODIFIED_PRECEDING
    "calendar": "MY-CAL", "eom": true,
    "first_coupon_date": null,                   // optional: explicit short/long first coupon
    "redemption": 100,                           // % of outstanding face at maturity
    "zero_coupon": false, "zero_yield_frequency": 1,
    "amortization": [["2029-03-15", 0.25]],      // (coupon date, fraction of ORIGINAL face)
    "calls": [["2029-03-15", 101]], "puts": [],  // (coupon date, price per 100)
    "settlement_date": "2026-12-07",
    "quote": {"type": "yield | clean_price | dirty_price | z_spread", "value": 0.0725},
    "notional": 10000000                         // optional -> settlement consideration, rounded half-up to 2 dp
  }]
}
```
Orders CSV: columns `price,quantity`. Curve CSV: columns `date,zero_rate` (continuously compounded).

## Architecture / execution flow

```
 JSON term sheet ──► io.parse_bond (strict) ──► models.BondTerms (frozen, hashable, validated)
                                                      │
                  calendars.BusinessCalendar ─────────┤
                                                      ▼
                        schedule.build_schedule  (LRU-cached; dates backward from maturity,
                        │   EOM rule, stubs, per-period year fractions, amortization, options)
                        ▼
                        schedule.compile_bond(terms, settlement)  ──►  CompiledBond
                        │      tau_k (periods from settlement), cash flows per exit scenario
                        │      (maturity / each call / each put), accrued interest
                        │      exact=False: float (fast)      exact=True: Fraction (oracle)
          ┌─────────────┼─────────────────────────────┬──────────────────────────┐
          ▼             ▼                             ▼                          ▼
   pricing.py      batch.BatchEngine            curve.py                    elasticity.py
   scalar kernel   vectorised kernel            zero curve, z-spread        demand fit, clearing
   Newton solver   (length-sorted chunks,       (log-linear DF)             price, proceeds-max
   YTW, risk       sequential row sums)
          │             │
          └─────► reference.py (60-digit Decimal) ◄── used by tests/CLI to prove parity
                         engine.PricingEngine ──► result dict ──► cli.py (table, JSON)
```

| Module | Responsibility |
|---|---|
| `daycount.py` | exact `Fraction` (or float) year fractions for all 7 conventions |
| `calendars.py` | business-day calendars + adjustment rules (holidays are data, none hard-coded) |
| `models.py` | validated, immutable term sheet |
| `schedule.py` | schedule generation, cash-flow compilation, accrued interest |
| `pricing.py` | price↔yield, risk (Macaulay/modified duration, DV01, convexity), YTW |
| `batch.py` | vectorised pricing/risk/yield-solve for whole universes |
| `curve.py` | zero curve, curve pricing, z-spread |
| `elasticity.py` | price-yield elasticity, demand-curve fit with exact t-CI, clearing/optimal price |
| `reference.py` | exact oracle used for verification only |
| `synthetic.py` | seeded random *valid* term sheets (property tests, benchmark) |

## The math (short)

Street/ICMA yield convention, `f` = compounding frequency, settlement `S` inside period `j`:

```
tau_1 = f · yf(S, end_j)        tau_k = tau_1 + (k − j)
P_dirty(y) = Σ_k A_k (1 + y/f)^(−tau_k)        (one cash flow left & tau ≤ 1: A / (1 + tau·y/f))
accrued    = outstanding_j · rate · 100 · yf(start_j, S)        P_clean = P_dirty − accrued
```
`P(y)` is strictly decreasing and convex on `(−f, ∞)`, so a bracket-safeguarded Newton iteration
with analytic derivatives converges globally. Risk: `ModDur = −P'/P`, `DV01 = −P'·1bp`,
`Convexity = P''/P`.

**Price elasticity.** (1) of price w.r.t. yield: `ε_{P,y} = (dP/dy)(y/P) = −ModDur·y`.
(2) of demand w.r.t. price, estimated from orders by OLS in log-log (`ln Q = a + ε ln P`) or
semi-log (`ln Q = a + bP`) form, model chosen by R², with an exact Student-t 95% interval.
Chain rule: `ε_{Q,y} = ε_{Q,P} · ε_{P,y}`. On the fitted curve: clearing price for a target size,
and proceeds-maximising price inside the observed band (never extrapolated).

## Invariants guaranteed (and where they are tested)

| Invariant | Test |
|---|---|
| price → yield → price round trip ≤ 1e-13 rel | `test_invariants` |
| float kernel == 60-digit Decimal on exact rational cash flows (≤ 1e-12; observed 2e-14) | `test_invariants`, demo |
| vectorised == scalar kernel (≤ 1e-13; observed 3e-16) | `test_batch` |
| bit-identical across runs, call order, cache state **and batch composition** | `test_invariants`, `test_batch` |
| clean + accrued = dirty; 0 ≤ accrued ≤ current coupon | `test_invariants` |
| price strictly decreasing & convex in yield; ModDur = MacDur/(1+y/f) | `test_invariants` |
| principal conserved exactly (Σ repayments = 100) | `test_invariants` |
| YTW ≤ YTM; price-to-worst ≤ price-to-maturity | `test_invariants`, `test_batch` |
| schedule structure (contiguous periods, step months, no coupon before first_coupon_date) | `test_invariants` |
| par bond on a coupon date prices at exactly 100 | `test_known_values` |
| Excel PRICE / YIELD / ACCRINT / DURATION / MDURATION documentation values reproduced | `test_known_values` |
| confidence intervals are calibrated (≈95% coverage) | `test_elasticity` |
| invalid yields/prices/term sheets are rejected, never silently priced | `test_invariants`, `test_engine_io_cli` |

## Assumptions and known limits (stated, not hidden)

* No ex-coupon / record-date handling; settlement is assumed to be a business day.
* Fixed-rate, zero-coupon and amortizing structures only (no floaters, inflation-linked, or
  make-whole calls). Calls/puts must fall on coupon dates; "worst" is computed over maturity and
  calls (puts favour the holder).
* Yields must exceed `−f` (−100% per period). A deep-premium bond whose call is days away can have
  a yield-to-call below that domain: the result is returned with `yield_to_worst: null` and an
  explanatory `yield_to_worst_error` rather than failing the whole request.
* Plain `ACT/ACT` is read as ICMA (bond-market usage). Last-period bonds use simple interest
  (money-market convention), as in standard street formulas.
* The sample holiday list is illustrative (fixed-date public holidays), not an official calendar.
* Bitwise reproducibility is guaranteed for a given platform/numpy build. Across different CPU
  SIMD back-ends numpy's `power` can differ in the last ulp; `reference.py` is the audit-grade answer.
* Benchmarks are machine-dependent: run `make bench` on your hardware.
* The Dockerfile pins the base image tag and `numpy==2.5.4` (`requirements.lock`); the logic was
  developed and tested with plain Python 3.12 outside Docker.
