# Problem 1 – High-Precision Bond Pricing Engine

**Candidate Name:** NIVEDITA SONI

**Institution \& Roll Identifier:** VIT Bhopal | 23BCE10556
**GitHub Repository Link:** https://github.com/NiveditaS23/Yubi-challenge-Problem-1---High-Precision-Bond-Pricing-Engine
**Target Commit Hash:** b79d641e12ec66a099da2e0cc3445adf9cae837a

## 1\. Problem Definition

Turn a term sheet plus a quote (yield, clean/dirty price, or z-spread) into price, accrued interest, yield, risk and price elasticity for large universes, honouring real conventions: day-counts, business-day rules, end-of-month, stubs, amortization, calls/puts. "Deterministic" means identical bits for identical input, regardless of call order, caching or batch composition.

## 2\. Solution Approach with use case

Use case: a desk prices an NCD book against a curve.

1. Strict JSON term sheets; unknown fields are errors.
2. Compile once per (bond, settlement): exact dates and cash flows.
3. Quote → yield → price, accrued, duration, DV01, convexity, yield-to-worst, z-spread.
4. Reprice the universe per market tick, vectorised.
5. Fit demand from orders → elasticity, clearing price, proceeds-maximising price.

Trade-off: float kernel for speed, proven against an exact Decimal oracle.

## 3\. User Interface Design

CLI with JSON/CSV in and out (`demo`, `price`, `elasticity`, `benchmark`). No GUI: this is an engine.

## 4\. System Architecture \& Technical Approach

**Formulation.** With f periods per year and settlement S in period j: τ₁ = f·yf(S, end\_j), τ\_k = τ₁ + k − j, P(y) = Σ A\_k(1+y/f)^(−τ\_k) (simple interest when one flow remains and τ ≤ 1); accrued = outstanding·rate·yf(start\_j, S). P is decreasing and convex, so bracket-safeguarded Newton with analytic derivatives converges globally.

**Elasticity.** ε\_{P,y} = −ModDur·y. Demand ε\_{Q,P} from log-log or semi-log OLS (best R²) with an exact Student-t interval; chain rule ε\_{Q,y} = ε\_{Q,P}·ε\_{P,y}.

**Choices.** Frozen hashable term sheets, LRU schedule cache, `Fraction` year fractions for the exact oracle. The numpy kernel uses length-sorted chunks, so long bonds never inflate padding for short ones. Row sums run strictly left-to-right, making prices independent of batch composition.

## 5\. Invariants, Concurrency \& Edge Conditions

**Invariants (96 tests):** price→yield→price round trip ≤ 1e-13; float equals 60-digit Decimal within 1e-12; vector equals scalar within 1e-13; bit-identical across runs, order, cache and batch composition; clean + accrued = dirty; principal conserved; price decreasing and convex in yield; YTW ≤ YTM; par bond on a coupon date prices at 100; Excel PRICE/YIELD/ACCRINT/DURATION/MDURATION documentation values reproduced.

**Adversarial cases:** leap-day and month-end schedules; long/short stubs; a 360-flow bond; yields from −50% to 5000%; unattainable prices (raise, never garbage); a callable 13 days from its call (null YTW with reason); malformed input. Elasticity 95% intervals cover truth 94.7–95.5% over 2,000 simulated datasets.

Pure, single-threaded; the only shared state is an LRU cache of immutable values.

## 6\. Empirical Benchmarks \& Performance Metrics

Environment: 1 vCPU Xeon 2.10 GHz, Linux x86\_64, Python 3.12.3, numpy 2.5.4, one thread. Data: 20,000 seeded synthetic bonds (7 day-counts, freq 1/2/4/12, 5% zeros, 15% stubs, 10% amortizing, 10% callable, 1 month–30 years). Median of 5 runs \[min–max]:

|Metric|Result|
|-|-|
|Compile|4,700 bonds/s \[4.3k–5.2k]|
|Vector reprice|1.44M prices/s \[1.06M–1.56M]|
|Scalar baseline|119k/s; speed-up 12.3× \[11.1–13.1]|
|Yield solve|93.8k/s vs scalar 12.0k/s; 8 iterations; 100% converged|
|Solve error|max \|Δy\| 9.3e-14; max \|ΔP\| 2.4e-12|
|Reprice 1,000 bonds|p50 1.76 ms, p99 2.43 ms|
|Single request (cold, full analytics)|p50 0.19, p95 1.06, p99 1.88 ms|
|Float vs Decimal|≤ 2.2e-14 relative|

## 7\. Trade-Off Analysis \& Scalability Limits

**Trade-offs.** Floats give \~1e-14 accuracy, not exact. Bit-reproducibility holds per platform/numpy build, not across CPU SIMD back-ends. No ex-coupon handling or floaters.

**At 10× (200k bonds, measured):**

* Compile is linear: 46.6 s at 4.3k/s (pure-Python date arithmetic). Fix: share schedules across identical conventions, shard processes, or port to Rust/Cython.
* Memory peaks near 2.5 GB (\~12 KB per bond of Python objects). Fix: flat CSR cash-flow arrays, streamed chunks.
* Pricing (78 ms) and solving (1.1 s) stay cheap.

## 8\. AI Assistance Audit Log

Tool Used: Claude (Anthropic) for assistance with code development, test generation, and documentation. I used the generated suggestions as a starting point, reviewed the implementation, tested its behaviour, and made corrections whenever I identified incorrect results or inconsistencies.

ChatGPT was used as an assistance tool during the development and validation of the High-Precision Bond Pricing Engine. Its assistance included understanding the project structure, reviewing implementation details, identifying potential edge cases, interpreting test results, and guiding the execution and validation process.

1. **Spurious coupon.** Back-generated quasi dates after issue were treated as payment dates, giving a long first stub an extra coupon. A hand-derived ICMA fraction (5/368 + 1/2) disagreed with the engine (5/368). Fix: coupon dates ≥ first\_coupon\_date, plus a structural oracle independent of the engine's date logic.
2. **Overflow.** The solver's lower bracket overflowed `b\\\*\\\*(−360)` on a 30-year monthly bond; the benchmark caught it. Fix: a floor derived from the longest τ.
3. **Wrong regime.** Batch Macaulay duration used compound discounting for simple-interest rows; a batch-vs-scalar parity test caught it.
4. **Non-determinism.** `np.sum` pairwise grouping let padding change a price's last bit. Fix: sequential row accumulation.

