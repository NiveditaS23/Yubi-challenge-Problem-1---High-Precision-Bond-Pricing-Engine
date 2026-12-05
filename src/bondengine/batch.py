"""Vectorised pricing engine (numpy) for large bond universes.

Design: "compile once, reprice many". Compiling a term sheet (dates, exact cash flows) is
done once per (bond, settlement) in `schedule.compile_bond`; repricing at new yields/quotes
is then pure array math. Rows are sorted by cash-flow count and processed in chunks so the
padded matrices stay small (a 30y monthly bond never inflates a universe of 2y bullets).

The kernel mirrors `pricing.py` exactly (including the simple-interest last-period rule) and
is cross-checked against it and the Decimal reference in the tests.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .errors import InvalidRequestError
from .schedule import CompiledBond, Scenario

_CHUNK = 4096


@dataclass
class _Chunk:
    idx: np.ndarray  # original row indices handled by this chunk, shape (c,)
    tau: np.ndarray  # (M, c)  cash-flow-major so each row-add of the sum is contiguous
    neg_tau: np.ndarray  # -tau, precomputed
    amt: np.ndarray  # (M, c)  zero-padded
    f: np.ndarray  # (c,)
    simple: np.ndarray  # (c,) bool: single cash flow with tau <= 1
    amt_tau: np.ndarray
    amt_tau_t1: np.ndarray


def _seq_sum(a: np.ndarray) -> np.ndarray:
    """Sum over axis 0 strictly left-to-right.

    ``np.sum`` uses pairwise summation whose grouping depends on the array length, so padding
    a row with zeros could change its last bit. A plain left-to-right loop over rows (each row is
    one vectorised add across the chunk) is sequential, and adding the padded 0.0 terms is exact,
    so a bond's price is independent of which other bonds share its chunk and follows the same
    summation order as the scalar kernel. (Bit-identical to np.cumsum(...)[-1] but ~7x faster.)
    """
    acc = a[0].copy()
    for j in range(1, a.shape[0]):
        acc += a[j]
    return acc


class _Rows:
    """A set of scenarios (one per row) laid out in length-sorted, zero-padded chunks."""

    def __init__(self, scenarios: Sequence[Scenario], freqs: Sequence[int], chunk: int = _CHUNK):
        n = len(scenarios)
        self.n = n
        lens = np.fromiter((len(s.tau) for s in scenarios), dtype=np.int64, count=n)
        order = np.argsort(lens, kind="stable")
        f_all = np.asarray(freqs, dtype=np.float64)
        self.chunks: List[_Chunk] = []
        for s0 in range(0, n, chunk):
            idx = order[s0 : s0 + chunk]
            width = int(lens[idx].max()) if len(idx) else 1
            tau = np.ones((width, len(idx)))
            amt = np.zeros((width, len(idx)))
            for r, i in enumerate(idx):
                L = lens[i]
                tau[:L, r] = scenarios[i].tau
                amt[:L, r] = scenarios[i].amount
            simple = (lens[idx] == 1) & (tau[0] <= 1.0)
            self.chunks.append(
                _Chunk(idx, tau, -tau, amt, f_all[idx], simple, amt * tau, amt * tau * (tau + 1.0))
            )

    def eval(self, y: np.ndarray, deriv: bool = False):
        """Dirty price (and dP/dy, d2P/dy2 if deriv) for per-row yields ``y``."""
        p_out = np.empty(self.n)
        d1_out = np.empty(self.n) if deriv else None
        d2_out = np.empty(self.n) if deriv else None
        for ch in self.chunks:
            yy, f = y[ch.idx], ch.f
            b = 1.0 + yy / f
            df = np.power(b, ch.neg_tau)  # (M, c) via broadcasting
            p = _seq_sum(ch.amt * df)
            if deriv:
                d1 = -_seq_sum(ch.amt_tau * df) / (f * b)
                d2 = _seq_sum(ch.amt_tau_t1 * df) / (f * f * b * b)
            if ch.simple.any():
                m = ch.simple
                a0, x = ch.amt[0, m], ch.tau[0, m] / f[m]
                d = 1.0 + x * yy[m]
                p[m] = a0 / d
                if deriv:
                    d1[m] = -a0 * x / (d * d)
                    d2[m] = 2.0 * a0 * x * x / (d ** 3)
            p_out[ch.idx] = p
            if deriv:
                d1_out[ch.idx] = d1
                d2_out[ch.idx] = d2
        return (p_out, d1_out, d2_out) if deriv else p_out

    def macaulay_numerator(self, y: np.ndarray) -> np.ndarray:
        """sum_k A_k df_k tau_k  (before dividing by f * P)."""
        out = np.empty(self.n)
        for ch in self.chunks:
            yy = y[ch.idx]
            b = 1.0 + yy / ch.f
            num = _seq_sum(ch.amt_tau * np.power(b, ch.neg_tau))
            if ch.simple.any():  # simple-interest rows use df = 1/(1 + tau*y/f), not (1+y/f)^-tau
                m = ch.simple
                d = 1.0 + ch.tau[0, m] / ch.f[m] * yy[m]
                num[m] = ch.amt[0, m] / d * ch.tau[0, m]
            out[ch.idx] = num
        return out


def _check_domain(y: np.ndarray, f: np.ndarray) -> None:
    if not np.all(np.isfinite(y)) or np.any(y <= -f):
        raise InvalidRequestError("one or more yields are non-finite or <= -frequency")


class BatchEngine:
    """Price / risk / yield-solve an entire universe of compiled bonds with array math."""

    def __init__(self, compiled: Sequence[CompiledBond], *, include_calls: bool = False):
        self.compiled = list(compiled)
        self.n = len(self.compiled)
        self.freq = np.array([c.comp_freq for c in self.compiled], dtype=np.float64)
        self.accrued = np.array([c.accrued for c in self.compiled], dtype=np.float64)
        self._mat = _Rows([c.maturity for c in self.compiled], self.freq)
        self._calls: Optional[_Rows] = None
        self._call_bond = np.empty(0, dtype=np.int64)
        if include_calls:
            scs, fq, owner = [], [], []
            for i, c in enumerate(self.compiled):
                for s in c.of_kind("call"):
                    scs.append(s)
                    fq.append(c.comp_freq)
                    owner.append(i)
            if scs:
                self._calls = _Rows(scs, fq)
                self._call_bond = np.array(owner, dtype=np.int64)
        tot = np.array([sum(c.maturity.amount) for c in self.compiled])
        tm = np.array(
            [sum(a * t for a, t in zip(c.maturity.amount, c.maturity.tau)) / sum(c.maturity.amount)
             for c in self.compiled]
        )
        self._guess_tot, self._guess_t = tot, tm
        tmax = np.array([max(c.maturity.tau) for c in self.compiled])
        # same floor as pricing.yield_floor: keeps (1+y/f)^(-tau_max) finite
        self._lo = self.freq * (np.maximum(1e-9, np.power(10.0, -250.0 / tmax)) - 1.0)

    # ------------------------------------------------------------------ pricing
    def dirty(self, y) -> np.ndarray:
        y = np.asarray(y, dtype=np.float64)
        _check_domain(y, self.freq)
        return self._mat.eval(y)

    def clean(self, y) -> np.ndarray:
        return self.dirty(y) - self.accrued

    def price_to_worst_dirty(self, y) -> np.ndarray:
        """Lowest dirty price over maturity and call exits (needs include_calls=True)."""
        y = np.asarray(y, dtype=np.float64)
        _check_domain(y, self.freq)
        worst = self._mat.eval(y)
        if self._calls is not None:
            pc = self._calls.eval(y[self._call_bond])
            np.minimum.at(worst, self._call_bond, pc)
        return worst

    def analytics(self, y) -> Dict[str, np.ndarray]:
        y = np.asarray(y, dtype=np.float64)
        _check_domain(y, self.freq)
        p, d1, d2 = self._mat.eval(y, deriv=True)
        mac = self._mat.macaulay_numerator(y) / (self.freq * p)
        return {
            "dirty": p, "clean": p - self.accrued, "accrued": self.accrued,
            "macaulay_duration": mac, "modified_duration": -d1 / p,
            "dv01": -d1 * 1e-4, "convexity": d2 / p,
        }

    # ------------------------------------------------------------------ yield solve
    def solve_yield(
        self, target_dirty, y0=None, tol: float = 1e-14, max_iter: int = 80
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        """Vectorised safeguarded Newton. Returns (yields, converged_mask, iterations)."""
        tgt = np.asarray(target_dirty, dtype=np.float64)
        if tgt.shape != (self.n,) or not np.all(np.isfinite(tgt)) or np.any(tgt <= 0):
            raise InvalidRequestError("target prices must be a positive finite array of length n")
        f = self.freq
        lo = self._lo.copy()
        hi = np.ones(self.n)
        for _ in range(40):  # widen the upper bracket until P(hi) <= target everywhere
            bad = self._mat.eval(hi) > tgt
            if not bad.any():
                break
            hi = np.where(bad, hi * 2.0, hi)
        if y0 is None:
            y = f * (np.power(self._guess_tot / tgt, 1.0 / self._guess_t) - 1.0)
        else:
            y = np.asarray(y0, dtype=np.float64).copy()
        y = np.clip(y, lo + 1e-12, hi - 1e-12)
        iters = 0
        for iters in range(1, max_iter + 1):
            with np.errstate(all="ignore"):
                p, d1, _ = self._mat.eval(y, deriv=True)
            g = p - tgt
            done = np.abs(g) <= tol * tgt
            if done.all():
                break
            lo = np.where(g > 0, y, lo)
            hi = np.where(g > 0, hi, y)
            with np.errstate(divide="ignore", invalid="ignore"):
                y_new = y - g / d1
            outside = ~((y_new > lo) & (y_new < hi))
            y_new = np.where(outside, 0.5 * (lo + hi), y_new)
            y = np.where(done, y, y_new)
        p = self._mat.eval(y)
        converged = np.abs(p - tgt) <= max(tol, 1e-13) * 10 * tgt
        return y, converged, iters

    def solve_yield_from_clean(self, clean, **kw):
        return self.solve_yield(np.asarray(clean, dtype=np.float64) + self.accrued, **kw)
