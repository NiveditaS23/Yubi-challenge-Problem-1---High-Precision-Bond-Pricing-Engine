"""Price elasticity.

Two distinct, linked notions (both are needed for a primary/secondary-market desk):

1. Elasticity of PRICE w.r.t. YIELD (a property of the bond's cash flows)
       eps_{P,y} = (dP/dy) * (y / P) = -ModifiedDuration * y
2. Price elasticity of DEMAND (a property of investor behaviour, estimated from orders)
       eps_{Q,P} = (dQ/Q) / (dP/P)
   fitted by OLS in one of two functional forms
       log-log   : ln Q = a + e * ln P          (constant elasticity e)
       semi-log  : ln Q = a + b * P             (elasticity b*P varies with price)
   The chain rule links them:  eps_{Q,y} = eps_{Q,P} * eps_{P,y}.

On top of the fitted demand curve the module answers the two issuer/dealer questions:
  * clearing price for a target size,
  * proceeds-maximising price inside an allowed band (proceeds R = P * Q(P)).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

from .errors import BondEngineError, InvalidRequestError
from .pricing import analytics
from .schedule import CompiledBond


def price_yield_elasticity(cb: CompiledBond, y: float, on_clean: bool = True) -> float:
    a = analytics(cb, y)
    base = a.clean if on_clean else a.dirty
    d_p_dy = -a.modified_duration * a.dirty  # dClean/dy == dDirty/dy (accrued is y-independent)
    return d_p_dy * y / base


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the regularised incomplete beta (Lentz's method)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-16:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _t_cdf(t: float, dof: int) -> float:
    """Student-t CDF for t >= 0 via the regularised incomplete beta function."""
    x = dof / (dof + t * t)
    return 1.0 - 0.5 * _betai(dof / 2.0, 0.5, x)


def _t_crit_975(dof: int) -> float:
    """Exact two-sided 95% Student-t critical value (bisection on the t CDF)."""
    lo, hi = 0.0, 1.0
    while _t_cdf(hi, dof) < 0.975:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _t_cdf(mid, dof) < 0.975:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class DemandFit:
    model: str  # "log-log" | "semi-log"
    intercept: float
    slope: float
    r2: float
    n: int
    se_slope: float
    slope_ci95: Tuple[float, float]

    def quantity(self, price: float) -> float:
        x = math.log(price) if self.model == "log-log" else price
        return math.exp(self.intercept + self.slope * x)

    def elasticity(self, price: float) -> float:
        return self.slope if self.model == "log-log" else self.slope * price

    def elasticity_ci95(self, price: float) -> Tuple[float, float]:
        lo, hi = self.slope_ci95
        k = 1.0 if self.model == "log-log" else price
        return (lo * k, hi * k) if k >= 0 else (hi * k, lo * k)


def _ols(x: Sequence[float], y: Sequence[float]):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    if sxx <= 0:
        raise InvalidRequestError("orders need at least two distinct prices to estimate elasticity")
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    slope = sxy / sxx
    icpt = my - slope * mx
    sse = sum((b - (icpt + slope * a)) ** 2 for a, b in zip(x, y))
    sst = sum((b - my) ** 2 for b in y)
    r2 = 1.0 - sse / sst if sst > 0 else 1.0
    dof = n - 2
    se = math.sqrt(sse / dof / sxx) if dof > 0 else float("nan")
    return icpt, slope, r2, se, dof


def fit_demand(prices: Sequence[float], quantities: Sequence[float], model: str = "auto") -> DemandFit:
    if len(prices) != len(quantities) or len(prices) < 3:
        raise InvalidRequestError("need >= 3 (price, quantity) observations")
    if any(not (math.isfinite(p) and p > 0) for p in prices) or any(
        not (math.isfinite(q) and q > 0) for q in quantities
    ):
        raise InvalidRequestError("prices and quantities must be positive and finite")
    lq = [math.log(q) for q in quantities]
    cands = {}
    if model in ("auto", "log-log"):
        cands["log-log"] = _ols([math.log(p) for p in prices], lq)
    if model in ("auto", "semi-log"):
        cands["semi-log"] = _ols(list(prices), lq)
    if not cands:
        raise InvalidRequestError("model must be auto, log-log or semi-log")
    name = max(cands, key=lambda m: cands[m][2])  # highest R^2
    icpt, slope, r2, se, dof = cands[name]
    half = _t_crit_975(dof) * se if dof > 0 else float("nan")
    return DemandFit(name, icpt, slope, r2, len(prices), se, (slope - half, slope + half))


def clearing_price(fit: DemandFit, target_quantity: float) -> float:
    """Price at which modelled demand equals ``target_quantity``."""
    if fit.slope >= 0:
        raise InvalidRequestError("fitted demand is not downward-sloping; no meaningful clearing price")
    if target_quantity <= 0:
        raise InvalidRequestError("target quantity must be positive")
    lq = math.log(target_quantity)
    x = (lq - fit.intercept) / fit.slope
    return math.exp(x) if fit.model == "log-log" else x


def proceeds_optimal_price(fit: DemandFit, p_min: float, p_max: float) -> Tuple[float, float, float]:
    """(price, quantity, proceeds) maximising P*Q(P) over [p_min, p_max]."""
    if not (0 < p_min < p_max):
        raise InvalidRequestError("need 0 < p_min < p_max")
    if fit.model == "semi-log":
        p_star = -1.0 / fit.slope if fit.slope < 0 else p_max  # unit-elastic point
        p = min(max(p_star, p_min), p_max)
    else:  # log-log: R ~ P^(1+e) is monotone
        p = p_min if fit.slope <= -1.0 else p_max
    q = fit.quantity(p)
    return p, q, p * q


def demand_yield_elasticity(fit: DemandFit, cb: CompiledBond, y: float) -> float:
    """eps_{Q,y} = eps_{Q,P} * eps_{P,y}, both evaluated at the clean price implied by y."""
    clean = analytics(cb, y).clean
    return fit.elasticity(clean) * price_yield_elasticity(cb, y)
