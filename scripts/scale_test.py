"""10x scale probe: where does the engine's time and memory go as the universe grows?

    PYTHONPATH=src python scripts/scale_test.py 20000 200000
"""
import resource
import sys
import time

import numpy as np

from bondengine.batch import BatchEngine
from bondengine.schedule import build_schedule, compile_bond
from bondengine.synthetic import random_universe


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # Linux: KiB -> MiB


for n in map(int, sys.argv[1:] or ["20000", "200000"]):
    build_schedule.cache_clear()
    t = time.perf_counter(); uni = random_universe(n, 7); t_gen = time.perf_counter() - t
    t = time.perf_counter(); cbs = [compile_bond(a, b) for a, b, _ in uni]; t_comp = time.perf_counter() - t
    y = np.array([q for _, _, q in uni])
    t = time.perf_counter(); be = BatchEngine(cbs); t_build = time.perf_counter() - t
    t = time.perf_counter(); p = be.dirty(y); t_price = time.perf_counter() - t
    t = time.perf_counter(); ys, ok, it = be.solve_yield(p); t_solve = time.perf_counter() - t
    print(f"n={n:>8,}  compile {t_comp:7.2f}s ({n/t_comp:,.0f}/s)  engine-build {t_build:6.2f}s  "
          f"price {t_price*1e3:8.1f}ms ({n/t_price:,.0f}/s)  solve {t_solve:6.2f}s ({n/t_solve:,.0f}/s, {it} it, "
          f"conv {ok.mean()*100:.2f}%)  peakRSS {rss_mb():,.0f} MiB")
