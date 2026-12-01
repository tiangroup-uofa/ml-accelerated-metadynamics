#!/usr/bin/env python3
"""Wall-clock costs on this machine (16-atom molecule). Run alone (no other jobs).
Energy / forces / full Hessian per model: xTB CLI, MACE, MACE+pair, MACE+ACE.
Thread counts are stated and identical for MACE/ACE/pair (8 threads, 1 Julia process with 8 threads)."""
import json
import os
import time
from pathlib import Path

import numpy as np
from ase.io import read

import hlib as L
import acelib

HERE = Path(__file__).resolve().parent
a = read(L.OLD / "geoms/TS_xtb.xyz")
L.mace_calc(8)


_rng = np.random.default_rng(0)


def jit(b):
    c = b.copy()
    c.positions += _rng.normal(0, 1e-6, c.positions.shape)      # defeat calculator result caching
    return c


def med(f, n=5):
    f()
    t = []
    for _ in range(n):
        s = time.perf_counter()
        f()
        t.append(time.perf_counter() - s)
    return float(np.median(t) * 1e3)


out = {"unit": "ms (median of 5)", "threads": 8, "cpu": os.cpu_count()}
out["xTB energy+gradient (CLI, 1 process, includes startup)"] = med(lambda: L.xtb_ef(jit(a)))
out["xTB Hessian (96 gradients, 12 parallel)"] = med(lambda: L.xtb_hessian(jit(a)), 2)
out["MACE energy+forces"] = med(lambda: L.mace_ef(jit(a)))
out["MACE Hessian (autodiff)"] = med(lambda: L.mace_hess(jit(a)), 3)
old = L.load_old_models()
for k in ("Delta_B_barrier",):
    out[f"MACE+pair {k}: E+F"] = med(lambda: old[k].ef(jit(a)))
    out[f"pair-only Hessian {k}"] = med(lambda: old[k].basis.eval(a), 3)
for n in ("ace_3body_EF", "ace_3body_L_EF", "ace_4body_L_EF"):
    if (HERE / "models" / f"{n}.json").exists():
        M = acelib.load(n)
        out[f"ACE correction only ({n}): E+F via Julia server"] = med(lambda: M.server.call(a.positions), 10)
        out[f"ACE correction only ({n}): Hessian via FD"] = med(lambda: M.server.call(a.positions, hess=True), 3)
        out[f"MACE+ACE ({n}): E+F"] = med(lambda: M.ef(jit(a)), 5)
        M.server.close()
json.dump(out, open(HERE / "results/cost.json", "w"), indent=1)
print(json.dumps(out, indent=1))
