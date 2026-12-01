#!/usr/bin/env python3
"""Local 2D PES around each certified saddle: own imaginary mode (q1) x softest real mode (q2).
Independently evaluated energies for the model and (second row) xTB at the same geometries."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase.io import read

import hlib as L

HERE = Path(__file__).resolve().parent
P = HERE / "results/p1f"
safe = lambda n: n.replace("(", "_").replace(")", "").replace("+", "_")
L.mace_calc(8)
old = L.load_old_models()
import acelib
sel = [("xTB", 0), ("raw_MACE", 0), ("Delta_B_barrier", 0), ("Delta_B_barrier", 1), ("B+F+0.1H(near)", 1)]
extra = sys.argv[1:]
for e in extra:
    n, k = e.split(":")
    sel.append((n, int(k)))
g = np.linspace(-0.15, 0.15, 11)
fig, axs = plt.subplots(2, len(sel), figsize=(3.6 * len(sel), 7.4), squeeze=False, layout="constrained")
out = {}
for j, (n, k) in enumerate(sel):
    f = P / f"{safe(n)}_S{k}.xyz"
    if not f.exists():
        axs[0, j].axis("off")
        axs[1, j].axis("off")
        continue
    a = read(f)
    H = np.load(P / f"{safe(n)}_S{k}_hess.npz")["H"]
    w, fr, Q = L.modes(a, H)
    c1, c2 = L.cart(a, Q[:, 0]).reshape(16, 3), L.cart(a, Q[:, 1]).reshape(16, 3)
    M = L.Model("xTB", kind="xtb") if n == "xTB" else (old[n] if n in old else acelib.load(n))
    G = [[a.copy() for _ in g] for _ in g]
    for i, x in enumerate(g):
        for m, y in enumerate(g):
            G[i][m].positions += x * c1 + y * c2
    flat = [b for r in G for b in r]
    xe = np.array([e for e, _ in L.xtb_ef_many(flat)]).reshape(11, 11)
    me = np.array([M.ef(b)[0] for b in flat]).reshape(11, 11) if n != "xTB" else xe
    for row, (Z, ttl) in enumerate(((me, f"{n} S{k}: own PES"), (xe, "xTB energies at same points"))):
        Zr = (Z - Z[5, 5]) * L.KC
        lev = np.linspace(-3, 3, 13)
        ct = axs[row, j].contourf(g, g, np.clip(Zr.T, -3, 3), levels=lev, cmap="RdBu_r")
        axs[row, j].contour(g, g, Zr.T, levels=lev, colors="k", linewidths=.3)
        axs[row, j].plot(0, 0, "k+", ms=9)
        axs[row, j].set(title=ttl, xlabel="q1 (Å)", ylabel="q2 (Å)" if j == 0 else "")
    out[f"{n}#{k}"] = dict(freqs=[float(fr[0]), float(fr[1])], model_dE_kcal=((me - me[5, 5]) * L.KC).tolist(), xtb_dE_kcal=((xe - xe[5, 5]) * L.KC).tolist(),
                           xtb_stationary_fmax_at_center=float(np.linalg.norm(L.xtb_ef(a)[1], axis=1).max()))
    print(n, k, "done", flush=True)
fig.colorbar(ct, ax=axs, shrink=.7, label="ΔE (kcal/mol), clipped to ±3; q1 = own imaginary mode, q2 = softest real mode")
fig.savefig(HERE / "figures/pes_contours.png", dpi=150, bbox_inches="tight")
json.dump(out, open(HERE / "results/pes_contours.json", "w"))
