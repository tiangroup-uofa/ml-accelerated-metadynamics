#!/usr/bin/env python3
"""Phase 1C: whiteboard reconstruction. Every point is an optimised, certified saddle.
2D plane = PCA (SVD) of Cartesian TS displacements from the xTB TS over all plotted saddles.
Vectors are unit Cartesian displacement directions; captured fractions are reported."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ase.io import read

import hlib as L

HERE = Path(__file__).resolve().parent
P = HERE / "results/p1f"
safe = lambda n: n.replace("(", "_").replace(")", "").replace("+", "_")
TSX = read(P / "xTB_S0.xyz")
LAB = {"xTB": ("xTB TS", "k", "*"), "raw_MACE": ("raw MACE", "#D55E00", "s"), "Delta_B_barrier": ("Delta-B", "#0072B2", "^"),
       "B+F(near)": ("B+F (near)", "#56B4E9", "v"), "B+F+0.1H(near)": ("B+F+0.1H (near)", "#009E73", "D"),
       "B+F+0.3H(near)": ("B+F+0.3H (near)", "#CC79A7", "P"), "B+F+1.0H(near)": ("B+F+1.0H (near)", "#E69F00", "X")}
import os
extra = sorted(q.stem for q in (HERE / "models").glob("*.json")) if (HERE / "models").exists() and os.environ.get("WITH_ACE") else []   # ACE extrapolation outliers shown separately


def to_frame(a):
    best = None
    for mir in (False, True):
        b = L.mirror_image(a, TSX) if mir else a
        R, r, cx, cy = L.kabsch(b.positions, TSX.positions, a.get_masses())
        if best is None or r < best[0]:
            best = (r, b, R)
    r, b, R = best
    X = (b.positions - b.get_center_of_mass()) @ R + TSX.get_center_of_mass()
    return X, float(r), b, R


entries = []
for n in LAB:
    f = P / f"{safe(n)}.json"
    if f.exists():
        J = json.load(open(f))
        for s in J["saddles"]:
            entries.append((n, s["k"], P / f"{safe(n)}_S{s['k']}.xyz", s))
for e in extra:
    f = P / f"{safe(e)}.json"
    if f.exists():
        for s in json.load(open(f))["saddles"]:
            entries.append((e, s["k"], P / f"{safe(e)}_S{s['k']}.xyz", s))
Xs, tags, meta = [], [], []
for n, k, p, s in entries:
    X, r, _, _ = to_frame(read(p))
    Xs.append(X)
    tags.append((n, k))
    meta.append((r, s))
D = np.array(Xs) - TSX.positions[None]
D = D.reshape(len(D), -1)                # xTB at origin
U, S, Vt = np.linalg.svd(D, full_matrices=False)
var = S**2 / (S**2).sum()
pc = D @ Vt[:2].T
out = dict(variance_captured_pc12=float(var[:2].sum()), per_component=[float(v) for v in var[:4]], plane_basis="SVD of Cartesian TS displacements about the xTB TS (origin)", points=[])
vec = {}
for n, k, p, s in entries:
    xyz = read(p)
    H = np.load(P / f"{safe(n)}_S{k}_hess.npz")["H"]
    w, fr, Q = L.modes(xyz, H)
    X, r, b, R = to_frame(xyz)
    for tag, idx in (("imag", 0), ("soft_real", 1)):
        c = L.cart(xyz, Q[:, idx]).reshape(16, 3)
        if b is not xyz:                  # mirrored image: apply the same permutation and reflection
            c = c.copy()
            c[:, 0] *= -1
            c = c[L.cs_permutation(TSX)[0]]
        v = (c @ R).ravel()
        pl = v @ Vt[:2].T
        vec[(n, k, tag)] = dict(vec2=pl, captured=float((pl**2).sum()))
    out["points"].append(dict(model=n, S=k, rmsd_fixed_to_xTB=float(r), coords=[float(x) for x in pc[[i for i, t in enumerate(tags) if t == (n, k)][0]]],
                              imag_vector_plane_capture=vec[(n, k, "imag")]["captured"], soft_real_vector_plane_capture=vec[(n, k, "soft_real")]["captured"], freq=s["freqs"][0]))
json.dump(out, open(HERE / "results" / ("whiteboard_with_ace.json" if os.environ.get("WITH_ACE") else "whiteboard.json"), "w"), indent=1)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(8.6, 6.8))
ax.margins(.25)
for i, (n, k) in enumerate(tags):
    name, c, m = LAB.get(n, (n, "0.4", "o"))
    ax.scatter(*pc[i], s=170 if n == "xTB" else 70, marker=m, color=c, zorder=4, edgecolor="w", lw=.5, label=f"{name} S{k}" if k == 0 or n == "xTB" else None)
    if n != "xTB":
        ax.annotate(f"{name} S{k}", pc[i], xytext=((6, 5) if i % 2 else (6, -10)), textcoords="offset points", fontsize=6)
    for tag, col, ls in (("imag", c, "-"), ("soft_real", c, ":")):
        v = vec[(n, k, tag)]["vec2"]
        ax.annotate("", pc[i] + 0.25 * v, pc[i] - 0.25 * v, annotation_clip=False, arrowprops=dict(linestyle=ls, arrowstyle="<->", color=col, lw=1.1, alpha=.8))
ax.axhline(0, color="0.9", lw=.7)
ax.axvline(0, color="0.9", lw=.7)
ax.set(xlabel=f"PC1 ({var[0]*100:.0f}% of TS displacement variance, Å)", ylabel=f"PC2 ({var[1]*100:.0f}%, Å)",
       title="Certified saddle points in a shared plane\nsolid: imaginary (negative-curvature) mode, dotted: softest positive-curvature mode; length = in-plane part")
ax.legend(fontsize=6.5, frameon=False, loc="best")
fig.tight_layout()
fig.savefig(HERE / "figures" / ("whiteboard_saddles_with_ace.png" if os.environ.get("WITH_ACE") else "whiteboard_saddles.png"), dpi=180)
print(json.dumps(dict(variance=out["variance_captured_pc12"], per=out["per_component"]), indent=1))
for p in out["points"]:
    print(p["model"], p["S"], round(p["rmsd_fixed_to_xTB"], 3), "imag in plane", round(p["imag_vector_plane_capture"], 2), round(p["freq"]))
