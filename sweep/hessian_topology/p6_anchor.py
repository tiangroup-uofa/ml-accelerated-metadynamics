#!/usr/bin/env python3
"""Exploratory arms added AFTER seeing that setting-B models have deep spurious wells at separations outside the training range.
Anchor set (192 configs, xTB+MACE labels): rigid rotated/translated ethylene vs butadiene at 2.8-6.0 A closest C-C contact, plus
0.05 A rattles of them and of compressed product-side geometries. Uses no TS information.
  p6_anchor.py  ->  models SBx_..., SAx_...  results/anchor.csv"""
import json
import sys
import time

import numpy as np
import pandas as pd
from ase.io import read

import p4_fit as P
from p4_fit import ACE, BASE, D, HERE, L, LAM, NB, at, dE, dF, ids, parent

rng = np.random.default_rng(77)
f = HERE / "data/anchors.npz"
if not f.exists():
    Rx = read(L.OLD / "geoms/R.xyz")
    Dm = Rx.get_all_distances()
    hs = [i for i, z in enumerate(Rx.get_chemical_symbols()) if z == "H"]
    eth = [4, 5] + [i for i in hs if min(Dm[i, 4], Dm[i, 5]) < 1.25]
    but = [i for i in range(16) if i not in eth]
    X, tag = [], []
    while len(X) < 144:
        q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        q *= np.sign(np.linalg.det(q))
        x = Rx.positions.copy()
        cm = x[eth].mean(0)
        x[eth] = (x[eth] - cm) @ q + cm
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        # place the fragments at a random closest C-C contact in [2.8, 6.0] A
        target = rng.uniform(2.8, 6.0)
        c = x[[0, 1, 2, 3]].mean(0) - x[[4, 5]].mean(0)
        for s in np.linspace(0, 8, 161):
            y = x.copy()
            y[eth] += s * d
            m = min(np.linalg.norm(y[i] - y[j]) for i in (0, 1, 2, 3) for j in (4, 5))
            if m >= target:
                break
        if min(np.linalg.norm(y[i] - y[j]) for i in but for j in eth) < 1.9:
            continue
        X.append(y + rng.normal(0, 0.04, (16, 3)))
        tag.append("separated")
    while len(X) < 192:
        k = int(rng.integers(13, 19))                       # product-side frames, 0.05-0.10 A rattle
        x = D["X"][ids.index(f"scan_{k:02d}")]
        d = rng.normal(size=(16, 3))
        X.append(x + d * rng.choice([0.05, 0.10]) / np.sqrt((d**2).sum(1).mean()))
        tag.append("product")
    X = np.array(X)
    ex = L.xtb_ef_many([at(x) for x in X], workers=6)
    mm = [L.mace_ef(at(x)) for x in X]
    np.savez_compressed(f, X=X, tag=tag, xE=np.array([e for e, _ in ex]), xF=np.array([q.ravel() for _, q in ex]), mE=np.array([e for e, _ in mm]), mF=np.array([q.ravel() for _, q in mm]))
with np.load(f) as z:
    Z_ = {k: z[k] for k in z.files}
aE, aF = Z_["xE"] - Z_["mE"], Z_["xF"] - Z_["mF"]
PZ = np.load(HERE / "data/pools.npz")
E, F, H, G = P.base_features("ace3")
nb = E.shape[1]
folds = P.make_folds(set(parent[BASE]))
rows = []
for name, pool, N, anchors, hess in (("SBx_rand960_anchor", "B_rand", 960, True, None), ("SBx_rand960_anchor_full", "B_rand", 960, True, "full"), ("SAx_rand960_anchor", "A_rand", 960, True, None),
                                     ("SBx_rand960_noanchor_check", "B_rand", 960, False, None), ("SBx_anchor_only", "B_rand", 0, True, None)):
    fit = P.Fit(G, nb)
    for p in sorted(set(parent[BASE])):
        idx = [q for q in BASE if parent[q] == p]
        fit.add("E", p, E[idx], dE[idx])
        fit.add("F", p, F[idx].reshape(-1, nb), dF[idx].ravel())
    if N:
        Ep, Fp = P.feat_pool("ace3", pool, PZ[f"{pool}_X"])
        s = np.where(PZ[f"{pool}_keep"])[0][:N]
        for p in sorted(set(PZ[f"{pool}_parent"][s])):
            q = s[PZ[f"{pool}_parent"][s] == p]
            fit.add("E", int(p), Ep[q], (PZ[f"{pool}_xE"] - PZ[f"{pool}_mE"])[q])
            fit.add("F", int(p), Fp[q].reshape(-1, nb), (PZ[f"{pool}_xF"] - PZ[f"{pool}_mF"])[q].ravel())
    if anchors:
        Ea, Fa = P.feat_pool("ace3", "anchors", Z_["X"])
        fit.add("E", 200, Ea, aE)
        fit.add("F", 200, Fa.reshape(-1, nb), aF.ravel())
    cost = len(aE) * anchors + (N if N else 0)
    if hess:
        cr, cc, _ = P.curvature_rows("B", "full", 960, H, rng)
        for p, A, y in cr:
            fit.add("C", p, A, y)
        cost += cc
    fit.finish()
    best = None
    for wC in ((0.0,) if fit.n["C"] == 0 else (0.1, 1.0, 10.0)):
        m, se = fit.cv(E, F, folds, wC, LAM)
        j, i = P.one_se(m, se, LAM)
        if best is None or m[i] < best[0]:
            best = (m[i], se[i], wC, j, i)
    mn, se_, wC, j, i = best
    c, b0 = fit.coef(fit.svd(set(), wC), lam=LAM[j])
    met = P.evaluate(E, F, H, c, b0)
    P.save(name, "ace3", c, b0, dict(setting=name[:3], arm="anchor", budget=cost, lam=float(LAM[j]), wC=wC))
    rows.append(dict(name=name, cost_grad=cost, lam=float(LAM[j]), wC=wC, cv=float(mn), cv_se=float(se_), anchor_E_rmse=float(np.sqrt(((Ea @ c + b0 - aE) ** 2).mean())) if anchors else np.nan, **met))
    print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items() if k in ("cost_grad", "cv", "anchor_E_rmse", "nbhd_F_rmse", "nbhd_H_rmse", "TS_lowest", "TS_n_imag", "TS_best_overlap", "TS_curv")}, flush=True)
pd.DataFrame(rows).to_csv(HERE / "results/anchor.csv", index=False)
