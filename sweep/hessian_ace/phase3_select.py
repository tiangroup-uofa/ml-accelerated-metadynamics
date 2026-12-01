#!/usr/bin/env python3
"""Select by validation, evaluate on untouched test sets, save models, directional-supervision ablation."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from ase import Atoms

import hlib as L
from phase2_regression import IU, SQ2, Block, evaluate, fit
import phase3_train as T

HERE = Path(__file__).resolve().parent
TR, VA, NB, TS = T.TR, T.VA, T.NB, T.TS
iTS = int(TS[0])
atTS = T.atoms[iTS]
BASES = ["pair"] + list(T.SPECS)


def full_hess(h_ut):
    H = np.zeros((48, 48))
    H[IU] = h_ut
    return H + H.T - np.diag(np.diag(H))


def ts_metrics(B, c):
    """model Hessian at the xTB TS geometry against xTB (all projected modes, 42-dim)"""
    Hm = T.mH[iTS] + full_hess(B.H[iTS] @ c)
    Hx = T.xH[iTS]
    wm, fm, Qm = L.modes(atTS, Hm)
    wr, fr, Qr = L.modes(atTS, Hx)
    S = abs(Qr.T @ Qm)
    from scipy.optimize import linear_sum_assignment
    r, m = linear_sum_assignment(-S)
    cx = L.cart(atTS, Qr[:, 0])
    k = int(np.argmax(S[0]))
    return dict(TS_lowest=float(fm[0]), TS_n_imag20=int((fm < -20).sum()), TS_imag_overlap=float(S[0, 0]), TS_best_overlap=float(S[0, k]),
                TS_best_freq=float(fm[k]), TS_curv_xtb_mode=float(cx @ Hm @ cx), TS_xtb_curv=float(cx @ Hx @ cx),
                TS_matched_freq_mae=float(abs(fm[m] - fr).mean()), TS_H_rmse=float(np.sqrt(((Hm - Hx) ** 2).mean())),
                TS_eig_mae=float(abs(wm[m] - wr).mean()), TS_mean_match_overlap=float(S[r, m].mean()))


def rep(name, B, Gk, c, b0, info, wH, lam, extra=None):
    d = dict(name=name, wH=wH, lam=lam, nb=int(len(c)), **{f"train_{k}": v for k, v in evaluate(B, TR, c, b0).items()},
             **{f"val_{k}": v for k, v in evaluate(B, VA, c, b0).items()},
             **{f"nbhd_{k}": v for k, v in evaluate(B, NB, c, b0).items()},
             **{f"ts_{k}": v for k, v in evaluate(B, TS, c, b0).items()}, **ts_metrics(B, c))
    d.update(extra or {})
    return d


def score(v, raw, withH):
    s = v["E_rmse"] / raw["E_rmse"] + v["F_rmse"] / raw["F_rmse"]
    if withH:
        s += v["H_rmse"] / raw["H_rmse"]
    return s


def main():
    LAM = np.logspace(-10, -2, 9)
    WH = [0.03, 0.1, 0.3, 1.0, 3.0]
    rows, saved = [], {}
    cost = {}
    for name in BASES:
        B, prior = T.block(name)
        G = T.scaled(name, B, prior)
        keep = np.isfinite(G)
        Bk = Block(B.E[:, keep], B.F[:, :, keep], B.H[:, :, keep], T.dE, T.dF, T.dH)
        Gk = G[keep]
        # raw MACE validation errors (c=0, intercept only)
        raw = evaluate(Bk, VA, np.zeros(Bk.E.shape[1]), float(Bk.dE[TR].mean()))
        rawt = {f"nbhd_{k}": v for k, v in evaluate(Bk, NB, np.zeros(Bk.E.shape[1]), float(Bk.dE[TR].mean())).items()}
        cand = {"EF": [], "EFH": []}
        for lam in LAM:
            c, b0, info = fit(Bk, TR, [], 1, 1, 0.0, lam, Gk)
            cand["EF"].append((score(evaluate(Bk, VA, c, b0), raw, False), 0.0, lam, c, b0, info))
            for wH in WH:
                c, b0, info = fit(Bk, TR, TR, 1, 1, wH, lam, Gk)
                cand["EFH"].append((score(evaluate(Bk, VA, c, b0), raw, True), wH, lam, c, b0, info))
        for kind in ("EF", "EFH"):
            t0 = time.time()
            s, wH, lam, c, b0, info = min(cand[kind], key=lambda x: x[0])
            rows.append(dict(rep(f"{name}_{kind}", Bk, Gk, c, b0, info, wH, lam,
                                 dict(val_score=s, n_hessian_train=len(TR) if kind == "EFH" else 0, cond=info["cond"],
                                      xtb_gradient_evals=(len(TR) * 96 if kind == "EFH" else 0) + len(TR)))))
            full = np.zeros(B.E.shape[1])
            full[keep] = c
            # store as full-length coefficients (pair: 48; ACE: package order)
            json.dump(dict(type="pair" if name == "pair" else "ace", coeffs=full.tolist(), b0=b0, spec=None if name == "pair" else T.SPECS[name],
                           Z=[int(z) for z in T.Z], wH=wH, lam=float(lam)), open(HERE / "models" / f"{name}_{kind}.json", "w"))
        # lowest-val and full grid for the ablation plots
        for kind in ("EF", "EFH"):
            for s, wH, lam, c, b0, info in cand[kind]:
                pass
        pd.DataFrame([dict(name=name, kind=k, score=s, wH=w, lam=l, **{f"val_{q}": z for q, z in evaluate(Bk, VA, c, b0).items()}, **{f"nbhd_{q}": z for q, z in evaluate(Bk, NB, c, b0).items()}, **ts_metrics(Bk, c))
                      for k in cand for s, w, l, c, b0, info in cand[k]]).to_csv(HERE / f"results/grid_{name}.csv", index=False)
        print(name, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "results/phase3_selected.csv", index=False)
    print(df.round(4).T.to_string())


if __name__ == "__main__":
    main()
