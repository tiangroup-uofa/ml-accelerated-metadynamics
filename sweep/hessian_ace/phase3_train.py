#!/usr/bin/env python3
"""Train/validate/test pairwise and linear-ACE delta models with and without Hessian supervision.
Features are cached in data/feat_<basis>.npz. Selection uses VALIDATION ONLY (parents 1,3,6,14,16).
The TS neighbourhood (parents 8-12, TS_xtb) is never used for fitting or selection."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from ase import Atoms

import hlib as L
from phase2_regression import IU, SQ2, Block, evaluate, fit, pair_features

HERE = Path(__file__).resolve().parent
D = np.load(HERE / "data/dataset.npz", allow_pickle=True)
X, Z, split, parent, ids = D["X"], D["Z"], D["split"], D["parent"], D["ids"]
xE, xF, xH, mE, mF, mH = (D[k] for k in ("xE", "xF", "xH", "mE", "mF", "mH"))
dE, dF, dH = xE - mE, xF - mF, xH - mH
atoms = [Atoms(numbers=Z, positions=x) for x in X]
SPECS = {"ace_2body": dict(order=1, totaldegree=12, rcut=4.0), "ace_3body": dict(order=2, totaldegree=8, rcut=4.0),
         "ace_4body": dict(order=3, totaldegree=6, rcut=4.0),
         "ace_3body_L": dict(order=2, totaldegree=12, rcut=4.0), "ace_4body_L": dict(order=3, totaldegree=8, rcut=4.0)}
JL, JP = os.environ["JL"], os.environ["JLPROJ"]
TR, VA = np.where(split == "train")[0], np.where(split == "val")[0]
NB, TE, TS = np.where(split == "test_nbhd")[0], np.where(split == "test_nbhd")[0], np.where(split == "test_ts")[0]
(HERE / "models").mkdir(exist_ok=True)


def features(name):
    f = HERE / f"data/feat_{name}.npz"
    if not f.exists():
        t0 = time.time()
        if name == "pair":
            B = L.PairBasis()
            E, F, H = pair_features(B, atoms)
            prior = None
        else:
            np.savez(HERE / "data/_in.npz", X=X, Z=Z.astype(np.int64), hess=np.array([1]))
            json.dump(SPECS[name], open(HERE / "data/_spec.json", "w"))
            subprocess.run([JL, "-t", "14", "--project=" + JP, str(HERE / "ace_basis.jl"), str(HERE / "data/_spec.json"),
                            str(HERE / "data/_in.npz"), str(HERE / "data/_out.npz")], check=True, stdout=subprocess.DEVNULL,
                           stderr=open(HERE / f"logs/ace_{name}.err", "w"))
            with np.load(HERE / "data/_out.npz") as o:
                E, F, H, prior = (o[k] for k in ("E", "F", "H", "prior"))
            os.remove(HERE / "data/_out.npz")
        # ACE model has no Eref; drop all-zero columns (identical in every structure)
        np.savez(f, E=E, F=F, H=H, prior=np.ones(E.shape[1]) if prior is None else prior)
        json.dump(dict(seconds=time.time() - t0, nb=int(E.shape[1]), n_struct=len(X)), open(HERE / f"data/feat_{name}.time.json", "w"))
    o = np.load(f)
    return o["E"], o["F"], o["H"], o["prior"]


def block(name):
    E, F, H, prior = features(name)
    return Block(E, F, H, dE, dF, dH), prior


def scaled(name, B, prior):
    """regularisation scale: ACE -> package smoothness prior; pair -> column rms over E/F/H rows (train)."""
    rms = np.sqrt((B.F[TR].reshape(-1, B.F.shape[2]) ** 2).mean(0)) + 1e-12
    if name == "pair":
        return np.where(rms < 1e-10, np.inf, rms)
    return np.maximum(prior, 1e-12) / max(prior.max(), 1e-12)


def main():
    LAM = np.logspace(-10, -2, 9)
    WH = [0.0, 0.03, 0.1, 0.3, 1.0, 3.0]
    rows, best = [], {}
    for name in ["pair"] + list(SPECS):
        B, prior = block(name)
        G = scaled(name, B, prior)
        print(name, "nb", B.E.shape[1], "train", len(TR), "val", len(VA), flush=True)
        keep = np.isfinite(G)
        for wH in WH:
            for lam in LAM:
                Bk = Block(B.E[:, keep], B.F[:, :, keep], B.H[:, :, keep], dE, dF, dH)
                t0 = time.time()
                c, b0, info = fit(Bk, TR, TR if wH > 0 else [], 1.0, 1.0, wH, lam, G[keep])
                t = time.time() - t0
                v = evaluate(Bk, VA, c, b0)
                rows.append(dict(model=name, wH=wH, lam=lam, fit_s=t, cond=info["cond"], nb=int(keep.sum()), **{f"val_{k}": x for k, x in v.items()}))
        # normalised validation score: E, F, H each in units of the raw residual (MACE-only) error on val
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "results/phase3_grid.csv", index=False)
    print(df.sort_values("val_F_rmse").head(5).to_string())


if __name__ == "__main__":
    main()
