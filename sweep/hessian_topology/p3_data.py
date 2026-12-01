#!/usr/bin/env python3
"""Phase 6 data pools (P3 of METHODS.md): xTB + MACE energies/forces for rand / targ displacement pools, settings A and B.
Also HVP step-size sensitivity. Output data/pools.npz, results/hvp_step_sensitivity.csv, DATA_SPLITS.json"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from ase import Atoms

HERE = Path(__file__).resolve().parent
ACE = HERE.parent / "hessian_ace"
sys.path.insert(0, str(ACE))
import hlib as L  # noqa: E402

(HERE / "data").mkdir(exist_ok=True)
D = np.load(ACE / "data/dataset.npz", allow_pickle=True)
ids, Z = list(D["ids"]), D["Z"]
scan = {k: ids.index(f"scan_{k:02d}") for k in range(19)}
ELIG = {"A": [k for k in range(19) if k not in (8, 9, 10, 11, 12)], "B": [k for k in range(19) if k != 10]}
TSX = D["X"][ids.index("TS_xtb")]
at = lambda x: Atoms(numbers=Z, positions=x)


def tr_free(x, v):
    """remove translation/rotation (Cartesian, unit masses) and normalise"""
    y = x - x.mean(0)
    V = []
    for k in range(3):
        e = np.eye(3)[k]
        V += [np.tile(e, 16), np.cross(e, y).ravel()]
    q = np.linalg.qr(np.array(V).T)[0]
    v = v.ravel() - q @ (q.T @ v.ravel())
    return v / np.linalg.norm(v)


def directions(setting, parent, x):
    """path tangent (neighbouring ELIGIBLE frames only), symmetric and antisymmetric forming stretch at geometry x"""
    E = ELIG[setting]
    i = E.index(parent) if parent in E else None
    nb = [E[j] for j in (i - 1, i + 1) if 0 <= j < len(E) and abs(E[j] - parent) == 1]
    if len(nb) == 0:
        nb = [E[j] for j in (i - 1, i + 1) if 0 <= j < len(E)]
    P = [D["X"][scan[k]] for k in nb]
    al = []
    for p in P:
        R, _, cx, cy = L.kabsch(p, x)
        al.append((p - cx) @ R + cy)
    t = (al[1] - al[0]) if len(al) == 2 else (al[0] - x)
    dirs = [tr_free(x, t)]
    u = []
    for a, b in L.FORM:
        v = np.zeros((16, 3))
        d = (x[a] - x[b]) / np.linalg.norm(x[a] - x[b])
        v[a], v[b] = d, -d
        u.append(v)
    dirs += [tr_free(x, u[0] + u[1]), tr_free(x, u[0] - u[1])]
    return np.array(dirs)


def main():
    out, meta = {}, {}
    for s in ("A", "B"):
        for kind in ("rand", "targ"):
            rng = np.random.default_rng({"A": 100, "B": 200}[s] + (0 if kind == "rand" else 1))
            X, par = [], []
            for n in range(960):
                k = ELIG[s][n % len(ELIG[s])]
                x = D["X"][scan[k]]
                if kind == "rand":
                    d = rng.normal(size=(16, 3))
                    d *= rng.choice([0.05, 0.10]) / np.sqrt((d**2).sum(1).mean())
                else:
                    c = rng.normal(size=3)
                    v = directions(s, k, x).T @ (c / np.linalg.norm(c))
                    d = (rng.choice([-1, 1]) * rng.choice([0.05, 0.10, 0.20]) * v / np.linalg.norm(v)).reshape(16, 3)
                X.append(x + d)
                par.append(k)
            X, par = np.array(X), np.array(par)
            r = np.array([L.rmsd(at(x), at(TSX)) for x in X])
            # strict setting: drop anything within 0.12 A of the TS (none expected); setting B keeps but records
            keep = r >= 0.12 if s == "A" else np.ones(len(X), bool)
            ex = L.xtb_ef_many([at(x) for x in X], workers=6)
            mm = [L.mace_ef(at(x)) for x in X]
            out.update({f"{s}_{kind}_X": X, f"{s}_{kind}_parent": par, f"{s}_{kind}_keep": keep, f"{s}_{kind}_rTS": r,
                        f"{s}_{kind}_xE": np.array([e for e, _ in ex]), f"{s}_{kind}_xF": np.array([f.ravel() for _, f in ex]),
                        f"{s}_{kind}_mE": np.array([e for e, _ in mm]), f"{s}_{kind}_mF": np.array([f.ravel() for _, f in mm])})
            meta[f"{s}_{kind}"] = dict(n=len(X), dropped=int((~keep).sum()), min_rmsd_to_TS=float(r.min()), forming_range=[float(min(np.mean(L.forming(at(x))) for x in X)), float(max(np.mean(L.forming(at(x))) for x in X))])
            print(s, kind, meta[f"{s}_{kind}"], flush=True)
    np.savez_compressed(HERE / "data/pools.npz", **out)
    # HVP step sensitivity: 12 (config, direction) pairs, direct central differences against the 48x48 FD Hessian
    rows = []
    tr = np.where(D["split"] == "train")[0]
    for q in tr[::7][:6]:
        x = D["X"][q]
        for v in directions("A", int(D["parent"][q]), x)[:2]:
            for h in (0.0025, 0.005, 0.01, 0.02):
                f = [e[1].ravel() for e in L.xtb_ef_many([at(x + h * v.reshape(16, 3)), at(x - h * v.reshape(16, 3))], workers=2)]
                hv = -(f[0] - f[1]) / (2 * h)
                ref = D["xH"][q] @ v
                rows.append(dict(config=ids[q], h=h, rel_err=float(np.linalg.norm(hv - ref) / np.linalg.norm(ref)), curv=float(v @ hv), curv_full=float(v @ ref)))
    pd.DataFrame(rows).to_csv(HERE / "results/hvp_step_sensitivity.csv", index=False)
    json.dump(dict(eligible_frames=ELIG, held_out="parents 8-12 rattles (test), TS_xtb, scan_10; setting B adds displacements of frames 8,9,11,12 only",
                   base_split=json.load(open(ACE / "data/split_final.json")), assignment={i: str(s) for i, s in zip(ids, D["split"])}, pools=meta,
                   seeds=dict(A_rand=100, A_targ=101, B_rand=200, B_targ=201)), open(HERE / "DATA_SPLITS.json", "w"), indent=1)


if __name__ == "__main__":
    main()
