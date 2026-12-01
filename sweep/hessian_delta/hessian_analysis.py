#!/usr/bin/env python3
"""Curvature of GFN2-xTB / MACE-OFF23 / MACE+PairwiseDelta on the Diels-Alder path,
plus a small force-vs-force+Hessian refit of the same pairwise delta.

Potential-energy Hessians only (no bias, no free energy). Reference = GFN2-xTB, NOT DFT.
Needs xtb outputs in xtb/ (see run_xtb.sh) and mace-torch.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ase.io import read
from ase.units import Bohr, Hartree

HERE = Path(__file__).resolve().parent
C = HERE.parent / "corrections"
sys.path.insert(0, str(C))
from pairwise_delta import PairwiseDelta  # noqa: E402

torch.set_num_threads(8)
KC, CM = 23.060548, 521.4709
FORM = [(0, 5), (3, 4)]
names = sorted(p.stem for p in (HERE / "geoms").glob("*.xyz"))
at = {n: read(HERE / "geoms" / f"{n}.xyz") for n in names}
form = {n: float(np.mean([a.get_distance(*p) for p in FORM])) for n, a in at.items()}


# ---------------------------------------------------------------- xTB reference
xE, xF, xH = {}, {}, {}
for n in names:
    d = HERE / "xtb" / n
    txt = (d / "hessian").read_text().split("$hessian")[1].split("$")[0]
    h = np.array(txt.split(), float).reshape(48, 48)
    xH[n] = 0.5 * (h + h.T) * Hartree / Bohr**2
    L = [s for s in (d / "in.engrad").read_text().split("\n")
         if s.strip() and not s.startswith("#")]
    xE[n] = float(L[1]) * Hartree
    xF[n] = -np.array([float(v) for v in L[2:50]]).reshape(16, 3) * Hartree / Bohr


def trproj(a, mw):
    m = a.get_masses() if mw else np.ones(len(a))
    s = np.sqrt(np.repeat(m, 3))
    x = a.positions - (a.positions * m[:, None]).sum(0) / m.sum()
    V = []
    for k in range(3):
        e = np.zeros(3)
        e[k] = 1
        V += [np.tile(e, len(a)) * s, np.cross(e, x).ravel() * s]
    q, _ = np.linalg.qr(np.array(V).T)
    return np.eye(3 * len(a)) - q @ q.T


def modes(a, H):
    s = np.repeat(a.get_masses(), 3) ** -0.5
    P = trproj(a, True)
    w, v = np.linalg.eigh(P @ (H * np.outer(s, s)) @ P)
    keep = sorted(np.argsort(abs(w))[6:])  # drop the 6 projected null vectors
    w, v = w[keep], v[:, keep]
    return np.sign(w) * np.sqrt(abs(w)) * CM, v


def cart(a, q):
    c = q * np.repeat(a.get_masses(), 3) ** -0.5
    return c / np.linalg.norm(c)


def fd(f, a, h=1e-3):
    out = []
    for i in range(48):
        p = a.copy()
        p.positions.flat[i] += h
        q = a.copy()
        q.positions.flat[i] -= h
        out.append((f(q) - f(p)) / (2 * h))
    return np.array(out)


# ---------------------------------------------------------------- MACE
from mace.calculators import mace_off  # noqa: E402
calc = mace_off(model="small", device="cpu", default_dtype="float64")
mE, mF, mH = {}, {}, {}
for n, a in at.items():
    a.calc = calc
    mE[n], mF[n] = a.get_potential_energy(), a.get_forces()
    h = calc.get_hessian(a).reshape(48, 48)
    mH[n] = 0.5 * (h + h.T)


def mace_f(a):
    a.calc = calc
    return a.get_forces().ravel()


fdcheck = float(abs(fd(mace_f, at["TS_xtb"]) - mH["TS_xtb"]).max())

# ---------------------------------------------------------------- delta features
base = PairwiseDelta()
feat = {n: base._features(a) for n, a in at.items()}
FH = {}
for n, a in at.items():
    h = fd(lambda b: base._features(b)[1].reshape(48, -1), a, 1e-4)
    FH[n] = 0.5 * (h + h.transpose(1, 0, 2))
stored = {k: PairwiseDelta.from_dict(v).coeffs
          for k, v in json.load(open(C / "phaseC/fitted_deltas.json")).items()}

man = pd.read_csv(C / "phaseC/manifest.csv")
role = man.role.values
PC = [read(C / "phaseC/geoms" / f) for f in man.file]
Fm = list(np.load(C / "phaseC/mace.npz", allow_pickle=True)["forces"])
Fx = list(np.load(C / "phaseC/xtb.npz", allow_pickle=True)["forces"])
Fm = [np.asarray(f, float).ravel() for f in Fm]
Fx = [np.asarray(f, float).ravel() for f in Fx]
idx = np.where(np.isin(role, ["baseline", "water", "barrier_extra"]))[0]
tst = np.where(role == "test")[0]
pf = {i: base._features(PC[i])[1].reshape(-1, base.n_basis) for i in [*idx, *tst]}
A0 = np.vstack([pf[i] for i in idx])
b0 = np.concatenate([Fx[i] - Fm[i] for i in idx])


def solve(A, b):
    return np.linalg.solve(A.T @ A + 1e-3 * np.eye(A.shape[1]), A.T @ b)


refit_err = float(abs(solve(A0, b0) - stored["B_barrier"]).max())

iu = np.triu_indices(48)


def hrows(ns):
    return (np.vstack([FH[n][iu] for n in ns]),
            np.concatenate([(xH[n] - mH[n])[iu] for n in ns]))


def frows(ns):
    return (np.vstack([feat[n][1].reshape(48, -1) for n in ns]),
            np.concatenate([(xF[n] - mF[n]).ravel() for n in ns]))


scan = [n for n in names if n.startswith("scan")]
TS = ["TS_xtb", "TS_delta", "TS_mace"]          # never in any Hessian training set
far = ["R", "P"] + [n for n in scan if form[n] > 2.6 or form[n] < 1.85]
near = ["R", "P"] + scan
models = {"raw_MACE": None, **{f"Delta_{k}": c for k, c in stored.items()}}
for tag, ns in [("far", far), ("near", near)]:
    Af, bf = frows(ns)
    Ah, bh = hrows(ns)
    models[f"B+F({tag})"] = solve(np.vstack([A0, Af]), np.r_[b0, bf])   # force control
    for w in [0.01, 0.03, 0.1, 0.3, 1.0]:
        models[f"B+F+{w}H({tag})"] = solve(np.vstack([A0, Af, w * Ah]), np.r_[b0, bf, w * bh])
Ah, bh = hrows(["TS_xtb"])
models["oracle_H(TS_xtb)"] = solve(Ah, bh)      # IN-SAMPLE representability bound only


def E(n, c): return mE[n] + (0 if c is None else feat[n][0] @ c)
def F(n, c): return mF[n] + (0 if c is None else feat[n][1] @ c)
def H(n, c): return mH[n] + (0 if c is None else FH[n] @ c)


rows = []


def rec(n, label, HH, FF):
    a = at[n]
    f, v = modes(a, HH)
    fx, vx = modes(a, xH[n])
    P, cx = trproj(a, False), cart(a, vx[:, 0])
    dH = P @ (HH - xH[n]) @ P
    rows.append(dict(
        geom=n, forming=form[n], model=label, lowest_cm=f[0], second_cm=f[1],
        n_imag20=int((f < -20).sum()), neg_eig=float(np.linalg.eigvalsh(P @ HH @ P)[0]),
        curv_xtb_mode=float(cx @ HH @ cx), overlap=float(abs(v[:, 0] @ vx[:, 0])),
        hess_rmse=float(np.sqrt(np.mean(dH**2))),
        hess_relerr=float(np.linalg.norm(dH) / np.linalg.norm(P @ xH[n] @ P)),
        freq_mae=float(abs(f - fx).mean()),
        force_rmse=float(np.sqrt(np.mean((FF - xF[n]) ** 2))),
        fmax=float(np.linalg.norm(FF, axis=1).max())))


for n in names:
    rec(n, "xTB", xH[n], xF[n])
    for k, c in models.items():
        rec(n, k, H(n, c), F(n, c))
df = pd.DataFrame(rows)
df.to_csv(HERE / "results/curvature_all.csv", index=False)

ftest = {k: float(np.mean([np.sqrt(np.mean((Fm[i] + (0 if c is None else pf[i] @ c) - Fx[i]) ** 2))
                           for i in tst])) for k, c in models.items()}

# ------------------------- profile on FIXED xTB-relaxed scan geometries
sc = sorted(scan, key=lambda n: -form[n])
d = np.array([form[n] for n in sc])
prof = pd.DataFrame({"frame": sc, "d": d, "xTB": [(xE[n] - xE["R"]) * KC for n in sc]})
for k, c in models.items():
    prof[k] = [(E(n, c) - E("R", c)) * KC for n in sc]
prof.to_csv(HERE / "results/profile.csv", index=False)
j = int(np.argmin(abs(d - form["TS_xtb"])))
c1 = {}
for k in prof.columns[2:]:
    y = prof[k].values
    w = slice(j - 2, j + 3)
    c1[k] = dict(d2E_3pt=float(2 * np.polyfit(d[j-1:j+2], y[j-1:j+2], 2)[0]),
                 d2E_quad5=float(2 * np.polyfit(d[w], y[w], 2)[0]),
                 max_E=float(y.max()), d_at_max=float(d[y.argmax()]), frame=sc[j], d=float(d[j]))
sp = {k: dict(E_TSxtb=float((E("TS_xtb", c) - E("R", c)) * KC),
              E_rxn=float((E("P", c) - E("R", c)) * KC)) for k, c in models.items()}
sp["xTB"] = dict(E_TSxtb=(xE["TS_xtb"] - xE["R"]) * KC, E_rxn=(xE["P"] - xE["R"]) * KC)


def krmsd(a, b):
    x, y = a.positions - a.positions.mean(0), b.positions - b.positions.mean(0)
    u, s, vt = np.linalg.svd(x.T @ y)
    D = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    return float(np.sqrt(((x @ u @ D @ vt - y) ** 2).sum(1).mean()))


near_tr = {t: min((krmsd(PC[i], at[t]), man.file[i]) for i in idx if len(PC[i]) == 16) for t in TS}
json.dump(dict(fd_vs_autodiff_max_eVA2=fdcheck, phaseC_refit_max_diff=refit_err,
               heldout_force_rmse=ftest, curvature_1d=c1, single_points=sp,
               nearest_force_train_rmsd=near_tr, hess_train_far=far, hess_train_near=near,
               coeffs={k: (None if c is None else c.tolist()) for k, c in models.items()}),
          open(HERE / "results/summary.json", "w"), indent=1)
pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 40)
print("fd check", fdcheck, "refit", refit_err, "nearest train", near_tr)
print("far", far)
for n in ["R", "P"] + TS:
    print("\n##", n, round(form[n], 3))
    print(df[df.geom == n].drop(columns=["geom", "forming"]).round(3).to_string(index=False))
print(pd.Series(ftest).round(4).to_string())
print(pd.DataFrame(c1).T.to_string())
print(pd.DataFrame(sp).T.round(2).to_string())
