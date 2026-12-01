#!/usr/bin/env python3
"""Phase 0: independent numerical audit. Writes results/phase0_audit.json"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from ase.io import read

import hlib as L

HERE = Path(__file__).resolve().parent
(HERE / "results").mkdir(exist_ok=True)
TS = read(L.OLD / "geoms/TS_xtb.xyz")
out = {}

# 1. step-size convergence: MACE (autodiff reference), xTB forward/central
Hm, asym = L.mace_hess(TS)
t = {"autodiff_asymmetry": asym}


def fd(f, h, central=True):
    R = []
    f0 = None if central else f(TS)
    for i in range(48):
        p = TS.copy()
        p.positions.flat[i] += h
        if central:
            q = TS.copy()
            q.positions.flat[i] -= h
            R.append(-(f(p) - f(q)) / (2 * h))
        else:
            R.append(-(f(p) - f0) / h)
    R = np.array(R)
    return 0.5 * (R + R.T)


mf = lambda a: L.mace_ef(a)[1].ravel()
for h in (0.02, 0.01, 0.005, 0.002, 0.001, 1e-4):
    t[f"mace_central_{h}"] = float(abs(fd(mf, h) - Hm).max())
for h in (0.01, 0.001, 1e-4):
    t[f"mace_forward_{h}"] = float(abs(fd(mf, h, False) - Hm).max())
out["mace_fd_vs_autodiff_max"] = t

Hx = L.read_xtb_hess(L.OLD / "xtb/TS_xtb")
x = {}
ref = None
for h in (0.02, 0.01, 0.005, 0.0026458, 0.001):
    H, a = L.xtb_hessian(TS, h)
    x[f"central_{h}"] = dict(asym=a, vs_xtb_hess_max=float(abs(H - Hx).max()),
                             rms=float(np.sqrt(((H - Hx) ** 2).mean())), freq0=float(L.modes(TS, H)[1][0]))
for h in (0.0026458, 0.001):
    H, a = L.xtb_hessian(TS, h, scheme="forward")
    x[f"forward_{h}"] = dict(asym=a, vs_xtb_hess_max=float(abs(H - Hx).max()),
                             rms=float(np.sqrt(((H - Hx) ** 2).mean())), freq0=float(L.modes(TS, H)[1][0]))
out["xtb_own_fd_vs_xtb_hess"] = x

# 2. projected-gradient reproduction, independent code path (modes via 42-dim internal basis)
w, fr, Q = L.modes(TS, Hx)
v = L.cart(TS, Q[:, 0])
if (TS.positions[0] - TS.positions[5]) @ (v[:3] - v[15:18]) < 0:
    v = -v
e0, f0 = L.mace_ef(TS)
ss = np.array([-0.02, -0.01, 0.01, 0.02])
es = []
for s in ss:
    a = TS.copy()
    a.positions += s * v.reshape(16, 3)
    es.append(L.mace_ef(a)[0] - e0)
es = np.array(es)
a5 = (es[0] - 8 * es[1] + 8 * es[2] - es[3]) / (12 * 0.01)
b5 = (-es[0] + 16 * es[1] + 16 * es[2] - es[3]) / (12 * 0.01**2)
out["raw_MACE_at_xTB_TS"] = dict(g_dot_v_forces=float(-(f0.ravel() @ v)), dEds_5pt=float(a5),
                                 vHv=float(v @ Hm @ v), d2E_5pt=float(b5),
                                 fmax=float(np.linalg.norm(f0, axis=1).max()))

# 3. stationary vs nonstationary classification of every stored geometry x model
rows = []
old = L.load_old_models()
geo = {p.stem: read(p) for p in sorted((L.OLD / "geoms").glob("*.xyz"))}
xe = {}
for n, a in geo.items():
    f = L.xtb_ef(a)[1]
    xe[n] = f
    rows.append(dict(geom=n, model="xTB", fmax=float(np.linalg.norm(f, axis=1).max())))
    for k in ("raw_MACE", "Delta_B_barrier"):
        f = old[k].ef(a)[1]
        rows.append(dict(geom=n, model=k, fmax=float(np.linalg.norm(f, axis=1).max())))
pd.DataFrame(rows).pivot(index="geom", columns="model", values="fmax").to_csv(HERE / "results/phase0_stationarity.csv")

# 4. leakage audit of the first pilot
man = pd.read_csv(L.CORR / "phaseC/manifest.csv")
PC = {f: read(L.CORR / "phaseC/geoms" / f) for f in man.file if f.startswith("g_")}
role = dict(zip(man.file, man.role))
par = dict(zip(man.file, man.parent))
leak = {}
scan = {n: geo[n] for n in geo if n.startswith("scan")}
for t_ in ("TS_xtb", "TS_mace", "TS_delta"):
    leak[t_] = dict(nearest_scan=min((L.rmsd(geo[t_], a), n) for n, a in scan.items()),
                    nearest_train_rattle=min((L.rmsd(geo[t_], PC[f]), f) for f in PC if role[f] in ("baseline", "barrier_extra")))
tp = sorted({int(par[f]) for f in PC if role[f] == "test"})
leak["test_parents"] = tp
leak["test_parents_inside_pilot_near_set"] = [p for p in tp]      # near = ALL scan frames
far = json.load(open(L.OLD / "results/summary.json"))["hess_train_far"]
leak["test_parents_inside_pilot_far_set"] = [p for p in tp if f"scan_{p:02d}" in far]
leak["min_rmsd_test_rattle_to_its_unrattled_parent"] = float(min(L.rmsd(PC[f], scan[f"scan_{int(par[f]):02d}"]) for f in PC if role[f] == "test"))
leak["phaseC_manifest_parent_is_scan_index"] = True
out["leakage"] = leak

# 5. exact loss used in the first pilot (read from the code; numbers here)
iu = np.triu_indices(48)
n_near = 2 + 19
out["pilot_loss"] = dict(
    energy_rows=0, hessian_rows="upper triangle incl. diagonal, off-diagonals counted once (Frobenius would be x2)",
    hess_rows_near=n_near * len(iu[0]), force_rows_extra_near=n_near * 48,
    force_rows_phaseC=int(sum(3 * len(read(L.CORR / "phaseC/geoms" / f)) for f, r in zip(man.file, man.role) if r in ("baseline", "water", "barrier_extra"))),
    row_weights="force rows 1 (eV/A), Hessian rows w (eV/A^2); no per-row, per-type or per-config normalisation",
    ridge=1e-3, basis="48 unscaled pair functions; ridge acts equally on all columns; 24 of 48 (C-O, H-O, O-O) are identically zero for C/H systems")
json.dump(out, open(HERE / "results/phase0_audit.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
