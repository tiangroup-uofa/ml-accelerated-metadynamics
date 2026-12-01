#!/usr/bin/env python3
"""Phase 6.1 coverage diagnosis and Phase 7.3 stability analysis. No fitting, no TS-based selection.
-> results/coverage.json, results/stability.csv, figures/coverage.png"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ase.io import read

import p4_fit as P
from p4_fit import ACE, BASE, D, HERE, L, NB, at, ids

tsx = read(ACE / "results/p1f/xTB_S0.xyz")
IS = read(HERE / "results/topo/Delta_B_barrier_M1.xyz")          # symmetric spurious minimum
IA = read(HERE / "results/topo/Delta_B_barrier_M0.xyz")          # one-bond spurious minimum
P_, keys = P.pool_geoms()
man = pd.read_csv(ACE.parent / "corrections/phaseC/manifest.csv")
role = dict(zip(man.file, man.role))
sets = {"Delta-B training (Phase C, DA part)": [q for q, i in enumerate(ids) if role.get(str(i)) in ("baseline", "barrier_extra")],
        "setting A base (77 + 43)": list(BASE)}
geo = {k: np.array([D["X"][q] for q in v]) for k, v in sets.items()}
geo["A + rand pool"] = P_["A_rand_X"][P_["A_rand_keep"]]
geo["A + targ pool"] = P_["A_targ_X"][P_["A_targ_keep"]]
geo["B + rand pool"] = P_["B_rand_X"]
geo["B + targ pool"] = P_["B_targ_X"]
out = {}
fig, axs = plt.subplots(2, 3, figsize=(12, 7.2), sharex=True, sharey=True, layout="constrained")
for ax, (k, X) in zip(axs.ravel(), geo.items()):
    f = np.array([sorted(L.forming(at(x))) for x in X])
    m, a = f.mean(1), f[:, 1] - f[:, 0]
    o = dict(n=len(X), reactant_basin=int((m > 2.75).sum()), barrier_region_2p1_2p6=int(((m > 2.1) & (m < 2.6)).sum()), product_basin=int((m < 1.75).sum()), asym_gt_0p3=int((a > 0.3).sum()), asym_gt_0p6=int((a > 0.6).sum()),
             nearest_rmsd=dict(xTB_TS=float(min(L.sym_min_rmsd(at(x), tsx) for x in X)), spurious_sym_min=float(min(L.sym_min_rmsd(at(x), IS) for x in X)), spurious_asym_min=float(min(L.sym_min_rmsd(at(x), IA) for x in X))))
    out[k] = o
    ax.plot(f[:, 0], f[:, 1], "o", ms=3, alpha=.45, color="#257de0", mew=0)
    ax.plot(*sorted(L.forming(tsx)), "*", ms=13, color="#191919", label="xTB TS")
    ax.plot(*sorted(L.forming(IS)), "D", ms=7, color="#dc3c3d", label="Delta-B symmetric minimum")
    ax.plot(*sorted(L.forming(IA)), "s", ms=7, color="#f2a600", label="Delta-B one-bond minimum")
    ax.set_title(f"{k}\nn={len(X)}, asymmetry > 0.6 Å: {o['asym_gt_0p6']}", fontsize=9)
    ax.set(xlabel="shorter forming C–C (Å)", ylabel="longer forming C–C (Å)")
axs[0, 0].legend(fontsize=7, frameon=False)
(HERE / "figures").mkdir(exist_ok=True)
fig.savefig(HERE / "figures/coverage.png", dpi=160)
json.dump(out, open(HERE / "results/coverage.json", "w"), indent=1)
print(json.dumps(out, indent=1))

# ---- stability of corrections on and off the data (correction energy and force only; MACE not needed)
E, F, H, G = P.base_features("ace3")
Ep, Fp, Hp, Gp = P.base_features("pair")
rng = np.random.default_rng(3)
base = [ids.index(f"scan_{k:02d}") for k in range(19)]
pert = {}
for amp in (0.0, 0.1, 0.2, 0.3):
    X = np.array([D["X"][q] + (lambda d: d * amp / max(np.sqrt((d**2).sum(1).mean()), 1e-9))(rng.normal(size=(16, 3))) for q in base for _ in range(1 if amp == 0 else 8)])
    pert[amp] = X
rows = []
names = ["SA_pair_none_0", "SA_ace3_none_0", "SA_ace3_rand_960", "SB_ace3_rand_960", "SB_ace3_full_960", "REG_01", "REG_02", "REG_05", "REG_10", "REG_16"] + ["OLD_ace_3body_EF", "OLD_ace_3body_EFH"]
feats = {}
for amp, X in pert.items():
    feats[("ace3", amp)] = P.feat_pool("ace3", f"stab_{amp}", X)
    feats[("pair", amp)] = P.feat_pool("pair", f"stab_{amp}", X)
for n in names:
    p = ACE / "models" / f"{n[4:]}.json" if n.startswith("OLD_") else HERE / "models" / f"{n}.json"
    if not p.exists():
        continue
    d = json.load(open(p))
    b = "pair" if d["type"] == "pair" else "ace3"
    c = np.array(d["coeffs"])
    c = c[P.KEEP] if b == "pair" else c
    for amp in pert:
        e, f = feats[(b, amp)]
        de = e @ c
        df = np.einsum("nik,k->ni", f, c)
        rows.append(dict(model=n, amp=amp, dE_std_eV=float(de.std()), dE_range_eV=float(de.max() - de.min()), dF_rms=float(np.sqrt((df**2).mean())), dF_max=float(abs(df).max()), coef_norm=float(np.linalg.norm(c)), coef_max=float(abs(c).max())))
st = pd.DataFrame(rows)
st.to_csv(HERE / "results/stability.csv", index=False)
print(st.pivot(index="model", columns="amp", values="dF_max").round(2).to_string())
