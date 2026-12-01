#!/usr/bin/env python3
"""Setting C (active learning): p6_active.py PARENT_MODEL NEW_NAME [N]
Queries = structures around PARENT_MODEL's own certified saddles and extra minima (from results/topo), labelled with xTB.
The parent's earlier active data are carried along. Selection rule identical to p4_fit (grouped CV over base parents, 1-SE).
Queries may lie near the xTB TS; the distance is recorded. This is NOT out-of-region generalisation."""
import json
import os
import sys
from pathlib import Path

import numpy as np
from ase.io import read

import p4_fit as P
from p4_fit import ACE, BASE, HERE, L, LAM, at, dE, dF, parent

par, new = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 192
basis = "ace3" if "ace3" in par else "pair"
safe = lambda n: n.replace("(", "_").replace(")", "").replace("+", "_")
T = json.load(open(HERE / f"results/topo/{safe(par)}.json"))
src = []
for s in T["saddles"]:
    src.append((f"S{s['k']}", read(HERE / f"results/topo/{safe(par)}_S{s['k']}.xyz")))
for m in T["minima"]:
    if m["cls"].startswith("intermediate"):
        src.append((f"M{m['k']}", read(HERE / f"results/topo/{safe(par)}_M{m['k']}.xyz")))
if not src:
    sys.exit("no query structures")
rng = np.random.default_rng(int.from_bytes(new.encode()[-4:], "little") % 2**32)
X, tag = [], []
for n in range(N):
    nm, a = src[n % len(src)]
    d = rng.normal(size=(16, 3))
    d *= rng.choice([0.0 if n < len(src) else 0.05, 0.05, 0.10]) / np.sqrt((d**2).sum(1).mean())
    X.append(a.positions + d)
    tag.append(nm)
X = np.array(X)
ex = L.xtb_ef_many([at(x) for x in X], workers=6)
mm = [L.mace_ef(at(x)) for x in X]
new_d = dict(X=X, xE=np.array([e for e, _ in ex]), xF=np.array([f.ravel() for _, f in ex]), mE=np.array([e for e, _ in mm]), mF=np.array([f.ravel() for _, f in mm]), tag=np.array(tag))
tsx = read(ACE / "results/p1f/xTB_S0.xyz")
new_d["rTS"] = np.array([L.sym_min_rmsd(at(x), tsx) for x in X])
f = HERE / f"data/active_{new}.npz"
np.savez_compressed(f, **new_d)
chain = []
meta_p = HERE / "models" / f"{par}.json"
m0 = json.load(open(meta_p)) if meta_p.exists() else {}
chain = m0.get("chain", []) + [new]
E, F, H, G = P.base_features(basis)
nb = E.shape[1]
fit = P.Fit(G, nb)
for p in sorted(set(parent[BASE])):
    idx = [q for q in BASE if parent[q] == p]
    fit.add("E", p, E[idx], dE[idx])
    fit.add("F", p, F[idx].reshape(-1, nb), dF[idx].ravel())
for g, c in enumerate(chain):
    with np.load(HERE / f"data/active_{c}.npz") as z:
        Z_ = {k: z[k] for k in z.files}
    Ea, Fa = P.feat_pool(basis, f"active_{c}", Z_["X"])
    fit.add("E", 100 + g, Ea, Z_["xE"] - Z_["mE"])
    fit.add("F", 100 + g, Fa.reshape(-1, nb), (Z_["xF"] - Z_["mF"]).ravel())
fit.finish()
folds = P.make_folds(set(parent[BASE]))
m, se = fit.cv(E, F, folds, 0.0, LAM)
j, i = P.one_se(m, se, LAM)
c, b0 = fit.coef(fit.svd(set(), 0.0), lam=LAM[j])
met = P.evaluate(E, F, H, c, b0)
P.save(new, basis, c, b0, dict(setting="C", arm="active", budget=N * len(chain), lam=float(LAM[j]), chain=chain, parent_model=par))
out = dict(name=new, parent=par, basis=basis, sources=[s for s, _ in src], n=N, min_rTS=float(new_d["rTS"].min()), lam=float(LAM[j]), cv=float(m[i]), cv_se=float(se[i]), **met)
json.dump(out, open(HERE / f"results/active_{new}.json", "w"), indent=1)
print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}))
