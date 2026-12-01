#!/usr/bin/env python3
"""Independent CI-NEB between the two minima reached downhill from a model's own concerted saddle (same frame and mapping).
The direct R->P bands in topo.py start from a separately relaxed, differently oriented complex and did not converge for xTB and MACE."""
import json, sys, numpy as np
from pathlib import Path
from ase.io import read
from ase.mep import NEB
from ase.optimize import FIRE
import topo as T
from topo import L
H = Path(__file__).resolve().parent
for name in sys.argv[1:]:
    M = T.get_model(name); d = json.load(open(H / f"results/topo/{T.safe(name)}.json"))
    s = d["saddles"][d["concerted_saddles"][0]]; e = [q for q in d["edges"] if q["saddle"] == s["k"]][0]["displace"]
    ends = [read(H / f"results/topo/{T.safe(name)}_M{i}.xyz") for i in e]
    ends.sort(key=lambda a: -np.mean(L.forming(a)))
    S = read(H / f"results/topo/{T.safe(name)}_S{s['k']}.xyz")
    # seed the band through a path that does NOT contain the saddle: IDPP between the two minima
    R, _, cx, cy = L.kabsch(ends[1].positions, ends[0].positions); ends[1].positions = (ends[1].positions - cx) @ R + cy
    im = [ends[0]] + [ends[0].copy() for _ in range(9)] + [ends[1]]
    n = NEB(im, k=0.3, method="improvedtangent", allow_shared_calculator=True); n.interpolate("idpp", apply_constraint=False)
    c = T.Counting(M, M.ef(ends[0])[0])
    for a in im: a.calc = c
    o = FIRE(n, logfile=None); o.run(fmax=0.2, steps=150); n.climb = True; ok = o.run(fmax=0.05, steps=300)
    E = np.array([a.get_potential_energy() for a in im]); k = int(E.argmax())
    res = dict(model=name, converged=bool(ok), fmax=float(np.sqrt((n.get_forces() ** 2).sum(1).max())), E_kcal=((E - E[0]) * L.KC).tolist(), forming=[L.forming(a) for a in im], top=k,
               rmsd_top_to_saddle=L.sym_min_rmsd(im[k], S), dE_saddle=(s["energy"] - E[0]) * L.KC, interior_minima=[i for i in range(1, 10) if E[i] < E[i-1] and E[i] < E[i+1]], calls=c.n)
    json.dump(res, open(H / f"results/neb_concerted_{T.safe(name)}.json", "w"), indent=1); print(name, {k: (np.round(v, 2).tolist() if isinstance(v, list) and k == "E_kcal" else v) for k, v in res.items() if k != "forming"}, flush=True)
