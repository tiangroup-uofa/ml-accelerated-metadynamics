#!/usr/bin/env python3
"""Phase 1A finalise one MODEL: regenerate every certified saddle, relax endpoints, build the
saddle/minimum topology.  -> results/p1f/MODEL.json, MODEL_S{k}.xyz, MODEL_{R,P}.xyz, MODEL_S{k}_hess.npz"""
import json
import sys
from pathlib import Path

import numpy as np
from ase.io import read, write

import hlib as L

HERE = Path(__file__).resolve().parent
P1, OUT = HERE / "results/p1", HERE / "results/p1f"
OUT.mkdir(parents=True, exist_ok=True)
name = sys.argv[1]
safe = name.replace("(", "_").replace(")", "").replace("+", "_")
L.mace_calc(4)
if name == "xTB":
    M = L.Model("xTB", kind="xtb")
elif (HERE / "models" / f"{safe}.json").exists():
    import acelib
    M = acelib.load(name)
else:
    M = L.load_old_models()[name]
J = json.load(open(P1 / f"{safe}.json"))
geo = {n: read(L.OLD / f"geoms/{n}.xyz") for n in ["TS_xtb", "TS_mace", "TS_delta", "scan_08", "scan_09", "scan_10", "scan_11", "scan_12", "R", "P"]}
tsx = read(P1 / "xTB_TS.xyz")


def rc_vec(a):
    p = a.positions
    v = np.zeros_like(p)
    for i, j in L.FORM:
        u = (p[i] - p[j]) / np.linalg.norm(p[i] - p[j])
        v[i] += u
        v[j] -= u
    q = v.ravel() * np.sqrt(np.repeat(a.get_masses(), 3))
    U = L.vib_basis(a)
    q = U @ (U.T @ q)
    return q / np.linalg.norm(q)


def cls(a):
    f = L.forming(a)
    return "product" if max(f) < 1.75 else "reactant" if min(f) > 2.75 else "intermediate"


fm = 1e-3 if name == "xTB" else 1e-4
out = dict(model=name, saddles=[], minima=[])
minima = []


def minimum_id(a, e, fmax_, conv):
    for k, m in enumerate(minima):
        if L.sym_min_rmsd(a, m["atoms"]) < 0.10 or (abs(e - m["e"]) * L.KC < 0.05 and np.allclose(sorted(L.forming(a)), sorted(L.forming(m["atoms"])), atol=.05)):
            return k
    minima.append(dict(atoms=a, e=e, fmax=fmax_, conv=conv))
    return len(minima) - 1


for k, u in enumerate(J["unique_valid"]):
    r = L.saddle(M, geo[u["start"]], fmax=fm, steps=80, follow=rc_vec(geo[u["start"]]))
    assert r["converged"]
    a = r["atoms"]
    write(OUT / f"{safe}_S{k}.xyz", a)
    np.savez(OUT / f"{safe}_S{k}_hess.npz", H=r["H"])
    c = L.cart(a, r["Q"][:, 0])
    ends = []
    for sg in (1, -1):
        b = a.copy()
        b.positions += sg * 0.10 * c.reshape(16, 3)
        q = L.relax(M, b, fmax=1e-3, steps=900)
        ends.append(minimum_id(q["atoms"], q["energy"], q["fmax"], q["converged"]))
    out["saddles"].append(dict(k=k, start=u["start"], n_starts_reaching=u["n_starts_reaching"], energy=r["energy"], fmax=r["fmax"],
        forming=L.forming(a), freqs=[float(x) for x in r["freqs"]], rmsd_fixed=L.rmsd(a, tsx), rmsd_heavy_fixed=L.rmsd(a, tsx, True),
        rmsd_sym=L.sym_min_rmsd(a, tsx), rmsd_heavy_sym=L.sym_min_rmsd(a, tsx, True), asymmetry=float(abs(np.diff(L.forming(a))[0])),
        ends=ends, angles={kk: float(a.get_angle(*t)) for kk, t in dict(C0C1C2=(0, 1, 2), C1C2C3=(1, 2, 3), C1C0C5=(1, 0, 5), C2C3C4=(2, 3, 4), C0C5C4=(0, 5, 4), C5C4C3=(5, 4, 3)).items()}))
# dedicated reactant complex and product minima (stored endpoints, broken-symmetry relaxed)
for tag in ("R", "P"):
    g = geo[tag].copy()
    g.positions += np.random.default_rng(1).normal(0, .03, g.positions.shape)      # leave the eclipsed-product saddle
    q = L.relax(M, g, fmax=1e-3, steps=1200)
    i = minimum_id(q["atoms"], q["energy"], q["fmax"], q["converged"])
    out[tag + "_min"] = i
    write(OUT / f"{safe}_{tag}.xyz", q["atoms"])
Rx = geo["R"]
D = Rx.get_all_distances()
hs = [i for i, z in enumerate(Rx.get_chemical_symbols()) if z == "H"]
eth = [4, 5] + [i for i in hs if min(D[i, 4], D[i, 5]) < 1.25]
but = [i for i in range(16) if i not in eth]
fe = {nm: L.relax(M, Rx[idx], fmax=1e-3, steps=600) for nm, idx in (("butadiene", but), ("ethylene", eth))}
sep = fe["butadiene"]["energy"] + fe["ethylene"]["energy"]
for k, m in enumerate(minima):
    f = L.modes(m["atoms"], M.hess(m["atoms"]))[1]
    out["minima"].append(dict(k=k, cls=cls(m["atoms"]), energy=m["e"], fmax=m["fmax"], converged=m["conv"], forming=L.forming(m["atoms"]),
                              freqs_low=[float(x) for x in f[:4]], n_imag20=int((f < -20).sum())))
    write(OUT / f"{safe}_min{k}.xyz", m["atoms"])
Er, Ep = out["minima"][out["R_min"]]["energy"], out["minima"][out["P_min"]]["energy"]
top = max(out["saddles"], key=lambda s: s["energy"]) if out["saddles"] else None
low = min(out["saddles"], key=lambda s: s["energy"]) if out["saddles"] else None
closest = min(out["saddles"], key=lambda s: s["rmsd_sym"]) if out["saddles"] else None
# energies relative to the relaxed reactant complex and separated fragments
for s in out["saddles"]:
    s["dE_from_Rmin"] = (s["energy"] - Er) * L.KC
    s["dE_from_frag"] = (s["energy"] - sep) * L.KC
    s["ends_cls"] = [out["minima"][e]["cls"] for e in s["ends"]]
out.update(E_R=Er, E_P=Ep, E_frag=sep, rxn_from_Rmin=(Ep - Er) * L.KC, rxn_from_frag=(Ep - sep) * L.KC,
           highest_saddle=top and top["k"], lowest_saddle=low and low["k"], closest_to_xTB=closest and closest["k"],
           overall_barrier_from_Rmin=top and (top["energy"] - Er) * L.KC, overall_barrier_from_frag=top and (top["energy"] - sep) * L.KC,
           single_step_R_to_P=[s["k"] for s in out["saddles"] if set(s["ends_cls"]) == {"reactant", "product"}],
           n_intermediates=sum(m["cls"] == "intermediate" and m["n_imag20"] == 0 for m in out["minima"]),
           fragments={k: dict(energy=v["energy"], fmax=v["fmax"], converged=v["converged"]) for k, v in fe.items()})
json.dump(out, open(OUT / f"{safe}.json", "w"), indent=1)
print(name, json.dumps({k: out[k] for k in ("rxn_from_Rmin", "overall_barrier_from_Rmin", "overall_barrier_from_frag", "single_step_R_to_P", "n_intermediates")}))
for s in out["saddles"]:
    print("  S", s["k"], np.round(s["forming"], 3), round(s["freqs"][0]), round(s["dE_from_Rmin"], 2), s["ends_cls"], "rmsd", round(s["rmsd_sym"], 3))
for m in out["minima"]:
    print("  min", m["k"], m["cls"], np.round(m["forming"], 2), np.round(m["freqs_low"][:2], 0), round((m["energy"] - Er) * L.KC, 2), "nimag", m["n_imag20"])
