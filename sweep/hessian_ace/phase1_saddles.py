#!/usr/bin/env python3
"""Phase 1A: independent multi-start saddle optimisation, certification, connectivity,
endpoints.   usage: phase1_saddles.py MODEL  -> results/p1/MODEL.json + xyz
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from ase.io import read, write

import hlib as L

HERE = Path(__file__).resolve().parent
OUT = HERE / "results/p1"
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
geo = {n: read(L.OLD / f"geoms/{n}.xyz") for n in
       ["TS_xtb", "TS_mace", "TS_delta", "scan_08", "scan_09", "scan_10", "scan_11", "scan_12", "R"]}
log = open(HERE / f"logs/p1_{safe}.log", "w")
tsx = geo["TS_xtb"]


def rc_vec(a):
    """mass-weighted unit vector of the symmetric forming-bond stretch (vibrational part)"""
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


def same(a, b):
    return L.sym_min_rmsd(a, b) < 0.02


fmax = 1e-3 if name == "xTB" else 1e-4
res = {"model": name, "fmax_criterion": fmax, "starts": {}}
cands = []
for s in ["TS_xtb", "TS_mace", "TS_delta", "scan_08", "scan_09", "scan_11", "scan_12"]:
    t0 = time.time()
    try:
        r = L.saddle(M, geo[s], fmax=fmax, steps=60, follow=rc_vec(geo[s]), log=log)
    except Exception as e:
        res["starts"][s] = dict(error=repr(e)[:200])
        continue
    b = r["atoms"]
    ni = int((r["freqs"] < -20).sum())
    f = L.forming(b)
    ov = float(abs(r["Q"][:, 0] @ rc_vec(b)))
    d = dict(converged=r["converged"], fmax=r["fmax"], steps=r["steps"], energy=r["energy"], n_imag20=ni,
             forming=f, freqs_low=[float(x) for x in r["freqs"][:4]], rc_overlap=ov,
             seconds=time.time() - t0, rmsd_to_xtbTS=L.rmsd(b, tsx))
    d["valid"] = bool(r["converged"] and ni == 1 and min(f) > 1.5 and max(f) < 3.0 and ov > 0.3)
    res["starts"][s] = d
    if d["valid"]:
        cands.append((r, s))
    log.write(f"== {s} {d}\n")
    log.flush()

uniq = []
for r, s in cands:
    if not any(same(r["atoms"], u[0]["atoms"]) for u in uniq):
        uniq.append((r, s))
uniq.sort(key=lambda x: x[0]["energy"])
res["unique_valid"] = [dict(start=s, energy=r["energy"], forming=L.forming(r["atoms"]), freq=float(r["freqs"][0]),
                            n_starts_reaching=sum(same(r["atoms"], c[0]["atoms"]) for c in cands)) for r, s in uniq]


def classify(a):
    f = L.forming(a)
    return "product" if max(f) < 1.75 else "reactant" if min(f) > 2.75 else "other"


primary, conn = None, []
for r, s in uniq:
    a0 = r["atoms"]
    c = L.cart(a0, r["Q"][:, 0])
    ends = {}
    for sg in (1, -1):
        b = a0.copy()
        b.positions += sg * 0.10 * c.reshape(16, 3)
        q = L.relax(M, b, fmax=1e-3, steps=800)
        ends[str(sg)] = dict(cls=classify(q["atoms"]), forming=L.forming(q["atoms"]), energy=q["energy"],
                             fmax=q["fmax"], converged=q["converged"], atoms=q["atoms"])
    ok = {ends["1"]["cls"], ends["-1"]["cls"]} == {"reactant", "product"} and all(e["converged"] for e in ends.values())
    conn.append(dict(start=s, connects=ok, **{k: {x: y for x, y in v.items() if x != "atoms"} for k, v in ends.items()}))
    log.write(f"conn {s} {conn[-1]}\n")
    log.flush()
    if primary is None and ok:
        primary = (r, s, ends)
res["connectivity"] = conn

if primary:
    r, s, ends = primary
    write(OUT / f"{safe}_TS.xyz", r["atoms"])
    for e in ends.values():
        e["freqs"] = [float(x) for x in L.modes(e["atoms"], M.hess(e["atoms"]))[1][:4]]
    P = [e for e in ends.values() if e["cls"] == "product"][0]
    R = [e for e in ends.values() if e["cls"] == "reactant"][0]
    write(OUT / f"{safe}_R.xyz", R["atoms"])
    write(OUT / f"{safe}_P.xyz", P["atoms"])
    Rx = geo["R"]
    D = Rx.get_all_distances()
    hs = [i for i, z in enumerate(Rx.get_chemical_symbols()) if z == "H"]
    eth = [4, 5] + [i for i in hs if min(D[i, 4], D[i, 5]) < 1.25]
    but = [i for i in range(16) if i not in eth]
    fe = {nm: L.relax(M, Rx[idx], fmax=2e-3, steps=400) for nm, idx in (("butadiene", but), ("ethylene", eth))}
    sep = fe["butadiene"]["energy"] + fe["ethylene"]["energy"]
    g = r["atoms"]
    res["primary"] = dict(
        start=s, energy=r["energy"], fmax=r["fmax"], forming=L.forming(g), freqs=[float(x) for x in r["freqs"]],
        rmsd_fixed=L.rmsd(g, tsx), rmsd_heavy_fixed=L.rmsd(g, tsx, True),
        rmsd_sym=L.sym_min_rmsd(g, tsx), rmsd_heavy_sym=L.sym_min_rmsd(g, tsx, True),
        angles={k: float(g.get_angle(*t)) for k, t in dict(C0C1C2=(0, 1, 2), C1C2C3=(1, 2, 3), C1C0C5=(1, 0, 5),
                                                          C2C3C4=(2, 3, 4), C0C5C4=(0, 5, 4), C5C4C3=(5, 4, 3)).items()},
        asymmetry=float(abs(np.diff(L.forming(g))[0])),
        barrier_from_complex=(r["energy"] - R["energy"]) * L.KC, barrier_from_fragments=(r["energy"] - sep) * L.KC,
        rxn_from_complex=(P["energy"] - R["energy"]) * L.KC, rxn_from_fragments=(P["energy"] - sep) * L.KC,
        R={k: R[k] for k in ("freqs", "forming", "energy", "fmax")},
        P={k: P[k] for k in ("freqs", "forming", "energy", "fmax")},
        fragments={k: dict(energy=v["energy"], fmax=v["fmax"], converged=v["converged"]) for k, v in fe.items()})
    np.savez(OUT / f"{safe}_hess.npz", H=r["H"])
else:
    res["primary"] = None

ef = {n: M.ef(geo[n]) for n in ["R", "TS_xtb"]}
res["fixed_geometry"] = dict(E_TSxtb_minus_R=(ef["TS_xtb"][0] - ef["R"][0]) * L.KC,
                             fmax_at_TS_xtb=float(np.linalg.norm(ef["TS_xtb"][1], axis=1).max()))
json.dump(res, open(OUT / f"{safe}.json", "w"), indent=1)
pr = res["primary"]
print(name)
for k, v in res["starts"].items():
    print("  ", k, v.get("valid"), v.get("converged"), v.get("steps"), np.round(v.get("forming", []), 3), np.round(v.get("freqs_low", []), 0), v.get("error", ""), round(v.get("seconds", 0)))
print("  conn", [(c["start"], c["connects"], c["1"]["cls"], c["-1"]["cls"], c["1"]["converged"], c["-1"]["converged"]) for c in conn])
if pr:
    print("  primary", {k: pr[k] for k in ("start", "forming", "rmsd_fixed", "rmsd_sym", "barrier_from_complex", "barrier_from_fragments", "rxn_from_complex")}, pr["freqs"][0], pr["R"], pr["P"])
