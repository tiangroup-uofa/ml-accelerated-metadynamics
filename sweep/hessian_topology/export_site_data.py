#!/usr/bin/env python3
"""Collect every number shown on the site's "Hessian & ACE" page into results/site_data.json (+ CSV tables).
Reads stored results only; the fixed-scan ACE profile also reads data/feat_ace_3body.npz if present, otherwise the
previously exported values are kept."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from ase import Atoms
from ase.io import read

HERE = Path(__file__).resolve().parent
ACE, OLD = HERE.parent / "hessian_ace", HERE.parent / "hessian_delta"
sys.path.insert(0, str(ACE))
import hlib as L  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

R = ACE / "results"
OUT = HERE / "results"
prev = json.load(open(OUT / "site_data.json")) if (OUT / "site_data.json").exists() else {}
S = {}
safe = lambda n: n.replace("(", "_").replace(")", "").replace("+", "_")
r3 = lambda x, n=3: [round(float(v), n) for v in x]
IU = np.triu_indices(48)


def full(h):
    H = np.zeros((48, 48))
    H[IU] = h
    return H + H.T - np.diag(np.diag(H))


# ------------------------------------------------ 1 fixed-geometry scan profile
D = np.load(ACE / "data/dataset.npz", allow_pickle=True)
ids = list(D["ids"])
scan = [ids.index(f"scan_{k:02d}") for k in range(19)]
at = [Atoms(numbers=D["Z"], positions=x) for x in D["X"]]
dist = [float(np.mean(L.forming(at[i]))) for i in scan]
B = L.PairBasis()
old = json.load(open(OLD / "results/summary.json"))["coeffs"]
prof = {"GFN2-xTB": D["xE"][scan], "raw MACE": D["mE"][scan]}
pf = {i: B.eval(at[i], hess=True) for i in scan + [ids.index("TS_xtb")]}
for lab, k in (("Delta-B", "Delta_B_barrier"), ("B+F (near)", "B+F(near)"), ("B+F+0.1H (near)", "B+F+0.1H(near)"), ("B+F+1.0H (near)", "B+F+1.0H(near)")):
    prof[lab] = np.array([D["mE"][i] + pf[i][0] @ np.array(old[k]) for i in scan])
iTS = ids.index("TS_xtb")
Hmod = {"GFN2-xTB": D["xH"][iTS], "raw MACE": D["mH"][iTS]}
for lab, k in (("Delta-B", "Delta_B_barrier"), ("B+F (near)", "B+F(near)"), ("B+F+0.1H (near)", "B+F+0.1H(near)"), ("B+F+1.0H (near)", "B+F+1.0H(near)")):
    Hmod[lab] = D["mH"][iTS] + pf[iTS][2] @ np.array(old[k])
import os
fe = next((q for q in (ACE / "data/feat_ace_3body.npz", Path(os.environ.get("CACHE", "cache")) / "hessian_ace_data/feat_ace_3body.npz") if q.exists()), ACE / "data/feat_ace_3body.npz")
ACEM = (("ACE 3-body E+F", "ace_3body_EF"), ("ACE 3-body E+F+H", "ace_3body_EFH"), ("ACE 3-body E+F (regularised)", "ace_3body_EF_R"))
if fe.exists():
    with np.load(fe) as z:
        E, H = z["E"], z["H"]
    for lab, k in ACEM:
        c = np.array(json.load(open(ACE / f"models/{k}.json"))["coeffs"])
        prof[lab] = D["mE"][scan] + E[scan] @ c
        Hmod[lab] = D["mH"][iTS] + full(H[iTS] @ c)
    del E, H
    S["profile"] = dict(d=r3(dist), E={k: r3((v - v[0]) * L.KC, 2) for k, v in prof.items()},
                        note="single points on fixed xTB-relaxed concerted-scan frames, relative to the 3.30 Å frame")
else:
    S["profile"] = prev["profile"]

# ------------------------------------------------ 2 spectra + overlaps at the exact xTB TS
a = at[iTS]
wX, fX, QX = L.modes(a, Hmod["GFN2-xTB"])
cx = L.cart(a, QX[:, 0])
modes, heat = {}, {}
for lab, H in Hmod.items():
    w, f, Q = L.modes(a, H)
    Sm = abs(QX.T @ Q)
    r, m = linear_sum_assignment(-Sm)
    b = int(np.argmax(Sm[0]))
    modes[lab] = dict(freqs=r3(f, 1), n_imag=int((f < -20).sum()), curvature=round(float(cx @ H @ cx), 3), best_overlap=round(float(Sm[0, b]), 3), best_freq=round(float(f[b]), 1),
                      matched_freq=r3(f[m], 1), matched_overlap=r3(Sm[r, m], 3), freq_mae=round(float(abs(f[m] - fX).mean()), 1),
                      hess_rmse=round(float(np.sqrt(((H - Hmod["GFN2-xTB"]) ** 2).mean())), 3))
    heat[lab] = [[round(float(v), 2) for v in row] for row in Sm]
S["fixed_TS"] = dict(xtb_freqs=r3(fX, 1), models=modes, heat=heat, note="all Hessians at the stored xTB TS (not stationary for MACE or any correction)")

# ------------------------------------------------ 3 own saddles: modes in the xTB-TS frame
TSX = read(R / "p1f/xTB_S0.xyz")
wx, fx, qx = L.modes(TSX, np.load(R / "p1f/xTB_S0_hess.npz")["H"])
own = []
LAB = {"xTB": "GFN2-xTB", "raw_MACE": "raw MACE", "Delta_B_barrier": "Delta-B", "B+F(near)": "B+F (near)", "B+F+0.1H(near)": "B+F+0.1H (near)", "B+F+1.0H(near)": "B+F+1.0H (near)",
       "ace_3body_EF": "ACE 3-body E+F", "ace_3body_EFH": "ACE 3-body E+F+H", "ace_3body_EF_R": "ACE 3-body E+F (regularised)"}
geos, dirs = [], []
for n, lab in LAB.items():
    f = R / f"p1f/{safe(n)}.json"
    if not f.exists():
        continue
    d = json.load(open(f))
    for s in d["saddles"]:
        x = read(R / f"p1f/{safe(n)}_S{s['k']}.xyz")
        w, fr, Q = L.modes(x, np.load(R / f"p1f/{safe(n)}_S{s['k']}_hess.npz")["H"])
        best = None
        for mir in (False, True):
            b = L.mirror_image(x, TSX) if mir else x
            Rm, rr, cxx, cy = L.kabsch(b.positions, TSX.positions)
            if best is None or rr < best[0]:
                best = (rr, mir, b, Rm, cxx, cy)
        rr, mir, b, Rm, cxx, cy = best

        def tr(v):
            v = v.reshape(16, 3).copy()
            if mir:
                v[:, 0] *= -1
                v = v[L.cs_permutation(TSX)[0]]
            return (v @ Rm).ravel()
        geos.append(((b.positions - cxx) @ Rm + cy - TSX.positions).ravel())
        dirs.append((tr(L.cart(x, Q[:, 0])), tr(L.cart(x, Q[:, 1]))))
        q = tr(Q[:, 0])
        own.append(dict(model=lab, saddle=s["k"], forming=r3(s["forming"]), freqs=r3(fr, 1), rmsd=round(rr, 3), overlap=round(float(abs(q @ qx[:, 0])), 3), dE=round(s["dE_from_Rmin"], 2),
                        ends="–".join(sorted(s["ends_cls"])), n_starts=s["n_starts_reaching"]))
core = [i for i, o in enumerate(own) if not o["model"].startswith("ACE")]
G = np.array(geos)
U, sv, Vt = np.linalg.svd(G[core], full_matrices=False)
for i, o in enumerate(own):
    o["xy"] = r3(G[i] @ Vt[:2].T)
    o["disp_captured"] = round(float(((G[i] @ Vt[:2].T) ** 2).sum() / max((G[i] ** 2).sum(), 1e-12)), 3) if o["model"] != "GFN2-xTB" else 1.0
    o["neg_dir"], o["pos_dir"] = r3(dirs[i][0] @ Vt[:2].T), r3(dirs[i][1] @ Vt[:2].T)
    o["neg_captured"], o["pos_captured"] = round(float((np.array(o["neg_dir"]) ** 2).sum()), 3), round(float((np.array(o["pos_dir"]) ** 2).sum()), 3)
S["own_TS"] = dict(saddles=own, var_captured=r3(sv[:3] ** 2 / (sv**2).sum()), note="plane: SVD of pilot-model TS displacements from the xTB TS; ACE saddles are projected into it but do not define it")

# ------------------------------------------------ 4 expressivity, ablations, cost
o = pd.read_csv(R / "p3_oracle.csv")
o = o[o.name.str.endswith("H_only_TSonly")]
S["expressivity"] = [dict(basis=n.replace("_H_only_TSonly", ""), hess_rmse=round(float(v), 3), lowest=round(float(f), 1), overlap=round(float(ov), 3), n_imag=int(k))
                     for n, v, f, ov, k in zip(o.name, o.TS_H_rmse, o.TS_lowest, o.TS_imag_overlap, o.TS_n_imag20)]
abl = []
for b in ("pair", "ace_2body", "ace_3body", "ace_4body", "ace_3body_L", "ace_4body_L"):
    g = pd.read_csv(R / f"p3_grid_{b}.csv")
    g = g.loc[g.groupby("wH").score.idxmin()].sort_values("wH")
    for _, x in g.iterrows():
        abl.append(dict(basis=b, wH=float(x.wH), val_F=round(x.val_F_rmse, 3), val_H=round(x.val_H_rmse, 3), nbhd_F=round(x.nbhd_F_rmse, 3), nbhd_H=round(x.nbhd_H_rmse, 3), nbhd_E=round(x.nbhd_E_rmse, 3),
                        freq_mae=round(x.TS_matched_freq_mae, 1), overlap=round(x.TS_best_overlap, 3), n_imag=int(x.TS_n_imag20), curvature=round(x.TS_curv_xtb_mode, 2), lowest=round(x.TS_lowest, 1)))
S["ablation"] = abl
S["pilot_ablation"] = [dict(model=k, **{q: modes[k][q] for q in ("freq_mae", "hess_rmse", "best_overlap", "n_imag", "curvature")}) for k in modes if k.startswith(("Delta", "B+F"))]
S["cost"] = json.load(open(R / "cost.json"))

# ------------------------------------------------ 5 independent topology verification (when available)
topo = {}
SHOW = {"xTB": "GFN2-xTB", "raw_MACE": "raw MACE", "Delta_B_barrier": "Delta-B", "B+F(near)": "B+F (near)", "B+F+0.1H(near)": "B+F+0.1H (near)", "B+F+1.0H(near)": "B+F+1.0H (near)",
        "SA_ace3_none_0": "ACE 3-body, strict (no TS data)", "SA_ace3_rand_960": "ACE 3-body, strict + 960 random forces", "SB_ace3_rand_960": "ACE 3-body, TS-informed + 960 random forces",
        "SB_ace3_full_960": "ACE 3-body, TS-informed + full Hessians", "SB_ace3_hvp_960": "ACE 3-body, TS-informed + HVP", "SBx_rand960_anchor": "ACE 3-body, TS-informed + anchors (post-hoc)", "SC_ace3_al1": "ACE 3-body, active learning round 1", "ace_3body_EF_R": "earlier ACE 3-body E+F (regularised)"}
for f in sorted((OUT / "topo").glob("*.json")):
    d = json.load(open(f))
    if d["model"] not in SHOW:
        continue
    fails = {}
    for s in d["sella"]:
        fails[s["failure"] or "certified"] = fails.get(s["failure"] or "certified", 0) + 1
    topo[d["model"]] = dict(label=SHOW[d["model"]], quick=d.get("quick", False), sella=fails,
                            saddles=[dict(k=s["k"], forming=r3(s["forming"], 2), nu=round(s["freqs"][0]), dE=None if s["dE_R"] is None else round(s["dE_R"], 2), rmsd=round(s["rmsd_to_xtbTS"], 3), overlap=round(s["imag_overlap_xtb"], 3),
                                          n_sources=len(s["sources"])) for s in d["saddles"]],
                            minima=[dict(k=m["k"], cls=m["cls"], forming=r3(m["forming"], 2), dE=None if m["dE_R"] is None else round(m["dE_R"], 2), n_imag=m["n_imag"]) for m in d["minima"]],
                            edges=d["edges"], path=d["path_RP"], concerted=d["concerted_saddles"], reaction=d["reaction_energy"], spread=d["R_conformer_spread_kcal"],
                            neb=[dict(cls=n.get("cls"), converged=n.get("converged"), E=r3(n["E_kcal"], 2) if "E_kcal" in n else None, d=[round(float(np.mean(x)), 3) for x in n["forming"]] if "forming" in n else None,
                                      n_int_min=len(n.get("interior_minima", [])), fmax=n.get("neb_fmax"), error=n.get("error")) for n in d["neb"]])
(OUT / "tables").mkdir(exist_ok=True)
S["topology"] = {m: topo[m] for m in SHOW if m in topo}
ar = pd.read_csv(OUT / "arms.csv")
S["arms"] = [dict(basis=r.basis, setting=r.setting, arm=r.arm, budget=int(r.budget), nbF=round(r.nbhd_F_rmse, 3), nbH=round(r.nbhd_H_rmse, 2), curv=round(r.TS_curv, 2), freq=round(r.TS_freq_mae, 1), overlap=round(r.TS_best_overlap, 3), nimag=int(r.TS_n_imag), cv=round(r.cv, 3)) for r in ar.itertuples()]
S["stability"] = json.loads(pd.read_csv(OUT / "stability.csv").pivot(index="model", columns="amp", values="dF_max").round(1).reset_index().to_json(orient="records"))
S["reg"] = dict(n=24, lowest_min=round(float(pd.read_csv(OUT / "reg.csv").lowest_min.min()), 0), lowest_max=round(float(pd.read_csv(OUT / "reg.csv").lowest_max.max()), 0))
pd.read_csv(OUT / "topology_summary.csv").to_csv(OUT / "tables/topology_summary.csv", index=False)
ar.to_csv(OUT / "tables/arms.csv", index=False)
pd.read_csv(OUT / "stability.csv").to_csv(OUT / "tables/stability.csv", index=False)
pd.read_csv(OUT / "reg.csv").to_csv(OUT / "tables/regularisation.csv", index=False)
json.dump(S, open(OUT / "site_data.json", "w"), separators=(",", ":"))
T = OUT / "tables"
pd.DataFrame([{k: v for k, v in x.items() if k not in ("freqs", "neg_dir", "pos_dir", "xy")} | dict(nu_imag=x["freqs"][0]) for x in own]).to_csv(T / "saddles.csv", index=False)
pd.DataFrame(abl).to_csv(T / "ablation.csv", index=False)
pd.DataFrame({"forming_CC": S["profile"]["d"], **S["profile"]["E"]}).to_csv(T / "fixed_scan_profile.csv", index=False)
pd.DataFrame([dict(model=k, **{q: w for q, w in v.items() if not isinstance(w, list)}) for k, v in modes.items()]).to_csv(T / "modes_at_xtb_TS.csv", index=False)
pd.DataFrame(S["expressivity"]).to_csv(T / "expressivity_in_sample.csv", index=False)
print({k: (len(v) if hasattr(v, "__len__") else v) for k, v in S.items()}, (OUT / "site_data.json").stat().st_size)
print(pd.DataFrame(S["expressivity"]).to_string())
