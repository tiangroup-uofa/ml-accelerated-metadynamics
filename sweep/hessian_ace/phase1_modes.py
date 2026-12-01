#!/usr/bin/env python3
"""Phase 1B: eigenmode correspondence + Tian figures. Reads results/p1/*.json, *_TS.xyz.
Mode matching uses Hungarian assignment on |overlap|, never sorted-eigenvalue order."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ase.io import read
from scipy.optimize import linear_sum_assignment

import hlib as L

HERE = Path(__file__).resolve().parent
P1 = HERE / "results/p1f"
tsx = read(L.OLD / "geoms/TS_xtb.xyz")
ORDER = ["xTB", "raw_MACE", "Delta_A_baseline", "Delta_B_barrier", "Delta_C_generic", "B+F(near)", "B+F+0.01H(near)",
         "B+F+0.03H(near)", "B+F+0.1H(near)", "B+F+0.3H(near)", "B+F+1.0H(near)", "B+F(far)", "B+F+0.1H(far)",
         "B+F+0.3H(far)", "B+F+1.0H(far)"]
safe = lambda n: n.replace("(", "_").replace(")", "").replace("+", "_")
res = {n: json.load(open(P1 / f"{safe(n)}.json")) for n in ORDER if (P1 / f"{safe(n)}.json").exists()}
EXTRA = sorted(p.stem for p in (HERE / "models").glob("*.json")) if (HERE / "models").exists() else []
models = {"xTB": L.Model("xTB", kind="xtb"), **L.load_old_models()}
L.mace_calc(8)
ok = [n for n in ORDER if n in res and res[n]["saddles"]]
# xTB's OWN optimised TS is the reference geometry
TSX = read(P1 / "xTB_S0.xyz")
HXX = L.read_xtb_hess  # (kept for provenance; all xTB Hessians below are own central differences)


def to_frame(atoms, Q):
    """Align `atoms` (and its modes Q) onto TSX, choosing the symmetry-equivalent image."""
    best = None
    for mir in (False, True):
        a = L.mirror_image(atoms, TSX) if mir else atoms
        R, r, cx, cy = L.kabsch(a.positions, TSX.positions, a.get_masses())
        if best is None or r < best[0]:
            best = (r, mir, a, R)
    r, mir, a, R = best
    Qr = None
    if Q is not None:
        V = Q.reshape(16, 3, -1).copy()
        if mir:
            V[:, 0, :] = -V[:, 0, :]
            perm = L.cs_permutation(TSX)[0]
            V = V[perm]
        V = np.einsum("aik,ij->ajk", V, R)
        Qr = V.reshape(48, -1)
    b = a.copy()
    b.positions = (a.positions - a.get_center_of_mass()) @ R + TSX.get_center_of_mass()
    return b, Qr, float(r)


def groups(fr, gap=12.0):
    out, cur = [], [0]
    for i in range(1, len(fr)):
        if fr[i] - fr[i - 1] < gap:
            cur.append(i)
        else:
            out.append(cur)
            cur = [i]
    out.append(cur)
    return [g for g in out if len(g) > 1]


def compare(wr, fr, Qr, wm, fm, Qm):
    """reference r vs model m, both in the same Cartesian frame (48,42)."""
    S = abs(Qr.T @ Qm)
    r, c = linear_sum_assignment(-S)
    m = np.empty(42, int)
    m[r] = c
    ov = S[np.arange(42), m]
    dfreq = fm[m] - fr
    ang = np.degrees(np.arccos(np.clip(ov, 0, 1)))
    pa = []
    for g in groups(fr):
        M = np.linalg.qr(Qr[:, g])[0].T @ np.linalg.qr(Qm[:, m[g]])[0]
        pa.append(dict(ref_modes=g, cm=[float(fr[g[0]]), float(fr[g[-1]])],
                       principal_angles_deg=[float(x) for x in np.degrees(np.arccos(np.clip(np.linalg.svd(M)[1], 0, 1)))]))
    k = int(np.argmax(S[0]))
    return dict(S=S, match=m, imag_overlap=float(S[0, 0]), matched_freq_mae=float(abs(dfreq).mean()),
                matched_freq_mae_no_imag=float(abs(dfreq[1:]).mean()), eig_mae=float(abs(wm[m] - wr).mean()),
                mean_angle=float(ang.mean()), median_angle=float(np.median(ang)), frac_overlap_gt0p9=float((ov > .9).mean()),
                imag_best_mode=k, imag_best_overlap=float(S[0, k]), imag_best_freq=float(fm[k]), imag_best_eig=float(wm[k]),
                n_neg_model=int((fm < -20).sum()), sorted_freq_mae=float(abs(fm - fr).mean()), principal=pa)


def xtbH(a):
    return L.xtb_hessian(a)[0]


# reference (xTB at its own optimised TS)
HX = xtbH(TSX)
wX, fX, QX = L.modes(TSX, HX)
rows, heat = [], {}
cache = {}
for n in ok:
    M = models[n]
    for sd in res[n]["saddles"]:
        k = sd["k"]
        tag = f"{n}#S{k}"
        xm = read(P1 / f"{safe(n)}_S{k}.xyz")
        xm_f, _, rm = to_frame(xm, None)
        G = {"xTB_TS": TSX, "own_TS": xm}
        if n not in cache:
            for q in ("scan_09", "scan_11"):
                G[q] = read(L.OLD / f"geoms/{q}.xyz")
        for g, at in G.items():
            if n == "xTB" and g == "xTB_TS":
                Hm = HX
            else:
                Hm = M.hess(at)
            Hx = HX if g == "xTB_TS" else xtbH(at)
            wm, fm, Qm = L.modes(at, Hm)
            wr, fr, Qr = L.modes(at, Hx)
            if g != "xTB_TS" and g != "own_TS" and n == "xTB":
                continue
            cmp_same = compare(wr, fr, Qr, wm, fm, Qm)
            rows.append(dict(model=tag, geometry=g, rmsd_own_to_xtbTS=rm, freq_lowest=float(fm[0]), n_imag20=int((fm < -20).sum()),
                             ref_lowest=float(fr[0]), hess_rmse=float(np.sqrt(((Hm - Hx) ** 2).mean())),
                             **{q: v for q, v in cmp_same.items() if q not in ("S", "match", "principal")}))
            if g == "xTB_TS":
                heat[(tag, g)] = cmp_same["S"]
                json.dump(cmp_same["principal"], open(HERE / f"results/principal_{safe(n)}_xTB_TS.json", "w"), indent=1)
            if g == "own_TS":
                xmf, Qmf, _ = to_frame(xm, Qm)
                Qmf = Qmf / np.linalg.norm(Qmf, axis=0)
                c2 = compare(wX, fX, QX, wm, fm, Qmf)
                rows.append(dict(model=tag, geometry="own_TS_vs_xTB_TS", rmsd_own_to_xtbTS=rm, freq_lowest=float(fm[0]), n_imag20=int((fm < -20).sum()),
                                 ref_lowest=float(fX[0]), **{q: v for q, v in c2.items() if q not in ("S", "match", "principal")}))
                heat[(tag, "own_vs_xtb")] = c2["S"]
                cache[tag] = dict(nu_m_at_xm=float(fm[0]), nu_x_at_xm=float(fr[0]), rmsd=rm)
    Hm_x = M.hess(TSX) if n != "xTB" else HX
    for sd in res[n]["saddles"]:
        tag = f"{n}#S{sd['k']}"
        cache[tag].update(nu_m_at_xx=float(L.modes(TSX, Hm_x)[1][0]), nu_x_at_xx=float(fX[0]))
        cache[tag]["spectra"] = dict(xtb=[float(x) for x in fX], model_at_xtbTS=[float(x) for x in L.modes(TSX, Hm_x)[1]],
                                     model_own=[float(x) for x in L.modes(read(P1 / f"{safe(n)}_S{sd['k']}.xyz"), M.hess(read(P1 / f"{safe(n)}_S{sd['k']}.xyz")))[1]])
    print(n, "done", flush=True)
df = pd.DataFrame(rows)
df.to_csv(HERE / "results/phase1_modes.csv", index=False)
json.dump(cache, open(HERE / "results/phase1_decomposition.json", "w"), indent=1)

# ------------------------------------------------ TS table
tab = []
for n in ORDER:
    if n not in res:
        continue
    d = res[n]
    for s in d["saddles"]:
        tab.append(dict(model=n, S=s["k"], CC1=s["forming"][0], CC2=s["forming"][1], nu_imag=s["freqs"][0], n_starts=s["n_starts_reaching"],
                        fmax=s["fmax"], rmsd_fixed=s["rmsd_fixed"], rmsd_heavy_fixed=s["rmsd_heavy_fixed"], rmsd_sym=s["rmsd_sym"],
                        rmsd_heavy_sym=s["rmsd_heavy_sym"], asymmetry=s["asymmetry"], dE_from_Rmin=s["dE_from_Rmin"], dE_from_frag=s["dE_from_frag"],
                        ends="-".join(sorted(s["ends_cls"])), **{"C1C0C5": s["angles"]["C1C0C5"], "C2C3C4": s["angles"]["C2C3C4"]},
                        single_step=bool(d["single_step_R_to_P"] and s["k"] in d["single_step_R_to_P"]), n_intermediates=d["n_intermediates"],
                        rxn_Rmin=d["rxn_from_Rmin"], rxn_frag=d["rxn_from_frag"]))
tab = pd.DataFrame(tab)
tab.to_csv(HERE / "results/phase1_ts_table.csv", index=False)
pd.set_option("display.width", 280, "display.max_columns", 40, "display.max_rows", 300)
print(tab.round(3).to_string())
df2 = pd.read_csv(HERE / "results/phase1_modes.csv") if (HERE / "results/phase1_modes.csv").exists() else df
df.to_csv(HERE / "results/phase1_modes.csv", index=False)
print(df[df.geometry.isin(["xTB_TS", "own_TS_vs_xTB_TS"])].round(3).to_string())

# ------------------------------------------------ figures
lab = {"raw_MACE#S0": "raw MACE", "Delta_B_barrier#S0": "Delta-B saddle 1", "Delta_B_barrier#S1": "Delta-B saddle 2", "B+F+0.1H(near)#S0": "B+F+0.1H saddle 1", "B+F+0.1H(near)#S1": "B+F+0.1H saddle 2"}
show = [n for n in lab if n in cache]
fig, ax = plt.subplots(2, len(show), figsize=(4.2 * len(show), 8.2))
for i, n in enumerate(show):
    for j, g in enumerate(("xTB_TS", "own_vs_xtb")):
        im = ax[j, i].imshow(heat[(n, g)], cmap="viridis", vmin=0, vmax=1, origin="lower", aspect="equal")
        ax[j, i].set(title=f"{lab[n]}: " + ("at exact xTB TS" if j == 0 else "own TS vs xTB TS"),
                     xlabel="model mode", ylabel="xTB mode" if i == 0 else "")
fig.colorbar(im, ax=ax, shrink=.6, label="|cosine| (mass-weighted)")
fig.savefig(HERE / "figures/mode_overlap_heatmaps.png", dpi=170, bbox_inches="tight")

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
for n, c in zip(show, ("#D55E00", "#0072B2", "#CC79A7", "#009E73")):
    s = cache[n]["spectra"]
    ax[0].plot(range(42), np.array(s["model_at_xtbTS"]) - np.array(s["xtb"]), ".-", ms=4, lw=.8, color=c, label=lab[n])
    ax[1].plot(range(42), np.array(s["model_own"]), ".-", ms=4, lw=.8, color=c, label=lab[n])
ax[1].plot(range(42), cache["xTB#S0"]["spectra"]["xtb"] if "xTB#S0" in cache else cache[show[0]]["spectra"]["xtb"], "k.-", lw=.8, ms=4, label="xTB at own TS")
ax[0].axhline(0, color="0.7", lw=.8)
ax[0].set(title="Frequency difference at the exact xTB TS (sorted index)", xlabel="sorted mode index", ylabel="ν(model) − ν(xTB) (cm⁻¹)")
ax[1].set(title="Spectra at each model's own TS", xlabel="sorted mode index", ylabel="ν (cm⁻¹)")
for x in ax:
    x.legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(HERE / "figures/spectra.png", dpi=170)
