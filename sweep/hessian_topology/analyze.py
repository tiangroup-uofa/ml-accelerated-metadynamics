#!/usr/bin/env python3
"""Aggregate topology, arms, regularisation -> results/topology_summary.csv, results/arm_topology.csv and publication figures."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
R, F = H / "results", H / "figures"
F.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 160})


def outcome(d):
    fails = [s["failure"] for s in d["sella"]]
    if d["concerted_saddles"]:
        return "concerted"
    if fails.count("diverged") >= 0.5 * len(fails):
        return "unstable"
    if d["path_RP"]["found"]:
        return "stepwise"
    has_is = any(m["cls"] == "intermediate_sym" and m["n_imag"] == 0 for m in d["minima"])
    links = [e["cls"] for e in d["edges"]]
    if any("product" in c and any(x.startswith("intermediate") for x in c) for c in links):
        return "intermediate, path to R not certified"
    return "incomplete" + (" (spurious minimum)" if has_is else "")


rows, topo = [], {}
for f in sorted((R / "topo").glob("*.json")):
    d = json.load(open(f))
    topo[d["model"]] = d
    S = d["saddles"]
    cl = min(S, key=lambda s: s["rmsd_to_xtbTS"]) if S else None
    hi = max((s for s in S if s["dE_R"] is not None), key=lambda s: s["dE_R"], default=None)
    inter = [m for m in d["minima"] if m["cls"].startswith("intermediate") and m["n_imag"] == 0 and (m["dE_R"] is None or abs(m["dE_R"]) < 300)]
    ext = [(r.get("forming"), r.get("energy")) for n in d["neb"] for r in n.get("refined", []) if r["failure"] == "outside_region" and r.get("forming")]
    fc = {}
    for s in d["sella"]:
        k = s["failure"] or "certified"
        fc[k] = fc.get(k, 0) + 1
    rows.append(dict(model=d["model"], quick=d.get("quick", False), outcome=outcome(d), n_sella=len(d["sella"]), certified=fc.get("certified", 0), diverged=fc.get("diverged", 0), not_converged=fc.get("not_converged_in_budget", 0),
                     wrong_order=sum(v for k, v in fc.items() if k.startswith("wrong")), other_fail=sum(v for k, v in fc.items() if k in ("outside_region", "mode_not_bond_forming", "optimizer_error", "evaluation_error")),
                     n_saddles=len(S), n_sym_min=sum(m["cls"] == "intermediate_sym" for m in inter), n_asym_min=sum(m["cls"] == "intermediate_asym" for m in inter),
                     closest_rmsd=cl and cl["rmsd_to_xtbTS"], closest_cos=cl and cl["imag_overlap_xtb"], closest_nu=cl and cl["freqs"][0], closest_CC1=cl and cl["forming"][0], closest_CC2=cl and cl["forming"][1],
                     highest_dE=hi and hi["dE_R"], path=d["path_RP"]["found"], barrier=d["path_RP"]["barrier_from_R"], reaction=d["reaction_energy"], R_spread=d["R_conformer_spread_kcal"],
                     edges_agree=sum(bool(e["agree"]) for e in d["edges"]), n_edges=len(d["edges"]), n_ext=len(ext), seconds=d["seconds"]))
T = pd.DataFrame(rows)
T.to_csv(R / "topology_summary.csv", index=False)
print(T[["model", "outcome", "certified", "n_sella", "diverged", "n_saddles", "n_sym_min", "n_asym_min", "closest_rmsd", "closest_cos", "closest_nu", "highest_dE", "barrier", "reaction", "edges_agree", "n_edges"]].round(2).to_string())

# ---------------- arms joined with topology
A = pd.read_csv(R / "arms.csv")
J = A.merge(T[["model", "outcome", "certified", "n_sella", "closest_rmsd", "closest_cos", "closest_nu", "n_sym_min", "n_asym_min", "highest_dE"]].rename(columns={"model": "name"}), on="name", how="left")
J.to_csv(R / "arm_topology.csv", index=False)

# ---------------- figure: force-only vs curvature arms, cost vs accuracy
arms = ["none", "rand", "targ", "full", "hvp", "hvp_rand", "lowmode", "curv", "targ+hvp"]
fig, ax = plt.subplots(2, 3, figsize=(12.4, 7), layout="constrained")
for i, b in enumerate(("pair", "ace3")):
    for j, (m, ttl) in enumerate((("nbhd_F_rmse", "held-out TS-neighbourhood force RMSE (eV/Å)"), ("nbhd_H_rmse", "held-out TS-neighbourhood Hessian RMSE (eV/Å²)"), ("TS_freq_mae", "matched frequency MAE at the xTB TS (cm⁻¹)"))):
        a = ax[i, j]
        for st, off, mk in (("A", -.16, "o"), ("B", .16, "s")):
            for N, fc in ((192, "white"), (960, None)):
                for k, arm in enumerate(arms):
                    q = A[(A.basis == b) & (A.setting == st) & (A.arm == arm) & (A.budget == (0 if arm == "none" else N))]
                    if len(q):
                        v = min(q[m].iloc[0], {"nbhd_F_rmse": 1.0, "nbhd_H_rmse": 2.0, "TS_freq_mae": 200}[m])
                        c = "#257de0" if st == "A" else "#f47230"
                        a.plot(k + off, v, mk, ms=6, mfc=fc or c, mec=c)
        a.set_xticks(range(len(arms)))
        a.set_xticklabels(arms, rotation=45, ha="right")
        a.set_title(("pairwise: " if b == "pair" else "ACE 3-body: ") + ttl, fontsize=9)
fig.legend([plt.Line2D([], [], marker="o", ls="", color="#257de0"), plt.Line2D([], [], marker="s", ls="", color="#f47230"), plt.Line2D([], [], marker="o", ls="", mfc="white", mec="k"), plt.Line2D([], [], marker="o", ls="", color="k")],
           ["setting A (strict)", "setting B (TS-informed)", "192 gradients", "960 gradients"], loc="outside upper center", ncol=4, fontsize=8, title="values above 1.0 eV/Å, 2.0 eV/Å² or 200 cm⁻¹ are drawn at the limit", title_fontsize=7)
fig.savefig(F / "arms_accuracy.png")

# ---------------- figure: static validation accuracy vs saddle-search success
V = J.dropna(subset=["outcome"])
fig, ax = plt.subplots(figsize=(7.5, 4.6), layout="constrained")
for b, mk in (("ace3", "o"), ("pair", "s")):
    q = V[V.basis == b]
    if len(q):
        col = ["#008a17" if o == "concerted" else "#dc3c3d" if o == "unstable" else "#f2a600" for o in q.outcome]
        ax.scatter(q.cv, q.certified / q.n_sella, c=col, marker=mk, s=60, edgecolor="white", zorder=3)
        for _, r in q.iterrows():
            ax.annotate(r["name"].replace("_ace3", "").replace("_pair", " pair"), (r.cv, r.certified / r.n_sella), fontsize=5.5, xytext=(3, 4), textcoords="offset points", rotation=40)
ax.set(xlabel="grouped-CV score (static energies + forces; lower is better)", ylabel="fraction of Sella runs reaching a certified saddle", title="Static accuracy vs saddle-search success")
ax.legend([plt.Line2D([], [], marker="o", ls="", color=c) for c in ("#008a17", "#f2a600", "#dc3c3d")], ["concerted", "spurious/other", "unstable"], fontsize=8)
fig.savefig(F / "static_vs_search.png")

# ---------------- figure: conditioning and regularisation
C = json.load(open(R / "conditioning.json"))
G = pd.read_csv(R / "reg.csv")
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.4), layout="constrained")
cols = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
for c, (k, v) in zip(cols, [(k, v) for k, v in C.items() if not k.endswith("|cv")]):
    ax[0].semilogy(v, color=c, lw=1.6, label=k)
ax[0].set(xlabel="singular-value index", ylabel="σ / σ_max", title="Design-matrix spectrum (ACE 3-body, setting A)")
ax[0].legend(fontsize=6)
for c, (k, v) in zip(cols, [(k, v) for k, v in C.items() if k.endswith("|cv")]):
    ax[1].errorbar(v[0], v[1], yerr=v[2], color=c, lw=1.4, elinewidth=.6, label=k[:-3])
ax[1].set_xscale("log")
ax[1].set(xlabel="relative ridge", ylabel="grouped-CV score", ylim=(0.65, 1.6), title="Cross-validation is flat for weak ridges")
lab = [f"{a[:22]}\n{b}, {c}" for a, b, c in zip(G.scaling, G.solver, G.rule)]
y = np.arange(len(G))
ax[2].hlines(y, G.lowest_min, G.lowest_max, color="#9aa5b1", lw=4)
ax[2].plot(G.TS_lowest, y, "o", color="#257de0", ms=4)
ax[2].axvline(-394, color="k", ls="--", lw=1)
ax[2].set_yticks(y)
ax[2].set_yticklabels([f"{r.solver} {r.rule}: {r.scaling[:26]}" for r in G.itertuples()], fontsize=5)
ax[2].set(xlabel="lowest mode at the xTB TS (cm⁻¹)", title="Range over leave-one-fold-out refits")
fig.savefig(F / "conditioning_regularisation.png")

# ---------------- figure: verified topology comparison (stationary points by mean forming distance)
def draw(models, fn, title):
    models = [m for m in models if m in topo]
    n = len(models)
    nc = 3 if n > 3 else n
    nr = -(-n // nc)
    fig, axs = plt.subplots(nr, nc, figsize=(3.6 * nc, 3.3 * nr), sharey=True, layout="constrained", squeeze=False)
    for ax in axs.ravel()[n:]:
        ax.axis("off")
    for ax, m in zip(axs.ravel(), models):
        d = topo[m]
        pts = {}
        for q in d["minima"]:
            if q["dE_R"] is not None and abs(q["dE_R"]) < 100:
                x = np.mean(q["forming"])
                ax.plot(x, q["dE_R"], "o", color="#2e6f95" if not q["cls"].startswith("inter") else "#f2a600", ms=7, mec="white")
                pts[q["k"]] = (x, q["dE_R"])
        for e in d["edges"]:
            s = d["saddles"][e["saddle"]]
            if s["dE_R"] is None or abs(s["dE_R"]) > 100:
                continue
            xs = (np.mean(s["forming"]), s["dE_R"])
            ax.plot(*xs, "^", color="#dc3c3d", ms=8, mec="white", zorder=4)
            for k in e["displace"]:
                if k in pts:
                    ax.plot([xs[0], pts[k][0]], [xs[1], pts[k][1]], "-", color="#52606d" if e["agree"] is not False else "#b0b8c0", lw=1)
        if not pts:
            ax.text(0.5, 0.5, "no converged minima", ha="center", transform=ax.transAxes, fontsize=8)
        ax.set_xlim(4.6, 1.4)
        ax.set_title(f"{m}\n{outcome(d)}", fontsize=8)
        ax.set_xlabel("mean forming C–C (Å)")
        ax.set_ylim(-75, 45)
    for r_ in range(nr):
        axs[r_, 0].set_ylabel("E above model's R (kcal/mol)")
    fig.suptitle(title, fontsize=9)
    fig.savefig(F / fn)


draw(["xTB", "raw_MACE", "Delta_B_barrier", "B+F(near)", "B+F+0.1H(near)", "B+F+1.0H(near)"], "topology_core.png", "Verified stationary points (full protocol): blue minima, amber spurious minima, red certified saddles")
draw(["xTB", "SA_ace3_none_0", "SA_ace3_rand_960", "SB_ace3_rand_960", "SB_ace3_full_960", "SB_ace3_hvp_960", "SC_ace3_al1"], "topology_targeted.png", "Before and after targeted sampling (ACE 3-body; A strict, B TS-informed, C active learning)")
print("figures done")
