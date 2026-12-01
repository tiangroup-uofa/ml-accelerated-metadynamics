#!/usr/bin/env python3
"""Summary figures from results/*.csv (no computation)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
F, RS = H / "figures", H / "results"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
BL = ["pair", "ace_2body", "ace_3body", "ace_4body", "ace_3body_L", "ace_4body_L"]
COL = dict(zip(BL, ["#0072B2", "#56B4E9", "#D55E00", "#CC79A7", "#E69F00", "#009E73"]))
NB = dict(zip(BL, [24, 96, 250, 270, 636, 648]))
sel = pd.read_csv(RS / "p3_selected.csv")
raw = None
import phase3_train as T
from phase2_regression import evaluate
import phase3_run as R
B, G, keep, n = R.prepare("pair")
raw = {q: evaluate(B, i, np.zeros(B.E.shape[1]), float(T.dE[T.TR].mean())) for q, i in (("val", T.VA), ("nbhd", T.NB))}

# ---- pairwise vs ACE, held-out neighbourhood forces and validation, EF vs EFH
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for j, (m, ttl) in enumerate((("val_F_rmse", "validation forces (parents not in train)"), ("nbhd_F_rmse", "held-out TS neighbourhood forces"), ("nbhd_H_rmse", "held-out TS neighbourhood Hessian"))):
    x = np.arange(len(BL))
    for k, (kd, off) in enumerate((("EF", -.2), ("EFH", .2))):
        v = [sel[sel.name == f"{b}_{kd}"][m].iloc[0] for b in BL]
        ax[j].bar(x + off, v, .38, color=[COL[b] for b in BL], alpha=1 if kd == "EF" else .45, edgecolor="k", lw=.4, label=kd)
    ax[j].axhline(raw[m.split("_")[0]][m.split("_")[1] + "_rmse"], color="k", ls="--", lw=1)
    ax[j].set_xticks(x)
    ax[j].set_xticklabels([f"{b}\n(nb={NB[b]})" for b in BL], rotation=30, ha="right", fontsize=7)
    ax[j].set(title=ttl, ylabel="RMSE " + ("(eV/Å)" if "F" in m else "(eV/Å²)"))
h, l = ax[0].get_legend_handles_labels()
fig.legend([plt.Rectangle((0, 0), 1, 1, fc="0.5"), plt.Rectangle((0, 0), 1, 1, fc="0.8"), plt.Line2D([], [], color="k", ls="--")], ["energies + forces", "+ Hessians (selected weight)", "raw MACE (c = 0)"], loc="upper center", ncol=3, fontsize=8)
fig.tight_layout(rect=(0, 0, 1, .94))
fig.savefig(F / "pairwise_vs_ace.png", dpi=170)

# ---- Hessian weight ablation: validation vs held-out TS-neighbourhood behaviour (grid, best lambda per wH by val score)
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for b in ("pair", "ace_3body", "ace_4body", "ace_3body_L"):
    g = pd.read_csv(RS / f"p3_grid_{b}.csv")
    gg = g.loc[g.groupby(["kind", "wH"]).score.idxmin()].sort_values("wH")
    gg["x"] = np.where(gg.wH == 0, 0.02, gg.wH)
    for j, m in enumerate(("val_H_rmse", "nbhd_F_rmse", "TS_curv_xtb_mode")):
        ax[j].plot(gg.x, gg[m], "-o", ms=4, color=COL[b], label=b)
ax[2].axhline(-4.70, color="k", ls="--", lw=1, label="xTB")
for j, t_ in enumerate(("validation Hessian RMSE (eV/Å²)", "held-out TS-neighbourhood force RMSE (eV/Å)", "curvature along xTB TS mode (eV/Å²)")):
    ax[j].set_xscale("log")
    ax[j].set(xlabel="Hessian weight wH (0 = forces only, plotted at 0.02)", title=t_)
ax[2].set_ylim(-25, 15)
ax[0].legend(fontsize=7)
fig.suptitle("Hessian-weight ablation; λ selected by validation score for each wH (TS data never used)", fontsize=9)
fig.tight_layout(rect=(0, 0, 1, .95))
fig.savefig(F / "hessian_ablation.png", dpi=170)

# ---- energy/force errors
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for j, (m, t_) in enumerate((("nbhd_E_rmse", "held-out TS neighbourhood energy RMSE (eV)"), ("nbhd_F_rmse", "held-out TS neighbourhood force RMSE (eV/Å)"))):
    v = [sel[sel.name == f"{b}_{kd}"][m].iloc[0] for b in BL for kd in ("EF", "EFH")]
    ax[j].bar(range(len(v)), v, color=[COL[b] for b in BL for _ in (0, 1)], alpha=.9)
    ax[j].set_xticks(range(len(v)))
    ax[j].set_xticklabels([f"{b} {k}" for b in BL for k in ("EF", "EFH")], rotation=60, ha="right", fontsize=7)
    ax[j].axhline(raw["nbhd"][m.split("_")[1] + "_rmse"], color="k", ls="--", lw=1)
    ax[j].set_title(t_)
fig.tight_layout()
fig.savefig(F / "energy_force_errors.png", dpi=170)

# ---- cost vs accuracy (accuracy: val force RMSE + H RMSE of selected models)
c = json.load(open(RS / "cost.json"))
fig, ax = plt.subplots(figsize=(6.4, 4))
pts = [("raw MACE", c["MACE energy+forces"], raw["nbhd"]["F_rmse"]), ("MACE+pair (stored pairwise)", c["MACE+pair Delta_B_barrier: E+F"], None)]
for b, k in (("ace_3body", "ace_3body_EF"), ("ace_3body_L", "ace_3body_L_EF"), ("ace_4body_L", "ace_4body_L_EF")):
    pts.append((f"MACE + {k}", c.get(f"MACE+ACE ({k}): E+F", np.nan), sel[sel.name == f"{k}"]["nbhd_F_rmse"].iloc[0]))
for l_, x, y in pts:
    if y is not None:
        ax.scatter(x, y, s=50)
        ax.annotate(l_, (x, y), xytext=(6, 4), textcoords="offset points", fontsize=8)
ax.set(xlabel="E+F wall time per call, 16 atoms, 8 threads (ms)", ylabel="held-out TS-neighbourhood force RMSE (eV/Å)", title="Cost vs accuracy (energies + forces; timing on this machine)")
ax.set_xlim(45, 62)
fig.tight_layout()
fig.savefig(F / "cost_vs_accuracy.png", dpi=170)

# ---- directional Hessian supervision
h = pd.read_csv(RS / "p3_hvp.csv")
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for b in ("ace_3body", "ace_3body_L"):
    for k, ls in (("full", "-"), ("hvp1", "--"), ("hvp3", ":"), ("tangent", "-.")):
        x = h[(h.name == b) & (h.kind == k)]
        ax[0].plot(x.budget, x.nbhd_F_rmse, ls, marker="o", ms=3, color=COL[b], label=f"{b} {k}")
        ax[1].plot(x.budget, x.nbhd_H_rmse, ls, marker="o", ms=3, color=COL[b])
ax[0].set(xlabel="extra xTB gradient evaluations (Hessian budget)", ylabel="held-out TS neighbourhood force RMSE (eV/Å)")
ax[1].set(xlabel="extra xTB gradient evaluations (Hessian budget)", ylabel="held-out TS neighbourhood Hessian RMSE (eV/Å²)")
ax[0].legend(fontsize=6, ncol=2)
fig.tight_layout()
fig.savefig(F / "directional_supervision.png", dpi=170)
print("figures written")
