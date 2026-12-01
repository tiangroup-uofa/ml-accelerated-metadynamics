#!/usr/bin/env python3
"""Post-hoc, PRE-SPECIFIED-RULE re-selection: largest ridge whose validation score is within 5% of the
best (1-SE-style rule, chosen because the unconstrained optimum sat at the minimum lambda and produced
unstable PESs). Exploratory: rule was set after seeing that instability, but does not use any TS metric.
Writes models/<basis>_<kind>_R.json and results/p3_selected_robust.csv"""
import json
import numpy as np
import pandas as pd

import phase3_run as R
from pathlib import Path

HERE = Path(__file__).resolve().parent
out = []
for name in ("pair", "ace_3body", "ace_4body"):
    g = pd.read_csv(HERE / f"results/p3_grid_{name}.csv")
    B, G, keep, nfull = R.prepare(name)
    for kind in ("EF", "EFH"):
        x = g[g.kind == kind]
        best = x.score.min()
        # among candidates within 5% pick the one with the largest lambda (then largest wH if EFH, for smoothness)
        y = x[x.score <= 1.05 * best].sort_values(["lam", "wH"], ascending=[False, False]).iloc[0]
        d = R.Data(B, G, R.TR, R.TR if kind == "EFH" else [])
        c, b0, i = d.solve(float(y.wH), float(y.lam))
        full = np.zeros(nfull)
        full[keep] = c
        json.dump(dict(type="pair" if name == "pair" else "ace", coeffs=full.tolist(), b0=b0, spec=None if name == "pair" else R.T.SPECS[name],
                       Z=[int(z) for z in R.T.Z], wH=float(y.wH), lam=float(y.lam), rule="largest lambda within 5% of best val score"),
                  open(HERE / "models" / f"{name}_{kind}_R.json", "w"))
        out.append(dict(name=f"{name}_{kind}_R", wH=float(y.wH), lam=float(y.lam), score=float(y.score), best_score=float(best), cond=i["cond"], **{k: v for k, v in R.metrics(B, c, b0).items()}))
pd.DataFrame(out).to_csv(HERE / "results/p3_selected_robust.csv", index=False)
print(pd.DataFrame(out)[["name", "wH", "lam", "score", "best_score", "val_F_rmse", "nbhd_F_rmse", "nbhd_H_rmse", "ts_E_rmse", "TS_lowest", "TS_n_imag20", "TS_imag_overlap", "TS_curv_xtb_mode", "TS_H_rmse"]].round(3).to_string())
