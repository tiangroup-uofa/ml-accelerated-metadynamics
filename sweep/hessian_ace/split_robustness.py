#!/usr/bin/env python3
"""Is 'EFH raises held-out-neighbourhood force error' a split artefact?
Refit 3-body ACE (and pair) with 5 random parent-level train/val splits of the non-TS data (test = same TS neighbourhood),
and with the neighbourhood folded out as leave-one-parent-out over parents 8..12 (each parent tested alone)."""
import numpy as np, pandas as pd
import phase3_run as R
import phase3_train as T
from phase2_regression import evaluate
out = []
PAR = T.parent; SPL = T.split
nontest = np.where((SPL == "train") | (SPL == "val"))[0]
for name in ("pair", "ace_3body"):
    B, G, keep, n = R.prepare(name)
    for seed in range(5):
        rng = np.random.default_rng(seed)
        pars = np.unique(PAR[nontest]); rng.shuffle(pars)
        va = set(pars[:4]); tr = [q for q in nontest if PAR[q] not in va]; vv = [q for q in nontest if PAR[q] in va]
        tr = np.array(tr)
        for kind, hid, ws in (("EF", [], [0.0]), ("EFH", tr, [0.3, 1.0, 3.0, 10.0])):
            d = R.Data(B, G, tr, hid)
            best = None
            for w in ws:
                for lam in np.logspace(-14, -4, 6):
                    c, b0, i = d.solve(w, lam)
                    v = evaluate(B, np.array(vv), c, b0)
                    s = v["E_rmse"] + v["F_rmse"] + (v["H_rmse"] if kind == "EFH" else 0) * 0.3
                    if best is None or s < best[0]: best = (s, c, b0, w, lam)
            _, c, b0, w, lam = best
            e = evaluate(B, R.NB, c, b0); m = R.ts_metrics(B, c)
            out.append(dict(name=name, seed=seed, kind=kind, w=w, lam=lam, nbhd_F=e["F_rmse"], nbhd_H=e["H_rmse"], nbhd_E=e["E_rmse"], val_F=evaluate(B, np.array(vv), c, b0)["F_rmse"], val_H=evaluate(B, np.array(vv), c, b0)["H_rmse"], TS_lowest=m["TS_lowest"], TS_overlap=m["TS_imag_overlap"], TS_curv=m["TS_curv_xtb_mode"]))
df = pd.DataFrame(out); df.to_csv("results/split_robustness.csv", index=False)
print(df.round(3).to_string())
p = df.pivot_table(index=["name", "seed"], columns="kind", values="nbhd_F").reset_index(); p["delta(EFH-EF)"] = p.EFH - p.EF; print(p.round(3).to_string())
