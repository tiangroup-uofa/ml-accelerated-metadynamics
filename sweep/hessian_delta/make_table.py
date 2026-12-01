#!/usr/bin/env python3
"""results/ -> summary_table.md"""
import json
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
d = pd.read_csv(HERE / "results/curvature_all.csv")
s = json.load(open(HERE / "results/summary.json"))
models = list(dict.fromkeys(d.model))
o = ["# Numerical comparison (reference = GFN2-xTB, not DFT)", "",
     "`oracle_H(TS_xtb)` is fitted on the xTB TS Hessian itself (in-sample).", ""]
for g in ["TS_xtb", "TS_delta", "TS_mace", "R", "P"]:
    t = d[d.geom == g].set_index("model").loc[models]
    o += [f"## {g} (forming C–C {t.forming.iloc[0]:.3f} Å)", "",
          "| model | E vs R (kcal/mol) | lowest mode (cm⁻¹) | n imag (< −20) | curvature along xTB lowest mode (eV/Å²) | mode overlap | Hessian RMSE (eV/Å²) | freq MAE (cm⁻¹) | force RMSE (eV/Å) | held-out force RMSE |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in t.iterrows():
        e = s["single_points"][k]
        ev = {"TS_xtb": f"{e['E_TSxtb']:.2f}", "P": f"{e['E_rxn']:.2f}"}.get(g, "—")
        h = s["heldout_force_rmse"].get(k)
        o.append(f"| {k} | {ev} | {r.lowest_cm:.0f} | {int(r.n_imag20)} | {r.curv_xtb_mode:+.2f} | "
                 f"{r.overlap:.2f} | {r.hess_rmse:.3f} | {r.freq_mae:.0f} | {r.force_rmse:.3f} | "
                 f"{'—' if h is None else format(h, '.3f')} |")
    o.append("")
(HERE / "summary_table.md").write_text("\n".join(o), encoding="utf8")
