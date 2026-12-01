#!/usr/bin/env python3
"""sweep/hessian_topology/results/site_data.json -> page data, generated tables and downloads for hessian-ace.qmd.
Every number in the generated tables and topology text comes from that file. Run before `quarto render`."""
import json
import shutil
from pathlib import Path

H = Path(__file__).resolve().parent
SRC = H.parent / "sweep/hessian_topology/results"
D = json.load(open(SRC / "site_data.json"))
(H / "_hessian_ace_data.html").write_text("<script>window.HACE=" + json.dumps(D, separators=(",", ":")) + ";</script>\n", encoding="utf8")
A = H / "assets/hessian_ace"
A.mkdir(parents=True, exist_ok=True)
for f in (SRC / "tables").glob("*.csv"):
    shutil.copy(f, A / f.name)
n = lambda v, k=0: ("−" if v < 0 else "") + f"{abs(v):.{k}f}"

# modes table
o = ["::: {.table-scroll}", "| model | imaginary modes (< −20 cm⁻¹) | curvature along xTB mode (eV/Å²) | best overlap with xTB imaginary mode (its frequency) | matched frequency MAE (cm⁻¹) | Hessian RMSE (eV/Å²) |", "|---|---|---|---|---|---|"]
for k, m in D["fixed_TS"]["models"].items():
    o.append(f"| {k} | {m['n_imag']} | {n(m['curvature'], 2)} | {m['best_overlap']:.2f} ({n(m['best_freq'])} cm⁻¹) | {m['freq_mae']:.0f} | {m['hess_rmse']:.2f} |")
o += [":::", "", "[Fixed xTB transition-state geometry. `near` pilot models were trained with a near-copy of this structure, so their rows are close to in-sample.]{.table-note}"]
(H / "_hessian_ace_modes_table.md").write_text("\n".join(o) + "\n", encoding="utf8")

# cost
c = D["cost"]
o = ["::: {.table-scroll}", "| evaluation (16 atoms) | median time (ms) |", "|---|---|"]
for k, lab in (("MACE energy+forces", "MACE-OFF23 small, energy + forces"), ("ACE correction only (ace_3body_EF): E+F via Julia server", "linear ACE 3-body correction (250 functions), energy + forces, added on top"),
               ("MACE+ACE (ace_3body_EF): E+F", "MACE + ACE, energy + forces"), ("MACE Hessian (autodiff)", "MACE Hessian (autodiff)"), ("ACE correction only (ace_3body_EF): Hessian via FD", "ACE correction Hessian (central differences)"),
               ("xTB energy+gradient (CLI, 1 process, includes startup)", "GFN2-xTB energy + gradient, command line, includes process start")):
    o.append(f"| {lab} | {c[k]:.1f} |")
o += [":::", "", "[Intel i7-11700F, 8 threads, float64, CPU only; median of 3–10 repeats with slightly perturbed geometries so that no result is cached. No confidence interval was measured and one molecule was timed, so read these as about 1 ms on top of about 50 ms. The correction is added to MACE; it does not replace it or make it faster.]{.table-note}"]
(H / "_hessian_ace_cost.md").write_text("\n".join(o) + "\n", encoding="utf8")

# topology table
T = D["topology"]
if not T:
    t = ["::: {.wip-banner}", "[In progress]{.lbl}", "", "Independent verification (Sella from 11 starts, two downhill methods, CI-NEB) is running. Until it is committed, the statements below rest on one exact-Hessian saddle optimiser.", ":::", ""]
    t += ["::: {.table-scroll}", "| model | saddle forming C–C (Å) | imaginary mode (cm⁻¹) | above its reactant complex (kcal/mol) | end points |", "|---|---|---|---|---|"]
    for s in D["own_TS"]["saddles"]:
        t.append(f"| {s['model']} | {s['forming'][0]:.2f} / {s['forming'][1]:.2f} | {n(s['freqs'][0])} | {n(s['dE'], 1)} | {s['ends']} |")
    t += [":::"]
else:
    t = ["Every model was searched again with an independent optimiser (Sella, 11 starts × 2 settings). Each certified saddle was followed downhill by two methods, and CI-NEB bands were run between the minima found.", "",
         "::: {.table-scroll}", "| model | Sella runs certified / total | distinct saddles (forming C–C, Å; ν, cm⁻¹; above R, kcal/mol) | extra minima between R and P | one-step R→P saddle | certified R→P path: highest saddle (kcal/mol) |", "|---|---|---|---|---|---|"]
    for m, x in T.items():
        tot = sum(x["sella"].values())
        sd = "; ".join(f"{s['forming'][0]:.2f}/{s['forming'][1]:.2f}, {n(s['nu'])}, {n(s['dE'], 1) if s['dE'] is not None else '?'}" for s in x["saddles"]) or "none"
        im = "; ".join(f"{q['forming'][0]:.2f}/{q['forming'][1]:.2f}" for q in x["minima"] if q["cls"].startswith("inter") and q["n_imag"] == 0) or "none found"
        t.append(f"| {x['label']} | {x['sella'].get('certified', 0)} / {tot} | {sd} | {im} | {'yes' if x['concerted'] else 'not found'} | {n(x['path']['barrier_from_R'], 1) if x['path']['found'] else 'incomplete'} |")
    t += [":::", "", "[Uncertified runs are not discarded: their failure classes are in `sweep/hessian_topology/results/topo/*.json`.]{.table-note}"]
(H / "_hessian_ace_topology.md").write_text("\n".join(t) + "\n", encoding="utf8")

E = {e["basis"]: e["hess_rmse"] for e in D["expressivity"]}
f = ["::: {.answers}"]
fi = [("Do better energies and forces guarantee the right reaction?", "[Demonstrated]{.tag .demo} No. At the xTB transition state the pairwise Delta-B is within 0.2 kcal/mol of xTB and halves the force error, yet it has no imaginary mode there."),
      ("Does the pairwise correction keep the mechanism?", "[Demonstrated]{.tag .demo} No. 12 of 13 pilot pairwise models have an extra symmetric minimum near 2.3 Å, where xTB has its transition state, between two saddles."),
      ("Have Hessian labels repaired it?", "[Not demonstrated]{.tag .neg} No completed Hessian-supervised model recovered the reference topology. Matched-frequency error improves with Hessian weight; the bond-forming mode does not come back."),
      ("Is the pairwise form a limit?", f"[Demonstrated]{{.tag .demo}} In-sample, yes: pairwise {E['pair']:.2f}, ACE 3-body {E['ace_3body']:.2f}, ACE 4-body {E['ace_4body']:.2f} eV/Å². In-sample capacity is not generalisation."),
      ("Does a lower Hessian error bring back the imaginary mode?", "[Demonstrated]{.tag .demo} Not necessarily; the two move independently in these fits."),
      ("Do good validation errors mean a usable surface?", "[Demonstrated]{.tag .demo} No. The large 3-body ACE had the lowest validation error and no usable saddle search."),
      ("Is any of this right physically?", "[Pending]{.tag .open} Unknown. DFT reference validation is outstanding.")]
for q, a in fi:
    f += ["::: {}", f"[{q}]{{.q}} {a}", ":::", ""]
f += [":::"]
(H / "_hessian_ace_findings.md").write_text("\n".join(f) + "\n", encoding="utf8")
print("ok", list(T))
