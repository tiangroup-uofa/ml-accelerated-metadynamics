# Errata for the Hessian / ACE studies and the results they revise

Original files are kept unchanged. Where this file and an older file disagree, this file is current.
All energies are potential energies on the named surface; the reference is GFN2-xTB, not DFT.

| # | original statement | where | correction | evidence |
|---|---|---|---|---|
| E1 | The TS structures are in no Hessian training set | `../hessian_delta/FINDINGS_hessian_delta.md` (refit pilot) | The `near` set contains `scan_10`, 0.0041 Å RMSD from the xTB TS. `near` results at the xTB TS are close to in-sample | `results/phase0_audit.json` → `leakage` |
| E2 | Held-out force RMSE (48 structures) for `B+F` and `B+F+H` | same | All eight test parent frames are in `near`, five of eight in `far`. Their 48 rattled test structures are therefore not independent of training | same |
| E3 | 6.33 kcal/mol (8.23 model-relaxed) as the corrected-MACE barrier | `../corrections/PHASE2_ITERATIVE_CORRECTION_FINDINGS.md`, site pages 08, p3, p4, index, methods | The saddle is real and certified on that surface, but it is one of two. The second is 10.69 kcal/mol above the model-relaxed reactant complex. 6.33 is not the complete reactant → product barrier | `results/p1f/Delta_B_barrier.json` |
| E4 | Delta corrects the Diels–Alder barrier region | Phase C and Phase 2 reports | 12 of 13 pilot pairwise models have a spurious symmetric minimum at 2.27–2.36 Å, between two saddles. The thirteenth, `B+F+1.0H(far)`, fails differently | `results/p1f/*.json` |
| E5 | Reaction energy −57.6 kcal/mol | Diels–Alder pages and findings | It uses the stored product `end.xyz`, which has two imaginary modes (eclipsed ring). Both endpoints relaxed: −67.8 (from the complex) | `../hessian_delta/xtb_relax/`, `results/p1f/xTB.json` |
| E6 | Raw MACE curvature +1.00 eV/Å² "from stiff modes" | first version of the Hessian pilot | Taken where MACE has a large gradient, so it is not a saddle curvature; the positive part comes from modes below 2000 cm⁻¹ | `../hessian_delta/results/audit_checks.json` |
| E7 | 24 of 48 pairwise columns | Phase C setup | The C–O, H–O and O–O columns are identically zero for C/H systems | `results/phase0_audit.json` |

**Status of the central hypothesis.** No completed Hessian-supervised experiment has recovered the reference
reaction topology (one concerted saddle joining reactant and product).

Failed and unconverged runs are kept in `results/p1/*.json` (per start: `converged`, `fmax`, `error`) and
`logs/p1_*.log`. Saddle searches for 2-body, large 4-body and large 3-body + Hessian ACE, and re-regularised
pairwise and 4-body models, were not completed in this study.
