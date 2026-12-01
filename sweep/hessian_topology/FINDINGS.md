# Reaction topology of delta-corrected MACE, independently verified; data, curvature labels and regularisation

30 Nov – 1 Dec 2026. Butadiene + ethylene → cyclohexene (16 atoms). Reference **GFN2-xTB**, baseline frozen **MACE-OFF23 small**.
**No DFT.** "Matches xTB" is not "accurate". All barriers are potential-energy barriers.
Read with [`METHODS.md`](METHODS.md) (what was fixed when), [`LIMITATIONS.md`](LIMITATIONS.md) and [`../hessian_ace/ERRATA.md`](../hessian_ace/ERRATA.md).
Tables: `results/topology_summary.csv`, `results/arms.csv`, `results/arm_topology.csv`, `results/reg.csv`, `results/anchor.csv`, `results/stability.csv`.

## Decision gates (answers first)

| # | question | answer |
|---|---|---|
| 1 | Is the artificial intermediate independently verified? | **Yes** for the pairwise models. Sella, a second saddle method, two downhill methods, NEB legs and three relaxers agree (next section) |
| 2 | Caused by representation, coverage, or optimiser artefacts? | **Not an optimiser artefact.** For the pairwise form mainly representation (TS-region data did not remove it). For 3-body ACE: coverage and weak regularisation. Both matter |
| 3 | Does full Hessian supervision beat force-only at equal reference cost? | **No** in these fits; extra forces were better in both settings |
| 4 | Does directional supervision beat full Hessians at equal cost? | **No.** None of HVP, random HVP, low modes or targeted directions did; fitting only directional curvature was harmful |
| 5 | Does a well-regularised linear ACE recover the intended topology? | **No model recovered it completely.** The best (setting B, random TS-region forces) has a single concerted saddle but an unphysical reactant basin |
| 6 | Does the corrected TS move closer to xTB? | Slightly: RMSD 0.146–0.174 Å (Delta-B saddles) to about 0.10 Å for the best ACE fits. They are asymmetric (about 2.5 / 2.17 Å) where xTB is symmetric (2.315) |
| 7 | Does imaginary-mode alignment improve? | Mixed. At the fixed xTB TS, overlap 0.98–0.99 with a wrong sign or extra imaginary modes; at own saddles 0.66–0.98, not systematically better |
| 8 | Is the overhead small? | Yes: about 1 ms on a 50 ms MACE call (earlier benchmark) |
| 9 | Unverified against DFT? | Everything physical: barriers, saddle position, mode, reaction energy, whether any minimum is real |
| 10 | Expand to a catalytic system? | **No.** |
| 11 | Defensible standalone paper? | Not from these data alone (see "What a paper would need") |

## 1. The artificial intermediate is real on the corrected surface (Phase 3)

Core models, full protocol: 11 starts × 2 Sella settings, IRC-type descent, six conformers, NEB legs.

| model | Sella runs certified | saddles (forming C–C, Å; ν; above R, kcal/mol) | extra minima | IRC vs displacement | outcome |
|---|---|---|---|---|---|
| GFN2-xTB | 22 / 22 | 2.32/2.32; −394; 6.97 | none | agree | concerted |
| raw MACE | 14 / 22 | 1.98/2.03; −738; 37.2 | none | agree | concerted |
| Delta-B | 20 / 22 | 2.59/2.26, −358, 8.3 · 2.00/2.00, −739, 10.7 | one-bond 3.30/2.34 (+2.7), symmetric 2.27/2.27 (+6.1) | 2 / 2 | stepwise |
| B+F (near) | 20 / 22 | −349, 11.9 · −730, 14.5 | one-bond (+6.3), symmetric (+10.0) | 2 / 2 | stepwise |
| B+F+0.1H (near) | 22 / 22 | −362, 11.7 · −745, 14.9 | one-bond (+5.7), symmetric (+9.7) | 2 / 2 | stepwise |
| B+F+1.0H (near) | 20 / 22 | −163, 5.8 · −713, 11.8 · third, 35.4 | symmetric (+5.2), one-bond (+2.8) | 3 / 3 | stepwise |

*Two methods and several optimisers find the same structure.* The symmetric minimum re-relaxes to the same geometry with BFGS, FIRE and LBFGS (0.000–0.002 Å, from 0.02 Å
displaced starts); The converged NEB legs (one-bond → symmetric → product, three core models) have their maxima at the certified saddles; the reactant → one-bond leg converged for B+F models and not for Delta-B. **Delta-A, Delta-C, B+F+0.3H (near), B+F (far), B+F+0.1H (far)** (7 starts, displacement
only) show the same pattern. Four earlier pilot models (B+F+0.01H and 0.03H near, B+F+0.3H and 1.0H far) were not rerun here.

* Delta-B complete path: reactant complex → (3.2, forming 3.38/2.57, outside the 3.2 Å certification gate) → one-bond minimum → (8.3) → symmetric minimum → (10.7) → product. The **overall
  barrier from the complex is 10.7 kcal/mol, not 6.33** (the latter is the first-saddle number). Conformer spread of the complex: 0.1 kcal/mol for Delta-B, 2.8–6.4 for the B+F models.
* At the symmetric minimum's geometry **xTB** has two imaginary modes (−391, −49 cm⁻¹; max force 0.70 eV/Å) and **raw MACE** one (−131): the minimum exists only on the corrected surface.
  It lies 0.10 Å RMSD from the xTB TS; the one-bond minimum 0.39 Å.
* **xTB independent band** (IDPP seed between the two minima reached downhill from the saddle): after 450 iterations fmax 0.28 eV/Å (not at tolerance), no interior minimum, climbing image 0.04 Å from the
  saddle, 7.08 vs 6.91 kcal/mol. The same for raw MACE failed (fmax 11, unphysical image): recorded, not used. Direct NEB from separately relaxed complexes did not converge for any of the six core models (it did for two pairwise ablation models).

## 2. Outstanding earlier experiments (Phase 4)

All ran with the independent protocol (quick mode); none recovered the concerted topology. Failure mechanisms are per run in `results/topo/*.json`.

| model | outcome | failure mechanisms |
|---|---|---|
| ACE 3-body EF / EFH / EFH_R | spurious minima | 2–3 saddles; no R→P path certified |
| ACE 3-body EF_R | stepwise: four saddles and three one-bond minima; barrier 6.66 kcal/mol | 4 of 7 runs certified; not the xTB mechanism, so the near-match to 6.97 means nothing |
| ACE 4-body EF, EFH, EF_R, EFH_R | incomplete or spurious | 1, 6, 1 and 1 of 7 runs certified; the rest not converged, wrong order or in the wrong region |
| ACE 2-body EF / EFH | no certified saddle | order-1 evaluator crashed in ACEpotentials 0.10.3 (`evaluate_ed`); rerun through the basis route (values agree to 1e-10): 0 of 7 certified |
| ACE 3-body L EF / EFH; 4-body L EF / EFH | no usable surface | 3, 2, 3 and 4 of 7 runs diverged; 3-body L EFH 3 runs certified one saddle 0.41 Å away |
| Pairwise EF, EFH, EF_R, EFH_R (TS held out) | spurious minima | 3, 4, 3 and 2 of 7 certified; saddles at −5.9 to −2.3 kcal/mol or undefined energies |

## 3. What fixes or does not fix it (Phases 5–6): matched-cost arms

Setting A: strict. Setting B: scan frames 8, 9, 11, 12 displaced (TS-informed, nearest structure 0.013 Å). Cost unit: one xTB gradient (full Hessian 96, HVP 2). Selection: grouped CV, 1-SE.
ACE 3-body (250 functions; the test structures are random displacements, which favours the random-force arm); the pairwise form behaves similarly with smaller effects (`results/arms.csv`).

| arm (cost ≈ 960 gradients) | A: nbhd F / H RMSE | B: nbhd F / H RMSE | B: curvature along xTB mode (xTB −4.70) | B topology |
|---|---|---|---|---|
| none (0) | 0.523 / 1.07 | – | – | spurious |
| **random forces** | **0.461 / 1.04** | **0.310 / 0.90** | −5.11 | **one saddle, concerted; but reactant basin is an unphysical deep well** |
| targeted forces | 0.568 / 1.30 | 0.423 / 1.30 | −6.28 | unstable |
| full Hessians (10 frames) | 0.525 / 1.06 | 0.498 / 1.02 | +1.93 | spurious minimum |
| HVP, targeted directions | 0.624 / 1.23 | 0.585 / 1.18 | +1.10 | spurious minimum |
| HVP, random directions | 0.574 / 1.09 | 0.555 / 1.05 | +4.07 | spurious minimum |
| HVP, MACE low modes | 0.538 / 1.12 | 0.520 / 1.10 | −2.04 | spurious minimum |
| curvature-only (vᵀHv) | 1.42 / 2.62 | 1.20 / 2.48 | −6.2 | not attempted (RMSE ≫) |
| forces + HVP | 0.711 / 1.47 | 0.429 / 1.25 | −6.62 | unstable |

Error metrics are for the held-out parents 8–12 (rattles; B trains on displaced frames of those parents, so in B it is partly interpolation).
The best arm in A is also random forces. At equal cost, forces on more structures beat curvature labels on fewer.

* **TS-informed forces remove the spurious minimum for ACE but not for the pairwise form.** `SB_pair_rand_960` is still stepwise (barrier 14.1 kcal/mol, spurious minima), whereas `SB_ace3_rand_960` has a
  single concerted saddle (2.49/2.17 Å, ν −448, overlap with the xTB mode 0.74) with profile 5–8 kcal/mol, near xTB's 6–7.
* **Why its "barrier from the complex" is meaningless (82.5 kcal/mol).** The model has deep wells at fragment separations outside the training range (minima 78 and 29 kcal/mol below the 3.30 Å frame). Such
  wells were found in several fits. Adding 192 anchor configurations (separated fragments and product-side rattles; **post-hoc**, see LIMITATIONS) reduced the depth to about 15–19 kcal/mol below the frame but did not give a certified
  R→P path: B+anchors, one saddle (2.50/2.17, −438, 2.9 kcal/mol above the 3.30 Å frame) that descends to the product and to a one-bond minimum at 3.01/2.24.
  Curvature at the xTB TS for B+anchors: −4.54 (xTB −4.70), overlap 0.992, but two imaginary modes. With full Hessians added (SBx_..._full, +960 gradients): no better.
* **Active learning (setting C)**: 192 queries around the model's own spurious points (0.07 Å from the xTB TS) gave the best held-out neighbourhood forces (0.275 eV/Å) and one saddle (2.50/2.16, −320 cm⁻¹, 7.4 kcal/mol above the 3.30 Å
  frame), but downhill relaxation left the physical range, and the second round (0.257 eV/Å) had no certified saddle. Third round skipped for lack of queries.
* **Coverage (Phase 6.1).** The Delta-B training set (76 reaction structures) contains **no structure with |d1 − d2| > 0.3 Å**; the one-bond spurious minimum lies 0.32 Å from any training structure. The
  symmetric minimum is 0.11 Å from the nearest, so the symmetric extra minimum is not a pure coverage effect for the pairwise form.

## 4. Linear ACE: conditioning, regularisation, stability (Phase 7)

* The 250-function design has effective rank 235 (15 exact dependencies). Cross-validation is flat over many orders of magnitude of ridge (`figures/conditioning_regularisation.png`). Condition numbers of the ACE design are large (1e14–1e16 in the earlier study) and effective
  rank depends on the rule; more regularisation is free in CV but not in curvature.
* **The sign of the curvature at the held-out TS is not determined by the data:** over 24 regulariser choices on setting A (E+F), the refits leaving one fold out give a lowest mode from −826 to +239 cm⁻¹; the well-regularised
  (1-SE) choices all give positive curvature (2.0 to 7.5 eV/Å²), the CV minima range from −2.8 to +3.0 (xTB −4.70). So the earlier "ACE 3-body E+F has the right sign" (−245 to −392 cm⁻¹) is within this noise, and so is its near-match of 6.66 vs 6.97 kcal/mol. I withdraw any reading of it as a success.
* **Stability off the data:** largest correction force on 19 path frames perturbed by 0.2 Å RMS: 1908 eV/Å for the earlier ACE 3-body EF, 490 for EFH, 17 for the well-regularised ACE fits (SA none), 1.4 for the pairwise form. At 0.3 Å: 8911, 10379, 55, 5.8.
  The static validation errors did not show this. Larger bases (636–648 functions) had no usable surface at all (earlier study).
* Model selection: a modest, well-regularised 3-body ACE is preferable to the larger bases we tried on both stability and accuracy-cost, but it is still not a correct potential. Order and degree did not help at fixed data.

## 5. What was not done, and limits of reading

`LIMITATIONS.md`. Notable: no DFT (`dft_templates/`, plan and inputs only); quick-mode runs are weaker than full mode; one low-priority run (REG_16) was stopped;
low-mode supervision used the frozen MACE Hessian rather than a reference one; the HVP step was tested (relative error 1e-4 at 0.005 Å, `results/hvp_step_sensitivity.csv`).

## What a paper would need

1. DFT references (TS, R, P, fragments, a few path frames, Hessians).
2. Several reactions, including reaction classes where the correct mechanism is concerted *and* where it is not, with held-out reactions.
3. A well-regularised, topology-tested residual model (stability test and coverage anchors in the selection rule) compared with, at minimum, force-only at equal cost and a Hessian-supervised one.
4. An exhaustive literature search, including abstract-only papers (Menon et al., 2610.34551; Darby et al., 2601.15072; Rodriguez et al.), which already cover parts of it.

The most defensible content now is a *negative and diagnostic* result: for a cheap residual on a foundation potential, matched-cost force data in the reaction region change topology more than Hessian labels, static errors do not predict usable saddles, and extra minima must be counted and
checked by descent, not inferred from a barrier. This is one reaction, one reference method and a small data set.
