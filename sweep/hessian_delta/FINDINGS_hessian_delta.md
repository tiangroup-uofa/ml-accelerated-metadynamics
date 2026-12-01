# Does energy/force Delta-ML also correct curvature? Diels–Alder Hessian pilot

Preliminary, 2026-11-30. Reaction: butadiene + ethylene → cyclohexene (16 atoms).

**Finding.** At the xTB transition state (TS), the existing Delta-B correction brings the energy to
within 0.2 kcal/mol of xTB and more than halves the force error, but the curvature along the
reaction mode has the **wrong sign** (xTB −4.70, Delta-B +5.18 eV/Å²) and the imaginary mode
disappears. Adding Hessian data to the same pairwise model did **not** fix this. The data support
*measuring* curvature. They do not show that Hessian training helps, and they point to the
functional form of the correction as the first obstacle. **Caveat (from the audit below):** this is a
fixed-geometry comparison at the xTB TS, which is not a stationary point of MACE or Delta-B. At its own
saddle Delta-B does have one imaginary mode (−358 cm⁻¹).

## Reference and provenance

- The stored Delta corrects **MACE-OFF23 (small) toward GFN2-xTB**. xTB is the target here, as in
  Phase C. This is not a claim that xTB is physically right.
- **The repository has no DFT energies, Hessians or frequencies for this reaction**, so there is no
  DFT column. The literature barriers quoted in earlier findings (22–27 and 27.5 kcal/mol) carry no
  citation and were not used. MACE-OFF23 is DFT-trained but is not a DFT reference.
- All numbers are **potential-energy** curvature: no bias, no metadynamics, no free energy.

## Method

- Geometries copied from earlier studies: reactant, xTB TS and product (`diels_alder/`), MACE TS
  (phase1c), Delta-B TS (`corrections/phase2/iter00`), and 19 concerted-scan frames.
- xTB 6.7.1 `--hess`; MACE autodiff Hessian; Delta Hessian from finite differences of its analytic
  forces. Translations and rotations are projected out; frequencies are mass-weighted.
- Directional curvature is vᵀHv along xTB's lowest mode at that geometry (unit Cartesian vector).
- Refit pilot: the Delta is linear in its 48 coefficients, so Hessian rows join the same ridge fit.
  Base data are the 106 Phase C configurations. `far` adds the reactant, product and scan frames with
  forming C–C > 2.6 or < 1.85 Å; `near` adds the reactant, product and all scan frames. `B+F` adds only
  forces at those frames (control); `B+F+wH` also adds Hessians with weight w. The three TS structures
  are in no Hessian set. Every weight tried is reported; none was selected.

Checks passed:

| check | this study | stored / independent |
|---|---|---|
| MACE barrier (kcal/mol) | 35.806 | 35.806 |
| xTB TS mode (cm⁻¹) | −394.0 | −394 |
| Delta-B TS mode (cm⁻¹) | −358.3 | −358.3 |
| Delta-B refit vs stored coefficients | max difference 3e-12 | |
| MACE autodiff vs finite-difference Hessian | max difference 2e-4 eV/Å² | |
| energies-only curvature, xTB / MACE / Delta-B (eV/Å²) | −4.70 / +1.00 / +5.18 (Hessian) | −4.70 / +1.00 / +5.17 |

## Results at the xTB TS (forming C–C 2.315 Å)

| model | E vs reactant (kcal/mol) | force RMSE (eV/Å) | curvature along xTB mode (eV/Å²) | lowest mode (cm⁻¹) | Hessian RMSE (eV/Å²) |
|---|---|---|---|---|---|
| GFN2-xTB (target) | 6.71 | 0 | **−4.70** | −394 | 0 |
| raw MACE | 27.93 | 0.593 | +1.00 | −142 | 0.932 |
| Delta-A | 7.53 | 0.315 | +4.80 | +165 | 0.742 |
| Delta-B | **6.93** | **0.268** | **+5.18** | +163 | 0.805 |
| Delta-C | 8.78 | 0.331 | +4.32 | +166 | 0.731 |
| B+F+0.1H (near) | 8.33 | 0.270 | +5.27 | +156 | 0.704 |
| B+F+1.0H (near) | 8.18 | 0.371 | +4.38 | +73 | 0.573 |
| Hessian-only fit *on this TS* (in-sample) | −67.2 | 0.624 | −1.78 | −288 | 0.424 |

1. **Energy and force agreement does not imply curvature agreement.** All three stored Deltas improve
   energy, forces and overall Hessian RMSE (0.93 → 0.73–0.81), yet none reproduces xTB's negative
   curvature along the reaction mode.
   **Corrected after the audit below.** The raw MACE value (+1.00) is taken where MACE has a large
   gradient, so it is not a saddle curvature and its sign depends on the choice of coordinates. MACE
   also still has an imaginary mode there (-142 cm-1, overlap 0.97). The positive part of the +1.00
   comes from modes below 1000 cm-1 (+1.05) and 1000-2000 cm-1 (+0.52), not from stiff C-H modes as
   first written. So "moves further from xTB" is not a fair reading of raw MACE vs Delta.
   Delta-B has almost no gradient along this mode, but it is not stationary in other directions
   (largest atomic force 0.84 eV/A), so its +5.18 carries a weaker form of the same caveat.
2. **The profile shows where this comes from.** On the fixed xTB scan geometries Delta-B has two humps,
   9.7 kcal/mol near 2.62 Å and 17.2 near 2.02 Å, with a dip at 2.32 Å where the xTB TS sits. The raw
   MACE maximum at 2.02 Å is lowered but not removed. The 1D second derivative in forming distance,
   using the actual frame spacing, agrees in sign: xTB −168, MACE +149, Delta-B +238 kcal/mol/Å².
3. **Each model's own saddle looks better.** Own-saddle modes are xTB −394 (2.315 Å), MACE −738
   (2.004 Å) and Delta-B −358 cm⁻¹ (2.428 Å mean, but asynchronous: 2.264 / 2.591 Å), so Delta-B improves the frequency by that measure. Its
   mode overlaps xTB's TS mode by only 0.66 (raw MACE: 0.91), and xTB gives −204 cm⁻¹ at that geometry.
   A matching frequency does not prove a matching saddle.
4. **Hessian data did not repair the sign.** With `near` Hessians, overall Hessian RMSE at the held-out
   TS falls from 0.804 to 0.573, but reaction curvature stays between +4.4 and +5.3. With `far` Hessians
   it worsens, to +12.2. Held-out force RMSE (48 structures, `near`): 0.455 without Hessians, 0.439 at
   weight 0.1, 0.495 at weight 1.0.
5. **The model form is limiting.** Fitting Hessians only at this TS, in-sample, reaches −1.78 of −4.70
   and destroys the energy. The correction is a radial pair term with no angular or many-body part.

## Reactant and product checks (these affect earlier numbers)

- **The stored product `end.xyz` is not an xTB minimum.** It has two imaginary modes (−260 and −149
  cm⁻¹) and an eclipsed ring. Relaxing it gives a twisted ring with no imaginary modes,
  **10.4 kcal/mol lower**. The published −57.6 kcal/mol reaction energy uses the unrelaxed product; with
  both endpoints relaxed here it is **−67.8 kcal/mol** (xTB).
- The stored reactant has one soft imaginary mode (−38 cm⁻¹). Relaxing it lowers the energy by 0.26
  kcal/mol, which would make the xTB barrier 6.97 instead of 6.71. The relaxed complex drifts apart
  (forming C–C 3.77 / 3.68 Å, from 3.35 Å).
- MACE and Delta Hessians at the reactant and product are evaluated at xTB geometries, which are not
  stationary for those models. Extra imaginary modes there are not evidence of real instability.

## Audit of Figure (b): why raw MACE looks linear

**It is a real projected gradient, not a bug.** The xTB TS is not a stationary point of MACE. The energies
were not altered; the subtracted curves are a separate panel (`figures/figure_b_audited.png`).
s is the length of a unit Cartesian displacement vector (48 components), in Å.

| geometry / mode | model | g·v from forces | a from fit | vᵀHv | 2b from fit | largest atomic force |
|---|---|---|---|---|---|---|
| xTB TS / xTB mode | xTB | +0.0010 | +0.0040 | −4.7009 | −4.7029 | 0.0113 |
| xTB TS / xTB mode | raw MACE | **−2.2129** | **−2.2109** | +0.9996 | +0.9959 | 1.837 |
| xTB TS / xTB mode | Delta-B | −0.0443 | −0.0450 | +5.1769 | +5.1677 | 0.845 |
| MACE TS / MACE mode | raw MACE | −0.0000 | +0.0197 | −15.614 | −15.447 | 8.6e-6 |
| Delta-B TS / Delta-B mode | Delta-B | −0.0000 | −0.0002 | −2.0361 | −2.0313 | 8.5e-5 |

Units: eV/Å (g·v, a, forces), eV/Å² (curvature). Quadratic fit over ±0.025 Å.

- For raw MACE at the xTB TS the linear term is 2.21 eV/Å × 0.15 Å = 7.7 kcal/mol, against 0.26 kcal/mol from
  the quadratic term. 54% of the gradient norm (4.11 eV/Å) lies along v. The curve is near-linear because the
  gradient is large and the curvature small.
- At its own saddle, MACE g·v is zero and the profile is a curved maximum (−738 cm⁻¹). That profile is strongly
  asymmetric: −6.9 kcal/mol at −0.15 Å against −1.4 at +0.15 Å.
- The quadratic fit degrades as the window widens, because of cubic and quartic terms. At MACE's own saddle the
  fitted slope is +0.020 (±0.025 Å) and +0.52 eV/Å (±0.15 Å), while the true gradient is zero. A quartic fit over
  ±0.025 Å gives a = 0.0001 and 2b = −15.613. **Over the plotted ±0.15 Å range the quadratic fit is not a valid
  test for this case.** For raw MACE at the xTB TS, 2b is +0.986 (±0.05 Å) and +0.903 (±0.15 Å).

| check | result |
|---|---|
| MACE force = −dE/dx, all 48 components, at the xTB TS | max difference 4.9e-5 eV/Å (largest force 1.51) |
| xTB force = −dE/dx, all 48 components, at the MACE TS (largest force 2.75) | max difference 4.3e-5 eV/Å |
| norm of v | 1.0 for all three modes |
| v used in the original figure vs recomputed projected v | overlap 0.99999999999 |
| translation / rotation content of v | < 3e-15 / < 2e-13 |
| frequency unit check: vᵀHv × mode norm vs eigenvalue, both models' own TS | agree to 1e-14 eV/Å²/amu |
| atom order (element sequence, forming and spectator C–C bonds, xTB input coordinates) | consistent; coordinate difference 0 |
| MACE under a random atom permutation | dE 9e-13 eV; dF 3e-15 eV/Å |
| new vs original raw-MACE energies at the shared displacements | max difference 5e-7 kcal/mol |
| xTB TS convergence | largest force 0.0113 eV/Å (looser than the other two) |

**Consequence.** Comparing models at the xTB TS geometry answers "do they share xTB's local surface?" It does not
compare transition states. Saddle curvature should be read from each model's own converged TS.

## Limitations

- One reaction, one target (xTB), MACE-OFF23 *small*, one correction architecture.
- Comparing at the xTB TS partly measures TS displacement between models.
- Phase C training data include rattled structures near the TS (nearest 0.089 Å RMSD from the xTB TS).
- Force and Hessian rows were balanced only through the weight sweep. Hessian rows at the reactant and
  product use the stored, non-minimum endpoints.
- Phase C force data used a 1000 K electronic temperature; the xTB runs here use the 300 K default. The
  xTB TS mode is −394.0 cm⁻¹ at both.

## Next experiments

1. DFT Hessians at a few structures (relaxed reactant and product, TS, 3–4 scan frames). Physical
   accuracy cannot be discussed before this.
2. A many-body Delta (angular terms or a small equivariant network), then the same test: forces only vs
   forces + Hessian-vector products along the reaction mode, at equal reference cost, TS held out.
3. Report reaction-mode curvature and mode overlap as standard metrics for Delta models.

## Reproduce

`run_xtb.sh` → `hessian_analysis.py` → `mode_scan_and_plots.py` → `make_table.py` → `audit_figure_b.py` (set `XTB`; needs
`mace-torch`). Full tables: `summary_table.md`, `results/`. Figures: `figures/energy_profile.png`,
`figures/curvature_comparison.png`.
