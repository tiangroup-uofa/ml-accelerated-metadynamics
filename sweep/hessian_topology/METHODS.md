# Methods and protocol

**When this was written.** P1 was written into the header of `topo.py` before its first run, but this document was written while the
first P1 queue (20:54 on 30 Nov 2026) was already running, after Sella results for Delta-B (two saddles), B+F near and xTB were visible. P1 is
therefore *not* a pre-registration; it records what the script does. P2-P5 were written before any P2-P5 run started, but after the
earlier sprint's results (including test-set results on the same TS region) were known, so they are not blind either.
Deviations are listed at the end, with reasons.
Reference GFN2-xTB; baseline frozen MACE-OFF23 small; corrections E = E_MACE + Σ c_k B_k, with F and H from the same scalar.

## P1. Topology verification (`topo.py`, Phase 3–4)
As in the script header. Budget per model: 11 starts × 2 Sella settings × 250 steps. Full mode also runs IRC-type descent,
six reactant conformers, CI-NEB (8 moving-image intervals, 60 + 90 steps) and optimiser sensitivity of the intermediates.
Quick mode (`TOPO_QUICK=1`, for the ablation models): 7 starts × 1 setting, displacement connectivity, two reactant
conformers, direct R→P CI-NEB. Failure classes: diverged, optimizer_error, not_converged_in_budget, wrong_order_N, outside_region,
mode_not_bond_forming, evaluation_error. A failed search is not evidence that a stationary point is absent.

Outcome classes for a model: **concerted** (a certified saddle whose two descents reach reactant and product), **stepwise**
(certified R→P path only through extra minima), **incomplete** (no certified R→P path), **unstable** (searches leave the physical
range: |ΔE| > 30 eV or |F| > 200 eV/Å).

## P2. Settings (never mixed)
- **A, strict out-of-region:** no reference information from parents 8–12 (forming C–C 2.12–2.52 Å), the TS structures, or anything
  within 0.12 Å RMSD of the xTB TS. No TS eigenvector is used for labels, directions or selection.
- **B, TS-region calibration:** A plus reference data on displacements of scan frames 8, 9, 11, 12. Frame 10 (a near-copy of the
  TS) and the TS itself stay out of all training and selection.
- **C, active learning:** A plus reference data at structures produced by a model (its own extra minima and saddles).
Results from one setting are not used to support claims about another.

## P3. Added data and matched budgets (Phase 5–6)
Cost unit: one xTB gradient. Force configuration = 1; Hessian-vector product by central differences = 2; full Hessian = 96. Budget
N = 192 and 960 added gradients per arm. Arms: `rand` (isotropic displacements 0.05 and 0.10 Å RMS of eligible frames), `targ` (forces
at ± 0.05, ± 0.10, ± 0.20 Å along targeted directions), `full` (full Hessians at eligible frames), `hvp` (H·v along targeted
directions at eligible frames), `hvp_rand` (H·v along random directions), `lowmode` (H·v along the lowest MACE modes), `curv` (only vᵀHv along the targeted
directions, same cost as `hvp`), `targ+hvp` (half and half).
Targeted directions, computed without any TS information: path tangent between neighbouring eligible frames, symmetric and
antisymmetric forming-bond stretch. Low modes come from the frozen MACE Hessian at the frame.
Step size for HVP: 0.005 Å; sensitivity checked at 0.0025, 0.01 and 0.02 Å.

## P4. Regression and model selection (Phase 7)
Block-normalised least squares (E, F and, if present, curvature rows), QR + SVD. Features are column-scaled by the ACE prior.
Selection: **grouped cross-validation over parent frames** (folds = parents, 7 folds) with the **one-standard-error rule**:
the largest ridge whose mean CV score (E RMSE/σ_E + F RMSE/σ_F) is within one standard error of the minimum. The curvature weight is
chosen from {0.1, 1, 10} by the same score. Hessian errors do not enter the score, so all arms are selected on the same labels.
No TS structure or TS-derived metric is used.
Regularisers compared on setting A, E+F: ridge on smoothness-prior columns (p = 4), p = 2, ridge with degree-independent unit-RMS columns,
truncated SVD (same rule on the truncation level), and an extra body-order penalty (×1, ×3, ×10 on ν ≥ 2 and ν ≥ 3 columns).

## P5. Metrics
Primary: TS RMSD, both forming bonds, imaginary-mode |cos|, matched eigenvalue errors, stationary-point order, connectivity.
Secondary: E, F, H RMSE on held-out parents 8–12 (plus rattles), frequency MAE, curvature along the xTB mode, cost.

## Deviations
(filled in as they occur)
