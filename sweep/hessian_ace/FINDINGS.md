# Hessian-informed delta learning and linear ACE corrections on the Diels–Alder TS

Preliminary, 2026-11-30. Butadiene + ethylene → cyclohexene, 16 atoms (C6H10).
**Reference = GFN2-xTB. Baseline = frozen MACE-OFF23 (small). No DFT data were used; nothing here is a
statement about physical accuracy.** All barriers are **potential-energy** barriers: no bias, no free energy.

## Short answers

1. **The pairwise corrections have the wrong transition-state topology.** 12 of the 13 pilot pairwise models
   (Delta-A/B/C, B+F and B+F+H, near and far) have a spurious symmetric minimum at 2.27-2.36 Å, where xTB has its
   TS, with a saddle on either side. The exception, B+F+1.0H (far), is wrong in a different way (one saddle,
   45 kcal/mol). In none did we find a saddle joining reactant directly to product.
2. **The pairwise form is a representational limit.** Fitted only to the xTB TS Hessian (in-sample), it leaves
   0.42 eV/Å² RMSE; 3- and 4-body ACE leave 0.14.
3. **Hessian supervision: mixed, no TS fix.** With the Hessian weight chosen on validation E+F+H, held-out
   TS-neighbourhood forces got worse in all five ACE bases. With a small weight and few Hessians (3-body ACE) the
   held-out Hessian improved (1.38 to 1.16 eV/Å²) at unchanged force error, but the imaginary mode was lost.
4. **Our earlier pilot leaked.** `scan_10`, in its `near` Hessian set, is 0.004 Å RMSD from the xTB TS; all eight
   force-test parents were in `near` and five in `far`. "TS structures held out" was effectively wrong for `near`.
5. **Best signal, not yet a result.** 3-body ACE fitted to energies and forces has the right sign of curvature at the
   held-out xTB TS for its best validation ridges (overlap 0.99), but the value is unstable: over the eight best
   ridges the lowest mode runs from -394 to +173 cm⁻¹. Its own path still passes through an intermediate.

## Phase 0: numerical audit (tests + `phase0_audit.py`)

| item | result |
|---|---|
| tests | 15 passed (derivatives, invariances, mass weighting, regression and QR solver, HVP packing, ACE basis) |
| GFN2-xTB Hessian | `xtb --hess` is a **central** difference (step 0.005 bohr). Our own central differences match it to 0.011 eV/Å² at h = 0.005 Å at the TS; one-sided differences of the same step are off by 0.15–0.39 and are asymmetric |
| `--hess` precision | coarse SCC accuracy (0.3) at non-stationary geometries: differences of up to 0.08 (R) and 0.06 (P) eV/Å² against our tighter calculation |
| MACE Hessian | autodiff; asymmetry < 1e-8; agrees with finite differences |
| pairwise delta Hessian | analytic here (the old code used finite differences); both agree |
| raw MACE at the xTB TS | g·v = −2.2129 eV/Å from forces vs −2.2129 from a 5-point fit; vᵀHv = +0.9996 vs +0.9996 |
| ACE basis (ACEpotentials.jl v0.10.3) | energy → force → Hessian derivatives agree with finite differences to 3e-5–9e-5 of a 4–29 scale; rotation + translation invariance 1.5e-15 |
| stationarity | stored geometries: only the xTB TS is near-stationary for xTB; MACE and Delta are not stationary at any scan frame (`results/phase0_stationarity.csv`) |
| pilot loss (pairwise, earlier study) | E rows 0; F and H rows with weight w, upper triangle, off-diagonals counted once (Frobenius would be ×2); no normalisation; ridge 1e-3 on unscaled columns; **24 of 48 columns are identically zero for C/H chemistry** |
| leakage audit | nearest training structure to the xTB TS: 0.004 Å (`scan_10`); all test parents were inside the `near` set |

**Frequency unit** and mode counting (42 vibrational modes) and all conventions are tested. `pair_EF`-type
fits etc. use E, F, H row blocks normalised by the training-residual RMS **and** the number of rows; the
Hessian block uses all 1176 unique elements with √2 on off-diagonals.

## Phase 1: saddle points, connectivity and modes

Saddle optimisation: exact-Hessian partitioned RFO from 7 starting geometries per model; certified only if
converged (1e-3 eV/Å xTB; 1e-4 others), exactly one imaginary mode (< −20 cm⁻¹), forming bonds 1.5–3 Å and
mode overlap with the forming-bond coordinate > 0.3. Connectivity from ±0.10 Å displacements along the mode.
xTB reproduces: TS −394 cm⁻¹, 2.315/2.315 Å; R → P connected; barrier 6.97 (from the complex) and 5.18
(from separated fragments), reaction energy −67.8 / −69.6 kcal/mol.

### Saddles of each potential (`summary_tables.md` has all rows)

| model | forming C–C (Å) | ν (cm⁻¹) | RMSD to xTB TS (Å, symmetry-min) | ΔE from R complex | mechanism |
|---|---|---|---|---|---|
| xTB | 2.315 / 2.315 | −394 | 0 | 6.97 | one step |
| raw MACE | 2.031 / 1.976 | −738 | 0.144 | 36.88 | one step, asymmetric |
| Delta-B, saddle 1 | 2.591 / 2.264 | −358 | 0.174 | 8.25 | two steps; both ends intermediates |
| Delta-B, saddle 2 | 1.995 / 1.995 | −739 | 0.146 | 10.69 | intermediate → product |
| B+F (near) | 2.581 / 2.266; 1.996 / 1.996 | −349; −730 | 0.168; 0.147 | 11.06; 13.72 | two steps |
| B+F+0.1H (near) | 2.596 / 2.283; 1.995 / 1.995 | −362; −745 | 0.151; 0.142 | 9.06; 12.24 | two steps |
| Delta-A, Delta-C | asymmetric; symmetric | −318, −274; −761, −700 | 0.13–0.15 | 10.1–16.1 | two steps |

Twelve of the 13 pilot pairwise models have a converged symmetric minimum at (2.27-2.36, 2.27-2.36) Å and a
second minimum with one bond near 2.3-2.4 and the other 3.2-3.8 Å (no imaginary modes below -20 cm⁻¹). xTB has its TS
there. The Phase 2 iteration-0 barrier of 6.33 kcal/mol (2.43 Å) belongs to saddle 1. Saddle 2 is higher, 10.69
kcal/mol above the relaxed complex, so **6.33 is not a reactant -> product barrier**. The step from the reactant complex
to the one-bond minimum was not located, so the full path is not certified, and other saddles may exist. Relaxed
complexes are soft and differ in conformer between models (B+F near has a -104 cm⁻¹ mode), so these barriers carry
several kcal/mol of reference uncertainty; fragment-referenced values are in `results/p1f/*.json`.

**RMSD values.** Fixed atom mapping equals the symmetry-minimised value for all pilot models listed (Cs mirror
checked). Heavy-atom RMSDs are in the CSV.

### Mode correspondence at the exact xTB TS (Hungarian matching, not eigenvalue order)

| model | imaginary modes < −20 | ν lowest (cm⁻¹) | best overlap with xTB's imaginary mode (its ν) |
|---|---|---|---|
| raw MACE | 1 | −142 | 0.97 (−142) |
| Delta-B | 0 | +163 | 0.70 (265) |
| B+F+0.1H (near) | 0 | +157 | 0.66 (276) |
| xTB | 1 | −394 | 1.00 |

At this geometry the pilot near-set models have no imaginary mode; the best-matching mode is positive. MACE and Delta are
not stationary here, so this compares local surfaces, not transition states. Matched-mode frequency MAE is 71-88
cm⁻¹ for the corrected models (97 for raw MACE); median matched angle 22-32 degrees. Principal angles and the
decomposition into saddle displacement, eigenvector rotation and eigenvalue distortion are in
`results/principal_*.json`, `results/phase1_decomposition.json` and `results/phase1_modes.csv`.

**Does Hessian supervision improve alignment over the force-only control (B+F near)?** Partly. Matched frequency MAE
falls steadily with weight (87.2, 87.1, 86.5, 83.0, 76.4, 71.4 cm⁻¹ for 0, 0.01, 0.03, 0.1, 0.3, 1.0), and so does Hessian RMSE
(0.80 to 0.57). The reaction mode does not recover: lowest mode 162 to 73 cm⁻¹ (still positive), best overlap with xTB's
imaginary mode 0.71, 0.71, 0.71, 0.66, 0.65, 0.71. Because `near` contains a near-copy of the TS, these are close to
in-sample numbers.

### Whiteboard (Tian's sketch)

The shared board itself could not be read (the page returns only the app shell; see LITERATURE). The figure is
built from the actual certified saddles: `figures/whiteboard_saddles.png`. The plane is the SVD plane of
the TS displacement vectors about the xTB TS. It captures 78% of the displacement variance (PC1 43%, PC2
35%). The xTB imaginary mode has 74% of its Cartesian direction in this plane; Delta-B's saddle 1 67%, its
saddle 2 8%, raw MACE 12%. `figures/pes_contours.png` shows local PES of each saddle and xTB energies at
the same points; `figures/whiteboard_saddles_with_ace.png` adds the ACE saddles. The gradient-subtracted
displacement curves for nonstationary geometries are in `../hessian_delta/figures/figure_b_audited.png`.

## Phase 2/3: ACE corrections and Hessian supervision

**Design.** Basis: ACEpotentials.jl v0.10.3, `ace1_model` (C,H), rcut 4.0 Å; the package's `order` is the
correlation order ν, i.e. body order − 1. Bases: 2-body (order 1, 96 functions), 3-body (order 2, degree 8,
250), 4-body (order 3, degree 6, 270), 3-body_L (order 2, degree 12, 636), 4-body_L (order 3, degree 8,
648), plus the existing pairwise form (24 C/H functions). E = E_MACE + Σ c_k B_k, all derivatives from the
same scalar; Hessian rows by central differences of the analytic force basis. MACE frozen.
Loss: block-normalised (E, F, H), ridge on prior-scaled columns, solved by QR of stacked blocks (no normal
equations; conditioning is ~1e16 for some ACE bases, so this matters).

**Split (made before training, revised once).** 176 structures: parents = the 19 scan frames. Test
neighbourhood = parents 8–12 (forming C–C 2.12–2.52 Å) plus anything within 0.12 Å RMSD of the xTB TS
(55 structures), plus the xTB TS itself; validation = parents 1, 3, 6, 14, 16 (43); train = 77.
*Initial rule excluded anything within 0.25 Å RMSD; it removed 65 of 176 (leaving 41 for training) and was
replaced before any training; both rules are logged.* Validation selects ridge and Hessian weight; no TS
structure is used. 

**Validation and held-out errors (raw MACE: val F 0.716, held-out neighbourhood F 0.718, H 1.459;
train F 0.527).** Lower is better for all except the TS row.

| model | val F | val H | held-out F (EF → EFH) | held-out H | TS curvature* | xTB TS curvature −4.70 |
|---|---|---|---|---|---|---|
| pairwise (24) | 0.562 | 2.13 | 0.631 → 0.631 | 1.42 | +9.8 / +9.7 | 1 imag mode, overlap 0.03 |
| ACE 2-body (96) | 0.41 | 1.86 → 1.68 | 0.52 → 0.58 | 3.4 → 1.3 | −16.9 / −6.8 | not usable |
| ACE 3-body (250) | 0.381 → 0.362 | 1.83 → 1.56 | 0.441 → 0.607 | 1.55 → 1.47 | −4.0 / +1.4 | EF: 0.99, 2 imag |
| ACE 4-body (270) | 0.397 → 0.385 | 1.84 → 1.66 | 0.428 → 0.507 | 1.50 → 1.29 | −1.5 / +4.0 | EF: 0.98, 1 imag |
| ACE 3-body L (636) | 0.303 → 0.263 | 1.42 → 1.22 | 0.404 → 0.538 | 1.41 → 1.57 | −17 / −23 | saddle search diverged (EF); EFH not run |
| ACE 4-body L (648) | 0.368 → 0.316 | 1.73 → 1.43 | 0.435 → 0.574 | 1.60 → 1.41 | −10 / −6.8 | saddle search not run |

*EF / EFH. Full table and grids in `summary_tables.md` and `results/p3_grid_*.csv`.*

* The selected ridges are extremely small (3e-16 to 1e-20 of the largest singular value squared; two at the grid
  edge), because validation RMSE keeps improving as ridge falls. The resulting PES can be unstable: 3-body L (E+F)
  diverged from all 7 starts, and 4-body EFH has relaxations that blow up. Static RMSE does not detect this.
* Re-selection with a rule set after seeing this but using no TS metric (largest ridge within 5% of the best validation
  score; exploratory, `results/p3_selected_robust.csv`): 3-body EF has one certified saddle (2.64 / 2.17 Å, -230 cm⁻¹, 6.66 kcal/mol
  above its complex; xTB 6.97); 3-body EFH has three (1.96 / 1.96, -1167 cm⁻¹; two asymmetric), 12.5 kcal/mol.
  Both paths run through intermediates. The closeness of 6.66 to 6.97 is not evidence of accuracy.
* **Hessian supervision:** with the weight chosen on validation E+F+H, validation Hessian error fell in every ACE basis
  (3-body 1.83 to 1.56) and held-out neighbourhood forces rose in every ACE basis. In 5 of 5 random parent splits for 3-body
  (EFH - EF: +0.034, +0.122, +0.092, +0.114, +0.072 eV/Å; pairwise -0.028 to +0.002). The splits share data and the rule
  includes Hessian error, so they are not independent confirmations.
* **Small-weight counter-example:** adding 1-16 full Hessians at weight 0.3 (chosen on E/F validation only) to 3-body
  ACE gives held-out Hessian RMSE 1.36, 1.34, 1.27, 1.25, 1.16 eV/Å² (forces-only at ridge 1e-14: 1.38) with force RMSE 0.43-0.44 unchanged.
  The TS lowest mode goes from -135 to +77 cm⁻¹, so the imaginary mode is lost. So the harm above comes from the
  large weight.
* **Representation vs supervision.** Fitting the xTB TS Hessian alone (in-sample): pairwise 0.42 eV/Å²
  RMSE (overlap 0.98, ν −293), ACE 3-body 0.137 (overlap 0.996, ν −378), ACE 4-body 0.137 (overlap 0.998, ν −372).
  With the TS neighbourhood (minus the TS) in training, ACE 3-body EFH gives RMSE 0.40 and ν −359 (overlap
  0.99). So ACE can represent the Hessian. Getting there from far data was not achieved here.
* **Directional supervision.** Equal reference cost (96-1536 extra xTB gradients, beyond the E/F labels). Held-out
  force RMSE for 3-body ACE: full Hessian 0.43-0.45, HVP with 1 probe 0.45-0.59, 3 probes 0.42-0.57, reaction-coordinate
  direction 0.47-0.57. Full Hessian was no worse than HVP; the directional choices were not better. Selection used
  E/F validation only. The pairwise basis does not respond. `results/p3_hvp.csv`, `figures/directional_supervision.png`.
* **Not done:** supervision on selected low-frequency modes; Hessian-cost-matched comparison using more configurations
  than the 77 available.

### Accuracy by the required metrics

Energies and forces (held-out), matched eigenvalue errors and cosines: `summary_tables.md` and
`results/`. **Barriers (highest located saddle above the relaxed complex; not errors):** pairwise near-set models 10.7-16.1, raw MACE 36.9,
ACE 3-body EF 6.8 (saddle 1 is 2.6 above its complex), xTB 6.97; the mechanism differs. **Reaction energies:** pairwise −47 to −58
(from the relaxed complex) vs xTB −67.8; ACE 3-body EF −69.0.

### Cost (this machine, 8 threads for MACE/ACE, 12 for parallel xTB, 16 atoms; `results/cost.json`)

| call | ms |
|---|---|
| xTB E+gradient (CLI, includes process startup) | 64 |
| xTB Hessian (96 gradients, 12 processes) | 1212 |
| MACE E+F | 50 |
| MACE Hessian (autodiff) | 2955 |
| pairwise correction (Python): E+F; Hessian | 1.6 above MACE; 9 |
| ACE 3-body (250 functions), Julia server: E+F; Hessian by central differences | 0.6; 31 |
| MACE + ACE E+F | 50 |

The ACE correction adds about 1 ms to a 50 ms MACE call. **We do not claim ACE is cheaper or better than
MACE:** it corrects MACE, it does not replace it, and the timing is for one 16-atom molecule. Training
cost: ACE fits take seconds to minutes once features exist; building the ACE features for 176 structures
with Hessians took 4–10 minutes per basis (14 Julia threads; some while other jobs ran). Basis builds: `data/feat_*.time.json`. The two large (`_L`) feature caches were deleted to free disk; `gen_feat2.py` rebuilds them.

## What we can and cannot say

**Supported:** the pairwise corrections have the wrong TS topology at every Hessian weight tried; the pairwise form cannot represent
the xTB TS Hessian as well as ACE can in-sample; in these TS-held-out fits, Hessian supervision did not recover the TS.

**Not supported / limits:** any benefit of Hessian supervision; a transferable TS (no model was validated
beyond one molecule, one reference method, one reaction); any claim about DFT; ACE generalisation from far
data (the 3-body EF overlap of 0.99 occurs at several ridges, but the lowest mode varies from −394 to +173 cm⁻¹ across them). **Extrapolation:** the split holds out a whole region, so this
is a difficult test; a random split would look better. Pair and ACE fits at the parent level with 77
training structures are small-data experiments.

**Fragment-referenced barriers are not meaningful for the ACE models** (training contained only C6H10
structures: no one-body or composition term, so the correction on butadiene or ethylene alone is
extrapolation). They are reported only relative to the relaxed complex.

## Limitations of this run

- Pairwise `B+F` etc. models come from the earlier pilot with the normalisation and leakage issues above.
- 4-body_L, 3-body_L (EFH) and 2-body ACE saddle searches, and `_R` searches for pairwise and 4-body, were not run or were stopped for time.
  A multi-start search with 7 starts can miss saddles. Sella was not used as a cross-check of the saddles.
- The `far` and `near` pilot models were re-run through the saddle search; `far` rows are in
  `summary_tables.md`.
- The xTB CLI is used through process spawning; timings include process start.
- MACE-OFF23 small only; the 1000 K electronic temperature used in the stored data does not enter here
  (all xTB values recomputed at the 300 K default, `--acc 0.01`).
- No DFT and no force-constant data exist for this reaction in the repository.

## Next experiments (in priority order)

1. A few DFT Hessians (R, P, TS region) before interpreting anything further.
2. Fix the selection criterion for expressive bases (stability penalty or PES-based validation, e.g. relaxing
   from TS-region frames) — static RMSE is not sufficient.
3. Repeat the linear-ACE experiment on a larger reaction set with at least one held-out reaction.
4. If Hessian data are kept, prefer reaction-mode or HVP supervision only where its held-out effect is shown.
