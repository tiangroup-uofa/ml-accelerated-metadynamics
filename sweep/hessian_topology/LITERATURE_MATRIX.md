# Literature matrix (built only from local files)

Conventions. Text in straight double quotes is verbatim from the extracted text of the named file (math appears as the LaTeX alt text, e.g. `\times`). Section/table names are those printed in the file. "Not found" means a case-insensitive search of the body and any embedded appendix (reference list excluded) returned nothing relevant; terms are listed. Figures are images and were not read: numbers that exist only inside a plot are not reported. Separate SI PDFs are not in the folder and were not read.

## 0. File check

| File | What it is | Readable |
|---|---|---|
| 2503.07839.html | arXiv v1 10 Mar 2025, full text + SI | yes |
| rod.xml | Published JCTC version of 2503.07839 (same work, revised) | yes, full text, no SI |
| 2505.12447.html | HORM, arXiv v1, full text + appendix | yes |
| 2603.04523.html | Projected Hessian Learning, arXiv v1, full text + appendix | yes |
| 2603.25373.html | Hi-MLIP/HINT, arXiv v1, full text, no SI embedded | yes |
| 2405.02247.html | NewtonNet Hessians, arXiv v1, full text | yes |
| nnc.xml | Published Nat Commun version of 2405.02247 (same work, retitled, revised) | yes, full text, no SI |
| 2603.21323.html | ML leftmost Hessian eigenvectors, arXiv v1, full text + SI | yes |
| 2601.12630.html | Enhanced CI-NEB / OCI-NEB, arXiv v4, full text + SI | yes |
| 2601.07742.html | PFT: phonon fine-tuning, arXiv v4, full text + appendix | yes, guess confirmed |
| ep.xml (scratchpad) | Kovács et al., linear ACE, JCTC 2021 | yes, full text, no SI |
| eight `[arXiv id].xml` files | 0 bytes each | empty, nothing to read |

None of the eleven non-empty files is abstract-only or the wrong paper. They contain NINE distinct papers: nnc.xml and rod.xml are journal versions of two of the arXiv files.

## 1. Rodriguez et al., 2503.07839.html and rod.xml

- Title/authors: "Does Hessian Data Improve the Performance of Machine Learning Potentials?", Austin Rodriguez et al.
- Date/venue: arXiv:2503.07839v1, 10 Mar 2025; rod.xml: J. Chem. Theory Comput. 2025, vol 21 (DOI 10.1021/acs.jctc.5c00402; published 2 Jul 2025).
- Architecture: ANI (Behler-Parrinello type): "The architecture of the ANI model makes use of modified Behler" (2.3).
- Reference: "All calculations were performed using the Gaussian16 software package at the level of theory \omega B97XD / 6-31g (d)" (arXiv 2.1).
- Supervision: E vs E-F vs E-F-H, full Hessian RMSE loss (Eq. 6): "single-point energies (E), atomic force vectors (E-F), and the Hessian matrix (E-F-H)" (3).
- TS metrics: RMSE on R/TS/P, IRC and NMS structures (Tables 2-4); one CI-NEB barrier: "The predicted reaction barrier of 63.63" vs "the DFT barrier of 63.99" kcal/mol (3.6). No TS success rate, no TS RMSD.
- Connectivity: NOT tested on the model surface. NEB endpoints are fixed: "The reactant and product geometries were first optimized both at the DFT level and at the model level before being used as endpoints for the NEB calculations" (2.5.1). IRCs are DFT geometries used as test points: "a data set of 34,248 structures from 600 Intrinsic Reaction Coordinate (IRC) paths" (2.1). Not found: downhill, intended, connectiv, isomorph.
- Spurious features: YES, qualitatively, for a few NEBs. Of the E-F-H model itself: "for reactions involving simultaneous processes (e.g., 2-proton transfers and a C-O bond breaking), the model predicted sequential multistep processes, reflected in the NEB barrier shape (Figure S16)" (3.6). Of E and E-F models: "producing highly irregular PESs with energy fluctuations and multiple peaks" (3.6). Also "they infer an erroneous energy increase below -1.0 IRC units" (3.1). Not counted, not relaxed to minima, not tied to a residual potential.
- Eigenvector alignment: not measured; frequencies compared visually (Fig. 5). Not found: eigenvector, eigenmode, cosine, overlap, alignment, leftmost.
- Delta/linear: no; total-energy neural network. Not found: residual, linear model, least-squares, ridge. rod.xml 3.1 only proposes: "Including a quadratic baseline in future work may help clarify how much of the extrapolation behavior is driven by the local Hessian".
- Cost-matched supervision: no. Learning curves count geometries, not reference cost: E-F-H "achieves a significantly lower RMSE in energy predictions using only 2% of the dataset volume compared to models trained with energy and energy-force loss functions using 80% of the dataset" (3.8). Hessian label cost is not charged.
- Cost: "Training times are approximately 25 times longer per epoch" (3.8). rod.xml 4: "Hessians can be tens of times more expensive to compute than atomic forces".
- Main result: energy RMSE 13.52 kcal/mol on NMS, "a 37.6% reduction compared to the model trained with energy and forces" (3.4). Hessian RMSE on IRC 14.66 vs 143.59 (Table 3). On stationary points "the E-F model outperforms the E-F-H model in force prediction" (3.2).
- Limitations: per-epoch cost; rod.xml 3.2: "Our train/test split was performed at the geometry level rather than at the reaction or compound level"; rod.xml 3.5: "the simulations were run only once per molecule per model".

## 2. HORM, 2505.12447.html

- Title/authors: "HORM: A Large Scale Molecular Hessian Database for Optimizing Reactive Machine Learning Interatomic Potentials", Taoyong Cui et al. (Deep Principle Inc.)
- Date: arXiv:2505.12447v1, 18 May 2025.
- Architecture: "we implement three MLIPs, namely AlphaNet [31], LEFTNet,[32] and EquiformerV2 [22], for TS search" (2.1); autograd and direct-force.
- Reference: "1,836,206 Hessian matrices computed at the \omega B97x/6-31G(d) level of theory" (1); GPU4PYSCF (3.1).
- Supervision: E-F vs E-F-H with stochastic Hessian rows via VJP; number of rows "is set to 1 for autograd-based models and 2 for direct-force-based models" (App. A).
- TS metrics: "(1) the number of successful GSM calculations, (2) the number of intended TSs", "(3) the root-mean-square displacement (RMSD) of optimized TS structures, and (4) the mean absolute error (MAE) of predicted barrier heights" (5.2).
- Connectivity: YES, IRC endpoint matching: "the number of intended TSs—defined by whether the TS connects to the correct reactants and products after the IRC verification" (5.2). No statement that the IRC is repeated on DFT. Not found: downhill, isomorph, connectiv.
- Spurious features: not found (spurious, artificial, artifact, unphysical, multistep, multiple peaks). Closest: direct-force models' "inaccurate and even asymmetric Hessian predictions" (1); asymmetry error in Table A.1.
- Eigenvector alignment: not found (eigenvector, eigenmode, cosine, leftmost; "overlap" occurs once, about t-SNE). Eigenvalue MAE only (Tables 1-2).
- Delta/linear: not found (residual, delta, correction, linear, least-squares, ridge). Full-PES neural networks.
- Cost-matched supervision: no. E-F and E-F-H use the same geometries; E-F-H adds Hessian labels. Row counts are not compared; "optimizing the number of Hessian rows used in the loss function" is future work (6).
- Cost: "This sampling reduces the Hessian computation complexity to \mathcal{O}(s)" (4). No training-time or DFT-hour figures found (cost, speedup).
- Main result: "EquiformerV2 increasing from just 3 intended TSs under E–F to 684 under E–F–H"; LEFTNet "showed a \sim 5 % increase in intended TSs and identified the highest number (697) of intended TSs"; "a median TS RMSD of 0.017 Å and a median barrier MAE of 0.538 kcal/mol"; but "TS RMSD and GSM success rates exhibited minimal improvement" (5.2).
- Limitations (6): "HORM primarily consists of small molecular systems"; "a narrow range of elemental species (C, H, O, N)"; "we have not yet evaluated the long-timescale molecular dynamics (MD) stability".

## 3. Projected Hessian Learning (PHL), 2603.04523.html

- Title/authors: "Projected Hessian Learning: Fast Curvature Supervision for Accurate Machine-Learning Interatomic Potentials", Austin Rodriguez et al.
- Date: arXiv:2603.04523v1, 04 Mar 2026 (body also prints "August 24, 2026").
- Architecture: "The code used to train and evaluate the ANI models in this paper" (Data and code availability); HVP training also implemented in hippynn.
- Reference: "All reference calculations were performed with Gaussian16 at the \omega B97XD/6-31G(d) level of theory" (3.1).
- Supervision: E-F; E-F-HVP one-column (one-hot probe); E-F-HVP PHL (random probe); E-F-H (full). Each HVP scheme with "(i) randomized-vector training" or "(ii) fixed-vector training" (3.2).
- TS metrics: none specific; RMSE of E, F, H on Test (R/TS/P), IRC, NMS. Not found: TS success rate, TS RMSD, barrier error, NEB, GSM, imaginary.
- Connectivity: not found (downhill, endpoint, intended, connectiv, isomorph, basin). IRC appears only as DFT test geometries.
- Spurious features: not found (spurious, unphysical, artifact, multistep, multiple peaks).
- Eigenvector alignment: not found (eigenvector, eigenmode, cosine, overlap, alignment, leftmost).
- Delta/linear: not found (residual, correction, linear model, least-squares, ridge). Total-energy neural network.
- Cost-matched supervision: PARTLY, the closest of the molecular papers. Two directional probes at equal label count: "The fixed-vector setting (Figure 3(b)) provides a more realistic scenario in which only one HVP per system is available from quantum chemistry" (4.2.2). NOT done: E-F vs HVP vs full-H at equal DFT cost (E-F gets no extra structures, full-H gets all columns); probes are random or coordinate axes, never eigenvectors or reaction directions; the probe is a "controlled surrogate for scenarios in which the ground-truth Hessian is not known in full, but itself sampled" (3.2), from a dataset whose "Analytical Hessians were obtained through frequency analyzes" (3.1). Reference cost is reported separately (4.4.2, Fig. 5), not used as the matching axis.
- Cost: "326.5 s per epoch, compared to 13.6 s and 13.3 s for the one-column probing and our Hutchinson-based PHL" (5). "a single HVP is expected to cost on the order of two force evaluations" (4.4.2); Fig. 5 shows "the estimated cost for evaluating Hessian–vector products".
- Main result: randomised probes: "both HVP-based approaches achieve statistically indistinguishable energy, force, and Hessian accuracy relative to full Hessian training while providing more than 24\times speedups per epoch" (Abstract). Fixed probe, NMS: "PHL reduces the energy RMSE by 6.2%, the force RMSE by 5.6%, and the Hessian RMSE by 11.2% relative to the one-column estimator" (4.2.2). Fixed-probe energy differences on Test and IRC not significant (p = 0.063, 0.399; Table 2).
- Limitations: no limitations section. Small molecules: "the tens-of-atoms regime explored here (typical N=14 )"; future work will "develop adaptive probing strategies" (5). The larger-N advantage is asymptotic analysis, not tested.

## 4. Hi-MLIP / HINT, 2603.25373.html

- Title/authors: "Hessian-informed machine learning interatomic potential towards bridging theory and experiments", Bangchen Yin et al. (ByteDance Seed, Tsinghua, Peking)
- Date: arXiv:2603.25373v1 [cs.LG], 26 Mar 2026.
- Architecture: "we employ AlphaNet [71], a state-of-the-art equivariant graph neural network" (IV).
- Reference: HORM labels "at \omega B97X/6-31G(d)"; pre-training labels "re-evaluated at the GFN2-xTB level" (IV). Hydrides: PBE, with OMat24 pre-training.
- Supervision: E/F plus scarce Hessians through stochastic projections (one-column vs Rademacher): "we use a sample size of m=5 random vectors per batch" (IV).
- TS metrics: ReactBench success rate on 960 reactions (Fig. 2d,e, plot only); Gibbs free-energy MAE for 124 reactions (Fig. 2f).
- Connectivity: YES, IRC endpoint matching: "to ensure that the forward and reverse IRC endpoints are exact the input reactant and product"; workflow is "for TS search and validation at full MLIP level" (IV). Not found: downhill, isomorph, connectiv.
- Spurious features: not found in the molecular/TS part (spurious, artificial, unphysical, multistep, multiple peaks). Opposite case in H3S: without Hessians the model "incorrectly predicts a simple quadratic single well potential energy surface"; with them it "accurately reproduces the double-well landscape" (II), i.e. a MISSING feature rather than an added one.
- Eigenvector alignment: not found (eigenvector, eigenmode, cosine, overlap, leftmost). Eigenvalue MAE only.
- Delta/linear: no. xTB is used for pre-train/fine-tune transfer, not as a delta baseline: "We pre-train our MLIP model on such datasets to establish a robust foundational understanding of the global PES curvature" (II). Not found: residual, linear model, least-squares, ridge ("delta" only as Kronecker/gap symbols).
- Cost-matched supervision: PARTLY (label count, not cost): "Ablation study comparing loss functions and pre-training strategies (PT) using {10^{5}} Hessian samples" (Fig. 2c), one-column vs Hutchinson. EF vs EFH on identical structure subsets (Fig. 2d), not at equal DFT cost.
- Cost: "two to four orders of magnitude reduction for the requirement of expensive Hessian labels" (Abstract); "the entire SSCHA workflow adds only 2.5 to 4 hours to the initial harmonic calculation" (II).
- Main result: "achieves similar accuracy with the full-dataset baseline ( \sim 1.7M) using only 10,000 DFT Hessian labels, representing a \sim 170-fold reduction" (II); TS success "comparable to the full-data baseline even when the Hessian sampling is reduced to a mere 0.1% of the 5% subset" (II).
- Limitations: no dedicated section. Free energies use DFT geometries: "To ensure a consistent comparison and eliminate the influence of failed TS optimized by MLIP" (IV). Number checks in section 10.

## 5. NewtonNet Hessians, 2405.02247.html and nnc.xml

- Titles/authors: "Deep Learning of ab initio Hessians for Transition State Optimization" (arXiv); "Analytical ab initio hessian from a deep learning potential for transition state optimization" (nnc.xml); Eric C.-Y. Yuan et al.
- Date/venue: arXiv:2405.02247v1, 03 May 2024; Nat. Commun. 2024, 15, 8865 (14 Oct 2024; DOI 10.1038/s41467-024-52481-5).
- Architecture: "an equivariant message-passing neural network (eMPNN), NewtonNet" (1).
- Reference: "using the \omega B97X functional40 and 6-31G* basis set" (4.1); ANI-1, Transition1x, ANI-1x subset.
- Supervision: no Hessian labels: "only the energy \tilde{E} and forces \tilde{F}_{i} are trained in the loss function" (4.2).
- TS metrics: optimisation steps, path length, 2-end/1-end IRC match, reaction vs conformational TS, noise robustness, sign of DFT eigenvalue at ML saddles, DFT reoptimisation outcome (2.2, Fig. 4).
- Connectivity: YES. "After TS optimization, we follow the intrinsic reaction coordinate (IRC) from the optimized TS structure to find the minimum energy path that connects the reactant and product" (2.2); "The comparison of reactants and products are based on graph isomorphism" (4.3). Fig. 4a counts are plot-only.
- Independently optimised saddles, cross-checked on DFT: "there are 10 cases for the QN-ML saddle points, and 11 for the full-ML Hessian saddle points, which have positive DFT Hessian eigenvalues"; "We further reoptimized all 240 reactions using the full Hessian ML TS structures as initial guesses on the DFT surface" (2.2). The check maps the ML negative mode to a DFT mode; a count of all negative DFT eigenvalues is not reported in the text.
- Spurious features: one remark, NEB profile of the pre-trained model: after fine-tuning "the false identification of an energy maximum has been eliminated" (2.1). Artificial intermediates not discussed. Not found: spurious, artificial, unphysical, multistep, intermediate.
- Eigenvector alignment: YES. "The eigenvalues are assigned based on the cosine similarity between the predicted and reference eigenvectors as a linear sum assignment problem" (4.1). nnc.xml only: "eigenvalue root mean square error (RMSE) of 318 kcal mol−1 Å−2 and eigenvector mean cosine similarity (MCS) 0.828 for TSs in unseen test reactions", improving to "0.839 eigenvector MCS"; "very accurate leftmost eigenvalue and eigenvector" (no separate leftmost cosine in the text).
- Delta/linear: not found (residual, baseline, linear model, least-squares, ridge).
- Cost-matched supervision: not done (one supervision type).
- Cost: "the Hessian calculation is over 1000 \times faster than the corresponding ab initio calculation" (1).
- Main result: "reducing the number of optimization steps to convergence by 2–3 \times compared to the quasi-Newton DFT and ML methods" (Abstract). "For \sim 96 \% of the reactions, NewtonNet predicts highly accurate imaginary frequencies" (2.2).
- Limitations: "at a low-level of DFT and basis set quality" (3); "given the training data these involve only closed-shell molecules" (2.2); "a constant 20% underestimation of Hessian eigenvalues from DFT" before augmentation (2.1).

## 6. ML leftmost Hessian eigenvectors, 2603.21323.html

- Title/authors: "Machine-Learned Leftmost Hessian Eigenvectors for Robust Transition State Finding", Guanchen Wu et al.
- Date: arXiv:2603.21323v1, 22 Mar 2026.
- Architecture: GotenNet encoder plus induced global attention decoder (GotenNet-GA) predicting the eigenvector; "on the PES defined by the NewtonNet MPNN model" (2.1).
- Reference: the MLIP, not DFT: "was generated using the fine-tuned NewtonNet model"; "For each structure in the training data, the full Hessian was computed via automatic differentiation" (2.1).
- Supervision: direct eigenvector supervision, loss 1-(cosine similarity)^2 (Table S1). Not an energy model; E/F/H supervision not compared.
- TS metrics: intended / partially intended / unintended / no reaction / TS error on 240 Sella reactions; wall time; gradient calls (3.3; counts only in Figs. 2-4).
- Connectivity: YES. "we followed the intrinsic reaction coordinate (IRC) from the resulting TS to determine the minimum energy path connecting the reactant and product wells" (3.3); "reactants and products were compared by testing for graph isomorphism" (2.3). On the ML surface: "These optimizations were conducted on the NewtonNet PES" (2.3).
- Spurious features: not found as PES artefacts (spurious, artificial, artifact, unphysical, multistep, multiple peaks). "no reaction (optimization collapsed to a local minimum)" is an optimiser outcome (3.3).
- Eigenvector alignment: YES, the central metric: "the root mean square (RMS) sine value between the predicted and ground truth eigenvectors"; best is "achieving the lowest RMS error of 0.47" on test (3.2, Table 1). Ground truth is NewtonNet, not DFT.
- Delta/linear: not found ("residual" is a network connection only; delta, linear model, least-squares, ridge).
- Cost-matched supervision: not done.
- Cost: "Although the standard QN method yields faster wall times, this occurs because the computational cost of the inference of our leftmost eigenvector predictor exceeds that of the inexpensive gradient evaluations on the MLIP PES used here" (3.3).
- Main result: "our LMHE optimizer recovers TS solutions at the same rate as full Hessian optimizers, and more robustly from degraded initial guess geometries" (Abstract).
- Limitations: single model gives "a higher rate of convergence failures compared to the baselines" (3.3), motivating the ensemble fallback.

## 7. OCI-NEB, 2601.12630.html

- Title/authors: "Enhanced Climbing Image Nudged Elastic Band method with Hessian Eigenmode Alignment", Rohit Goswami et al.
- Date: arXiv:2601.12630v4, 07 Apr 2026 (body also prints "August 24, 2026").
- Nature: a SADDLE-SEARCH ALGORITHM paper. No potential is trained: "We never need the full Hessian" (Sec. 2.3.1).
- Architecture/reference: PET-MAD-S v1.5.0, "trained on the diverse MAD dataset, encompassing bulk crystals, surfaces, and molecular fragments at the PBEsol functional level"; Pt(111) tests use "an analytic Morse potential" (2.4).
- Supervision: not applicable.
- TS metrics: force evaluations; RMSD between OCI-NEB and CI-NEB saddles (Tables 3-4).
- Connectivity: no IRC or downhill test (IRC, intrinsic reaction, downhill, intended, connectiv, isomorph: not found). Endpoints are imposed and "same saddle" is checked by RMSD: "OCI-NEB converges to the same transition states as CI-NEB" (3). "the static protocol converges to the wrong saddle point" for HCN (4).
- Spurious features: model-induced stationary points not analysed; one comment on ML surfaces "whose surface topology may deviate from the smooth harmonic basins assumed by traditional optimizers" (5). The "artificial steric barrier" (4) comes from atom permutation.
- Eigenvector alignment: a different quantity: "the alignment between the dimer axis" and the NEB path tangent (2.3.2, Eq. 10), an in-run control variable. No ML-vs-reference eigenvector comparison.
- Delta/linear: not applicable ("residual" is regression statistics).
- Cost-matched supervision: not applicable.
- Cost/main result: "overall speedup (13920 vs 5712 total force evaluations"; "OCI-NEB strictly improves performance on all 24 systems"; Pt(111): "reduced the mean computational cost by 31%, from 409 to 280 evaluations" while "7 exhibit modest regressions" (3).
- Limitations: "The method assumes an initial path" (5); "Starting the MMF early can lead to a separate, higher energy saddle when seeded with a poor initial path" (4). Parameters tuned on the same systems: "by running OCI-NEB on all 24 Baker systems" (4).

## 8. PFT, 2601.07742.html

- Title/authors: "PFT: Phonon Fine-tuning for Machine Learned Interatomic Potentials", Teddy Koker et al.
- Date: arXiv:2601.07742v4, 30 May 2026 (keyword line mentions ICML).
- Architecture: "we start with the Nequix MP" (4.1; 708K parameters, Table 3); also MACE-MP-0.
- Reference: "using the PBE exchange correlation functional in order to match the settings of the Materials Project data" (4.1), finite-displacement phonons (MDR Phonon).
- Supervision: E/F/S plus one random Hessian column per structure per step: "effectively selecting one column of the Hessian. This requires only a single Hessian-vector product" (3.2).
- TS metrics: none; crystals at equilibrium. Not found: transition state, saddle, IRC, NEB.
- Connectivity: not found (IRC, downhill, endpoint, intended, connectiv, isomorph, basin).
- Spurious features: not found for minima/intermediates (spurious, unphysical, artifact, multistep). Related: "the non-PFT model shows an imaginary mode around the q -point A" for mp-990448 (Fig. 4).
- Eigenvector alignment: not found (eigenvector, eigenmode, cosine, overlap, leftmost). Band structures compared visually.
- Delta/linear: not found (residual, correction, linear model, least-squares). Fine-tunes full potentials.
- Cost-matched supervision: YES in one ablation, though not labelled so: the same DFT displacement calculations used as plain E/F/S labels or as force constants. "directly fine-tuning on the phonon displacements results in a significantly worse Hessian error (Fig. 3, Table 1)" although the data "contains sufficient information for constructing the full Hessian" (3.2). Table 1 omega_max MAE: base 24 K, fine-tune on displacements 182 K, PFT 12 K. Caveat: "larger energy errors on MDR Phonon data are likely due to a mismatch in energies" (Fig. 3). Coordinate columns only, no directional choice.
- Cost: "adding the HVP loss term incurs a roughly 3\times time and memory cost" (A.7); vs full Hessian "stochastic HVP reduces wall-clock time by approximately 30 \times and peak GPU memory by 90 \times" (A.1).
- Main result: "PFT improves Nequix MP by 55% on average across phonon thermodynamic properties" (Abstract); "from 0.446 to 0.307 \kappa_{\text{SRME}}" (1).
- Limitations: "The evaluations in this work consist mainly of materials at or near equilibrium configurations" (6); without co-training it "worsens RMSD and F1 by 5% and 60% respectively" (4.5); bulk modulus MAE worse, 15.03 to 16.49 GPa (Table A.3).

## 9. Linear ACE, ep.xml

- Title/authors: "Linear Atomic Cluster Expansion Force Fields for Organic Molecules: Beyond RMSE", Dávid Péter Kovács et al.
- Date/venue: J. Chem. Theory Comput. 2021, 17 (DOI 10.1021/acs.jctc.1c00647; printed dates 4 Nov 2021 and 14 Dec 2021).
- Architecture: linear body-ordered ACE, four- or five-body: "the model is linear in its free parameters" (2.1).
- Reference: MD17/rMD17 and ISO17 DFT; 3BPA: "the ωB97X exchange correlation functional" with 6-31G(d) (3.3.1).
- Supervision: E and F: "the loss can be written in a linear least-squares form" (2.4). A force-only variant (ACE F) is also fitted. Hessian: not found.
- TS metrics: none. Not found: transition state, saddle, IRC, Hessian. Nearest: O-H bond breaking and torsion scans (3.1.4), 3BPA dihedral PES (3.3.2).
- Connectivity: not found (IRC, downhill, endpoint, intended, connectiv, isomorph, basin).
- Spurious features: general warning about nonlinear ML models: "Spurious local minima or even wildly wrong atomization energies are par for the course" (1). Own model: "The linear ACE and ANI models can also be prone to hitting holes in the potential at the highest temperatures" (3.1.3); "ACE having too high a peak at" one 3BPA location (3.3.2). No count of extra minima or saddles.
- Eigenvector alignment: not in the body (eigenvector, cosine: not found); frequencies only (Fig. 4). The SI, not in the folder, is said to contain "normal-mode vector analysis of the MD17 models", at minima.
- Delta/linear: LINEAR yes; DELTA/residual no: total energy with an isolated-atom one-body term. Not found: residual, delta, baseline, correction.
- Cost-matched supervision: no. E0 / AVG / F variants differ in one-body term or labels on the same geometries: "using the isolated atom energies for the one-body term gives slightly higher RMS errors but leads to far superior extrapolation" (2.4).
- Cost: "a much smaller basis, e.g., 10K, to take advantage of the submillisecond evaluation times" (3.1.1).
- Main result: "The ACE model achieves the lowest error for all 10 molecules" (3.1.2, normal-mode frequencies); rMD17 average force MAE 8.0 vs 12.8 meV/Å for sGDML (Table 2).
- Limitations: "the steep increase in the number of basis functions as new chemical elements are added to the model" (4); long-range electrostatics missing (4); saturation "showing the limitations of the relatively low-body-order model" (3.1.1).

## 10. Discrepancies noticed while reading (checks by the matrix author, not claims by the papers)

- Hi-MLIP: "(0.0005% Hess of full dataset)" (Fig. 2) does not equal 0.1% of 5%, which is 0.005%.
- Hi-MLIP attributes to the original AlphaNet on HORM a Hessian MAE of 0.415 and an eigenvalue MAE of 3.887 eV/Å^2. HORM Table 1 (validation) lists AlphaNet E-F-H 0.303 and 0.024; 0.415 is HORM's out-of-distribution RGD1 value (Table 2); 3.887 is not in the HORM file. Definitions may differ; do not reuse the improvement factor unchecked.
- PHL: the 35,087 R/TS/P structures "were excluded from training" (3.1), but Appendix B says "80% of the structures were used for training" for the reactant, transition state and product dataset. Eq. 12 defines probes as +/-1 while 3.2 and App. B use Gaussian vectors.
- Rodriguez: rod.xml 3.6 says the E-F-H model "located transition states for both the single-step and multistep chemical reactions", while the same section says concerted processes were split into "sequential multistep processes".
- Rodriguez: Table 2 caption counts all 35,087 structures, the size of the whole dataset, for a set called held-out in the 3.2 heading.
- OCI-NEB: text says "25 reactions" of Baker-Chan, results cover 24 (system 07 absent). The HTML abstract lost percent signs: "a reduction in energy and force calculations of 57while a 31results".
- PHL and OCI-NEB print "August 24, 2026" although their arXiv stamps are Mar/Apr 2026 (probably a rendering date).

## 11. Closing section: which of the six items are explicitly evaluated

1. Basin connectivity: evaluated by IRC endpoint matching in HORM (2505.12447), Hi-MLIP (2603.25373), NewtonNet Hessians (2405.02247 / nnc.xml) and leftmost eigenvectors (2603.21323); the last two classify endpoints by graph isomorphism. Hi-MLIP and leftmost-eigenvector IRCs are stated to be on the ML surface. None of the papers uses downhill relaxation from the saddle to the intended minima as a separate test. Rodriguez, PHL, PFT, OCI-NEB and linear ACE do not test it (OCI-NEB imposes endpoints and compares saddles by RMSD).
2. Artificial intermediates from residual potentials: none of these papers (no paper fits a residual potential). Nearest, qualitative and for full potentials only: Rodriguez (E-F-H NEB "predicted sequential multistep processes"; E and E-F "multiple peaks"), NewtonNet (pre-trained model's "false identification of an energy maximum"), linear ACE (general remark on "Spurious local minima"). No paper counts or systematically relaxes such features.
3. Independently optimised saddle topology: evaluated, in different strengths, by NewtonNet (saddles optimised on the ML PES, reaction-mode sign checked on DFT, then DFT reoptimisation; 10 (QN) and 11 (full Hessian) ML saddles had positive DFT eigenvalues), HORM (MLIP-optimised TSs, IRC plus RMSD and barrier error), Hi-MLIP (MLIP-optimised TSs, IRC success only) and leftmost eigenvectors (NewtonNet PES only). OCI-NEB compares two algorithms' saddles on one surface. No paper reports, in the text read, the full Hessian index (number of negative eigenvalues) of each model saddle on the reference surface.
4. Eigenvector alignment: NewtonNet (cosine similarity of ML vs DFT eigenvectors; nnc.xml MCS 0.828 and 0.839 at TSs) and leftmost eigenvectors (RMS sine 0.47, against NewtonNet, not DFT). OCI-NEB measures dimer-axis vs NEB-tangent alignment, a different quantity. None of the Hessian-SUPERVISED papers (Rodriguez, HORM, PHL, Hi-MLIP, PFT) reports eigenvector alignment in the files read; HORM and Hi-MLIP report eigenvalue MAE only.
5. Linear many-body residual corrections: none of these papers. Linear ACE is a linear many-body model but fits total energies (E and F), not a residual, and uses no Hessian or TS data.
6. Cost-matched directional supervision: none of these papers does it in full (E/F vs directional vs full Hessian at equal reference-calculation cost with physically chosen directions). Partial: PHL (one fixed one-hot vs one fixed random HVP per structure, equal label count), Hi-MLIP (one-column vs Rademacher projection at the same 10^5 Hessian labels), PFT (the same DFT displacement calculations used as E/F/S labels vs as Hessian columns; not called cost-matched). No paper supervises an energy model along eigenvectors or a reaction direction.

Scope caveat: separate SI PDFs and plot-only numbers were not available, so "none" means none in the files read.
