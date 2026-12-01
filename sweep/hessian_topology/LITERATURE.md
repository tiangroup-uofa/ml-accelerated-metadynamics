# Literature and novelty

Read in full text (arXiv HTML or Europe PMC XML) with quotes in [`LITERATURE_MATRIX.md`](LITERATURE_MATRIX.md): nine distinct papers.
The quoted strings were checked by script against the source files. **Abstract only:** the last three rows below. The review is still incomplete.

| paper | date | model | reference | supervision | TS metrics | connectivity | eigenvectors | residual or linear | relation to this work |
|---|---|---|---|---|---|---|---|---|---|
| Kovács et al., Linear ACE, JCTC 2021 | 2021 | linear ACE | DFT | E, F | none | no | no | linear, total energy | basis and regularisation we use; normal modes at minima only |
| Rodriguez et al., Does Hessian Data Improve…, JCTC 2025 | Mar/Jul 2025 | ANI-type | ωB97XD/6-31G(d) | E; E,F; E,F,H | RMSE on R/TS/P, IRC; one NEB | no (NEB end points fixed) | no | no | **reports Hessian-trained NEBs splitting concerted reactions into "sequential multistep processes"** (qualitative); Hessians helped energies and forces of non-equilibrium structures |
| HORM | May 2025 | AlphaNet, LEFTNet, EquiformerV2 | ωB97x/6-31G(d) | E,F vs E,F,H (row sampling) | intended TSs, RMSD, barrier MAE | IRC end-point match | no (eigenvalue MAE) | no | large positive effect of Hessians on intended TSs (EquiformerV2: 3 → 684) |
| Projected Hessian Learning | Mar 2026 | ANI | ωB97XD/6-31G(d) | HVP probes vs full | none | no | no | no | closest prior art on cheaper curvature labels; probes are random or coordinate axes |
| Hi-MLIP / HINT | Mar 2026 | AlphaNet | ωB97X, GFN2-xTB pre-training | projections of scarce Hessians | TS success, ΔG | IRC end-point match | no | no (transfer, not residual) | fewer Hessian labels suffice; some numbers inconsistent, see matrix §10 |
| NewtonNet Hessians, Nat. Commun. 2024 | 2024 | eMPNN | ωB97X/6-31G* | E, F only | steps, IRC match, DFT re-optimisation | IRC, graph isomorphism | **yes** (mean cosine 0.828, 0.839 at TSs) | no | eigenvector cosine as a metric predates us |
| Leftmost Hessian eigenvectors | Mar 2026 | GotenNet-GA | NewtonNet surface | eigenvectors | intended TSs | IRC on ML surface | **yes** (RMS sine 0.47) | no | direct eigenvector learning; ground truth is an ML surface |
| OCI-NEB | Jan 2026 | (algorithm) | — | — | RMSD to CI-NEB saddle | no | dimer vs tangent only | no | path algorithm; not a fitting paper |
| PFT (phonon fine-tuning) | Jan 2026 | universal MLIPs | PBE phonons | Hessian columns | none | no | no | no | displacement data as *force* labels made phonon errors far worse; opposite of our finding for TS forces, different task |
| Menon, Sanchez Ortega, Drautz, thermodynamic correction layer (arXiv 2610.34551) | Oct 2026 | **linear ACE correction on a foundation potential** | assessed thermodynamics | energies | none | no | no | **linear ACE residual** | abstract only. So "linear ACE residual on a frozen foundation potential" is **not** a new construction |
| Darby et al., Regularity priors for linear ACE (2601.15072) | Jan 2026 | linear ACE | — | E, F | none | no | no | linear | abstract only: priors "eliminate spurious false minima". Directly relevant to our instability |
| Dral et al. (2610.18027) | Oct 2026 | MLPs | — | — | — | — | — | — | abstract only; background |

**What the nine read papers evaluate.** Basin connectivity: yes (IRC end-point matching: HORM, Hi-MLIP, NewtonNet, leftmost eigenvectors). Independently optimised
saddle topology: partly (NewtonNet, HORM, Hi-MLIP). Eigenvector alignment: NewtonNet and leftmost-eigenvector papers only; none of the *Hessian-supervised*
papers reports it. Artificial intermediates from residual (delta) potentials: none (no paper fits a residual); Rodriguez has the qualitative
full-potential analogue. Linear many-body residual with curvature labels: none. Cost-matched directional supervision with physical directions: none in full (PHL, Hi-MLIP, PFT partly).

**Assessment.** Verified as *not* novel: Hessian labels for reactive potentials, HVP labels, eigenvector cosines, linear ACE, linear ACE residual on a
foundation potential, IRC connectivity tests, the idea that regularity priors remove false minima. Plausible gap in the papers read (not a novelty claim):
counting and certifying extra minima and saddles created by a delta correction, and comparing force data with curvature labels for a
linear residual at equal reference cost with leave-group-out selection. A dedicated search and reading of the three abstract-only papers and their citations is needed first.
Numbers quoted above come from [`LITERATURE_MATRIX.md`](LITERATURE_MATRIX.md).
