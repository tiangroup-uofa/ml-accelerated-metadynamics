# Literature: established results vs our potential contribution

Sources: search results and the Europe PMC full text of Kovács et al. The PMC web page is behind a
bot check and was not used; the whiteboard (tldraw) page returns only an app shell, so its content was
**not** readable. Items marked "search summary" were not read in full.

## Established

- **Linear ACE (Kovács et al. 2021, J. Chem. Theory Comput. 17, DOI 10.1021/acs.jctc.1c00647; full text
  via Europe PMC PMC8675139).**
  - Energy = sum of site energies, linear in invariant basis functions; ν-correlation products are called
    ν-correlation or (ν+1)-body basis functions. Truncated by correlation order and polynomial degree.
  - Fitted by regularized least squares on energies and forces with weights `w_E`, `w_F`; Tikhonov
    regularization, or rank-revealing QR with a diagonal prior scaling (truncated small singular values).
  - Normal-mode analysis is done on relaxed models (re-optimised geometry per molecule, then vibrational
    analysis); the ACE model has the lowest frequency error across the 10 MD17 molecules.
  - Evaluation time is reported against other models on a per-atom basis (Figure 2).
  - Not found in the extracted passages: fitting to Hessians or use of force-constant data as labels.
- **Hessian data for machine-learned potentials is an active, established topic:**
  - "Does Hessian Data Improve the Performance of Machine Learning
    Potentials?" JCTC 2025 (DOI 10.1021/acs.jctc.5c00402, search summary): reports improvements from adding
    Hessian data, including for reaction pathways and transition states, at higher training cost.
  - HORM, Scientific Data 2025 (search summary): ~1.84 M reactive Hessians (ωB97x/6-31G(d))
    with stochastic row sampling; reports up to 63% lower Hessian MAE and gains in transition-state search
    success.
  - Projected Hessian Learning (arXiv 2603.04523, search summary): supervision by Hessian-vector products.
  - "Analytical ab initio hessian ... for transition state optimization", Nature
    Communications 2024 (search summary): autograd Hessians in saddle searches.
  - "Harnessing Machine Learning to Enhance Transition State Search ...", Advanced Science 2025
    (search summary); Hi-MLIP, arXiv 2603.25373 (search summary) reports better TS search with E/F/H
    training than E/F, especially with scarce data.
- **Search gaps (absence of hits, not proof):** no source found for Hessian rows in a linear ACE/SNAP least
  squares fit, or for Δ-learning corrections of Hessians. Neither search was exhaustive.

## Potential contribution, stated narrowly

1. A linear, scalar-potential **Δ-correction on a frozen foundation MLIP** (MACE-OFF23) trained from
   E + F + H, in which the Hessian rows cost only a linear solve.
2. A transition-state **diagnostic protocol** that separates saddle displacement, eigenvector rotation and
   eigenvalue distortion, and that tests connectivity (does the model saddle join R to P?) rather than
   reporting a barrier from one saddle. This is where our data are distinctive: several energy/force-accurate
   corrections still create spurious intermediates.
3. Comparing HVP and full-Hessian supervision at equal reference-gradient cost for a linear basis.

Items 1 and 3 overlap with the established Hessian-training literature; item 2 is the part we did not find
elsewhere in our search. **None of these claims is supported as a performance improvement here** (see FINDINGS).
Before writing a paper, a full literature search (especially SNAP/MTP/ACE force-constant fits and
Hessian-vector training) is needed; ours was limited to a few searches.
