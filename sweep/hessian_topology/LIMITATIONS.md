# Limitations

1. **Reference.** GFN2-xTB, not DFT. Nothing here is about physical accuracy. No DFT data exist for this reaction in the repository and no
   quantum-chemistry program is installed on the machine used. MACE-OFF23 is not a DFT reference.
2. **One system.** One 16-atom reaction, one baseline (MACE-OFF23 small), one data family. No catalytic, charged or open-shell case.
3. **Small, rattled training data.** 120 base structures (77 + 43) in 14 parent groups; energies spread by about 1 eV. Nearby data can be correlated within a parent, so
   grouped cross-validation is the right unit but still has only 14 groups.
4. **Setting B and C are informed by the TS region.** The B targeted pool has a structure 0.013 Å from the xTB TS, and the C queries lie 0.07–0.11 Å from it. They are calibration and active
   learning, not generalisation, and are never compared with A as if they were.
5. **Finite searches.** Sella starts 11 (full) or 7 (quick), 250 steps. A missing saddle or minimum is not evidence of absence. Quick-mode runs have no IRC-type descent, no NEB
   legs and no conformer scan beyond two, so their connectivity labels are weaker (marked `quick`).
6. **Gate.** Saddles with a forming bond longer than 3.2 Å are outside the registered certification region, so the saddle between the reactant complex and the one-bond minimum is
   recorded but not certified. Full reactant → product paths are therefore labelled "not certified" for the pairwise models; the highest *certified* saddle is given.
7. **Soft reactant complex.** Different relaxed complexes differ by 0–6 kcal/mol, depending on the model; xTB 0.06. Barriers from the complex carry this uncertainty. Fragment-referenced
   numbers are not defined for ACE corrections, whose training contains only C6H10.
8. **Spurious wells far from the data.** The corrections are unconstrained outside the training range. Several models have deep minima at separated geometries (tens of kcal/mol below the
   reactant), so "R" for them is not a chemical reactant and `barrier_from_R` values of such models are meaningless. Scan-referenced energies are given instead where used.
9. **Post-hoc elements.** (i) The anchor set and the anchor arms were added after seeing the wells. (ii) Protocol P1 was written while its first queue ran. (iii) The held-out rule and a first
   ridge rule changed in the earlier study. (iv) Two TS metrics from the earlier study were visible when P2–P5 were written.
10. **Selection uncertainty.** The grouped-CV score is nearly flat over many ridges; 1-SE is one reasonable rule, not the only one, and different ridges within one SE change the sign of the curvature at
    the xTB TS.
11. **Infrastructure.** Several runs were stopped or crashed (nearly full system drive, pagefile growth, Julia evaluator failure for order-1 models). Each was rerun or recorded as failed.
12. **Comparability.** Models were fitted on different amounts and kinds of data by design; only the matched-cost arms are meant to be compared with each other.
