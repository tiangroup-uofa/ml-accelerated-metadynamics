# DFT reference plan (templates only; nothing here has been run)

**Audit (30 Nov 2026).** No quantum-chemistry program is installed on the machine used here (ORCA, Gaussian, Psi4, NWChem, CP2K, Q-Chem, Molpro,
Turbomole, DFTB+, GAMESS, PySCF, GPAW: none found). The repository has no DFT data for this reaction, documents no HPC workflow,
and no group-approved level of theory for it (Gaussian appears only in the Sn-β study, as a parser waiting for data). No credentials were looked for
and no jobs were submitted. MACE-OFF23 is trained on DFT but is not a DFT reference.

**What is needed, in order**

| step | structures | calculation | purpose |
|---|---|---|---|
| 1 | butadiene, ethylene, product | optimisation + frequencies | fragments are stiffer references than the soft complex |
| 2 | TS (xTB start) | TS optimisation + frequencies, then IRC | position, order, imaginary mode, connectivity |
| 3 | reactant complex | optimisation + frequencies | complex-referenced barrier; expect soft modes |
| 4 | `path_scan_08, 09, 11, 12` | energy + gradient | off-stationary forces near the TS |
| 5 | TS, product, one path frame | full Hessians (from steps 1-2 plus one extra) | curvature labels |
| 6 | Delta-B and ACE extra minima | optimisation | does any of them survive on the DFT surface? |

Start with a small double-zeta calculation to check cost, then the agreed level. Discuss with the group: functional (MACE-OFF23's own training
level would isolate MACE's fitting error; a different functional tests accuracy), dispersion, basis, whether counterpoise matters for the complex.
Placeholders `{METHOD} {BASIS} {NPROCS} {MAXCORE_MB} {MEM}` must be filled in.

Two different questions, never interchangeable: **MACE → xTB fidelity** (this study) and **MACE → DFT accuracy** (needs these data).
