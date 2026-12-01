Every model was searched again with an independent optimiser (Sella, 11 starts × 2 settings for the core models; 7 starts × 1, marked *quick*, for the others). Each certified saddle was followed downhill, and CI-NEB bands were run between minima. xTB is concerted in 22 of 22 runs; its independent NEB band has no interior minimum and its climbing image lies within 0.04 Å of the saddle (7.1 vs 6.9 kcal/mol), although that band did not reach the force tolerance.

::: {.table-scroll}
| model | Sella runs certified / total | distinct saddles (forming C–C, Å; ν, cm⁻¹; above the model's reactant complex, kcal/mol) | extra minima (forming C–C, Å) | one-step R→P saddle | status |
|---|---|---|---|---|---|
| GFN2-xTB | 22 / 22 | 2.32/2.32, −394, 7.0 | none found | yes | concerted |
| raw MACE | 14 / 22 | 1.98/2.03, −738, 37.2 | none found | yes | concerted |
| Delta-B | 20 / 22 | 2.59/2.26, −358, 8.2; 2.00/2.00, −739, 10.7 | 3.30/2.34; 2.27/2.27 | not found | extra minima |
| B+F (near) | 20 / 22 | 2.58/2.27, −349, 11.9; 2.00/2.00, −730, 14.6 | 3.27/2.33; 2.27/2.27 | not found | extra minima |
| B+F+0.1H (near) | 22 / 22 | 2.60/2.28, −362, 11.7; 2.00/2.00, −745, 14.9 | 3.30/2.35; 2.28/2.28 | not found | extra minima |
| B+F+1.0H (near) | 20 / 22 | 2.35/2.59, −163, 5.8; 1.98/1.98, −713, 11.8; 2.56/1.54, −197, 35.4 | 2.40/3.67; 2.36/2.36; 2.91/1.54 | not found | extra minima |
| ACE 3-body, strict (no TS data) (*quick*) | 2 / 7 | 2.61/2.20, −498, 18.3; 1.99/1.99, −852, 9.4 | 2.14/2.14 | not found | extra minima |
| ACE 3-body, strict + 960 random forces (*quick*) | 4 / 7 | 2.03/2.03, −502, 19.0; 2.57/2.20, −481, 28.6 | 2.10/2.10 | not found | extra minima |
| ACE 3-body, TS-informed + 960 random forces (*quick*) | 4 / 7 | 2.49/2.17, −448, n/a | none found | yes | concerted; reactant well unphysical, barrier not meaningful |
| ACE 3-body, TS-informed + full Hessians (*quick*) | 2 / 7 | 2.62/2.20, −450, 16.4; 1.99/1.99, −810, 7.5 | 2.13/2.13 | not found | extra minima |
| ACE 3-body, TS-informed + HVP (*quick*) | 2 / 7 | 1.98/1.98, −917, 16.8 | 2.13/2.13 | not found | extra minima |
| ACE 3-body, TS-informed + anchors (post-hoc) (*quick*) | 3 / 7 | 2.50/2.17, −438, 17.8 | 3.01/2.24 | not found | extra minima |
| ACE 3-body, active learning round 1 (*quick*) | 6 / 7 | 2.50/2.16, −320, n/a | none found | not found | incomplete |
| earlier ACE 3-body E+F (regularised) (*quick*) | 4 / 7 | 3.17/2.45, −423, 6.2; 2.64/2.17, −230, 6.7; 2.45/3.17, −423, 6.2; 2.18/2.77, −82, 6.6 | 3.08/2.20; 2.79/2.18; 2.20/3.08 | not found | extra minima |
:::

[Failed runs are kept with their failure class in `sweep/hessian_topology/results/topo/*.json`; all models are in the [full table](assets/hessian_ace/topology_summary.csv).]{.table-note}

**Away from the data.** Largest correction force (eV/Å) when the path frames are perturbed randomly:

| model | 0 Å | 0.1 Å | 0.2 Å | 0.3 Å |
|---|---|---|---|---|
| earlier ACE 3-body E+F | 2.8 | 6.5 | 1907.7 | 8911.1 |
| earlier ACE 3-body E+F+H | 3.2 | 4.6 | 490.1 | 10379.2 |
| ACE 3-body, grouped-CV ridge | 2.9 | 4.7 | 17.3 | 55.0 |
| ACE 3-body, TS-informed + 960 random forces | 2.8 | 4.4 | 18.0 | 62.3 |
| pairwise | 0.9 | 1.1 | 1.4 | 5.8 |

[Static validation errors did not show these excursions.]{.table-note}
