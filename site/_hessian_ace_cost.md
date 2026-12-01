::: {.table-scroll}
| evaluation (16 atoms) | median time (ms) |
|---|---|
| MACE-OFF23 small, energy + forces | 49.9 |
| linear ACE 3-body correction (250 functions), energy + forces, added on top | 0.6 |
| MACE + ACE, energy + forces | 50.5 |
| MACE Hessian (autodiff) | 2955.1 |
| ACE correction Hessian (central differences) | 31.3 |
| GFN2-xTB energy + gradient, command line, includes process start | 63.8 |
:::

[Intel i7-11700F, 8 threads, float64, CPU only; median of 3–10 repeats with slightly perturbed geometries so that no result is cached. No confidence interval was measured and one molecule was timed, so read these as about 1 ms on top of about 50 ms. The correction is added to MACE; it does not replace it or make it faster.]{.table-note}
