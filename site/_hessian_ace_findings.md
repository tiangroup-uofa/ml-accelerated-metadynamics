::: {.answers}
::: {}
[Do better energies and forces guarantee the right reaction?]{.q} [Demonstrated]{.tag .demo} No. At the xTB transition state the pairwise Delta-B is within 0.2 kcal/mol of xTB and halves the force error, yet it has no imaginary mode there.
:::

::: {}
[Does the pairwise correction keep the mechanism?]{.q} [Demonstrated]{.tag .demo} No. 12 of 13 pilot pairwise models have an extra symmetric minimum near 2.3 Å, where xTB has its transition state, between two saddles.
:::

::: {}
[Have Hessian labels repaired it?]{.q} [Not demonstrated]{.tag .neg} No completed Hessian-supervised model recovered the reference topology. Matched-frequency error improves with Hessian weight; the bond-forming mode does not come back.
:::

::: {}
[Is the pairwise form a limit?]{.q} [Demonstrated]{.tag .demo} In-sample, yes: pairwise 0.42, ACE 3-body 0.14, ACE 4-body 0.14 eV/Å². In-sample capacity is not generalisation.
:::

::: {}
[Does a lower Hessian error bring back the imaginary mode?]{.q} [Demonstrated]{.tag .demo} Not necessarily; the two move independently in these fits.
:::

::: {}
[Do good validation errors mean a usable surface?]{.q} [Demonstrated]{.tag .demo} No. The large 3-body ACE had the lowest validation error and no usable saddle search.
:::

::: {}
[Is any of this right physically?]{.q} [Pending]{.tag .open} Unknown. DFT reference validation is outstanding.
:::

:::
