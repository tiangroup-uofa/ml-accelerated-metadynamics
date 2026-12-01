::: {.answers}
::: {}
[Is the extra intermediate real on the corrected surface?]{.q} [Demonstrated]{.tag .demo} Yes, independently: Sella, a second saddle method, two downhill methods and NEB legs agree for the core pairwise models. xTB has two imaginary modes at that geometry, so it is not a feature of xTB.
:::

::: {}
[Do extra curvature labels beat extra forces at equal reference cost?]{.q} [Negative]{.tag .neg} Not in these fits. Random forces near the reaction were best in both settings; full Hessians, Hessian–vector products and low-mode labels were worse, and fitting only directional curvature was harmful.
:::

::: {}
[Can more data near the transition state change the topology?]{.q} [Preliminary]{.tag .wip} For the 3-body ACE the extra minimum disappears; for the pairwise form it does not. The result is still not a correct potential: it has unphysical wells at separated fragments.
:::

::: {}
[Is the 3-body ACE curvature determined by the data?]{.q} [Demonstrated]{.tag .demo} No. Over 24 regularisation choices, refits leaving out one fold give a lowest mode anywhere from −826 to 239 cm⁻¹.
:::

::: {}
[Do better energies and forces guarantee the right reaction?]{.q} [Demonstrated]{.tag .demo} No. At the xTB transition state the pairwise Delta-B is within 0.2 kcal/mol of xTB and halves the force error, yet it has no imaginary mode there.
:::

::: {}
[Does the pairwise correction keep the mechanism?]{.q} [Demonstrated]{.tag .demo} No. 12 of 13 earlier pilot pairwise models (11 rerun independently here) have an extra symmetric minimum near 2.3 Å, where xTB has its transition state, between two saddles.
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
