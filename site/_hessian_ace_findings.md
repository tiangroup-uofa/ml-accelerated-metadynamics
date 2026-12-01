::: {.answers}
::: {}
[Is the extra intermediate real on the corrected surface?]{.q} [Demonstrated]{.tag .demo} Yes, independently: Sella, a second saddle method, two downhill methods and NEB legs agree for the core pairwise models. On xTB that geometry has forces up to 0.7 eV/Å and two imaginary modes, so it is not an xTB minimum.
:::

::: {}
[Do extra curvature labels beat extra forces at equal reference cost?]{.q} [Negative]{.tag .neg} Not in these fits. Extra random-displacement forces gave the lowest held-out force error in both settings; full Hessians, Hessian–vector products and low-mode labels did not match them, and fitting only directional curvature was harmful. The held-out structures are themselves random displacements, which favours that arm, and this is one reaction.
:::

::: {}
[Can more data near the transition state change the topology?]{.q} [Preliminary]{.tag .wip} For the 3-body ACE the extra minimum disappears; for the pairwise form it does not. The result is still not a correct potential: it has unphysical wells at separated fragments.
:::

::: {}
[Is the 3-body ACE curvature determined by the data?]{.q} [Demonstrated]{.tag .demo} No. Over 24 regularisation choices, refits leaving out one fold give a lowest mode anywhere from −826 to 239 cm⁻¹.
:::

::: {}
[Do better energies and forces guarantee the right reaction?]{.q} [Demonstrated]{.tag .demo} No. At the xTB transition state the pairwise Delta-B is within about 0.2 kcal/mol of xTB and more than halves the force error, yet it has no imaginary mode there. (Delta-B is not stationary at that geometry.)
:::

::: {}
[Does the pairwise correction keep the mechanism?]{.q} [Demonstrated]{.tag .demo} No. 12 of 13 earlier pilot pairwise models (9 of the 13 were rerun independently, all 9 with the same pattern) have an extra symmetric minimum near 2.3 Å, where xTB has its transition state, between two saddles.
:::

::: {}
[Have Hessian labels repaired it?]{.q} [Not demonstrated]{.tag .neg} No completed Hessian-supervised model recovered the reference topology. Matched-frequency error improves with Hessian weight; the bond-forming mode does not come back.
:::

::: {}
[Is the pairwise form a limit?]{.q} [Demonstrated]{.tag .demo} In-sample, yes: pairwise 0.42, ACE 3-body 0.14, ACE 4-body 0.14 eV/Å². In-sample capacity is not generalisation.
:::

::: {}
[Does a lower Hessian error bring back the imaginary mode?]{.q} [Demonstrated]{.tag .demo} Not necessarily. In the pilot fits the Hessian error fell with Hessian weight while the imaginary mode did not return.
:::

::: {}
[Do good validation errors mean a usable surface?]{.q} [Demonstrated]{.tag .demo} No. Among the energy-and-force fits the large 3-body ACE had the lowest validation force error, yet none of its saddle searches reached a certified saddle.
:::

::: {}
[Is any of this right physically?]{.q} [Pending]{.tag .open} Unknown. DFT reference validation is outstanding.
:::

:::
