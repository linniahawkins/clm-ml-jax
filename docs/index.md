# CLM-ML-JAX

CLM-ml v2 is the multilayer canopy model developed for the Community Land Model by Gordon
Bonan (Bonan et al. 2021, 2026). CLM-ML-JAX is a JAX version of it: it gives the same results
as the Fortran model ([gbonan/CLM-ml_v2.CHATS](https://github.com/gbonan/CLM-ml_v2.CHATS)) and
adds

- **gradients** of any output with respect to parameters, forcing and initial state, for
  sensitivity analysis and calibration;
- **GPU execution**, and runs from one flux tower up to the whole globe;
- **configuration in four readable files** per experiment, with every setting explained.

The canopy is resolved in layers from the ground to the forcing height, with sunlit and shaded
leaves in each, a roughness-sublayer turbulence closure, leaf photosynthesis and stomatal
optimization coupled to plant hydraulics, and an implicit solution of the air temperature,
humidity and leaf temperature profiles.

CLM-ml v2 prescribes the soil water. As options, the ground can be CLM's (CTSM 5.4),
translated routine by routine and checked against CLM's Fortran: predicted soil water (CLM's
soil hydrology and roots), soil water that freezes and thaws, CLM's snowpack and bare ground
(CLM's bare-soil patch). [What the model contains and how it was checked](checks.md) lists
the tests behind each part; the new physics has been compared with CLM, not yet with
observations.

**Start here:** [Getting started](getting_started.md) runs one day at the CHATS walnut orchard
in a few minutes. Then [your own tower](your_own_tower.md), the
[examples](examples.md) (including gradients), and the [settings reference](reference/settings.md).

```{toctree}
:maxdepth: 2
:hidden:

getting_started
your_own_tower
examples
how_the_model_works
checks
changelog
reference/settings
```

## Citation

Please cite the software ([`CITATION.cff`](repo:CITATION.cff)), the model it translates and,
with predicted soil water, frozen soil, snow or bare ground, CLM:

- Bonan, G. B., Patton, E. G., Finnigan, J. J., Baldocchi, D. D., & Harman, I. N. (2021).
  Moving beyond the incorrect but useful paradigm: reevaluating big-leaf and multilayer plant
  canopies to model biosphere-atmosphere fluxes – a review. *Agricultural and Forest
  Meteorology*, 306, 108435. <https://doi.org/10.1016/j.agrformet.2021.108435>
- Bonan, G. B., Burns, S. P., & Patton, E. G. (2026). Beyond surface fluxes: Observational and
  computational needs of multilayer canopy models – A walnut orchard test case. *Agricultural
  and Forest Meteorology*, 378, 110960. <https://doi.org/10.1016/j.agrformet.2025.110960>
- Lawrence, D. M., Fisher, R. A., Koven, C. D., et al. (2019). The Community Land Model
  version 5: Description of new features, benchmarking, and impact of forcing uncertainty.
  *Journal of Advances in Modeling Earth Systems*, 11, 4245-4287.
  <https://doi.org/10.1029/2018MS001583>. The soil, snow and bare-ground code translates
  CTSM 5.4 (`ctsm5.4.004`, <https://github.com/ESCOMP/CTSM>).

Some snowpack functions were adapted, with permission, from
[gentine/cesm-jax](https://github.com/gentine/cesm-jax), a JAX port of CESM code.

Source code, issues and the development record:
[github.com/linniahawkins/clm-ml-jax](https://github.com/linniahawkins/clm-ml-jax).
