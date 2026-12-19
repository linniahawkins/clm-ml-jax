# Changelog

The changes of each version, newest first. Decision numbers refer to
`docs/design/decisions.md`, open items (O*N*) to `docs/design/open_items.md`.

## Unreleased

Since 0.1.0: CLM's ground below the canopy (CTSM 5.4), as options, and a check of the
software's accuracy. The default configuration is still CLM-ml v2's (prescribed soil water,
decision 226). The new physics was checked against CLM's Fortran and CLM's runs, not
against observations.

### Added

- **Predicted soil water** (`model.yaml` `soil.water: predicted`): CLM's soil hydrology
  (infiltration and runoff, ponded water, the Richards equation with CLM's adaptive
  sub-steps, the water table, drainage), with CLM's roots and root water redistribution
  (`soil.root_conductance`, `soil.root_biomass`, `soil.root_redistribution`; decisions
  131-151, 169).
- **Soil water that freezes and thaws** (`soil.freeze_thaw`, on with predicted soil water):
  supercooled water, the frost table, the perched water table; towers can divide
  precipitation into rain and snow (`forcing.meteorology.snowfall`; decisions 152-167).
- **Excess ice** (`soil.excess_ice`, off by default; decisions 170, 179).
- **CLM's snowpack** (`snow.pack: layers`, on with predicted soil water that freezes): up to
  12 layers, compaction, water, heat solved with the soil, SNICAR-AD albedo (clean snow),
  grain growth, covered fraction, burial of the canopy, Meier's roughness; over snow layers
  the canopy's ground surface is the top layer (decisions 182-207, 223-224).
- **Bare ground** (CLM's bare-soil patch, PFT 0): `pft: not_vegetated` at a tower; always
  present in grid runs; outputs `air_temperature_2m`, `specific_humidity_2m` (decisions
  208-222).
- **Grid runs:** the soil texture of every surface-data layer (`grid.soil_texture`); a start
  from a CLM restart (`initial_conditions.source: clm_restart`; Phase 13).
- **Derivative rules** for the new physics: `numerics.phase_change_derivative`,
  `numerics.soil_overflow_derivative`, `numerics.snow_albedo_derivative`; no derivative
  through grain growth's table (decision 242). Users' table of where derivatives are not
  exact or mislead a calibration: `how_the_model_works.md` sections 6a and 6b.
- **Checks in every run:** Fortran's 15 checks of the implicit flux-profile solution
  (decision 237, O4) and a balance of the canopy's intercepted water (decision 238).
- **Tests:** golden tests of 24 CLM-ml v2 canopy routines from a harness that records the
  Fortran's own CHATS run (decisions 230-235); golden tests of CTSM 5.4's soil, snow and
  bare-ground routines from a harness on CTSM's unit-test framework; derivative tests of
  every soil, snow and bare-ground routine and of the snowpack step in seven regimes; a
  US-UMB winter extract and its gradient test (decision 245); tests that each conservation
  check fires; invariance with the new physics (chunk length, devices).
- Documentation: [What the model contains and how it was checked](docs/checks.md), this
  changelog, the citation of CLM and the acknowledgement of `gentine/cesm-jax`.

### Changed

- With predicted soil water the canopy sees the soil levels weighted by their conductance
  (CLM's root water potential; decision 150); prescribed runs keep CLM-ml v2's weighting.
- Frost or dew forms by the surface temperature after the heat solve (CLM's rule; decision
  220).
- CI installs JAX 0.10.2; the bit-for-bit test runs on Derecho, GitHub's machines compare
  within the round-off sensitivity (decision 228).

### Fixed

- Free convection at a leaf no warmer than the air (conductances 1.7e-9 too large at their
  minimum; decision 234).
- Canopy drip on steps without precipitation was lost; it now falls as rain or snow by the
  air temperature (decision 240).
- Canopy interception counted unused layer slots (decision 146).
- A tower run stopped at the first 31 December (decision 149).

### Known issues

- The top layer's leaf water potential in the May 2007 comparison with CLM-ml v2 correlates
  at 0.99985, below the 0.9999 required (O91).
- A run continued from its end-of-run restart differs from the uninterrupted run (O90).
- Grid runs start without snow (O103); snow on the canopy is CLM-ml's interception store
  (O99); no aerosols in snow (O100); sparse and buried canopies stay canopies (O54).
- Under a leafless forest the snowpack lasts longer than CLM's (O102).

## 0.1.0 (2026-11-24)

CLM-ml v2 in JAX with prescribed soil water: the modernization (experiment folders of four
YAML files, the `clm-ml` command, runs from one tower to the globe, output streams,
restarts), gradients with derivative rules for water stress and the Obukhov length, GPU
optimization, and the documentation site.
