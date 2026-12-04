# Phase 14 plan: a snowpack under the multilayer canopy

Written 2026-12-03, to follow Phase 13 (`git show 5cf9a21:docs/design/soil_completion_plan.md`); branch `phase14/snow`.
**Status: a proposal for after Phase 13. No decision of section 8 is taken.**
The plan follows the method of Phases 10 and 12 (decisions 136, 139-144, 158-163): a code
translation of CLM (`ctsm5.4.004`), each routine equal to CLM's Fortran on idealized
sweeps, then sequences of the whole snowpack over time, with derivatives checked against
finite differences at every step of the work. It also says what a colleague's JAX port of
CLM (`gentine/cesm-jax`, CESM 2.2.2) can contribute (section 3.4).

Contents: 1 summary · 2 what the model does now · 3 what CLM does and what is needed ·
4 what is added to the model · 5 derivatives · 6 testing · 7 order of work ·
8 decisions for the maintainer · 9 risks · 10 what stays out.

---

## 1. Summary

1. **The canopy model was built to sit on CLM's snow.** CLM-ml v2's Fortran, when coupled
   to CLM, takes from CLM the temperature, depth and conductivity of the *first snow/soil
   layer* (`MLCanopyFluxesMod`: `soil_t = t_soisno(snl+1)`), the ground albedo with snow
   (`albgrd`), the leaf area left above the snow (`elai`), and skips canopies buried by snow
   (`filter_exposedvegp`). Its stand-alone soil temperature routine already computes the
   thermal properties of snow layers (Jordan 1991) but solves the soil only. So a snowpack
   enters through interfaces the canopy already has; the canopy's equations do not change,
   only some of their inputs (section 3.3).
2. **What is to be translated** (CTSM 5.4, a vegetated column, no lakes, glaciers, urban,
   crops or hillslopes): new snow and its density; up to 12 snow layers, started, combined,
   divided and capped; water percolating through them; compaction; the snow-covered
   fraction; snow in the heat equation and in the phase change; snow albedo and the solar
   radiation absorbed by each layer (SNICAR); the burial of the canopy; the ground's
   vapour flux from snow. About 3 000 lines of Fortran, and 2 000 more for SNICAR.
3. **The rest of the soil comes first, in Phase 13** (`git show 5cf9a21:docs/design/soil_completion_plan.md`):
   per-level soil on grids, starting grid runs from a CLM restart, excess ice, and the
   defaults. This phase takes only the soil questions snow touches: the canopy's side of
   an icy surface (decision 155, choice 9) and the freezing pond (decision 159, choice 10).
4. **The colleague's port is a second reference, not code to import.** It covers almost
   all of the snow physics, tested bit for bit against CLM5.0's Fortran, but it is of an
   older CLM (several parameters and three routines differ from 5.4; SNICAR was rewritten),
   it is written over all columns with Fortran names and indices rather than in this
   model's column functions, it is not yet made differentiable, and its repository has no
   license. What it gives: worked solutions to the hardest JAX problem here (a variable
   number of snow layers in fixed-size arrays), and an independent check of our
   translation for the routines that did not change (section 3.4).
5. **Snow makes results discontinuous.** Layers appear, merge and split at thresholds; the
   derivative exists between these events and not across them, as for the water table's
   level. Gradients flow through the layers' values, never through their number.
6. **Size.** About twice Phase 12.
   SNICAR is a sub-phase of its own (14.5) and could be a phase of its own (choice 4).

---

## 2. What the model does now

| | Now (`soil.water: predicted`, `soil.freeze_thaw: true`) |
|---|---|
| Snowfall | grids: CLM's division of precipitation; towers: optional (`forcing.meteorology.snowfall: by_temperature`, decision 165) |
| Snow on the canopy | CLM-ml's interception: one store of water for rain and snow (CLM5's interception fraction); no unloading; no effect on leaf optics |
| Snow on the ground | a store of water (`SoilState.snow`, CLM's `h2osno_no_layers`; decision 153) melted by the top soil level's heat; no albedo, no covered fraction, no insulation, no sublimation, no depth |
| Ground surface in the canopy solution | one ground temperature `tg`; ground heat flux `gsoi = tk (tg − T₁)/dz₁` into the top soil level; albedo of the soil (`soil.soil_albedo`); emissivity 0.96; humidity of the soil pores (CLM-ml's); latent heat of vaporization (decision 155); ground roughness 0.01 m |
| Soil temperature | CLM-ml's heat diffusion of the soil levels with `gsoi` at the top, then CLM's phase change (decision 159) |
| Canopy | all plant area active; never buried |

Without `freeze_thaw` snow enters the soil as liquid at once (decision 145); with
prescribed soil water snow on the ground is discarded (CLM-ml v2).

---

## 3. What CLM does, and what is needed

### 3.1 Routine by routine

**T** translate · **P** translate, the colleague's port as a second reference (the routine
is the same in CLM5.0 and 5.4) · **C** a choice of section 8 · **N** not needed.

| # | Routine (CTSM 5.4 module) | What it does | |
|---|---|---|---|
| 1 | `UpdateQuantitiesForNewSnow`, `NewSnowBulkDensity`, `UpdateState_AddNewSnow` (SnowHydrologyMod) | density of new snow (Slater 2017 with wind), snow depth, the store `h2osno_no_layers`; `snomelt_accum` (new in 5.4) | P, with 5.4's `snomelt_accum` |
| 2 | `InitializeExplicitSnowPack` and helpers | the first snow layer when the snow is 1 cm deep | P |
| 3 | `SnowWater`, top-layer fluxes, percolation, thickness adjustment | liquid water through the layers; dew, frost, evaporation, sublimation at the top layer; outflow to the soil | P |
| 4 | `SnowCompaction`, `OverburdenCompactionVionnet2012`, `WindDriftCompaction` | destructive metamorphism, overburden, wind drift | P, with 5.4's parameters (`upplim_destruct_metamorph` 250, `ceta` 358) |
| 5 | `CombineSnowLayers`, `Combo`, `DivideSnowLayers`, `ZeroEmptySnowLayers` | keep layers between their minimum and maximum thickness; remove the pack when it is gone | P |
| 6 | `SnowCapping` (without tracers, `reset_snow` off) | snow above 10 000 mm leaves as runoff | P (needed only on glaciers in practice; translated for completeness) |
| 7 | `SnowCoverFractionSwensonLawrence2012Mod` | the snow-covered fraction from the snow's depth and its history (accumulation, melt) | P |
| 8 | snow layers in `SoilThermProp` | conductivity (Jordan 1991, or Sturm 1997 in `clm6_0`) and heat capacity of snow | T; the Jordan form is in CLM-ml v2's copy; C (choice 5) |
| 9 | snow layers in the heat equation | the snow layers above the soil levels in one tridiagonal solve, solar radiation absorbed in each layer as a source | C (choice 3): CLM-ml's solve extended (recommended) or CLM's |
| 10 | snow layers in `Phasechange_beta` | melt and refreeze in each snow layer; replaces the store's melt of decision 153 when there are layers | T (the routine is already called in place by the harness, decision 158) |
| 11 | `PhaseChangeH2osfc` | the pond freezes into the bottom snow layer | C (choice 10) |
| 12 | `SNICAR_RT` (SnowSnicarMod, SNICAR-AD in 5.4), `SnowAge_grain`, optics tables | snow albedo per band, direct and diffuse, and the solar radiation absorbed by each layer; grain size growth | T (5.4 rewrote it; the port is of the older solver); C (choice 4) |
| 13 | snow part of `SurfaceAlbedo` | ground albedo = soil and snow weighted by the covered fraction | T |
| 14 | snow part of `SurfaceRadiation` | absorbed solar radiation divided among the snow layers | T |
| 15 | `CalculateSurfaceHumidity`, latent heat in `BiogeophysPreFluxCalcs` | humidity at the snow surface (saturation over the top layer); heat of sublimation | C (choice 9) |
| 16 | snow part of `SoilFluxes` | the ground's vapour flux from the snow's top layer, with 5.4's limit on snow evaporation | T |
| 17 | ground emissivity | 0.96 soil, 0.97 snow, weighted by the covered fraction | T |
| 18 | ground roughness over snow | ZengWang2007: 0.0024 m; `clm6_0` (Meier 2022): from `snomelt_accum` | C (choice 8) |
| 19 | burial in `SatellitePhenology` | the leaf and stem area above the snow (`elai`, `esai`); for grasses and crops 5.4 changed the burial depth | C (choice 6) |
| 20 | canopy snow (`CanopyHydrologyMod`: `snocan`, unloading; `fcansno` in leaf optics) | snow on leaves separate from liquid; unloading by wind and warmth | C (choice 7) |
| – | aerosols in snow (deposition, scavenging) | | C (choice 4): none at towers |
| – | excess ice; lakes, glaciers, urban, crops, hillslopes, wetlands | | N (section 10) |

### 3.2 CLM's order within a step, with the new calls

1. new snow on the ground (CLM: before the fluxes): density, depth, covered fraction, the
   first layer if 1 cm is reached;
2. albedo (CLM: at the end of the step before): soil and SNICAR, weighted;
3. the canopy's sub-steps, the ground being the top snow layer where there are layers;
4. heat: snow and soil temperature, then the phase change of snow and soil;
5. the ground's vapour flux divided among snow, soil liquid and soil ice;
6. snow water: top-layer fluxes, percolation, compaction, combine, divide, capping;
   meltwater to the soil;
7. soil hydrology, as now.

Where the order cannot be CLM's: as in decision 164, the snow that reaches the ground is
known only after the canopy's sub-steps (interception is inside them), so the step's
snowfall joins the pack after the fluxes, not before. To be measured against CLM's order
in the sequences of 14.4.

### 3.3 Where CLM's snow meets CLM-ml's canopy

- **One ground surface or fractional snow.** CLM (default `use_subgrid_fluxes = .true.`)
  computes the fluxes of the snow-covered part and the bare part with their own
  temperatures. CLM-ml's flux-profile solution has one ground temperature. CLM's own
  option `use_subgrid_fluxes = .false.` (used on lakes) treats a ground with snow as
  wholly snow-covered for the fluxes (`frac_sno_eff = 1`), the albedo still weighted by the
  covered fraction. That option fits CLM-ml's one ground temperature and CLM-ml v2's
  interface exactly (choice 2).
- **The ground heat flux** goes into the top snow layer (`tk`, `dz` of that layer, as
  CLM-ml v2 passes them), and the heat equation carries it down through snow into soil.
- **Albedo and absorbed solar radiation.** The canopy's two-stream solution already takes
  the ground's direct and diffuse albedo per band. It gives the solar radiation absorbed by
  the ground, which SNICAR's absorption profile divides among the snow layers and the top
  soil level.
- **Burial.** CLM reduces leaf and stem area by the fraction of the canopy's height under
  snow and drops buried canopies from the canopy calculation. In the multilayer canopy a
  buried canopy still needs a defined state (choice 6).
- **Snow without layers** (under 1 cm): CLM's store, as now (decision 153), with the
  covered fraction that CLM gives it.

### 3.4 What the colleague's port contributes

| | Use |
|---|---|
| Fixed-size snow arrays with a layer count per column (`snl`), masks, shifts for combining and dividing; no Python loops over columns | the pattern to follow; already proven bit for bit against Fortran |
| Routines unchanged between 5.0 and 5.4 (rows marked P) | a cross-check: the same inputs through their function and ours, in a probe in scratch, besides our CTSM harness |
| Their band-matrix soil temperature with snow and pond | a reference if choice 3 takes CLM's solve |
| Their SNICAR | not useful: 5.4's solver is a different one |
| Parameters | not used: CLM5.0's values; ours come from `ctsm60_params` through `params.yaml` |
| Code | not copied without the colleague's agreement (no license in the repository); if copied, rewritten into this model's column functions, 0-based levels and named tuples (decision 138) |

Differences between 5.0 and 5.4 in the snow routines, from a routine-by-routine diff of
the two Fortran trees: compaction parameters, grain-growth parameters, `snomelt_accum`,
the Sturm 1997 conductivity, the snow evaporation limit in `SoilFluxes`, the burial of
grasses and crops, the Meier 2022 ground roughness, and SNICAR (rewritten).

---

## 4. What has to be added to the model

**Option** (`model.yaml`, static): `soil.snow: store | layers`, default `store` (today's
model, bit for bit). `layers` requires `soil.water: predicted` and `soil.freeze_thaw:
true`, because snow needs both phase change and a soil that takes meltwater.

**State** (`SoilState`, or a `SnowState` beside it): 12 snow slots of liquid, ice,
temperature, thickness, depth and grain radius; the number of layers; snow depth, the
store, the covered fraction's history (`int_snow`, `swe_old`), `snomelt_accum`. Restart
format 10.

**Inputs:** SNICAR's optics table (`snicar_optics_5bnd_c013122.nc`), read once like the
psihat table and passed to the compiled program as data (CLAUDE.md: data never trigger
compilation). Wind speed and air temperature at the reference height for new snow density
and unloading (already in the forcing).

**New code** (pure functions of one column, decision 138):
- `processes/snow.py`: new snow, layers (start, combine, divide, zero), percolation,
  compaction, capping;
- `processes/snow_cover.py`: Swenson and Lawrence (2012);
- `processes/snow_albedo.py`: SNICAR-AD, grain size;
- `processes/soil.py`: snow thermal properties; the heat solve with snow layers; the phase
  change for snow layers;
- `processes/surface_runoff.py`: the vapour flux divided with snow;
- `step.py`: the order of 3.2; the ground's inputs to the canopy (3.3).

**Parameters** (`params.yaml`, from CLM's file through `clm-ml params`): the snow
parameters of `ctsm60_params` (compaction, grain growth, unloading if choice 7, new snow
density). PFT parameters unchanged unless choice 6 needs canopy bottom heights (open item
O11).

**Outputs:** snow water, depth, covered fraction, layer count, per-layer temperature and
density (optional stream), snow melt, sublimation, albedo of the ground, buried fraction.

**Unchanged:** CHATS and every run with `soil.snow: store`, bit for bit; the `.out` writer.

---

## 5. Derivatives

- **Layer number is data, not shape.** 12 slots always computed; masks keep empty slots
  out (as levels below bedrock now). The number of layers changes in jumps; gradients pass
  through layer values only, and finite-difference checks avoid steps where layers change
  (the method of decision 147: two step sizes, compare no closer than they agree).
- **Combining and dividing** is a sequence of pairwise operations over the slots: a
  `lax.scan` or unrolled masked passes, never index scatters into a scan's carry
  (CLAUDE.md). The port's divisions on empty slots (`Combo`: heat over mass) need safe
  denominators so that hidden branches give no NaN gradients.
- **Powers and exponentials with parameter exponents** (new snow density, compaction,
  grain growth, Sturm's conductivity): bases that cannot be zero or negative.
- **SNICAR-AD**: a fixed sequence of adding-doubling operations, no iteration (the older
  solver's retry loop is gone; to confirm in 14.1).
- **The zero curtain:** a melting snowpack sits at 0 °C; its temperature has no
  sensitivity, its mass carries it (as for freezing soil, decision 166).
- Each sub-phase ends with finite-difference checks of its functions; the whole-model
  gradient tier gains a snow case (14.7).

---

## 6. Testing

### 6.1 Routines against CLM's Fortran

The CTSM harness of Phase 10 (`tests/fortran_validation/ctsm_harness/`). CTSM's unit-test
build already includes `SnowHydrology_test`, so `SnowHydrologyMod` builds there; SNICAR
needs its optics file and its module in the build (probe 14.1). Sweeps: snowfall from
nothing to heavy, warm and cold, windy and calm; packs of 0 to 12 layers, thin and thick,
wet and dry, at the thresholds of combining and dividing; melt, refreeze, rain on snow;
solar zenith angles and grain radii for SNICAR. Each golden test checks that its sweep
reaches every branch.

### 6.2 Cross-check with the colleague's port

For the routines marked P: the same inputs (CLM5.0 parameters set to 5.4's where they
differ) through their function and ours, in a probe in scratch. Not a committed test
(their code is not a dependency).

### 6.3 Properties that need no reference

- water: snowfall = change of the pack + melt to the soil + sublimation + capping, to
  round-off, every step; the column's balance with snow;
- energy: ground heat flux + solar absorbed in the snow = change of heat + heat of fusion;
- a pack that never forms: `layers` equals `store` bit for bit (CHATS, US-MMS summer);
- padded patches and empty slots change nothing.

### 6.4 Sequences against CLM

As decisions 144 and 162: the snow routines of CLM run in CLM's order over idealized
winters (accumulation, mid-winter rain, spring melt), driven by given fluxes, beside ours.

### 6.5 Coupled runs

A snowy tower beside a CLM run at the same place (choice 12), US-MMS's winters again (to
see what the snowpack changes in Phase 12's frozen soil), and the 1° globe in January.
Judged, as before, by agreement with CLM where the physics is CLM's, and by the size of
the differences where the canopy coupling differs.

---

## 7. Order of work

| Step | Content | Ends with |
|---|---|---|
| 14.0 | Branch: stack on `phase12/frozen_soil`, or start from `main` after the maintainer merges Phases 10-12 (choice 14) | |
| 14.1 | Probes, no model code: harness builds of `SnowHydrologyMod`, SNICAR and its optics file; the CLM settings of the CLM run to compare against; the colleague's functions callable from a probe without installing anything; a canopy with all plant area buried | a short report and the section 8 choices settled |
| 14.2 | Snow state and layers: new snow, first layer, combine, divide, zero, capping | golden tests; derivative checks |
| 14.3 | Snow water: top-layer fluxes, percolation, compaction, covered fraction | golden tests; cross-check; derivative checks |
| 14.4 | Heat: snow thermal properties, the heat solve with snow layers, the phase change of snow layers; sequences against CLM | golden tests; energy and water checks; sequences |
| 14.5 | SNICAR-AD and grain size; ground albedo; absorption by layer | golden tests; derivative checks; cost on a tower and the GPU |
| 14.6 | Into the model: option, state, restart 9, order of the step, the ground's inputs to the canopy, burial, outputs, parameters | regression bit for bit for `store`; snow tests (`tests/regression/test_snowpack.py`) |
| 14.7 | Derivatives through the model; timing test (more than ~1.5× slower is discussed) | gradient tier with a snow case; GPU tier |
| 14.8 | Coupled runs (6.5) | a decision recording the results |
| 14.9 | Close: documents, decisions, open items | all tiers |

---

## 8. Decisions for the maintainer

| # | Choice | Options | Recommendation |
|---|---|---|---|
| 1 | Where the snowpack is allowed | `soil.snow: layers` only with predicted soil water and `freeze_thaw`; or also with prescribed water | only with both: meltwater needs a soil that takes it, snow needs phase change |
| 2 | The ground surface | (a) one ground surface: CLM's `use_subgrid_fluxes = .false.` (snow, when present, covers the ground for the fluxes; albedo weighted by the covered fraction); (b) CLM's default fractional fluxes, two ground temperatures in the canopy solution | (a): CLM's own option and CLM-ml v2's interface; (b) changes the canopy's equations and could follow later. Thin patchy snow is where they differ most |
| 3 | The heat solve | (a) CLM-ml's soil solve extended with snow layers on top, the ground heat flux into the top layer (as decision 159 did for the phase change); (b) CLM's `SoilTemperature` with its surface feedback and pond layer | (a) |
| 4 | Snow albedo | (a) SNICAR-AD as in 5.4, without aerosols at towers (deposition as a later option); (b) a phase for SNICAR alone after a snowpack phase, with a temporary simpler albedo | (a), as its own sub-phase |
| 5 | Snow conductivity | Jordan 1991 (CLM5, CLM-ml v2's copy) or Sturm 1997 (`clm6_0`) | an option with both; default the setting of the CLM run we compare against |
| 6 | Burial of the canopy | (a) CLM's: leaf and stem area scaled by the fraction above the snow, the profile's shape kept; (b) the canopy layers below the snow surface removed; and what a wholly buried canopy computes | (a), with a minimum plant area for a buried canopy (probe 14.1); trees are rarely buried |
| 7 | Snow on the canopy | CLM-ml's one store (now) or CLM's separate snow with unloading and its effect on leaf optics | keep CLM-ml's in this phase; an open item |
| 8 | Ground roughness over snow | CLM-ml's 0.01 m (now), CLM's 0.0024 m, or Meier 2022 | CLM-ml's in this phase (it is the roughness under a canopy); record the departure |
| 9 | Humidity and latent heat at an icy surface (reopens decision 155) | CLM's: saturation over the top snow layer, heat of sublimation over snow and ice; or CLM-ml's | CLM's for snow (needed for a snowpack to sublimate); and the same for frozen soil, for consistency |
| 10 | Freezing pond | stays liquid (decision 159) or CLM's `PhaseChangeH2osfc` into the bottom snow layer | stays liquid; an open item |
| 11 | The colleague's code | reference and cross-check only; or copy parts with permission | reference and cross-check; ask the colleague whether they would mind us copying parts, and tell them of the 5.4 differences |
| 12 | Evaluation site | a snowy tower with a CLM run beside it: US-UMB (deciduous, Michigan; a branch `add-us-umb-site` exists), US-NR1 (subalpine conifers, deep snow), or another | the maintainer's; US-NR1 for deep snow under a canopy |
| 13 | Excess ice with snow | done in Phase 13; here only its interaction with snow layers (none in CLM beyond the heat solve) | – |
| 14 | Branch | after Phase 13 | – |

---

## 9. Risks

- **Size.** About twice Phase 12. SNICAR alone is a third of it.
- **Round-off sensitivity.** Layer thresholds, like the phase change (O94), turn last-bit
  differences into different layerings: runs with snow will likely not meet the noise-twin
  tolerance; a regression policy for snow runs as for freezing soil.
- **Cost.** 12 more levels per patch and SNICAR each step (CLM computes albedo hourly);
  memory on the GPU globe. Measured in 14.5 and 14.7.
- **The one-surface choice** differs from CLM most for thin, patchy snow, the commonest
  snow on the globe.
- **A buried canopy** may need a change in how the canopy handles zero plant area.
- **The harness** may not build SNICAR as easily as `SnowHydrologyMod`.

---

## 10. What stays out

Out of this phase: lakes, glaciers, urban, crops and irrigation, hillslopes, wetlands,
aerosol deposition, canopy snow (choice 7), the freezing pond (choice 10). The soil items
are in Phase 13's plan; O90 and O94 remain open items.
