# Phase 14 plan: a snowpack under the multilayer canopy

Revised 2026-12-04 (first draft 2026-12-03, in git history: `git show 797ee6b:docs/design/snow_plan.md`).
Branch `phase14/snow` from `main`. **Status: the choices of section 10 were settled with the
maintainer on 2026-12-04 (decisions 182-192); 14.1-14.9 done: Phase 14 closed 2026-12-05 (section 13; decisions 193-204).**

The method is that of Phases 10 and 12 (decisions 136, 138, 139-144, 158-163): a code
translation of CLM (`ctsm5.4.004`), each routine equal to CLM's Fortran on idealized sweeps,
then the whole snowpack over time beside CLM's routines, with derivatives checked against
finite differences at every step of the work. What is new in this revision: the colleague's
JAX port of CLM (`gentine/cesm-jax`) is used as a **starting point for code**, not only as a
cross-check, and the plan says routine by routine what it gives, what has to change, and what
it takes to make it differentiable.

**What changed from the first draft:**
- A routine-by-routine comparison of CLM5.0 (the port's CLM) and CTSM 5.4 (ours), with
  comments and spaces ignored (section 4.2). Snow hydrology barely changed; SNICAR, the soil
  temperature and the ground fluxes changed a lot.
- The port's code was read for this plan: how it holds a variable number of layers in
  fixed-size arrays, and where it would give wrong (NaN) or empty derivatives (section 7.2).
- CTSM 5.4's snow albedo solver was read: it has no iteration, but it reads its optical tables
  at a *rounded* grain size, so the albedo has no derivative with respect to the grain size.
  A derivative rule is added (section 7.4, decision 191).
- The order of work is now: adapt, make safe for derivatives, verify against CTSM 5.4 (section 9).

Contents: 1 summary · 2 what the model does now · 3 what CLM does · 4 the colleague's port ·
5 how snow enters this model · 6 what is added · 7 derivatives · 8 testing · 9 order of work ·
10 decisions · 11 risks · 12 what stays out · 13 what the probes of 14.1 found.

---

## 1. Summary

1. **The canopy model was built to sit on CLM's snow.** CLM-ml v2, coupled to CLM, takes
   the temperature, depth and conductivity of the *first snow or soil layer*
   (`MLCanopyFluxesMod`: `soil_t = t_soisno(snl+1)`), the ground albedo with snow, the leaf
   area above the snow (`elai`), and skips buried canopies (`filter_exposedvegp`). Its soil
   temperature routine solves the soil only, with the ground heat flux at the top. So a
   snowpack enters through interfaces the canopy already has; the canopy's equations do not
   change, only some of their inputs.
2. **What is translated** (CTSM 5.4, a natural vegetated column): new snow and its density;
   up to 12 snow layers, started, combined, divided and capped; water percolating through
   them; compaction; the snow-covered fraction; snow in the heat equation and the phase
   change; snow albedo and the sunlight absorbed in each layer (SNICAR-AD); grain growth; the
   burial of the canopy; the ground's vapour flux from snow.
3. **The colleague's port covers most of it, for CLM5.0.** Its snow hydrology (about 900
   lines of JAX, equal to CLM5.0's Fortran to the last bit or to 1e-13) is, in arithmetic,
   CTSM 5.4's: 5.4 only moved six constants into the parameter file, changed one threshold,
   and added one diagnostic (section 4.2). That module, the snow-covered fraction and grain
   growth can be adapted rather than translated. SNICAR (rewritten in 5.4), the heat solve
   (ours is CLM-ml's) and the coupling to the multilayer canopy are new work.
4. **Adapting is not copying.** The port is written over all columns at once with Fortran
   names, CLM's level numbers, configuration read from its own namelist when imported, and
   parameters as fixed Python numbers. It was never made differentiable. Every function
   taken from it is rewritten into this model's form (decision 138), and every one gets
   derivative fixes (section 7.2). CTSM 5.4's Fortran stays the authority; the port is a
   second, independent check.
5. **Snow makes results jump.** Layers appear, merge and split at thresholds; the derivative
   exists between these events and not across them, as for the water table's level.
   Gradients flow through the layers' values, never through their number.
6. **Permission.** The colleague has agreed to the use of the port (decision 182); it is
   credited in the documentation and the decision register. Its repository has no licence
   file (checked 2026-12-04, commit `28bac06`).

---

## 2. What the model does now

| | Now (`soil.water: predicted`, `soil.freeze_thaw: true`) |
|---|---|
| Snowfall | grids: CLM's division of precipitation; towers: optional (`forcing.meteorology.snowfall: by_temperature`, decision 165) |
| Snow on the canopy | CLM-ml's interception: one store of water for rain and snow; no unloading |
| Snow on the ground | a store of water (`SoilState.snow`, CLM's `h2osno_no_layers`; decision 153) melted by the top soil level's heat; no albedo, no covered fraction, no insulation, no sublimation, no depth |
| Ground surface in the canopy solution | one ground temperature; ground heat flux into the top soil level; soil albedo; emissivity 0.96; CLM-ml's pore humidity; heat of vaporization (decision 155); roughness 0.01 m |
| Soil temperature | CLM-ml's heat diffusion of the soil levels, then CLM's phase change (decision 159) |
| Canopy | all plant area active; never buried |

---

## 3. What CLM does

### 3.1 Routine by routine

Source: **A** adapt the port's function (the routine is unchanged, or changed only in
constants, between CLM5.0 and 5.4); **T** translate from 5.4 (the port's version is a
reference); **O** extend our own translation; **C** a choice of section 10.

| # | Routine (CTSM 5.4) | What it does | Source |
|---|---|---|---|
| 1 | `NewSnowBulkDensity`, `UpdateQuantitiesForNewSnow`, `UpdateState_AddNewSnow` | density of new snow (Slater 2017, with wind), snow depth, the store; `snomelt_accum` (5.4) | A |
| 2 | `InitializeExplicitSnowPack` | the first layer once the snow is 1 cm deep | A |
| 3 | `SnowWater`: top-layer fluxes, percolation, thickness adjustment | dew, frost, sublimation at the top; liquid water down through the layers; outflow to the soil | A |
| 4 | `SnowCompaction`, `OverburdenCompactionVionnet2012`, `WindDriftCompaction` | destructive metamorphism, overburden, wind drift | A (5.4's constants from the parameter file) |
| 5 | `CombineSnowLayers`, `Combo`, `DivideSnowLayers`, `ZeroEmptySnowLayers`, `MassWeightedSnowRadius` | layers kept between their minimum and maximum thickness; the pack removed when too thin | A |
| 6 | `SnowCapping` | snow above 10 000 mm leaves as runoff | A (threshold 1e-3 in 5.4) |
| 7 | `SnowCoverFractionSwensonLawrence2012Mod` | covered fraction from depth and history (accumulation, melt) | A |
| 8 | snow in `SoilThermProp` | conductivity (Sturm 1997, `clm6_0`) and heat capacity of snow | O (decision 183) |
| 9 | snow in the heat equation | snow layers above the soil levels in one tridiagonal solve; sunlight absorbed in each layer as a source | O (decision 185) |
| 10 | snow in `Phasechange_beta` | melt and refreeze in each snow layer | O (our translation of 5.4's routine, decision 159, with its snow-layer branches added) |
| 11 | `PhaseChangeH2osfc` | the pond freezes into the bottom snow layer | not in this phase (decision 188) |
| 12 | `SNICAR_RT` (adding-doubling in 5.4), `SnowOptics_init` | snow albedo per band, direct and diffuse; sunlight absorbed by each layer | T (decision 186) |
| 13 | `SnowAge_grain`, `FreshSnowRadius` | grain growth (dry, wet, refreezing), fresh snow radius | A (5.4's constants from the parameter file) |
| 14 | snow in `SurfaceAlbedo`, `SurfaceRadiation` | ground albedo of soil and snow weighted by the covered fraction; absorbed sunlight divided among the layers | T |
| 15 | `CalculateSurfaceHumidity`, latent heat in `BiogeophysPreFluxCalcs` | humidity and latent heat at a snow or frozen surface | T (decision 190) |
| 16 | snow in `SoilFluxes` | the ground's vapour flux from the top snow layer, 5.4's limit on snow evaporation | T |
| 17 | ground emissivity | 0.97 over snow, weighted by the covered fraction | T |
| 18 | ground roughness over snow (`FrictionVelocityMod`) | `clm6_0`: Meier 2022 from `snomelt_accum` | T (decision 189) |
| 19 | burial (`SatellitePhenology`: `elai`, `esai`) | leaf and stem area above the snow | T (decision 187) |
| 20 | canopy snow (`CanopyHydrologyMod`: snow store, unloading) | | not in this phase (decision 188, O99) |
| – | aerosols in snow | | not in this phase (decision 186, O100) |

### 3.2 CLM's order within a step, with the new calls

1. new snow on the ground: density, depth, covered fraction, the first layer at 1 cm;
2. albedo: soil and snow (CLM computes it at the end of the step before, from the same
   state, so computing it at the start of this step is equivalent);
3. the canopy's sub-steps, the ground surface being the top snow layer where there are layers;
4. heat: snow and soil temperature, then the phase change of snow and soil;
5. the ground's vapour flux divided among snow, soil liquid and soil ice;
6. snow water: top-layer fluxes, percolation, compaction, combine, divide, capping;
   meltwater to the soil;
7. grain growth;
8. soil hydrology, as now.

Where the order cannot be CLM's (as in decision 164): the snow that reaches the ground is
known only after the canopy's sub-steps (interception is inside them), so a step's snowfall
joins the pack after the fluxes. The effect is measured in the sequences of step 14.4.

### 3.3 Where CLM's snow meets CLM-ml's canopy

- **One ground surface (decision 184).** CLM by default computes the fluxes of the
  snow-covered and the bare part with their own temperatures. CLM-ml's flux-profile
  solution has one ground temperature. CLM's own option `use_subgrid_fluxes = .false.`
  treats a ground with snow as wholly snow-covered for the fluxes (`frac_sno_eff = 1`), the
  albedo still weighted by the covered fraction. That fits CLM-ml v2's interface exactly.
- **The ground heat flux** goes into the top snow layer (its conductivity and depth, as
  CLM-ml v2 passes them), and the heat solve carries it down through snow into soil.
- **Albedo and absorbed sunlight.** The canopy's two-stream solution already takes the
  ground's direct and diffuse albedo per band and gives the sunlight absorbed by the ground,
  which SNICAR's profile divides among the snow layers and the top soil level.
- **Burial.** CLM reduces leaf and stem area by the fraction of the canopy's height under
  snow and drops buried canopies from the canopy calculation; here the same scaling, with a
  minimum plant area for a wholly buried canopy (decision 187).
- **Snow without layers** (under 1 cm): CLM's store, as now, with a covered fraction and
  SNICAR's albedo of a single thin layer, as CLM gives it.

---

## 4. The colleague's port

### 4.1 What it is

`gentine/cesm-jax` (commit `28bac06`, 2026-11-30): a JAX port of CESM `release-cesm2.2.2`,
whose land model is CLM5.0, for one target (CLM5 with prescribed phenology inside an SE ne30
atmosphere run). Each function carries `# ported_from: <file>.F90::<routine>` and is tested
against the Fortran, compiled from CESM's sources and called from Python, to the last bit or
to 1e-13. A clone is in `/glade/derecho/scratch/linnia/tmp/cesmjax_src/cesm-jax`.

How it is written, and why that matters here:
- **All columns at once**, with Fortran's filters as true/false masks and CLM's level
  numbers (`snl`, snow layers −11..0). This model writes the physics of one column and runs
  it over patches with `vmap`; the arithmetic carries over, the bookkeeping does not.
- **The variable number of layers in fixed-size arrays, without index scatters:** loops over
  the 12 slots written out in Python, each slot's update masked by whether it is in use;
  removing a layer shifts the ones above it with `roll` and a mask; one layer picked by a
  per-column index with a one-hot mask. This is the pattern this model needs (CLAUDE.md:
  never scatter into a scan's carry with array indices), already shown equal to Fortran.
- **Configuration read from its namelist file when a module is imported**, and parameters as
  fixed Python numbers. Here parameters are inputs (`params.yaml`) and differentiable.
- **Not differentiable yet.** No derivative tests in its CLM part; its iterative routines are
  `lax.while_loop`s, which reverse-mode differentiation cannot pass through; divisions by
  zero in masked branches (section 7.2).

### 4.2 CLM5.0 against CTSM 5.4, routine by routine

Comments, case and spaces ignored (probe of 2026-12-04; lines changed out of lines in 5.4):

| Module | Result |
|---|---|
| `SnowHydrologyMod` | 23 of 43 routines identical (`CombineSnowLayers`, `Combo`, `SnowWater`, percolation, `SnowCapping`, `ZeroEmptySnowLayers`, `InitSnowLayers`, ...). In the 20 others the only changes are: error messages, the namelist and tracer routines, and constants now read from the parameter file (`ceta` 450 → parameter, `rho_max`, `tau_ref`, `wind_snowcompact_fact`, `upplim_destruct_metamorph`, `snw_rds_min`); `min_snow_to_keep` 1e-9 → 1e-3 in capping; `snomelt_accum` added; error messages; aerosol scavenging factors from the file |
| `SnowCoverFractionSwensonLawrence2012Mod` | identical but for a glacier type name |
| `SnowSnicarMod` | `SNICAR_RT` rewritten (771 of 836 lines: adding-doubling solver, non-spherical grains, internal mixing of black carbon, 480-band option); optical tables changed; `SnowAge_grain` the same arithmetic with its constants from the parameter file |
| `SoilTemperatureMod` | changed throughout (excess ice, Sturm 1997, the matrix assembly); our own translation of the 5.4 soil parts exists already |
| `SurfaceAlbedoMod`, `SurfaceRadiationMod`, `SoilFluxesMod` | changed (116, 33 and 169 lines): translated from 5.4, the port a reference |
| `CanopyHydrologyMod` | snow unloading: constants from the file; otherwise the same |

So the port's snow hydrology, covered fraction and grain growth are CTSM 5.4's arithmetic once
the 5.4 constants are given; that is where the port saves most work.

### 4.3 What is taken, and what each piece needs

| From the port | Taken as | Changes needed |
|---|---|---|
| `SnowHydrologyMod.py` (snow water, compaction, capping, `Combo`) | code to adapt; new snow, the first layer, combine, divide and zero are our own translation (decision 193), the port a reference | one column; 0-based slots (5.2); 5.4's constants and `snomelt_accum`; derivative fixes (7.2); aerosol fields left out (decision 186) |
| `SnowCoverFractionSwensonLawrence2012Mod.py` | code to adapt | one column; derivative fixes (`acos` at 1, power with a parameter exponent) |
| `SnowSnicarMod.py`: `SnowAge_grain`, `FreshSnowRadius`, table readers | code to adapt (`SnowAge_grain`, `FreshSnowRadius`); reference (readers: 5.4's table file differs) | 5.4's constants; derivative rule for the table lookups (7.4) |
| `SnowSnicarMod.py`: `SNICAR_RT` | not used | CLM5.0's solver; 5.4's adding-doubling solver is translated new |
| `SoilTemperatureMod.py` (CLM's band-diagonal solve with snow and pond) | reference | the heat solve is CLM-ml's (decision 185); for the snow parts of `Phasechange_beta` a check of our 5.4 translation (its conductivity is Jordan's; ours Sturm's) |
| `SurfaceAlbedoMod.py`, `SurfaceRadiationMod.py`, `SoilFluxesMod.py`, `SurfaceHumidityMod.py`, `SatellitePhenologyMod.py` | reference | 5.4 differs; translated from 5.4 |
| `CanopyHydrologyMod.py` (snow unloading), `PhaseChangeH2osfc` | not in this phase (decision 188) | for O99 and O9 later |
| its tests: the cases and branches they reach | a checklist | our golden data come from CTSM 5.4 through our harness (decision 140) |

Each adapted function is checked twice: against CTSM 5.4's Fortran through the harness
(the committed test), and against the port's function on the same inputs with the constants
set equal (a probe in scratch, not a committed test; their code is not a dependency).
The two should agree to round-off for every unchanged routine; a difference is a bug in the
adaptation.

---

## 5. How snow enters this model

### 5.1 Options

A new `model.yaml` section `snow:` (static settings):
- `snow.pack: store | layers`, default `store` (today's model, bit for bit). `layers`
  requires `soil.water: predicted` and `soil.freeze_thaw: true` (decision 183).
- No other snow options: the conductivity is Sturm's (decision 183), the roughness over snow
  Meier's (decision 189), snow clean (decision 186), canopy snow CLM-ml's (decision 188).

And `numerics.snow_table_derivative: interpolated | exact`, default `interpolated`
(decision 191, section 7.4).

CLM's surface humidity and latent heat over ice (decision 190) apply with `soil.freeze_thaw`
whether or not there is a snowpack: a science change to today's predicted runs, made in its
own commit, with the references regenerated.

### 5.2 Snow layers in fixed-size arrays

- **Twelve slots, numbered from the ground up:** slot 0 is the layer on the soil, slots
  0..n−1 are in use, the slots above hold zeros (CLM zeroes empty layers; outputs mask them
  with NaN). This is CLM's numbering turned positive (CLM's layer `j` is slot `−j`), so the
  port's loops carry over directly, and it matches the canopy's layers, which are also
  numbered from the ground.
- **The number of layers** is an integer in the state (CLM's `−snl`). It never sets a shape;
  it sets masks.
- **No Python loops over layers in the time step** (CLAUDE.md) means no loops whose length
  depends on the data. The port's loops over the 12 slots are fixed and written out when the
  program is compiled; whether that or a `lax.scan` over slots compiles faster is measured in
  step 14.1.
- **The heat solve** works on one column of 12 snow slots above the soil levels, top first;
  slots not in use get rows that leave them unchanged (1 on the diagonal, nothing beside it),
  so the tridiagonal solver is the same size every step.

### 5.3 State, inputs, outputs

- **State:** a `SnowState` beside `SoilState`: per slot liquid, ice, temperature, thickness,
  grain radius; the number of layers; snow depth, the covered fraction and its history
  (`int_snow`), the snow melt of the step before (CLM uses it in the next step's covered
  fraction), `snomelt_accum`; the store without layers moves here from `SoilState.snow`
  (code-only, bit for bit). Restart format 10.
- **Parameters** (`params.yaml`, a `snow:` section beside `hydrology:`, filled from CLM's
  parameter file by `clm-ml params`): `wimp`, `ssi`, `drift_gs`, `eta0_vionnet`, `ceta`,
  `rho_max`, `tau_ref`, `wind_snowcompact_fact`, `upplim_destruct_metamorph`, `snw_rds_min`,
  grain growth (`xdrdt`, `C2_liq_Brun89`, refrozen and fresh grain radii), Meier's
  roughness parameters (`b1_param`, `b4_param`, `meier_param1`, `meier_param2`), the covered
  fraction's `accum_factor` and `int_snow_max`, and the layer thickness limits (namelist
  `snow_dzmin_*`, `snow_dzmax_*`). All differentiable; the thickness limits only move events,
  so their derivative is zero.
- **Inputs:** SNICAR's optical table (`snicar_optics_5bnd_c013122.nc`) and the grain-growth
  table (`snicar_drdt_bst_fit_60_c070416.nc`), read once like the psihat table and passed to
  the compiled program as data (data never trigger compilation). The standard deviation of
  elevation for the covered fraction's melt curve (`n_melt`): from the surface data on grids,
  a tower setting (like FMAX and SLOPE, decision 181) at towers.
- **Outputs:** snow water, depth, covered fraction, number of layers, ground albedo, melt,
  sublimation, buried fraction; per-layer temperature, density and grain radius in an optional
  stream.

**Unchanged:** CHATS and every run with `snow.pack: store`, bit for bit; the `.out` writer.

---

## 6. What is added to the code

Pure functions of one column, by process (decision 138), each with its `Fortran reference:`
line:
- `processes/snow.py`: new snow, the first layer, snow water, compaction, combine, divide,
  zero, capping;
- `processes/snow_cover.py`: Swenson and Lawrence (2012);
- `processes/snow_albedo.py`: SNICAR-AD, grain growth, fresh snow radius;
- `processes/soil.py`: snow thermal properties; the heat solve with snow; the phase change
  with snow layers;
- `processes/surface_runoff.py`: the vapour flux divided with snow;
- `step.py`: the order of 3.2; the ground's inputs to the canopy (3.3); burial;
- `io/`: the two SNICAR tables; restart format 10; outputs.

---

## 7. Derivatives

### 7.1 Rules carried over

The model's rules apply: no Python `if` on values; `jnp.where` with safe values in the branch
not taken (both branches are differentiated); powers with a parameter exponent need a base
that cannot reach zero or turn negative; every new derivative checked against finite
differences; derivative-only rules change derivatives, never forward values.

### 7.2 Where the port's code would give NaN or empty derivatives

Found by reading the port; step 14.1 confirms the list by differentiating its functions on
random packs. Each is fixed when the function is adapted, without changing forward values.

| Where | What happens | Fix |
|---|---|---|
| `Combo` (combining two layers) | temperature = heat ÷ heat capacity; on unused slot pairs 0 ÷ 0 | safe denominator where the pair is empty |
| `CombineSnowLayers` | grain radius weighted by mass ÷ total mass; mass ÷ thickness on empty slots | safe denominators |
| `SnowCompaction` | ice ÷ (covered fraction × thickness), ice ÷ mass, (old − new mass) ÷ mass, (old − new ice fraction) ÷ old ice fraction, all over the 12 slots | safe denominators on slots not in use |
| `BulkFlux_SnowPercolation` | water ÷ (thickness × covered fraction) on empty slots | safe denominators |
| `DivideSnowLayers` | excess ÷ thickness; temperature gradient ÷ thickness | safe denominators |
| `SnowCapping` | ice fraction = ice ÷ mass of the bottom layer | safe denominator |
| `FracSnowDuringMelt` | `acos(min(1, 2r − 1))` has an infinite slope at r = 1 (no melt yet); `(...)^n_melt` with a base reaching 0 and `n_melt` a parameter | evaluate at a safe value where r = 1, keep CLM's value; base kept above 0 in the branch not taken |
| SNICAR, `SnowAge_grain` | tables read at rounded grain size, temperature, temperature gradient and density | derivative rule (7.4) |
| Meier 2022 roughness (ours, from 5.4) | `log10(snomelt_accum)` evaluated in the branch for no melt yet (`< 1e-5`) | safe argument in that branch |
| `truncate_small_values`, `min`, `max` | derivative cut or one-sided | as CLM; no change |

A test for every adapted function: the gradient of a scalar of its outputs is finite for
columns with 0, 1, 2 and 12 layers, and for every slot pattern reached by the sweeps.

### 7.3 Events

Layers appear (1 cm), merge, split and vanish at thresholds; the pack is removed when it is
too thin or too light. Between events the derivative exists and is checked against finite
differences; across an event it does not exist. Combining keeps mass and heat, so totals
(water, heat content, depth) are continuous across combining and dividing even where single
layers jump. Finite-difference checks use windows without events and two step sizes,
compared no closer than they agree (decision 147's method).

### 7.4 Table lookups at rounded values

SNICAR-AD reads its optical properties at the grain radius rounded to the nearest micrometre;
`SnowAge_grain` reads its growth rates at rounded temperature, temperature gradient and
density. The forward values must stay CLM's, but the exact derivative of a rounded lookup is
zero: the albedo would appear insensitive to grain size, and grain-growth parameters could not
be calibrated. Proposed: `numerics.snow_table_derivative: interpolated` (the default), CLM's
values forward and, for the derivative, the slope of the table between its neighbouring rows;
`exact` gives the zero slope. The same form as the four existing derivative-only rules
(`water_stress_derivative`, `obukhov_derivative`, `phase_change_derivative`,
`soil_overflow_derivative`). Decision 191.

### 7.5 The zero curtain

A melting snowpack sits at 0 °C; its temperature has no sensitivity there and its mass
carries the response, as in freezing soil (decision 166). The phase change's stabilized rule
(decision 163) is extended to the snow layers.

### 7.6 Tests of derivatives

- each sub-phase: forward- and reverse-mode derivatives of each new function against finite
  differences, and the NaN test of 7.2;
- the gradient tier gains a snow case: forward mode over ten steps of a melting day and of a
  snowy night (fluxes, snow water, depth, albedo with respect to snow parameters, `vcmax25`
  and the initial pack); reverse mode over several days with layer events;
- the GPU gradient tier with the snow case.

---

## 8. Testing

### 8.1 Routines against CTSM 5.4's Fortran

The CTSM harness (`tests/fortran_validation/ctsm_harness/`). CTSM's unit-test build already
includes `SnowHydrologyMod` (it has its own pFUnit tests); SNICAR needs its module and table
files in the build (probe 14.1). Sweeps: snowfall from nothing to heavy, warm and cold, windy
and calm; packs of 0 to 12 layers, thin and thick, wet and dry, at the thresholds of combining
and dividing; melt, refreeze, rain on snow; sun angles and grain radii for SNICAR, including
the high sun-angle correction. Each golden test checks that its sweep reaches every branch;
the port's tests are a checklist of branches worth reaching.

### 8.2 The port on the same inputs (probe, not committed)

Section 4.3. The port's modules read their namelist file when imported; the probe gives
them the values they expect without installing anything into the maintainer's environments.

### 8.3 Properties that need no reference

- water: snowfall = change of the pack + melt to the soil + sublimation + capping, to
  round-off, every step; the column's balance with snow;
- energy: ground heat flux + sunlight absorbed in the snow = change of heat + heat of fusion;
- a pack that never forms: `layers` equals `store` bit for bit (CHATS, US-MMS summer);
- padded patches and empty slots change nothing.

### 8.4 Sequences against CLM

As decisions 144 and 162: CLM's snow routines in CLM's order over idealized winters
(accumulation, mid-winter rain, spring melt), driven by given fluxes, beside ours, compared
one step ahead and free running.

### 8.5 Coupled runs

US-UMB (decision 192) beside a CTSM 5.4 run at the same place (`clm6_0`, aerosols off,
`use_subgrid_fluxes` left at CLM's default, so that the comparison shows what decision 184
changes); US-MMS's winters again (what the snowpack changes in Phase 12's frozen soil); and
the 1° globe in January and April. Judged by
agreement with CLM where the physics is CLM's, and by the size of the differences where the
canopy coupling differs. Runs with snow are compared one step ahead or against a perturbed
twin, not bit for bit (section 11).

---

## 9. Order of work

| Step | Content | Ends with |
|---|---|---|
| 14.0 | Branch `phase14/snow` from `main` (done, with this plan and decisions 182-192); the credit in the documentation | |
| 14.1 | Probes, no model code: the port's snow functions callable from a probe; their derivatives on random packs (confirm 7.2); harness builds of `SnowHydrologyMod` and `SnowSnicarMod` with the 5.4 tables; compile time of the 12-slot loops written out against a `lax.scan` inside the time scan; a canopy with all plant area buried (the minimum of decision 187); what US-UMB's set-up and CLM run need | a short report to the maintainer |
| 14.2 | Layers: new snow, the first layer, combine, divide, zero (ours, decision 193), capping (adapted) | golden tests; port cross-check; derivative and NaN tests |
| 14.3 | Snow water: top-layer fluxes, percolation, compaction, covered fraction (adapted) | the same |
| 14.4 | Heat: snow thermal properties, the heat solve with snow, the phase change of snow layers (ours, extended); sequences against CLM. Then, in its own commit, CLM's humidity and latent heat over ice and snow (decision 190) | golden tests; energy and water checks; sequences; derivative tests; references regenerated for decision 190 |
| 14.5 | Radiation: SNICAR-AD (new), grain growth (adapted), the tables, ground albedo, absorption by layer, the table derivative rule | golden tests; derivative tests; cost on a tower and on the GPU |
| 14.6 | Into the model: options, state, restart 10, the order of a step, the ground's inputs to the canopy, burial, roughness over snow, parameters, outputs | regression bit for bit for `store`; `tests/regression/test_snowpack.py` (one snowy day, as few runs as possible) |
| 14.7 | Derivatives through the model; timing test (more than ~1.5× slower is discussed) | gradient tier with a snow case; GPU tier |
| 14.8 | Coupled runs (8.5) | a decision recording the results |
| 14.9 | Close: documents, decisions, open items | all tiers |

Steps 14.2 to 14.5 each follow the same order for every function: compare CLM5.0 and 5.4
for that routine; adapt the port's function into one column with 5.4's constants (or
translate from 5.4); fix its derivatives; golden test against 5.4; cross-check with the port;
finite-difference check.

---

## 10. Decisions (settled with the maintainer, 2026-12-04)

| # | Choice | Decided | Decision |
|---|---|---|---|
| 1 | Where the snowpack is allowed | only with predicted soil water and freeze and thaw | 183 |
| 2 | The ground surface | one surface: snow, when present, covers the ground for the fluxes (CLM's `use_subgrid_fluxes = .false.`); albedo weighted by the covered fraction | 184 |
| 3 | The heat solve | CLM-ml's soil solve with the snow layers on top | 185 |
| 4 | Snow albedo and aerosols | SNICAR-AD as in 5.4 (`clm6_0` settings), clean snow; the CLM run compared against without aerosols; deposition O100 | 186 |
| 5 | Snow conductivity | Sturm 1997 only | 183 |
| 6 | Burial of the canopy | CLM's scaling, with a minimum plant area | 187 |
| 7 | Snow on the canopy | CLM-ml's one store; O99 | 188 |
| 8 | Ground roughness over snow | Meier 2022 (`clm6_0`); snow-free ground keeps 0.01 m | 189 |
| 9 | Humidity and latent heat at an icy surface | CLM's, over snow and over frozen soil (replaces decision 155) | 190 |
| 10 | Freezing pond | stays liquid; O9 | 188 |
| 11 | The colleague's code | adapted where CLM5.0 and 5.4 agree (permission given); credited in the documentation and the decision register | 182 |
| 12 | Derivative of the table lookups | `interpolated` by default, `exact` a setting | 191 |
| 13 | Evaluation site | US-UMB | 192 |

## 11. Risks

- **Size.** The port removes most of the work of the largest module (snow hydrology), but
  SNICAR-AD, the heat solve, the canopy coupling and the derivative work are new. Still
  larger than Phase 12.
- **Hidden CLM5.0 assumptions in the port.** It covers only what its target reached
  (Vionnet compaction, Slater density, wind on); these are also `clm6_0`'s defaults, but every
  adapted function is checked against 5.4, never trusted from the port alone.
- **Round-off sensitivity.** Layer thresholds, like the phase change (O94), turn last-bit
  differences into different layerings: runs with snow will likely not meet the noise-twin
  tolerance; a regression policy for snow runs as for freezing soil.
- **Compile time and cost.** Twelve slots written out in several routines, inside the time
  scan and its gradient; SNICAR every step (CLM computes albedo when the radiation is
  updated). Measured in 14.1, 14.5 and 14.7.
- **The one-surface choice** differs from CLM most for thin, patchy snow, the commonest snow
  on the globe.
- **A buried canopy** may need a change in how the canopy handles zero plant area.
- **Decision 190 changes today's runs.** Runs with predicted soil water whose ground
  freezes change, snowpack or not; measured at US-MMS's winters before and after.

---

## 12. What stays out

Lakes, glaciers, urban, crops and irrigation, hillslopes, wetlands; aerosol deposition
(O100), canopy snow (O99), the freezing pond (O9); bare-ground patches (O54),
planned on their own (the snow functions are written for any column, so bare ground can use
them). O90 and O97 remain open items.

---

## 13. What the probes of step 14.1 found (2026-12-04)

Probes in scratch, no model code (`/glade/derecho/scratch/linnia/phase14/`: `probes/`, a copy
of the port in `port/`, a copy of the harness in `harness_probe/`).

1. **The port runs without its CESM case.** Its modules read their namelist when imported; a
   copy given a six-line `lnd_in` with CTSM 5.4's `clm6_0` values imports and runs. Its
   `__init__` sets XLA flags for parity with gfortran (no fused multiply-add, the algebraic
   simplifier off): the port and this model must run in separate processes when compared.
   CTSM 5.4's parameter file differs from CLM5.0's also in grain growth (`xdrdt` 5, refrozen
   grains 1500 µm, `snw_rds_min` 54.526 µm), not only in compaction.
2. **Derivatives through the port's functions are NaN, as section 7.2 expected, and worse:**
   on 300 random columns (2 143 of 3 600 slots empty) the NaNs of the empty slots reach the
   column values: in `SnowWater` the derivative with respect to the covered fraction is NaN in
   277 of 300 columns, i.e. every column with an empty slot; `SnowCompaction`,
   `CombineSnowLayers`, `DivideSnowLayers` and `SnowCapping` likewise. A gradient through the
   whole model would be NaN. `FracSnowDuringMelt` is NaN with no melt yet and with no snow
   left. The fix works: percolation with safe denominators on unused slots gives the same
   forward values bit for bit, finite derivatives everywhere, and derivatives equal to finite
   differences (5.5555555556e-4 against 5.5555555557e-4).
3. **The harness builds and runs CTSM 5.4's SNICAR-AD.** `SnowHydrologyMod` and
   `SnowSnicarMod` are already in CTSM's unit-test build. File input is a stand-in there, so a
   driver fills SNICAR's tables (written as text from `snicar_optics_5bnd_c013122.nc`) as
   `SnowOptics_init` does; `params_inst` of `SnowSnicarMod` made visible. The harness's column
   has 5 snow levels (`my_nlevsno=5`): snow drivers need a column with CLM's 12. Results with
   0, 1, 4 and 12 layers: energy closes exactly; visible albedo 0.92-0.99, near-infrared
   0.68-0.82. Found: with 12 layers and a low sun (cosine 0.2) the deepest absorption moves one
   layer up, for diffuse light too, totals unchanged: CLM's behaviour, to be reached by the
   golden sweeps of 14.5. With 5 bands CLM fills its hydrophilic black-carbon tables from the
   hydrophobic variables (no effect with clean snow).
4. **Compilation is the cost of the slots written out.** The port's `SnowWater`,
   `SnowCompaction`, `CombineSnowLayers`, `DivideSnowLayers`, `ZeroEmptySnowLayers` in a
   47-step scan on one column: first call 38.8 s forward, 60.3 s with the gradient; then
   1.05 ms per step (the model with freeze and thaw: 19 s, 109 s, 11.9 ms per step). The
   optimized program has 485 000 lines; `CombineSnowLayers` alone 209 000 (17 s), because
   each of its 12 passes shifts every field over all 37 levels; `DivideSnowLayers` 59 000,
   `SnowWater` 35 000, `SnowCompaction` 11 000. So: run time is no concern (+9 % on a tower),
   but combining and dividing are written as loops over the slots (`lax.scan`), not written
   out, and without the eight aerosol fields; their compile time is measured in 14.2.
5. **A buried canopy is already defined.** CHATS7's day with leaf and stem area scaled by
   1, 0.1, 0.02, 0.005 and 0: every value and the derivatives (with respect to the scale and
   to `vcmax25`) finite; with no plant area the existing floor
   (`minimum_leafy_layer_plant_area`, 0.01 m² m⁻² per leafy layer) keeps 0.19 m² m⁻² of stem
   area, sensible heat 74 W m⁻² against −23 with the full canopy. Decision 187's minimum is
   this floor; no new one is needed. CLM instead treats a canopy with less than 0.05 m² m⁻²
   exposed as bare ground; the difference is the floor's area.
6. **Towers read CLM's exposed leaf area.** The CLM history's `ELAI` and `ESAI` are buried
   by CLM's own snow. With `snow.pack: layers` a tower must read `TLAI`, `TSAI` and bury them
   with its own snow depth (grids already use the total). The history of the US-UMB run needs
   both.
7. **US-UMB:** every input is in Derecho's shared input data: forcing
   `CTSM_DATM_US-UMB_2000-2014.nc` (PLUMBER2.c20260729, hourly), the surface dataset
   `surfdata_1x1_PLUMBER2_US-UMB_hist_2000_16pfts_c251023.nc` (PFT 7 at 100 %, sandy loam,
   colour 16, bedrock 27.8 m, FMAX 0, slope 0.35°, `STD_ELEV` 20 m so `n_melt` 10), the LAI
   stream, and CTSM's PLUMBER2 user mods. CLM-ml v2's tower table has US-UMB. The branch
   `add-us-umb-site` holds only an old installation fix. Needed: the CLM runs as for US-MMS
   (spin-up, then 2000-2014) with `snicar_use_aerosol = .false.` and an hourly history with
   `TLAI`, `TSAI`, `ELAI`, `ESAI`, soil water and temperature, and the snow fields (snow water,
   depth, covered fraction, layer temperatures, ground albedo, melt, sublimation, roughness).
   **Done 2026-12-04:** CTSM 5.4.004 cases `/glade/work/linnia/cases/US-UMB_ctsm54_SP.spinup`
   (45 years cycling 2000-2014; water storage steady from the second cycle) and
   `US-UMB_ctsm54_SP.transient` (2000-2014, hourly double-precision `h2` with those fields),
   made by `/glade/work/linnia/phase14_us_umb/clm_runs/setup_cases.sh`; output in
   `/glade/derecho/scratch/linnia/archive/US-UMB_ctsm54_SP.transient/`. CTSM 5.4 calls
   `snicar_use_aerosol = .false.` experimental: build-namelist needs `-ignore_warnings`, and
   the model stops at start-up (`controlMod.F90`), so each case has a SourceMods copy of
   `controlMod.F90` without that one condition; the option only zeroes the aerosol deposition
   on snow (`AerosolMod.F90`). Balance errors below 2e-9. Found: the forcing misses most of the
   snow (O101): at most 63 mm of snow water and 3 layers.
8. **Combining and dividing are our own translation** (decision 193): the port's code written
   out over 37 levels is replaced by one top-down pass over the 12 slots each, merging in
   place, then one gather.

**Step 14.2 (2026-12-04), the layers.** `processes/snow.py`: `SnowLayers` (12 slots from the
ground, the number of layers), CLM's thickness limits, the density of new snow, the first
layer, capping, combining, dividing and zeroing (decision 193). Not in 14.2: adding the
step's snowfall to the pack and the snow depth and integrated snowfall it changes
(`UpdateQuantitiesForNewSnow`): they need the covered fraction and come with it in 14.3.
- **Equal to CTSM 5.4's Fortran** (`test_golden_snow_layers.py`; harness driver
  `test_snow_layers.pf` on a column with 12 snow levels): six routines, 1 814 cases, the
  same number of layers in every case; the layer routines' values 91-100 % bit for bit and
  the others within 6e-16, the density of new snow 58 % bit for bit and within 1.6e-15
  (powers and `tanh`). The sweeps remove layers (390 of 430 combining cases), whole packs (34),
  send a bottom layer's water to the soil, split packs up to 12 layers (41) and cap.
- **Found:** `WaterDiagnosticBulkType` has its own copy of `snw_rds_min` (the grain radius
  of a new pack); the harness sets it.
- **Derivatives:** finite for packs of 0, 1, 2 and 12 layers and random packs through
  combining, dividing, zeroing and capping; equal to finite differences between events.
- **Cost:** in a 47-step scan on one column, combining, dividing, zeroing and capping
  compile in 0.8 s (gradient 2.0 s; 5 700 lines of optimized program) and run in 0.04 ms a
  step (gradient 0.25 ms); 4 096 columns: 4.0 s and 66 ms a step (gradient 7.0 s, 113 ms).
  The port's combining and dividing alone took about 20 s to compile.
- **Port cross-check not run:** for these routines the port is no longer the starting point
  (decision 193), and the comparison with CTSM 5.4's Fortran is to the last bit.

**Step 14.3 (2026-12-04), the water in the snow.** `processes/snow.py`: new snow
(`add_new_snow`: the density, covered fraction and depth, integrated snowfall, the melt
accumulated since the snow fell, the snow added to the top layer or the store), the ice
fraction at the start of a step, the water in the snow (`snow_water`: the top layer's
fluxes with CLM's truncation, percolation, the thickness kept above solid, what drains to
the soil) and compaction (`snow_compaction`: destructive, Vionnet overburden, melt, wind
drift, one pass from the top down); `processes/snow_cover.py`: Swenson and Lawrence (2012)
with CLM's π (CLM-ml v2's `rpi` has ten digits). Decision 194: CLM's `use_subgrid_fluxes =
.false.` in every snow routine (decision 184's one surface).
- **Equal to CTSM 5.4's Fortran** (three new harness drivers in `test_snow_layers.pf`,
  500 cases each; `SnowCoverFractionSwensonLawrence2012Mod` added to the test build, the
  `private` statement of its type commented out, `AerosolMod`'s allocation made visible):
  new snow within 6e-14 (89-100 % bit for bit; the integrated snowfall through `cos` and a
  power), the water in the snow within 7e-15 (89-100 % bit for bit), compaction within
  1e-13. The sweeps reach snowfall on bare ground, on snow without layers and on packs,
  melt the step before (the depletion curve), percolation from every layer and from the
  bottom, layers dense enough to block it, the top layer emptied (CLM's truncation), and
  saturated and ice-poor layers that stop the wind drift.
- **Derivatives:** finite for packs of 0, 1, 2 and 12 layers through new snow, the water
  and compaction, and at the depletion curve's ends (no melt yet, no snow left); equal to
  finite differences between events.
- **Port cross-check not run**, as in 14.2: the comparison with the Fortran is to round-off.

**Step 14.4 (2026-12-04), heat.** `processes/snow.py`: the snow layers' thermal properties
(Sturm 1997 with CLM's single-precision constants; heat capacity per covered area, at least
1e-6), their node depths, the column of snow slots above soil levels in CLM's order with the
conductivity at each interface (`snow_column`), melting and refreezing of snow layers
(`snow_phase_change`) and the vapour flux over the top snow layer with CTSM 5.4's limit
(`snow_vapor_fluxes`); `processes/soil.py`: the heat solve takes a first row (slots above
the pack keep their values) and sources absorbed below the top level (decision 185); the
soil's phase change knows the snow above it (its top level is then not the surface).
- **Equal to CTSM 5.4's Fortran** (new driver file `test_snow_heat.pf`): the thermal
  properties of snow and soil with 0 to 12 layers (400 cases), the phase change of snow
  layers and the soil under them with and without a surface feedback, covered fractions
  below 1 and a pond (500 cases), and the vapour flux with the evaporation limit (300
  cases).
- **Sequences against CLM (plan 8.4)**: a new driver (`snow_sequence` in
  `test_snow_layers.pf`) runs CLM's snow routines in CLM's order over 24 sequences of up
  to five days (accumulation on bare ground, deep packs, rain on snow, diurnal melt and
  refreeze, spring melt to bare ground, sublimation), the temperature solution stood for by
  a relaxation. Our chain of functions gives the same layers at every step and the same
  values to 1e-9 one step ahead, and free running stays within 1e-7 with the same number of
  layers throughout.
- **No derivative rule for snow layers** (plan 7.5): a snow layer has no supercooled water,
  so its phase change has no overshoot (decision 163's problem is in the soil's supercooled
  water); the derivatives through the heat solve and the snow's phase change are finite for
  0 to 12 layers and equal to finite differences between events.
- **Decision 190** (built as decision 195): the ground's own latent heat in the canopy's
  solution and the pore humidity from liquid water plus ice, with freeze and thaw only.
  Runs without freezing are bit for bit unchanged.

**Step 14.5 (2026-12-04), radiation.** `processes/snow_albedo.py`: SNICAR-AD as CTSM 5.4
(`clm6_0`: five bands, hexagonal plates, mid-latitude winter spectrum; clean snow), the
ground's albedo with snow and the shares of the absorbed sunlight in each layer weighted
as CLM weights them without subgrid fluxes, the sunlight absorbed per layer with CLM's
rules for shallow snow, grain growth (`SnowAge_grain`) and the fresh-snow radius;
`io/snicar.py` and `clm_ml/data/snicar.nc`: the parts of CLM's two SNICAR files the model
reads (0.3 MB, values unchanged). Decision 191's rule: CLM's rounded table lookups forward,
the derivative from the table's slope between neighbouring rows (`derivative="interpolated"`),
or zero (`"exact"`); also for the grain radius in the low-sun correction.
- **Equal to CTSM 5.4's Fortran** (new driver file `test_snow_albedo.pf`; the tables written
  from the model's copy): SNICAR for 400 cases (0 to 12 layers, 30 to 1500 µm grains, low
  and high sun, direct and diffuse, too little snow), the ground's albedo and the absorbed
  sunlight per layer for 300 cases (covered fractions below 1, snow shallower and deeper
  than 10 cm), grain growth for 400 cases (both ends of the table, wet layers, new and
  refrozen snow), all on the first run.
- **Energy**: albedo plus the absorbed shares is 1 in each band. **Derivatives**: finite
  for 0 to 12 layers, low and high sun; equal to finite differences with respect to the
  snow's water, the sun and the covered fraction; with respect to the grain radius the
  interpolated rule gives the table's slope (within 5 % of a 20 µm secant), the exact rule
  zero.
- **Cost** (CPU, a 47-step scan, the ground albedo with both SNICAR calls): one column
  0.03 ms a step (gradient 0.23 ms; compile 0.6 s, gradient 6 s); 4 096 columns 36 ms a
  step. The model's step on a tower is about 12 ms, so SNICAR every step is affordable (CLM
  calls it once per radiation step).

**Step 14.6 (2026-12-04), into the model** (decision 196). `model.yaml` `snow.pack: store |
layers` and `numerics.snow_table_derivative`; `params.yaml` `snow:` (27 parameters, CLM's
`clm6_0` values; `clm-ml params` reads those a CLM file holds); `domain.yaml`
`soil.elevation_std` (grids: `STD_ELEV`); `state.SnowState` and restart format 10; the step
in CLM's order (decision 196's list); 22 outputs (snow water, depth, covered fraction,
layers, ground and snow albedo, melt, refreezing, drainage, sublimation, unmet evaporation,
capping, roughness, exposed leaf and stem area, and each layer's temperature, thickness,
ice, liquid water and grain radius); a snow-water conservation check. The canopy takes the
ground's emissivity and roughness as inputs (None: CLM-ml v2's constants and arithmetic).
- **Store runs unchanged**: CHATS bit for bit and noise twin; the regression reference
  regenerated only for the new (unset) diagnostic fields, every existing field bit for bit.
- **`tests/regression/test_snowpack.py`**: without snow the snowpack run equals the store
  run to round-off (two compiled programs; the water bit for bit); a cold CHATS day with 30
  mm of snowfall builds a bright pack of up to 4 layers (albedo above 0.85, Meier's fresh
  roughness 0.08 mm), melts by day, passes every conservation check, and resumes from a
  restart bit for bit.
- **Found on the way**: `test_setup.py` still expected the CHATS7 tower without CLM's FMAX
  (decision 181 gave it 0.384); corrected.

**Step 14.7 (2026-12-05), derivatives and cost.** `tests/test_gradient_accuracy_snow.py`
(gradient tier, and the GPU tier's job): on the cold CHATS with 30 mm of snow, a melting
day and a freezing night, forward derivatives of ten steps with respect to snow parameters
(`ssi`, `eta0_vionnet`, `xdrdt`, `snw_rds_min`), the pack's ice and temperature and
`vcmax25`. With the exact table rule they equal central finite differences (within 1e-3);
with the default interpolated rule the derivatives through the grain radius (CLM rounds it
to a micrometre, so a finite difference of 1e-5 sees nothing) follow a secant over a 20 %
change within a factor of two and have the sign of the physics (coarser grains darker).
Three days in reverse mode, through the snowfall, the first layers, merging, dividing and
melt: finite. **Found and fixed**: with no snow at all SNICAR's one stand-in layer held no
water, its optical depth 0 and its single-scattering albedo 0/0 in a result that is
discarded: forward values right, reverse-mode gradients NaN for every parameter from the
first step; the stand-in now gets water (forward values unchanged).
- **Timing test** (CPU, the cold CHATS tower, 48 steps): the snowpack costs 1.05 times the
  store's run time per step forward (10.96 against 10.42 ms) and 1.04 times with the
  gradient (56.7 against 54.6 ms); compiling takes 1.35 times (18 s) and 1.49 times (150 s).


**Step 14.8 (2026-12-05), coupled runs** (decisions 198-200). US-UMB with CRUJRA's
meteorology (decision 198) beside CLM: CLM-ML's snow lasts 1-3 weeks longer, because the
ground's exchange with the air under the leafless canopy is CLM-ml v2's log profile (150-250
s/m over snow) where CLM's under-canopy rule gives 1-5 s/m; kept (decision 199, O102). The
snow's albedo and the radiation at the ground agree with CLM's. US-MMS: little snow, little
change. The 1° globe, January to April: every patch but one runs (O104, a GPU shortwave
balance under a buried canopy); the run starts without snow (O103). Found: the frozen-soil
gradient tests against wide secants fail since decision 195 (O105), and on the CPU the
chunk gradient with sub-step checkpoints differs from the one without by round-off above
its test's tolerance (O106).

**Step 14.9 (2026-12-05), close** (decisions 201-204). The snowpack is the default with
predicted soil water that freezes (decision 203); the soil's own tests keep the store. The
snowpack's difference from CLM under a leafless canopy is recorded and left as is (decision
201, O102). The gradient tier's tests: the checkpointed gradient within reverse mode's
round-off (decision 202, O106); the frozen-soil tests compare with the trend of the rough
forward values (decision 204, O105). Left open: O99, O100, O102, O103, O104.
