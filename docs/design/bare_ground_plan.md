# Phase 15 plan: bare ground

Written 2026-12-07. Branch `phase15/bare_ground` from `phase14/snow`. **Status: the choices
of section 8 were settled with the maintainer on 2026-12-07 (decisions 208-216); 15.1 done
(section 12); 15.2 done (the ground column in `ground_column.py`); 15.3 done (`processes/friction_velocity.py`,
equal to CLM's Fortran); 15.4 done (`processes/bare_ground.py::bare_ground_fluxes`, equal to
CLM's Fortran; decision 217); 15.5 done (`bare_step.py`, the `bare_ground` params section;
decision 218; section 12.2); 15.6 done (decision 221); 15.7 done (section 12.3); 15.8 done (decision 222, section 12.4); 15.9: Phase 15 closed 2026-12-08 (section 12.5).**

The method is that of Phases 10, 12 and 14: a code translation of CLM (`ctsm5.4.004`). Each
routine is checked against CLM's Fortran on idealized sweeps, using golden data from the
harness on CTSM's unit-test framework. Then whole runs are compared with CLM. Derivatives are
checked against finite differences at every step of the work.

Contents: 1 summary · 2 what the model does now · 3 what CLM does · 4 what already exists ·
5 how bare ground enters this model · 6 derivatives · 7 testing · 8 choices ·
9 order of work · 10 risks · 11 what stays out · 12 what the probes of 15.1 found.

---

## 1. Summary

1. **What is missing.** Grid runs leave out CLM's bare-soil patch (PFT 0) and renormalize the
   vegetated patches' weights (decision 28). Gridcells with no vegetation (deserts, polar bare
   land) are not run. A gridcell's output is per m² of vegetated land, not per m² of land as in
   CLM (decision 108). This is the largest difference that remains between this model and
   CLM's natural vegetated land unit.
2. **What is translated.** CLM's `BareGroundFluxes`: the Monin-Obukhov flux-profile solution
   between the ground and the reference height, with no canopy. It uses three fixed
   iterations of `FrictionVelocity` started by `MoninObukIni`, and CLM's thermal roughness
   (Meier 2022 in CTSM 5.4). Also translated: the parts of `SurfaceRadiation`,
   `SoilTemperature` and `SoilFluxes` that a column with no canopy uses. These are the
   absorbed sunlight from the ground albedo, the emitted longwave, the linearized surface
   energy balance at the top of the heat solve, and the correction of the fluxes by the
   change in ground temperature.
3. **Most of the column is already there.** The soil water, freezing and thawing, the
   snowpack with SNICAR, the soil evaporative resistance (Swenson and Lawrence 2014), CLM's
   surface humidity, the evaporation limits of `SoilFluxes`, and the roughness over snow were
   all built in Phases 10-14 (section 4). A bare patch is these pieces without the canopy
   sub-steps.
4. **A bare patch is a third kind of patch.** Today patches are run in two groups (C3 and
   C4), each with its own compiled step. Bare ground would be a third group with its own step
   function and the same state layout. The canopy fields of a bare patch are unused, and
   NaN in the output.
5. **The sparse and buried canopies are a separate question.** CLM also sends a *vegetated*
   patch to `BareGroundFluxes` for one step whenever its exposed leaf plus stem area is below
   0.05, or when snow buries it. This model keeps a minimum plant area instead (decisions
   30-31), and that stays as it is in this phase (decision 208).

---

## 2. What the model does now

| | Now |
|---|---|
| PFT 0 in grid runs | left out; vegetated weights renormalized to 1 (decision 28) |
| Gridcells with no vegetation | not run |
| Gridcell output | per m² of vegetated land; `vegetated_fraction` written so totals can be formed (decision 108) |
| Towers | always a vegetated PFT |
| Vegetated patch with LAI + SAI → 0, or buried by snow | a sparse canopy: every leafy layer keeps 0.01 m² m⁻² (decisions 30-31; O7, O54) |
| Ground under the canopy | CLM-ml's: ground temperature in the canopy's flux-profile equations at each 5-min sub-step; ground heat flux into the heat solve; roughness 0.01 m for soil, Meier's over snow |

---

## 3. What CLM does (CTSM 5.4)

### 3.1 Which patches are bare

`UpdateSatellitePhenologyCanopy` sets `frac_veg_nosno = 1` only if `elai + esai >= 0.05`.
PFT 0 never has leaf area, so it is always bare. `setExposedvegpFilter` then sends each
patch, at each step, either to `CanopyFluxes` or to `BareGroundFluxes`. In CLM, all patches of
the natural vegetated land unit share one soil column. Here each patch has its own soil
column (decision 23, option B deferred), so the bare patch has its own column too.

### 3.2 Routine by routine

| Routine (CTSM 5.4) | What it does for a bare patch | Here |
|---|---|---|
| `FrictionVelocityMod::SetRoughnessLengthsAndForcHeightsNonLake` | ground roughness: `zlnd` (0.00085 m in the CTSM 6.0 parameter file) for soil, Meier's over snow | snow part translated (Phase 14); soil value new |
| `BiogeophysPreFluxCalcs` | `zii` = 1000 m, `beta` = 1 (convective velocity); `thm`, `thv` | new, small |
| `CalculateSurfaceHumidity` | `qg`, `dqgdT` over soil and snow | translated (decision 190) |
| `SurfaceResistanceMod::calc_soil_resistance_sl14` | `soilresis` | translated (CLM-ml uses it) |
| `SurfaceAlbedo` / `SurfaceRadiation` (no canopy) | ground albedo with snow; `sabg = solad(1−albgrd) + solai(1−albgri)`; sunlight absorbed in each snow layer | albedo and `sabg_lyr` translated (Phase 14); the no-canopy case is new |
| `MoninObukIni` | first Obukhov length from the bulk Richardson number | new |
| `FrictionVelocity` | u*, the profile functions for heat and vapour (`temp1`, `temp2`) at the reference height and at 2 m, CLM's stability functions | new |
| `BareGroundFluxes` | 3 iterations: u*, T*, q*, Meier's `z0hg = z0qg`, ζ limited to [−100, `zetamaxstable`], convective velocity; then the resistances, sensible heat, evaporation (`soilresis` unless dew), `cgrnds`, `cgrndl`, `cgrnd`, stresses, 2-m temperature and humidity | new |
| `SoilTemperature` (top boundary) | the surface flux `hs` and its slope `dhsdT = −cgrnd − 4 εσT³` in the top row of the heat solve, so the ground temperature and the fluxes are solved together | new (decision 209) |
| `SoilFluxes` | corrects sensible heat and evaporation by `tinc × cgrnds / cgrndl`; emitted longwave; evaporation limits; `eflx_soil_grnd` | limits translated (Phases 10, 14); `tinc` correction and longwave new |
| Hydrology, snow | unchanged: no interception, all rain and snow reach the ground, no transpiration | existing code with zero canopy |

The human-stress indices at 2 m (wet bulb, heat index, ...) are not translated.

### 3.3 Settings of CTSM 5.4 that matter

- `z0param_method = Meier2022` (CTSM 6.0 physics, our CLM comparison runs). With it
  `zetamaxstable = 2.0`. Vegetated patches here use CLM-ml's own limits; the bare patch would
  use CLM's.
- `use_subgrid_fluxes = .true.` in CLM; here one ground surface (decision 184). The bare
  patch follows decision 184: one surface temperature, the snow's or the soil's.
- `wind_min = 1 m s⁻¹` in the parameter file. CLM-ml's canopy uses 0.5 m s⁻¹.

---

## 4. What already exists

| Piece | Where |
|---|---|
| Soil evaporative resistance | `processes/soil.py::soil_evaporative_resistance` |
| CLM's surface humidity | `processes/soil.py::surface_matric_potential` and the decision-190 path |
| Ground albedo, SNICAR, sunlight per snow layer | `processes/snow_albedo.py` |
| Roughness over snow (Meier) | `processes/snow.py` |
| Evaporation limits of `SoilFluxes` | `processes/surface_runoff.py`, `processes/snow.py` |
| Heat solve of snow and soil, phase change | `processes/soil.py::soil_temperature`, `processes/snowpack.py::heat` |
| Soil water, runoff, drainage | `processes/hydrology.py::soil_hydrology` |
| PFT 0 in the surface data | read and dropped in `grid.py` (`N_NATPFT`) |

The colleague's port (`gentine/cesm-jax`, CLM5.0) has `BareGroundFluxesMod.py`,
`FrictionVelocityMod.py`, `SoilFluxesMod.py` and `SurfaceResistanceMod.py`, with tests
against CLM5.0. CLM5.0 has no Meier roughness and has other defaults. Step 15.1 compares
5.0 and 5.4 routine by routine, as was done for snow (snow plan, section 4.2), to decide
what can be adapted.

---

## 5. How bare ground enters this model

### 5.1 A third group of patches (decision 216 for the code's layout)

- `step.py` gets a bare-ground step: same `State`, `StepInputs` and `PatchConstants`, same
  `StepState` result. It skips everything of the canopy. The canopy fields of the state are
  carried unchanged, and the canopy diagnostics are filled.
- `driver.py`'s groups become (pathway or bare): C3, C4, bare. Each group is a contiguous
  slice, vmapped on its own, and the results are joined (slices and concatenation, never
  scatters). The device layout (`Simulation.layout`) gets the third group.
- One compiled program per group. A bare step has no sub-steps and no layers, so it costs
  little; compile time grows by one small program.
- Restarts: no new state variable. The ground temperature is the top layer's, as in CLM. The
  restart format would not change unless a check finds otherwise.

### 5.2 The step of a bare patch

In CLM's order: the ground's roughness, humidity and soil resistance from the start-of-step
state; the ground albedo (soil and snow, SNICAR) and the absorbed sunlight; `BareGroundFluxes`
with the start-of-step ground temperature; the heat solve with the linearized surface balance
(decision 209); the phase change; the `SoilFluxes` correction by `tinc` and the evaporation
limits; soil hydrology and the snowpack's water with the step's rain and snow, all of it
reaching the ground.

**Time stepping.** CLM computes the bare fluxes once per step with the step's forcing. The
canopy instead uses six 5-min sub-steps with interpolated forcing. The bare patch has one
solve per step, as CLM (decision 210).

### 5.3 Where bare patches come from

- **Grids:** PFT 0 of the natural vegetated land unit, with its weight `PCT_NATVEG ×
  PCT_NAT_PFT[0]`. Gridcells that are all bare are then run. Glacier, lake, urban and wetland
  land units stay out. This changes decisions 28 and 108: the gridcell mean becomes per m² of
  natural vegetated plus crop land, i.e. CLM's soil and crop land units. Always on, with no
  option to leave bare ground out (decision 211).
- **Towers:** `domain.yaml` accepts `pft: not_vegetated` (CLM's name for PFT 0). That allows
  a bare tower and an idealized single-point test (decision 212).
- **Prescribed soil water:** a bare patch reads `H2OSOI` like any patch (in CLM it is the
  same column as the vegetation's). Its evaporation then does not change the soil water, as
  for the vegetated patches. Allowed in both modes.

### 5.4 Outputs

- Patch outputs of the ground and the whole patch (sensible and latent heat, ground heat
  flux, net radiation, albedo, soil, snow, runoff) are defined for bare patches. Canopy
  outputs (GPP, layers, leaves, transpiration) are NaN for bare patches. Totals that sum
  over the patch weights take GPP, transpiration and canopy evaporation as 0 on bare
  patches, as CLM does.
- New patch outputs: 2-m temperature and humidity (CLM's `t_ref2m`, `q_ref2m`), u*, the
  Obukhov length, whether the patch is bare.
- `vegetated_fraction` stays in the gridcell file and `bare_fraction` is added, so CLM's
  per-m²-of-land values can still be formed.

### 5.5 Code organization (decision 216)

The physics stays in `src/clm_ml/processes/`, one file per process, pure functions. Bare
ground reuses the existing functions as they are and adds two files:

| File | Holds | Status |
|---|---|---|
| `processes/friction_velocity.py` | CLM's surface-layer (Monin-Obukhov) theory: `MoninObukIni`, `FrictionVelocity`, the stability functions | new; beside `turbulence.py`, which stays CLM-ml's canopy turbulence (Harman and Finnigan): two theories, kept apart |
| `processes/bare_ground.py` | `BareGroundFluxes`; the surface balance terms `hs`, `dhsdT`; `SoilFluxes`' correction by the change of ground temperature; emitted longwave | new |
| `processes/soil.py::soil_temperature` | an optional surface-balance term in the top row | additive: without it the arithmetic is unchanged (bit for bit) |
| `processes/snowpack.py::heat` | passes that term through | additive |
| ground roughness (`processes/snow.py`) | CLM's `zlnd` for bare soil; 0.01 m under the canopy | additive |
| `soil.py`, `snow_albedo.py`, `surface_runoff.py`, `hydrology.py`, `snow.py`, `snowpack.py` (the rest) | soil resistance, humidity, albedo, evaporation limits, phase change, water, snow | reused unchanged |

**The step.** `step.py::step` is today about 600 lines of orchestration with three parts
inline: (1) the ground column before the fluxes (soil water from the state, excess ice,
properties, albedo, the snow at the start of the step); (2) the canopy sub-steps; (3) the
ground column after the fluxes (heat solve, phase change, hydrology, the snowpack's end of
step, balance checks, the new state). A bare patch needs (1) and (3), not (2). Copying them
would make two versions that drift apart; a "bare" branch through the canopy step would
mix the two. So step 15.2 first moves (1) and (3), as they are, into a ground-column module
with two functions (a code-only change, bit for bit, in its own commit, as the snowpack's part
was moved to `processes/snowpack.py`). Then:

- vegetated step (`step.py`): column before → canopy sub-steps → column after;
- bare step: column before → `bare_ground` fluxes → column after.

Both share every line of the soil and snow code; they differ only in the middle.

**The driver.** The patch groups become C3, C4 or bare (now a C3/C4 flag), and
`patch_step` picks the step function for its group. `grid.py` and `domain.py` take PFT 0
(decisions 211, 212).

**The state.** A bare patch carries the same `State` as a vegetated one; its canopy fields
are held and unused. The driver keeps joining groups by slices and the restart format stays
one; separate state types per group would complicate both for a small saving in memory.

---

## 6. Derivatives

`BareGroundFluxes` has three fixed iterations and no stopping rule. It differentiates as it
stands, with no implicit-function rule needed. The places that need care:

- **Meier's thermal roughness**: `|T*|^0.25` has an infinite slope at T* = 0 (neutral, mostly
  at dawn and dusk). Use a safe power: the forward value is unchanged, and the derivative is
  finite at 0. Check whether CLM's value at T* = 0 is the intended limit.
- **Convective velocity**: `(−g u* θv* zi / θv)^0.333` is evaluated on both sides of
  `jnp.where`, and the base is negative when stable. It needs a safe base.
- **`FrictionVelocity`'s branches** on ζ (four ranges for momentum, four for heat). The
  values are continuous at the joins and the slopes are not, so a derivative with a kink is
  fine. Logs and powers of `1 − 16ζ` need safe arguments on the unused side.
- **ζ limits** (`min`, `max`): the derivative is zero where a limit holds, as in CLM.
- **The linearized surface balance**: the heat solve stays linear, so its derivative is
  exact.
- **Evaporation limit and dew switch** (`dqh > 0`): the derivative jumps at the switch, as in
  CLM. These are events, like the snow's (snow plan, section 7.3).

Tests: each new routine's gradient against finite differences (stable, unstable, near
neutral, dew, dry soil, snow-covered); then a day of a bare patch's step, with respect to
`zlnd`, `wind_min`, the soil parameters and the forcing.

---

## 7. Testing

1. **Routines against CTSM 5.4** (harness, rtol 1e-9 or better): `MoninObukIni`,
   `FrictionVelocity` (ζ sweeping every range), `BareGroundFluxes` (stable, unstable,
   dew, dry soil, snow over soil, frozen top level), the `tinc` correction and longwave of
   `SoilFluxes`. The heat solve is CLM-ml's (decision 209), so its top row is checked by
   the energy balance and a hand-built case, not against CLM.
2. **The port on the same inputs** (probe in scratch, not committed), where 5.0 = 5.4.
3. **Properties:** energy and water balance each step (recorded in `balance_error`); a bare
   patch in a gridcell does not change the others' results; tower runs with no bare patch
   are bit for bit unchanged (CHATS7 and the tower references). Grid references are
   regenerated (decision 211).
4. **Sequences against CLM:** a CLM single-point case at a bare gridcell (one hot desert,
   one cold bare/snow-covered high-latitude point), run with PFT-level history; compare a
   year of fluxes, ground temperature, soil water and snow (decision 213).
5. **The 1° globe** beside CLM, now on CLM's land basis: gridcell means and the bare
   patches' own fluxes.

---

## 8. Choices (settled with the maintainer, 2026-12-07)

| # | Question | Settled | Decision |
|---|---|---|---|
| B1 | Which patches are bare? | PFT 0 only. Vegetated patches keep the minimum plant area; CLM's per-step switch (`elai + esai < 0.05`, burial) is not translated: it would leave the layers' canopy state orphaned at each switch, with jumps and no gradient. O54 stays open for sparse canopies. | 208 |
| B2 | Heat solve of a bare patch | CLM-ml's fully implicit solve (as for vegetated and snow-covered patches, decision 185) with CLM's linearized surface balance (`hs`, `dhsdT`) in the top row; not CLM's Crank-Nicolson `SoilTemperature`. | 209 |
| B3 | Time stepping | CLM's: one flux solve per model step with the step's forcing, no sub-steps. | 210 |
| B4 | Grid accounting | Bare patches always included; gridcell output per m² of CLM's soil and crop land units; no option to leave them out. Revises decisions 28 and 108; grid regression references regenerated. | 211 |
| B5 | Bare towers | `pft: not_vegetated` allowed in `domain.yaml`. | 212 |
| B6 | Reference for whole runs | Two CLM single-point bare cases (a hot desert, a cold bare point with snow) with PFT-level history, and the 1° globe; an observed site later, in the evaluation phase. | 213 |
| B7 | Parameters | `zlnd`, `wind_min`, `a_coef`, `a_exp`, `zetamaxstable` and Meier's constants in `params.yaml` (differentiable), CTSM 6.0 values. | 214 |
| B8 | Ground under the canopy | CLM-ml's ground exchange under the canopy is kept (decision 199): a leafless deciduous patch and a bare patch on one gridcell exchange heat differently (decisions 199, 201). | 215 |

---

## 9. Order of work

| Step | Work | Ends with |
|---|---|---|
| 15.1 | Probes, no model code: CLM5.0 vs 5.4 for the four modules; harness builds and calls `BareGroundFluxes` and `FrictionVelocity`; count bare patches and area on the 1° globe; list CLM's bare-ground outputs to compare | findings in this plan (section 12) |
| 15.2 | Code only: the ground column before and after the fluxes moved out of `step.py` into their own module (section 5.5) | bit for bit; fast tests, bit-for-bit and noise-twin tests |
| 15.3 | `MoninObukIni`, `FrictionVelocity` (new `processes/friction_velocity.py`), golden tests, derivatives | tests pass |
| 15.4 | `BareGroundFluxes` (new `processes/bare_ground.py`), golden tests, derivatives | tests pass |
| 15.5 | The bare step: radiation, fluxes, heat solve with the surface balance, `SoilFluxes`, water, snow; balance checks | a bare tower runs a year |
| 15.6 | Patches: third group, grid PFT 0, bare towers, outputs, gridcell basis, schema, restarts | tower runs bit for bit; grid references regenerated; new end-to-end test |
| 15.7 | Gradient tier, timing test | within tolerances; slowdown reported |
| 15.8 | Coupled runs beside CLM (decision 213) | decision recording the comparison |
| 15.9 | Documents, docs site, close | phase closed |

---

## 10. Risks

- **Grid results change** once bare patches are included: every grid regression reference,
  the globe comparisons of earlier phases and decision 108's basis. There is no option to
  return to the old grid results (decision 211); earlier runs stay as recorded.
- **Deserts are new territory** for this model: very dry top levels (the soil resistance up
  to 1e6 s m⁻¹, evaporation limits) and hot surfaces; predicted soil water has not yet seen
  them.
- **Cold bare ground with snow**: the snowpack has so far always had a canopy above it. On a
  bare patch the snow's fluxes are CLM's own, which is a useful check of Phase 14, and may
  show issues there.
- **GPU layout** with three groups: padding per group may cost memory on the globe.

---

## 11. What stays out

- CLM's per-step bare switch for vegetated patches (decision 208); O54 stays open.
- Glacier, lake, urban and wetland land units.
- The human-stress indices.
- `use_subgrid_fluxes` (decision 184).
- Shared soil columns between patches (decision 23 option B).

---

## 12. What the probes of step 15.1 found (2026-12-07)

Probes and their outputs in `/glade/derecho/scratch/linnia/phase15/` (`probes/`,
`harness_probe/`); no model code changed.

**(a) CLM5.0 against CTSM 5.4** (CESM 2.2.2's CTSM, tag `release-cesm2.2.04`, against
`ctsm5.4.004`; comments, case and spaces ignored):

| Routine | Result |
|---|---|
| `MoninObukIni` | identical |
| `FrictionVelocity` | identical arithmetic (four arguments changed from `intent(out)` to `intent(inout)`) |
| `BareGroundFluxes` | 5.4 adds Meier's thermal roughness (chosen by `z0param_method`); updates the forcing heights `forc_hgt_t/q_patch = forc_hgt + z0hg` at each iteration, so `FrictionVelocity`'s heat and vapour profiles use the new roughness (5.0 keeps the heights fixed); records ζ, the iteration count, `kbm1`, the column roughness; `QSat`'s new interface |
| `SetRoughnessLengthsAndForcHeightsNonLake` | changed (Meier over snow, glaciers): already translated in Phase 14 |

So the port's `MoninObukIni` and `FrictionVelocity` (with its stability functions) are 5.4's
arithmetic and can be adapted (decision 182's rule); its `BareGroundFluxes` needs 5.4's two
changes above. The port's code is short and clear (171 and 280 lines), one patch's arithmetic
over arrays with the three iterations written out. Derivative hazards seen in it: the
convective velocity `(−g u* θv* zi/θv)^0.333` is computed on both sides of `jnp.where`, with a
negative base when stable (NaN gradients); Meier's `|T*|^0.25` (5.4 only) has an infinite slope
at T* = 0.

**(b) The harness calls CLM's routines.** A probe driver (a copy of the harness in scratch)
ran `MoninObukIni` and `BareGroundFluxes` (which calls `FrictionVelocity` three times) for a
bare patch: an unstable day, a stable night and dew, all finite. What a committed driver
needs in `build.py`:
- `BareGroundFluxesMod.F90` and `SurfaceResistanceMod.F90` added to the test build;
- a stand-in for `ch4Mod` (the methane module is not in CTSM's test build and brings much of
  the biogeochemistry; `BareGroundFluxes` writes one of its fields), like the urban stand-in;
- `InitAllocate` made public for seven types (energy fluxes, temperature, photosynthesis,
  human indices, canopy state, soil state, atmospheric forcing), so the driver can allocate
  every field the routine reaches;
- `BareGroundFluxesMod`'s parameters made settable, and `SurfaceResistanceMod`'s
  `soil_resis_method` (a module variable without a `private` keyword: a new kind of edit,
  `integer ::` to `integer, public ::`).
- Found on the way: `FrictionVelocity`'s `InitForTesting` sets `zlnd` and `zsno` swapped
  relative to the CTSM 6.0 parameter file (0.000775 and 0.00085); drivers set them
  explicitly. The snow-albedo driver stops when its case file is missing (the others skip):
  harmless with `generate_golden.py`, which writes every case file, but a fresh work
  directory cannot run the harness alone.

Seen in the three cases (CTSM 6.0 settings): both stable cases sit at ζ = `zetamaxstable` = 2;
at small u* Meier's thermal roughness exceeds the momentum roughness (0.016 against 0.00085 m
at u* = 0.03 m/s); unstable, sensible heat 152 W m⁻² for 15 K.

**(c) The 1° globe** (surface data of the grid compset, inside its land mask):

| | |
|---|---|
| gridcells with soil or crop land | 15 275 (14 346 run today) |
| gridcells that gain a bare patch | 14 030 (8 006 with at least 1 % bare) |
| gridcells all bare, not run today | 929: 424 south of 60° S, 258 between 0 and 30° N, 241 north of 60° N |
| bare soil in the soil and crop land units | 26.7 of 129.9 million km² (20.5 %) |
| patches | 72 575 today, +14 030 bare (+19 %) |

A fifth of the land these runs represent becomes bare soil, so gridcell means change
substantially in deserts and polar regions (decision 211). The added patches are cheap to
step (no canopy), but each carries the canopy fields of the state (decision 216): about 19 %
more state memory on the globe.

**(d) CLM outputs to compare a bare patch with:** per patch `FSH`, `FSH_G`, `EFLX_LH_TOT`,
`FGR`, `FSA`, `FIRE`, `TSA` (2-m temperature), `TSKIN`, `TAUX`; per column `TG`, `TSOI`,
`H2OSOI`, `SOILRESIS`, `SNOWDP`, `H2OSNO`; the surface layer `FV`, `OBU`, `ZETA`, `Z0HG_P`,
`Z0MG`, `RAH1`, `RAW1` (several inactive by default: the single-point cases add them with
`hist_fincl` and write patch-level history with `hist_dov2xy = .false.`).

**(e) A parameter to know:** CTSM 6.0's bare-soil roughness `zlnd` is 0.00085 m (CLM5:
0.01 m). Under a canopy this model keeps CLM-ml's 0.01 m. The bare patch's soil is
therefore about 12 times smoother than the ground under a canopy, as CLM6 has it (decision
214).

### 12.2 What step 15.5 found (2026-12-07)

The bare step (`bare_step.py`) was run in a probe (scratch,
`/glade/derecho/scratch/linnia/phase15/bare_probe/`) on the US-UMB experiment of Phase 14
(CRUJRA forcing, predicted soil water that freezes, the snowpack) with its patch's step
replaced by the bare step and the leaf and stem area set to zero, for 2008. The values below
are those after decision 219 (the first version, ced1d0f, did not pass the surface feedback
to the snowpack's heat solve: the column took the flux as given).

- The year runs (34 s on one CPU); no conservation check fails, including the bare patch's
  ground heat flux against the heat the column took in (decision 219); net radiation equals
  sensible + latent + ground heat each day to 1e-13 W m⁻².
- Snow lies January to March and melts in April (ground heat flux 40 W m⁻² that month);
  summer sensible heat 58-92 W m⁻², latent heat 35-45 W m⁻² (bare soil with CLM's soil
  resistance); three steps start a snowpack.
- Derivatives of a day's mean fluxes and top soil temperature with respect to `zlnd`,
  `zetamaxstable`, `wind_min`, `meier_beta`, `meier_c`: in July equal to finite differences
  to 8 digits. In January (snow, frozen soil) with the defaults they differ, because of the
  derivative-only rules of the phase change and the snow tables (decisions 124, 191, O94);
  with both set to `exact` they agree to about 0.02 %. The rules can change the sign of a
  derivative.
- Found reading CTSM's driver: O110 (frost or dew under a canopy is decided by the
  start-of-step temperature; CLM uses the temperature after the heat solve), O111 (the step
  that starts a snowpack on a bare patch; closed by decision 219: with the old order the
  probe's soil energy check failed by 93 W m⁻² on 2 January).

### 12.3 What step 15.7 found (2026-12-07)

- **Gradient tiers.** `tests/test_gradient_accuracy_bare.py` (in both tiers): forward
  derivatives of ten steps with respect to `zlnd`, `zetamaxstable`, Meier's two coefficients
  and the top soil level's temperature and liquid water at the start equal central finite
  differences on a May afternoon at CHATS and on new snow (the cold CHATS, exact rules); two
  cold days in reverse mode give finite gradients. The CPU tier (36 tests in 8 files) and the
  GPU tier (27 tests, job 8427815 on `77383bf`) pass. Two CPU tiers run at once on a login
  node are killed for memory (`-9`): run one at a time.
- **Timing** (`timing/results_model.jsonl`, CHATS7, 47 steps, CPU): vegetated patches cost
  what they did (prescribed soil water 10.7 ms forward and 48.1 ms gradient per step,
  Phase 12.7: 11.0 and 50.8; predicted soil water that freezes 10.5 and 53.2, Phase 12.7:
  11.9 and 54.2). A bare patch costs 0.3 ms forward and 2.1 ms gradient per step, about 35
  times less than a canopy patch.
- **The 1° globe on one A100** (1 January - 1 May 2000, 86 605 patches of which 14 030 bare,
  15 275 gridcells): 464 s per 10-day chunk against 441 s in Phase 14 without bare ground
  (+5 % for +19 % patches); peak host memory 10.6 GB (10.0).

### 12.4 What step 15.8 found (2026-12-08)

Decision 222 gives the setup and the numbers. In short: at an all-bare Saharan gridcell
CLM-ML's bare patch follows CLM to a fraction of a W m⁻² over 14 years (daily correlations
1.000); at an all-bare High Arctic gridcell the air and the soil follow CLM to 0.1 K and the
winter fluxes are equal, but the snowpack is 10-20 % lighter and melts out about 5 days
earlier (O112: CLM's fractional snow surface and the snow it keeps through some summers,
against CLM-ML's one surface). On the 1° globe every bare patch runs, Antarctica's interior
included; the January-April comparison of all-bare gridcells starts from another state than
CLM's and drifts warmer by April. The CLM cases' setup script fixed two things on the way: a
single column needs one task (the f09 layout took 15 nodes), and the 60-year spin-up runs as
three one-hour segments in the shared queue.

### 12.5 Close (2026-12-08)

Code unchanged since `d117780` (15.6) but for tests, the timing tool and documents. At the
close: fast tests 1403 pass; all of `tests/regression` 352 pass (at `d117780`, with the
Illinois grid test updated for its bare patches); the CPU gradient tier (36 tests) and the
GPU gradient tier (27, job 8427815 on `77383bf`) pass; the comparison with Fortran over May
2007 fails only `test_correlation[aux]` at 0.999896, as recorded in O91 before this phase.
The documentation site was not built (no Sphinx with the site's theme in the Derecho
environments); its pages changed only in Markdown. Left open: O54 (sparse and buried
vegetated canopies as bare ground), O112 (the bare Arctic snowpack). The branch waits for
the maintainer's merge, after `phase14/snow`.

