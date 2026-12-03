# Phase 13 plan: completing the soil (grids, the start of a run, excess ice, defaults)

Written 2026-12-03 on branch `phase13/soil` (from `phase12/frozen_soil`).
**Status: the choices of section 7 are taken (2026-12-03, decisions 168-172: all as
recommended, except choice 8: the phase branches from Phase 12 without waiting for merges).**
A short phase before the snowpack (Phase 14, `snow_plan.md`). It finishes what CLM's soil
does on the vegetated column that CLM-ML does not yet do, other than snow, and settles the
defaults that the maintainer left for later. Method as in Phases 10 and 12: translation of
`ctsm5.4.004`, equal to CLM's Fortran where CLM's code is translated, derivatives checked
against finite differences in each step.

Contents: 1 summary · 2 where the soil stands · 3 the four pieces · 4 derivatives ·
5 testing · 6 order of work · 7 decisions for the maintainer · 8 risks.

---

## 1. Summary

1. **CLM's soil hydrology on a vegetated column is translated** (Phases 10 and 12): every
   routine CTSM 5.4 runs there with its default settings, each equal to CLM's Fortran.
   What CTSM 5.4 has beyond that is either off by default (Van Genuchten retention curve,
   hillslopes, an aquifer at the bottom, VIC), on other land units (lakes, wetlands,
   glaciers, urban, crops), replaced by CLM-ml's own physics (soil moisture stress), or
   snow (Phase 14).
2. **Four pieces remain**, each small in code:
   - **A. Soil properties per level on grids** (O88). Towers can already take CLM's
     texture and organic matter level by level (decision 137); grid runs still use the
     surface dataset's top layer for the whole column. The same mapping, applied to grids.
   - **B. Starting a grid run from a CLM restart** (O12). Grid runs now start from
     interpolated monthly means, which Phase 12 found out of balance (the January globe
     exchanged more than 300 W m⁻² of phase-change heat on its first day in 1 % of the
     patches). The CLM run whose history files feed the grid runs also wrote restarts
     (every ten years from 1915), and CTSM's `initdata` has `clm60` restarts on the same
     f09 grid. They hold each column's temperature, liquid, ice, water table, perched
     water table, pond and excess ice (and the snowpack, for Phase 14).
   - **C. Excess ice.** On in CTSM 5.4's `clm6_0` physics (`namelist_defaults_ctsm.xml`;
     decision 159 says otherwise and is to be corrected). Ice lenses beyond the pore space
     in permafrost, from 0.5 m down to the bedrock, read from a 0.125° file or a restart.
     They thicken the levels, add heat capacity and conductivity, reduce the pore space for
     water, and only melt (the ground subsides); they never form again.
   - **D. Defaults** left open: CLM's roots (O93), `freeze_thaw` for predicted soil water,
     predicted soil water for grid runs, per-level soil for grids.
3. **Also in reach** (each a choice of section 7): O95 (padding round-off with predicted
   soil water: sums in a fixed order), O91 (find when the May 2007 comparison started to
   fail), O94 (a stable phase change, a science change).
4. **Effect.** A and B change global results; C changes permafrost regions only; towers are
   unchanged unless they choose the options. CHATS stays CLM-ml v2's, bit for bit.

---

## 2. Where the soil stands

| | Towers | Grids |
|---|---|---|
| Texture and organic matter | one value, a class, or per level from a CLM surface dataset (decision 137) | the surface dataset's top layer for every level (`grid.py`); organic matter in the top 0.5 m |
| Bedrock | given | `zbedrock` from the surface dataset |
| Start | `TSOI`, `H2OSOI` (and `SOILLIQ`, `SOILICE` with `freeze_thaw`) of a CLM history, or a restart | monthly means of those fields from a CLM history (O12), or a restart |
| Excess ice | none | none |
| Defaults | prescribed soil water, CLM-ml's roots, no freezing | the same |

---

## 3. The four pieces

### 3.A Soil properties per level on grids (O88)

- **CLM:** `SoilStateInitTimeConstMod` maps each soil level to the surface dataset's layer
  whose interfaces bracket its node, with organic matter at every level, capped at
  `organic_max`; below `nlevsoi` the bottom layer and no organic matter.
- **Now:** translated for towers (`setup.soil.texture_profile`); `grid.py` reads only layer
  0 of `PCT_SAND`, `PCT_CLAY`, `ORGANIC`.
- **Change:** `grid.py` reads all layers and calls `texture_profile`; an option of the grid
  domain (`soil.texture: top_layer | layers`), its default choice 4.
- **Check:** porosity, saturated suction, `b` and conductivity against CLM's (`WATSAT`,
  `SUCSAT`, `BSW`, `HKSAT` of the CLM run's initial history `h0i` where it has them; as
  US-MMS was checked in decision 137).

### 3.B Starting from a CLM restart (O12)

- **What a CLM restart holds** (checked in a `clm60` f09 restart): per column
  `T_SOISNO`, `H2OSOI_LIQ`, `H2OSOI_ICE` (snow and soil levels), `ZWT`, `ZWT_PERCH`,
  `H2OSFC`, `EXCESS_ICE`, and the snowpack (`DZSNO`, `frac_sno`, ...); `cols1d_*` give each
  column's gridcell and land unit.
- **Mapping:** CLM has one soil column for all natural vegetation of a gridcell; CLM-ML has
  one per patch. Every natural patch of a gridcell takes the state of the gridcell's
  natural vegetated column (land unit type 1). Crop columns are not used (CLM-ML has no
  crops).
- **Change:** `domain.yaml` (grids) `initial_state: {from: history_monthly_means |
  clm_restart, file: ...}`; the reader in `io/`, beside the history reader; the state goes
  through the same checks as now (water within porosity, the CHATS-style adjustments do
  not apply to grids). Towers: the same reader takes the column at the tower's gridcell
  (CLM single-point runs write restarts too), as an option.
- **What it does not give:** CLM-ML's own equilibrium. A restart is CLM's balance, not
  CLM-ML's (Phase 12: CLM-ML's winter soil is warmer than CLM's). Spin-up of CLM-ML itself
  (repeating a year from its own restarts) is choice 5.
- **Which restart:** the f09 `clm60` restarts in CTSM's `initdata` (permanent, on
  campaign storage) or the restarts of the CLM run whose histories the grid runs read
  (scratch, may be purged). Choice 6.

### 3.C Excess ice

What CTSM 5.4 does with `use_excess_ice` (a vegetated column, no snow):

| # | Where (CTSM 5.4) | What | |
|---|---|---|---|
| 1 | `WaterStateType::InitCold` | cold start: `dz × denice × exice_init` in every level at or below the one holding 0.5 m, above the bedrock, if frozen; the top level never | T |
| 2 | `ExcessIceStreamType` | `exice_init` (volumetric, 0.125°) from `exice_init_0.125x0.125_c20220516.nc` | T (read once at setup; or the restart's `EXCESS_ICE`) |
| 3 | `SetSoilWaterFractions` (SoilHydrologyMod) | ice fraction with the level thickened by the excess ice: `(ice + excess)/(dz_ext × denice)` | T (already translated without the term) |
| 4 | `SoilThermProp` | excess ice in the saturation of the conductivity and in the heat capacity | T |
| 5 | `SoilTemperature` | the levels thickened (`dz`, `zi`, `z` shifted down by the ice above) for the heat solve | C (choice 3): CLM-ml's solve given the thickened levels |
| 6 | `Phasechange_beta` | above 0 °C excess ice melts once the level's own ice is gone (levels 2 and below); its meltwater joins the level's liquid; it never refreezes as excess ice; subsidence `exice_subs` | T (the harness calls the routine in place with its excess-ice branch) |
| 7 | `TotalWaterAndHeatMod` | excess ice in the column's water and heat | T (the water balance check) |

- **Option:** `soil.excess_ice: false | true`, requires `freeze_thaw`.
- **State:** `excess_ice` per level (kg m⁻²). Restart format 9 (Phase 14 then takes 10).
- **Outputs:** excess ice, its melt, subsidence.
- **Towers:** off unless chosen; US-MMS has none.

### 3.D Defaults

Choices 1-2 of section 7. Changing a default changes the results of every experiment that
does not set the option, so each is recorded as a decision, and the regression references
of the affected compsets are regenerated explicitly.

---

## 4. Derivatives

- A: properties are set up once; their gradients with respect to texture parameters are
  as now.
- B: a reader, no derivative.
- C: excess ice only melts: `max(0, ice − melt)`, a one-sided limit; the derivative is
  exact between switches. The thickened levels make `dz` depend on state inside the heat
  solve: checked against finite differences, including at zero excess ice (no NaN from
  divisions by thickness).
- Each step ends with its finite-difference checks; the gradient tier gains an excess-ice
  case on a permafrost column.

---

## 5. Testing

- **A:** CLM's per-level properties for a set of 1° gridcells (sandy, clay, peat) equal to
  CLM's history values to single precision; the grid regression test regenerated for this
  change only (stated in the commit).
- **B:** the restart reader on a small extract of a CLM restart (a few gridcells, made by
  a script in `tests/`, skipped where the file is absent); every patch's starting state
  equals its column's; a run from it closes its water and energy balances from the first
  step; the first-day phase-change heat on the January globe against Phase 12's start.
- **C:** golden data from the CTSM harness: `Phasechange_beta` with `use_excess_ice` on
  (sweeps of excess ice from none to several times the pore space, above and below 0 °C,
  the top level and below), `SetSoilWaterFractions` and `SoilThermProp` with excess ice;
  the cold start against CLM's `InitCold` for profiles of temperature and bedrock. Water
  and energy conserved, with subsidence; a column without excess ice is bit for bit the
  run without the option.
- **All:** existing tests unchanged where the options are off; noise twins; the tiers of
  CLAUDE.md.

---

## 6. Order of work

| Step | Content | Ends with |
|---|---|---|
| 13.0 | Branch: on `phase12/frozen_soil`, or on `main` after Phases 10-12 are merged (choice 8) | |
| 13.1 | Probes: the restart's columns and fields; CLM's per-level properties in the `h0i` history; the harness with `use_excess_ice`; which `initdata` restart fits our 2000 runs | a short report; section 7 settled |
| 13.2 | A: per-level soil on grids | tests; the grid regression regenerated |
| 13.3 | B: the CLM restart reader; a grid run from it | tests; the January globe's first day |
| 13.4 | C: excess ice | golden tests; derivative checks; a permafrost tower-style test |
| 13.5 | D: defaults; O95 if chosen | regression references regenerated as decided |
| 13.6 | Coupled runs: the 1° globe for ten days of January and July from the restart, with per-level soil and excess ice, beside Phase 12's runs; US-MMS unchanged | a decision with the results |
| 13.7 | Close: decisions (from 168), open items, CLAUDE.md, documentation | all tiers |

---

## 7. Decisions for the maintainer

| # | Choice | Recommendation |
|---|---|---|
| 1 | CLM's roots (`soil.root_conductance: clm`, `root_biomass: from_leaf_area`) as the default of predicted soil water | yes: they follow CLM through the 2012 drought (decision 151); prescribed runs stay CLM-ml v2's |
| 2 | `freeze_thaw` the default of predicted soil water; predicted soil water the default of grid runs | `freeze_thaw` yes; predicted soil water on grids after Phase 14 (frozen soil without snow is not realistic in winter) |
| 3 | Excess ice in the heat solve: the levels thickened as CLM does, or the soil levels kept and only mass, heat capacity and conductivity changed | thickened, as CLM |
| 4 | Per-level soil the default of grid runs | yes: prescribed grid runs read CLM's water, which CLM computed with per-level soil |
| 5 | Spin-up of CLM-ML itself (repeat a year from its own restarts) | a documented recipe using existing restarts and `run.yaml`, no new code; a CLI command later if used often |
| 6 | Which CLM restart for the globe | CTSM's `initdata` `clm60` f09 restart of 2000-01-01 (permanent); the scratch run's restarts only for comparisons |
| 7 | O95, O91, O94 in this phase | O95 yes (small); O91 yes (a bisection, no code change unless a defect is found); O94 no (a science change for its own discussion) |
| 8 | Branch | merge Phases 10-12 first (maintainer: branch from Phase 12) |

---

## 8. Risks

- **Column mapping.** CLM's natural column holds the soil of all its PFTs; CLM-ML's
  patches start equal and then diverge. Expected and harmless, but the first days are
  compared per gridcell, not per patch.
- **Restart versions.** `clm60` restarts from CTSM 5.3 may name fields differently from
  5.4's; the probe checks.
- **Scratch purge** of the CLM run's restarts (choice 6 avoids depending on them).
- **Excess ice and CLM-ml's heat solve** (choice 3): CLM shifts the depths of all levels
  below an ice lens; the canopy sees only the top level, so the effect on the canopy is
  small, but the soil temperature profile shifts.
