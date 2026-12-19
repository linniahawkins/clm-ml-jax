# What the model contains and how it was checked

This page lists the parts of CLM-ML-JAX, where each comes from, and the tests behind it. The
model is a translation: each part is judged by whether it computes what its Fortran
computes, not by comparison with observations. **No observations were used** to check or tune
any part listed here; an evaluation against measurements is still to be done.

The numbers come from the decision register (`docs/design/decisions.md`, cited as "decision
N") and the open items (`docs/design/open_items.md`, "O*N*").

## The parts

| Part | Setting | Translated from | Checked against |
|---|---|---|---|
| The multilayer canopy: radiation, turbulence (Harman-Finnigan roughness sublayer), leaf boundary layer, photosynthesis, stomatal optimization, plant hydraulics, the implicit flux-profile solution, interception | always | CLM-ml v2 ([gbonan/CLM-ml_v2.CHATS](https://github.com/gbonan/CLM-ml_v2.CHATS)) | CLM-ml v2's Fortran, routine by routine and over May 2007 at CHATS |
| Soil temperature (CLM-ml v2's heat diffusion) and prescribed soil water | default | CLM-ml v2 | the same |
| Predicted soil water: infiltration and runoff, ponded water, the Richards equation with CLM's adaptive sub-steps, the water table and drainage, CLM's roots and root water redistribution | `soil.water: predicted` | CTSM 5.4 (`ctsm5.4.004`) | CTSM's Fortran, routine by routine and in sequences; runs beside CLM |
| Soil water that freezes and thaws, the frost table and the perched water table | `soil.freeze_thaw` (on with predicted soil water) | CTSM 5.4 | the same |
| Excess ice (ice lenses in permafrost) | `soil.excess_ice` (off by default) | CTSM 5.4 | CTSM's Fortran |
| CLM's snowpack: up to 12 layers, compaction, water, heat, SNICAR-AD albedo (clean snow), grain growth, covered fraction, burial of the canopy | `snow.pack: layers` (on with predicted soil water that freezes) | CTSM 5.4 | CTSM's Fortran; runs beside CLM |
| Bare ground (CLM's bare-soil patch, PFT 0): Monin-Obukhov surface layer and bare-ground fluxes | `pft: not_vegetated` at a tower; always on grids | CTSM 5.4 | CTSM's Fortran; runs beside CLM |
| Starting from a CLM restart; the soil texture of every surface-data layer on grids | `initial_conditions.source: clm_restart`; `grid.soil_texture: layers` | CTSM 5.4 | CLM's soil properties on the whole globe |

Where the JAX model departs from its Fortran on purpose, the departure is listed in
[How the model works](how_the_model_works.md), section 5b.

## 1. Routine by routine, against the Fortran

Each translated function names its Fortran (`Fortran reference: Module.F90::Subroutine`)
and is tested on inputs recorded from that Fortran, at a relative tolerance of 1e-9. The
golden data are made by running the Fortran itself, by scripts in the repository, and are
never edited to make a test pass. In all, 980 golden cases (`tests/fortran_validation/`).

- **CLM-ml v2's canopy** (`clmml_harness/`, decisions 230-235): CLM-ml v2 is built with a
  module that records the canopy state just before and after each routine call, on chosen
  steps of CHATS in April and May 2007 (the most stable and unstable steps, calm nights, dry
  leaves, a wet canopy, dew, sunrise and sunset, midday, random steps). 24 routines are
  tested this way, among them photosynthesis, the stomatal optimization, leaf water
  potential, two-stream and longwave radiation, the Obukhov length, the wind profile and
  conductances, the flux-profile solution, interception and the soil temperature. Iterative
  solvers are compared within the Fortran's own stopping tolerance (decision 233). Two
  defects were found and corrected this way (decision 234); one difference is kept: the
  Fortran's single-precision constants in the soil's evaporative resistance (at most 1.8e-8
  relative, decision 239). Smaller helpers have older golden files (`test_golden_jax.py`).
- **CTSM 5.4's soil, snow and bare ground** (`ctsm_harness/`): drivers added to CTSM's own
  unit-test framework call one routine on inputs that sweep its cases (saturated and dry
  soil, ice, perched water, one to twelve snow layers, every stability regime). Sequences of
  up to 240 steps chain the routines in CLM's order: one step ahead (each step from the
  Fortran's state, 1e-9, the same number of snow layers) and free running (the same layers,
  within 1e-7; for freezing soil within the model's own round-off sensitivity).

Not yet done: a table of every function with a `Fortran reference:` line and the test that
covers it (O116).

## 2. Whole runs against CLM-ml v2's Fortran

May 2007 at CHATS, the configuration of Bonan, Burns & Patton (2026)
(`tests/test_fortran_python_comparison.py`, the six `.out` files of CLM-ml v2): every
output column within 2.5 % of the Fortran's (mean error at most 0.06 % of the column's
largest value) and correlated at r ≥ 0.9999 (lowest 0.999908, the top layer's leaf water potential;
decisions 250, 251).

## 3. Checks inside every run

Every step records the largest error of each conservation check, and the host stops the run
(or leaves the failing patch out) after each chunk: the canopy's energy (seven checks), the
canopy's intercepted water, Fortran's 15 checks of the implicit flux-profile solution (as
two checks, decision 237), the soil's heat with phase change, the bare ground's surface
energy, the soil water with pond and aquifer, and the snow's water. A test injects an error
just above each limit and requires the run to stop (`tests/regression/test_balance_checks_fire.py`).
The canopy-water check found canopy drip lost on steps without precipitation, now
corrected (decision 240).

## 4. The same answer however a run is divided

Tested bit for bit: the chunk length, restarts written during a run, and four devices, with
prescribed and predicted soil water, frozen soil, the snowpack and bare ground
(`test_invariance_new_physics.py`, `test_restart.py`, `test_devices.py`). Padding patches
change results only at round-off with predicted soil water (1e-13; O95). Known: a run
continued from its *end-of-run* restart differs from the uninterrupted run, because a run's
last step repeats its own forcing, as in CLM-ml v2 (O90).

## 5. Derivatives

- **Against finite differences:** every routine of the soil, snow and bare ground in each
  regime (`tests/clm_ml/test_routine_derivatives.py`); a whole snowpack step in seven regimes
  (first layer, division, merging, melt water, a cold night, the soil freezing and thawing);
  windows of 10 steps to 3 days with the default settings (CHATS, a cold CHATS, US-UMB in
  winter); the canopy over days at CHATS. Together the gradient tier
  (`tests/gradient_tier.py`), run on the CPU and on an A100.
- **Where the exact derivative is not used:** six derivative rules (water stress, Obukhov
  length, phase change, soil overflow, snow albedo table, grain growth table), each with
  its reason: [How the model works](how_the_model_works.md), section 6a.
- **Usefulness for calibration** (decision 241), for the snow parameters only: the
  derivative of each of 21 parameters compared with the response to changes of 1, 10 and
  25 %, over a day to a season, at US-UMB and an Arctic bare gridcell. Away from melt-out
  the derivatives follow the response; where they do not (melt-out, a thin new snow, large
  changes of low-density snow) is in section 6b. Not done: the soil and bare-ground
  parameters (O117), and twin calibrations that recover known parameters (O119).

## 6. Beside CLM (not an evaluation)

Coupled runs beside CTSM 5.4 runs of the same places and forcing, to see that the translated
physics behaves as CLM's does inside a different canopy model. Differences are expected
where the canopy differs.

- **Predicted soil water, US-MMS** (deciduous forest, 2010-2014; decision 148): the water
  balance closes to 2e-12 mm per step; drainage 255-462 mm a year against CLM's 298-461; the
  column water within 41 mm of CLM's at every year's end.
- **Freezing soil, US-MMS** (decision 167): frost in the upper 0.09-0.6 m each winter (CLM
  0.16-0.8 m); the winter soil is warmer than CLM's, from the canopy's ground energy
  balance, not the freezing.
- **The snowpack, US-UMB** (deciduous forest, 2000-2014; decisions 200, 224): daily snow
  water correlates with CLM's at 0.83; the snow lasts on average 2.6 days longer than CLM's
  (from 11 days earlier to 12 days later), and the peak is 18 mm larger: the weak exchange
  of heat between the ground and the air under a leafless canopy in CLM-ml v2 (decisions
  199, 201; O102).
- **Bare ground** (decision 222): in the Sahara every energy flux within 0.5 W m⁻² of CLM's
  on average; in the Arctic air and soil within 0.1 K, the snowpack 10-20 % lighter (O112).
- **The 1° globe** (72 575-86 605 patches on one A100; decisions 148, 167, 200, 222): every
  patch runs, the water balance closes to 4e-12 mm per step. Grid runs start without snow
  (O103).

## 7. Tests and where they run

- `tests/clm_ml`, `tests/fortran_validation`: after every change (about a minute).
- `tests/regression`: end-to-end runs against a reference recorded on NCAR's Derecho with JAX
  0.10.2, bit for bit there; elsewhere within the model's own round-off sensitivity (twin
  runs 1e-12 apart; decision 228).
- The comparison with CLM-ml v2's Fortran, the gradient tier on the CPU and a GPU, and the
  timing test: at the end of each phase of development.
- CI on GitHub runs the fast tests and the round-off-tolerant regression tests with JAX
  0.10.2 on Python 3.11 and 3.12, and builds this documentation.

The policy behind these tests: `docs/design/numerics_and_regression.md`.
