# Phase 17 plan: release 1.0.0 with predicted soil water

Agreed with the maintainer on 2026-12-17 (decisions 225-238). Open items: O113 (CI), O114
(derivatives), O115 (documentation), O116 (CLM-ml v2 golden tests), and the blockers of
decisions 227 and 230.

## Goal

Tag version 1.0.0 of CLM-ML-JAX, with predicted soil water, frozen soil, CLM's snowpack and
bare ground, once the **software is shown to be accurate**:

1. every translated routine equals its Fortran (CLM-ml v2 or CTSM 5.4);
2. a whole run equals CLM-ml v2's Fortran where CLM-ml v2 applies (prescribed soil water);
3. derivatives equal finite differences wherever the model is smooth, and are documented
   where they are not;
4. a run gives the same answer however it is divided (chunks, restarts, padding, devices);
5. the tests pass on CI and on Derecho, and the documentation describes the model as it is.

**Not in this phase:** evaluation against observations (maintainer, 2026-12-17). The release
notes say plainly that the new physics was checked against CLM's code, not observations.

## 1. Decisions (settled 2026-12-17)

| # | Question | Options | Decided |
|---|---|---|---|
| D1 | Default `soil.water` in 1.0.0 | keep `prescribed` (CLM-ml v2, bit for bit with the papers) / `predicted` | `prescribed` stays the default, `predicted` a fully supported option (decision 226) |
| D2 | Version number | 1.0.0 / 0.2.0 | 1.0.0 (decision 225) |
| D3 | Open items: blockers or documented? | each item below | O90, O4: blockers (accuracy of the software; O91 at first, documented since decision 231); O103 (grid runs start without snow): a blocker if 1.0 offers global snow runs, otherwise documented; O28, O5, O6, O53, O54, O95, O104, O108, O109: documented as known limitations (decision 227) |
| D4 | JAX in CI | pin 0.10.2 in CI / test the newest JAX too | pin 0.10.2 for the required jobs; the newest JAX in the weekly job only, as information (decision 228) |

## 2. Steps

### 17.1 CI back to green (implementation)
CI has failed on every run since early December, `main` included. Causes, from the job
results (the logs need the maintainer's login):
- `jax>=0.10.2` is not pinned: Python 3.12 jobs get JAX 0.12.1 (0.10.2 is the last JAX for
  Python 3.11), so bit-for-bit comparisons fail there;
- GitHub's processors are not Derecho's: last-bit differences, failing at random;
- the coverage job fails on every run: `pytest.ini` adds `--no-cov`, pytest-cov warns that
  coverage is disabled, and `filterwarnings = error` makes the warning a failure (reproduced
  on Derecho).

Work: read the logs (the maintainer pastes them); a CI constraints file pinning JAX 0.10.2;
on GitHub run the noise-twin and tolerance tests, keep bit for bit on Derecho (where the
reference is recorded); fix the coverage job; the weekly suite green. Decision recorded.

### 17.2 Agreement with CLM-ml v2's Fortran (O91): dropped
Not pursued (maintainer, 2026-12-17, decision 231): one column, in the fourth decimal of
its correlation; documented as a known limitation. The original description:
The May 2007 comparison fails in one column (top-layer leaf water potential, up to 0.17 MPa
on dry afternoons), introduced in the modernization's Phases 1-5. Bisect over those commits
with the comparison test (CPU batch jobs), find the change, diagnose with probes, bring the
diagnosis to the maintainer before any code change.

### 17.3 Golden tests of CLM-ml v2's canopy routines (O116; blocker, decision 230)
**Status 2026-12-18:** harness and 24 routines done (decisions 232-235, 239), with CLM-ml's soil
column, the sub-step averaging and the layer setup; left: the inventory table (O116).

Found 2026-12-17 (inventory of the functions marked `Fortran reference:`): the CTSM physics
(soil water, frozen soil, snow, bare ground) has routine-level golden tests, but of CLM-ml v2
only the helpers do (temperature functions, beta distributions, the Prandtl number, the ψ̂
lookup, leaf boundary layer and heat capacity, saturation vapour pressure, the tridiagonal
solvers). Leaf photosynthesis, the stomatal optimization, leaf water potential and plant
hydraulics, two-stream and Norman radiation, longwave, the flux-profile solution, the
Obukhov length (`ObuFunc`, `GetObu`, `HF2008`), the wind profile and conductances,
interception and CLM-ml's soil temperature are compared with the Fortran only end to end (the
May 2007 comparison, O91). 121 of the 194 functions with a `Fortran reference:` line are not
called by name in a golden test; some are thin wrappers reached through others. The
CLM-ml v2 golden JSON files were made in May 2026 (`df6e299`) with Fortran test programs that
are not in the repository.

**Work:**
1. *A CLM-ml v2 harness* beside the CTSM one (`tests/fortran_validation/clmml_harness/`):
   the Fortran of [gbonan/CLM-ml_v2.CHATS](https://github.com/gbonan/CLM-ml_v2.CHATS) built
   on Derecho (a compile job, shown first), small drivers that set a routine's inputs, call
   it and write its outputs as golden JSON. The build and generation scripts in the
   repository so that anyone can regenerate the data.
2. *Inputs* (decision 232): captured from the Fortran's own CHATS run, April-May 2007: the
   canopy state just before and after each routine on chosen steps (day and night, stable
   and unstable air, dew, rain, dry afternoons, low sun). No hand-set edge cases.
3. *Golden tests* at rtol 1e-9, as for the CTSM routines, for every routine listed above;
   the inventory as a table (routine, golden test or the reason it has none), kept in
   `tests/fortran_validation/` and rerun at the end of the phase.

Where a routine differs from its Fortran, the difference is diagnosed with probes and
brought to the maintainer before any change (a departure kept on purpose, such as the 25
fixed secant steps of the Obukhov solver, is tested against the Fortran's own algorithm where
possible, or recorded). Golden JSON files are never edited to make a test pass.

### 17.4 Accuracy of the software beyond single routines
Planned 2026-12-17 (decisions 236-238). Order: 4.3 and 4.4 first (no change of results), then
4.2 and 4.1 (they change results and the reference), then 4.5.

**4.1 Restarts (O90): not done (maintainer, 2026-12-17; decision 236 withdrawn).** Restarts
written during a run resume bit for bit (prescribed and predicted soil water, frozen soil,
snow, bare ground). A run continued from its end-of-run restart differs from the
uninterrupted run (the forcing at the two ends of a run repeats its edge record, as CLM-ml
v2's Fortran): documented as a known issue for the release notes.

**4.2 Fortran's checks of the flux-profile solution (O4; blocker; decision 237).** The 15
checks of `ErrorCheck01` and `ErrorCheck02` (`flux_profile.implicit_errors`) recorded every
stage as two entries of `balance_error`, each the largest error relative to the Fortran's
limit; the host message names the check. Timing test before and after; the reference is
regenerated (the record grows).

**4.3 Conservation with the new physics.** Checked every step now: the canopy energy (seven
checks), the soil heat with phase change (canopy and bare patches), the bare ground's surface
energy, the soil water with pond and aquifer, the snow water. Added: the canopy's intercepted
water (decision 238). Each check is shown to fire: a test injects an error just above its
limit and requires the run to stop (or the patch to be excluded).

**4.4 Invariance.** Tested now: chunk length, mid-run restarts, padding and four devices with
prescribed soil water; mid-run restarts with the new physics. Added with predicted soil water,
frozen soil, snow and a bare patch: chunk length (bit for bit), four devices (bit for bit), and
padding at round-off (1e-13, O95).

**4.5 GPU (O104; documented unless a clean fix appears, decision 227).** A GPU probe (`gpudev`,
UCLB0069, shown first) writes the buried crop patch's shortwave balance error per step to find
the amplifying operation; then fix or document.

**4.6** O5 (solver stopping rules) closed by decision 233.

**Status 2026-12-18:** 4.2 done (O4 closed); 4.3 done, each check shown to fire
(`test_balance_checks_fire.py`), and the canopy-water check found the drip lost without
precipitation (decision 240, fixed); 4.4 done for chunk length and four devices
(`test_invariance_new_physics.py`); 4.5 not reproduced alone on the GPU, documented (O104).
Cost of the new checks: 1.07x forward, 1.01x gradient (8 CPU steps).

### 17.5 Derivatives of soil water, frozen soil, snow and bare ground
**What exists now** (`tests/test_gradient_accuracy_{soil_water,frozen_soil,snow,bare}.py`):
forward-mode derivatives over 10-step windows against central finite differences, all at
CHATS7 or an 18 K colder CHATS7; a two-day reverse-mode gradient checked against finite
differences for soil water only; for snow and bare ground the multi-day reverse-mode tests
check only that the gradient is finite and non-zero; the snow and bare tests use the exact
table and phase-change rules, not the defaults users get; a subset of parameters; some
routines (runoff, drainage, snow cover, the snowpack's assembly) may have no routine-level
derivative test (to be checked in the inventory).

**Work:**
1. *Inventory:* every differentiable input that soil, snow and bare ground read (each
   `params.yaml` entry, each state field, the forcing) against the test that checks its
   derivative. Gaps listed.
2. *Routine level:* for every process function, forward-mode derivatives against central
   finite differences in each regime: saturated, dry, near the wilting point, a perched
   table, freezing, thawing, one and many snow layers, layers merging and dividing,
   melt-out, bare soil wet and dry, stable and unstable. Tolerances fixed before running.
3. *Chunk level, with the default settings:* windows of 1-5 days through each regime
   above, reverse mode checked against finite differences of several sizes (a step-size
   sweep tells a kink from a wrong derivative).
4. *More than one tower:* US-UMB (snow under a deciduous forest), US-MMS (drought),
   a Sahara and an Arctic bare gridcell. These are gradient checks only, not evaluation.
5. *GPU:* the same derivatives on an A100 (`jobs/grad_gpu.pbs`) equal the CPU's.
6. *Where the derivative is not exact:* a table for users of every derivative-only rule
   (water stress, Obukhov length, phase change, snow tables) and every known unbounded or
   kinked derivative (O94, O98, O108), with what the user should do.

Each discrepancy is diagnosed with probes and brought to the maintainer before any change.
New tests go into the gradient tier; its run time on the CPU is reported (now ~30 min).

**Usefulness for calibration (decision 241; the core of 17.5).** The work above shows a derivative is *right*; this shows where it
is *useful*: an exact derivative misleads a calibration when it is zero while the response
over a realistic change is not (thresholds, clamps, level and layer switches), much larger
than that response (steep transitions, O94), growing with the window (feedbacks through snow,
ice and the lagged rules), or rough (a local slope unlike the trend over the range, decision
204). A zero where the process is inactive (snow parameters in July) is right.

1. *Local slope against the response over the range.* For each calibrated parameter and
   target: the reverse-mode derivative and secants over ±1, ±10 and ±25 % of the parameter's
   range. Each pair is classed: useful (they agree), inactive (both zero), blind to a
   threshold (slope about 0, response not), rough or exploding (slope much larger, or of the
   other sign).
2. *Window length:* 1 day, 1 week, 1 month, 1 season. Where the slope stops agreeing with
   the ±10 % response gives each process's longest useful calibration window.
3. *Switch census* for the cells that fail: how often each non-smooth point is crossed in
   the window (snow layers merging and dividing, the water table's level, the phase change's
   branches, frost and dew, the stability regime), to name the cause.
4. *Twin calibrations* (moved to a later phase, for every process at once: decision 247, O119): synthetic observations from perturbed parameters, recovered with
   gradients (as `chats_demos` step 7), for the soil and snow parameters.
5. *Adjustments* (moved with step 4, decision 247), each a science choice of the maintainer, forward values unchanged: a
   derivative-only rule (as the phase change, water stress, Obukhov length); leaving a
   numerical parameter out of gradient calibration; calibrating another form of the
   parameter (its logarithm, a scale); shorter windows, or the state as uncertain at each
   window's start.

*Places:* CHATS7 (control), US-UMB winter-spring (snow), US-MMS summer 2012 (drought), an
Arctic bare gridcell (freeze and thaw). *Targets:* latent and sensible heat, GPP, snow
water and depth, soil water of the top 0.5 m, runoff; daily, monthly and seasonal means.

*Parameters:* calibrated (physical) or not (numerical choices, caps, constants):

| Group | Calibrated | Not calibrated |
|---|---|---|
| hydrology | `e_ice`, `fff`, `baseflow_scalar`, `n_baseflow`, `perched_baseflow_scalar`, `pc`, `mu`, `aq_sp_yield_min`, `slopebeta`, `slopemax` | none |
| snow | `wimp`, `ssi`, `eta0_vionnet`, `ceta`, `rho_max`, `drift_gs`, `tau_ref`, `wind_snowcompact_fact`, `upplim_destruct_metamorph`, `snw_rds_min`, `snw_rds_refrz`, `fresh_snw_rds_max`, `xdrdt`, `c2_liq_brun89`, `accum_factor`, `n_melt_coef`, `int_snow_max`, `b1_param`, `b4_param`, `meier_param1`, `meier_param2` | the six `snow_dzmin_*`/`snow_dzmax_*` (layer discretization), `h2osno_max` (a cap) |
| bare ground | `zlnd`, `a_coef`, `a_exp`, `meier_beta`, `meier_c` | `zetamaxstable`, `wind_min` (limits), `nu` (a constant) |
| PFT, roots | `root_radius`, `root_density`, `root_resistivity`, `root_profile_beta`, `root_to_leaf_ratio`, `root_conductance_max`, `root_psi50`, `root_ck` | `zeta_max_stable` (a limit) |

Open for the maintainer: the soil's hydraulic and thermal properties (from sand, clay and
organic matter of the surface data) are not in `params.yaml`, though they are often the most
calibrated soil parameters; whether to make them calibratable (for example as scale factors)
is a separate decision.

**Status 2026-12-18 (where to resume):**
- *Done.* Item 1, the inventory (a survey; the list of gaps is in scratch, below, not yet a
  table in the repository). Item 2, routine level, mostly: 16 small soil, snow and
  bare-ground routines (`tests/clm_ml/test_routine_derivatives.py`), one assembled snowpack
  step in four regimes (first layer, division, melt water, a cold night;
  `tests/test_gradient_accuracy_snow_step.py`, in the gradient tier), grain growth.
- *Usefulness, first place (US-UMB, 2000, the 21 snow parameters, windows of 1, 7 and 28
  days from 1 February (accumulation) and 26 February (melt)).* Most pairs are
  insensitive (a ±25 % change below what a calibration could see). Accumulation: the slopes
  of `upplim_destruct_metamorph` and `rho_max` were twice the response for the fluxes and of
  the wrong sign for the albedo. Diagnosed: the grain growth table's interpolated
  derivative (the growth time scale changes several-hundredfold between neighbouring rows);
  fixed by decision 242 (no derivative through that table; `snow_table_derivative` renamed
  `snow_albedo_derivative`, still interpolated). With it the slopes equal finite changes of
  1-25 % for every output over 28 days. Melt: the date the snow disappears moves with
  `b1_param`, `n_melt_coef` and others, a switch no derivative sees (slopes exploding or
  blind in 7- and 28-day windows); not a defect, to be documented with advice (item 6).
- *Decision 242 tested and re-classified.* The tiers passed except the snow derivative
  test's freezing night, failing since decision 224 (Phase 16): its pack starts at the
  melting point, on the saturation vapour pressure's switch from water to ice (CLM's too);
  the test now leaves that input out of its count of close agreements (decision 244).
  US-UMB with decision 242 (`classes_242.txt`): the accumulation window has no wrong-sign,
  exploding or off pair left (28 days: 7 useful, 2 local, the rest insensitive); the melt
  window's classes are unchanged (so not the growth table). Switch census of the melt
  window (7 days, the 9 parameters with troubled pairs, changes of 1, 10 and 25 %;
  `census.py`, `census.out`, `census_melt.json`): the snow is gone at step 319 of 336 in the
  base run and between steps 227 and 325 in the changed runs (`b1_param` -25 % the
  earliest). Over the steps before the earliest melt-out every pair that responds is useful
  (17 useful, 55 insensitive, none wrong-sign, exploding, blind or off): the melt window's
  troubled pairs are the melt-out switch, item (a) done.
- *Item (b), more places (2026-12-18; `snow_usefulness.py --experiment`; results
  `classes_umb_early.txt`, `classes_umb_season.txt`, `classes_arctic.txt`).* US-UMB early
  winter (from 18 November 2000, the first pack): 1 day 1 useful pair; 7 days 7 useful, 1
  local; 28 days 21 useful, 5 local, 2 off (`accum_factor` for the sensible and ground heat,
  slopes 3-8 times smaller than the response; not diagnosed), none wrong-sign, exploding or
  blind; parameters insensitive in February matter (`wind_snowcompact_fact`,
  `fresh_snw_rds_max`, `accum_factor`). US-UMB season (90 days from 1 December 2000, before
  the melt): 5 useful, 4 local (`rho_max`, `wind_snowcompact_fact` and
  `upplim_destruct_metamorph` for the soil temperature and depth at the end: right for small
  changes, the response curving over 10 %), the rest insensitive; none wrong-sign, exploding,
  blind or off: away from melt-out the slopes stay useful over a season. Arctic bare gridcell, onset (from 8 September 2000):
  1 day 8 blind (a first layer forming and merged away within a step at 1 cm, O118); 7 days
  2 useful, 5 off, 2 blind, 1 exploding; 28 days 7 useful, 1 off, 1 blind (the albedo through
  the grain growth table's density rows, O118); melt (from 20 June 2001): 7 days 3 useful,
  the rest insensitive.
- *Items (c), (d).* `tests/test_gradient_accuracy_snow_us_umb.py` (decision 245; reverse
  mode, default settings, 3-day accumulation and melt windows; the melt-out step with the
  exact rules); `tests/test_gradient_accuracy_snow_step.py` with layers merging and the soil
  freezing and thawing (7 regimes). Melt-out and a perched table do not occur in the step
  test's three days; melt-out is tested at US-UMB, the perched table at routine level only
  (`test_processes_frozen_soil.py`).
- *Item 6 done (decision 246).* The table for users: `how_the_model_works.md` 6a (the six
  derivative rules, their defaults, where the exact derivative fails, when to change them) and
  6b (where a derivative misleads a calibration, from the usefulness probes, with what to do).
  Left in 17.5: item 5 (GPU gradient tier with the new tests), the gradient tier's CPU run
  time. Usefulness steps 4-5 (twin calibrations; adjustments) moved to a later phase, for
  every process at once (decision 247, O119).
- *Item 5 done (2026-12-19).* The gradient tier on the CPU at 87d32db: 46 passed in 65 min
  (frozen soil 19 min, the model API 12, soil water 8.5, US-UMB snow 8.1). On an A100 (job
  8597574, at 7a0fb10): the same 46 passed in 5 h 52 min; the job stopped at its 6 h walltime
  in `test_model_patches.py`, whose PFT gradient did not run (decision 252, O120).
- *Next, in order.* (a) Done (above): re-classify US-UMB with decision 242: which melt-window cells are
  left, and whether they are all the melt-out switch (switch census, usefulness step 3).
  (b) Snow only in this phase (decision 243; soil and bare ground: next phase, O117): a
  season window and early winter at US-UMB (the parameters insensitive in February may
  matter there), and the snow of an Arctic bare gridcell.
  (c) Items 3 and 4 as committed tests: 1-5 day windows with the default settings, reverse
  mode against finite differences of several sizes, at more than one tower (the snow and
  bare reverse-mode tests now check only that the gradient is finite). (d) Routine tests
  still missing: snow layers merging, melt-out, a perched table, freezing and thawing.
  (e) Item 5 (GPU gradient tier with the new tests) and item 6 (the table for users), and
  the gradient tier's CPU run time (usefulness steps 4-5: a later phase, decision 247). Propose a concrete plan for (b)-(c) to the maintainer
  before starting.
- *Probes and notes* (scratch, not in the repository):
  `/glade/derecho/scratch/linnia/phase17/usefulness/` (`snow_usefulness.py`, `classify.py`,
  `diagnose.py`, `table_probe.py`, `growth_check.py`, the job scripts and results; the
  probe experiment `us_umb/`), and `/glade/derecho/scratch/linnia/phase17/notes/`
  (`derivative_inventory_summary.md`, `snow_table_rule_diagnosis.md`).

### 17.6 Documentation
**Status 2026-12-19: done** (O115, O50 closed). README and front page: the soil, snow and
bare-ground options, CLM's citation; `how_the_model_works.md`: section 1,
the skeleton (bare step, `ground_column`), the state table, sections 5 and 7 (bare ground,
Fortran's checks now run, O90, O54, O103; O91 closed by decision 251); `examples.md`: predicted soil water
(`chats7_1day_soil`); `CONTRIBUTING.md`: the two harnesses, the tiers with the gradient tier;
`numerics_and_regression.md` section 7 (soil, snow, bare ground); `CITATION.cff`: CLM5
(Lawrence et al. 2019), CTSM 5.4 (no acknowledgement of `gentine/cesm-jax`: decision 249); `CHANGELOG.md` and its page; the page
`docs/checks.md` ("What the model contains and how it was checked": no "1.0" in its title,
decision 248). The API reference (O49) not done. The site builds without warnings
(alabaster: furo is not in the Derecho environment). Not done: a snow example (it needs a
compset for US-UMB, new code: proposed to the maintainer).

Found 2026-12-17:
- `README.md` and `docs/index.md` do not mention predicted soil water, frozen soil, snow
  or bare ground;
- `how_the_model_works.md` section 7 still says "No bare ground"; section 6 (gradients)
  describes two derivative rules, not the phase-change and snow-table rules; section 1
  describes only the canopy;
- `docs/examples.md` has no example with predicted soil water or snow;
- `CONTRIBUTING.md` unchanged since 2026-11-24 (O50: the testing tiers, the CTSM harness);
- `numerics_and_regression.md` has nothing on the snowpack or bare ground;
- `CITATION.cff` and the README cite CLM-ml v2 only: add CTSM 5.4 (the soil, snow and
  bare-ground physics) and acknowledge `gentine/cesm-jax` (functions adapted, permission
  given), with the reference the colleague prefers;
- no CHANGELOG (O52).

Work: correct and complete each of these; a page "What 1.0 contains and how it was
checked" (the golden tests, the Fortran comparisons, the gradient tests, the CLM
comparisons of Phases 10-16, and that no observations were used); the API reference (O49)
only if the maintainer wants it; the docs build with warnings as errors.

### 17.7 Closing and the release
**Revised 2026-12-19 (decision 248):** Phase 17 closes without a release: the tests below, CI
and the documentation build, but no version change, tag or release notes (O52, a later
phase); the CHANGELOG lists the work under "Unreleased".

**Closed 2026-12-19** (decisions 225-252). At 43ffd8f (job 8597759, CPU): the fast tests 1442
passed; all of `tests/regression` 374 passed; the CLM-ml v2 golden tests are in the fast tier
(no slow ones left); May 2007 against CLM-ml v2's Fortran 12 of 12 (at 7a0fb10, after the
test's fix, decision 250; lowest correlation 0.999908). The gradient tiers: 17.5 item 5. The
timing test: a chunk 12.4 ms per step forward and 51.3 ms its gradient (8 steps, CPU), 12.9
and 56.0 on 2026-12-17. The documentation builds without warnings. Not done: CI on the
branch (O113), the PFT gradient (O120), the version and the tag (O52).

All of `tests/regression`, the slow tests, the Fortran comparisons (CLM-ml v2 and the CTSM
harness), the CPU and GPU gradient tiers, the timing test, the documentation build; CI
green; version 1.0.0 in `pyproject.toml` and `CITATION.cff`; CHANGELOG; tag and GitHub
release notes (no PyPI, decision 98); merged to `main` by the maintainer's PR.

## 3. Order and cost

17.1 first (every later step needs a trustworthy CI). 17.2, 17.3 and 17.4 then, as they may
change results and the references. 17.5 after them, on the corrected code. 17.6 last, so that it describes the final
model. Compute: CPU batch jobs on P93300041 (bisection, gradient
checks, regression), a few GPU jobs on UCLB0069; every job shown before it is submitted.
