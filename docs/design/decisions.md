# Decision register (CLM-ML-JAX modernization)

The meaningful decisions of the modernization in one place: what was decided, why, and
whether the model departs from Fortran CLM-ml v2 / CTSM because of it.

## How to use

- **One entry per decision**, grouped by topic. IDs are stable: never renumber; a new
  decision gets the next free ID (append it to its topic) in the same commit as the change.
- **Entry format:** `**N. Title**`, then one line `date · phase · who · status · departure`,
  then the decision (one or two sentences), the reason (one sentence) and `Source:` (the
  original IDs).
  - *who:* **maintainer** (decided by the maintainer) or **implementation** (decided while
    implementing; science choices are never decided this way).
  - *status:* in force / superseded by N / revised by N / completed (a one-time choice that
    has been carried out) / open (decided to wait).
  - *departure:* **Departure from Fortran: yes/no**: whether the decision makes the model
    compute something different from CLM-ml v2 (or, for global runs, from CTSM 5.4/CDEPS).
- **Superseded decisions stay**, marked, with a pointer to what replaced them.
- The older documents were the detailed record (measurements, alternatives, probes):
  `modernization_plan.md` §0 and §8, `phase7_scope.md` (D1-D12), `phase7_decisions.md`
  (C0-C35), `global_input.md` (input decisions 1-8, G1-G20, open issues),
  `phase6_progress.md` (review items R1-R11), and the GPU and gradient logs
  (`gpu_progress.md`, `gradient_progress.md`). They were deleted in Phase 9.0 (decision 128)
  and remain in git history: `git show 4f33cd7:docs/design/<file>`. `Source:` lines that
  name them refer to that version.
- Open questions and tasks are not decisions: they belong in [`open_items.md`](open_items.md).

### Old IDs to new IDs

| Old ID | New | Old ID | New | Old ID | New |
|---|---|---|---|---|---|
| plan §0 1 | 7 | plan §0 26 | 26 | C20 | 17, 67 |
| plan §0 2 | 8 | plan §0 27 | 14 | C21 | 17, 54, 81 |
| plan §0 3 | 21 | plan §0 28 | 27 | C22 | 62 |
| plan §0 4 | 22 | plan §0 29 | 28 | C23 | 63 |
| plan §0 5 | 23 | plan §0 30 | 49 | C24 | 47, 84 |
| plan §0 6 | 24 | plan §0 31 | 45 | C25 | 77 (plan of 7.4) |
| plan §0 7 | 61 | plan §0 32 | 50 | C26 | 63 |
| plan §0 8 | 9 | plan §0 33 | 38 | C27 | 55, 77, 83 |
| plan §0 9 | 12 | plan §0 34 | 42 | C28 | 15, 20, 38, 77, 78 |
| plan §0 10 | 10 | plan §0 35 | 15, 17, 18, 25, 47, 70, 76, 79, 86 | C29 | 83 |
| plan §0 11 | 11 | plan §0 36 | 47 | C30 | 11, 74, 85 |
| plan §0 12 | 36 | plan §0 37 | 19 | C31 | 19, 56, 77 |
| plan §0 13 | 40 | §8 1 | 7 | C32 | 73 |
| plan §0 14 | 41 | §8 2 | 24 | C33 | 75, 85 |
| plan §0 15 | 48 | §8 3 | 66 | C34 | 17 |
| plan §0 16 | 72 | §8 4 | 11 | C35 | 19 |
| plan §0 17 | 37 | §8 5 | 80 | G1, G2, G4-G8 | 43 |
| plan §0 18 | 80 | §8 6 | 74 | G3 | 42 |
| plan §0 19 | 24 | §8 7 | 65 | G9 | 44, 45 |
| plan §0 20 | 15 | §8 8 | 29 | G10, G11 | 46 |
| plan §0 21 | 80 | §8 9 | 13 | G12, G13 | 27 |
| plan §0 22 | 25 | D1 | 79 | G14 | 33 |
| plan §0 23 | 26 | D2 | 73 | G15 | 12, 14 |
| plan §0 24 | 39 | D3 | 47 | G16 | 35 |
| plan §0 25 | 30 | D4 | 42 | G17 | 34 |
| C0 | 69, 70 | D5 | 86 | G18 | 29 |
| C1 | 85 | D6 | 76 | G19 | 28 |
| C2, C7 | 75 (transition, superseded) | D7 | 67 | G20 | 49 |
| C3 | 70 | D8 | 17 | input dec. 1, 3 | 43 |
| C4 | 68 | D9 | 18 | input dec. 2 | 33 |
| C5 | 82 | D10 | 25 | input dec. 4, 5, 8 | 32 |
| C6 | 75, 76 | D11 | 15 | input dec. 6 | 14 |
| C8 | 76 | D12 | 70 | input dec. 7 | 27 |
| C9 | 53, 80 | R1 | 31 | numerics §1 | 58 |
| C10 | 67, 80 | R2 | 42 | numerics §2 | 53, 59 |
| C11 | 57 | R3, R6 | 73 | numerics §3 | 60 |
| C12, C13 | 17, 80 | R8 | 19 (obsolete) | numerics §4 | 53 |
| C14 | 55, 67 | R9 | 44 | numerics §4.4 | 51 |
| C15 | 62, 64 | issue 12 | 50 | numerics §5 | 52 |
| C16 | 17, 67, 80 | issue 14 | 49 | numerics §6 | 64, 66, 68 |
| C17 | 17, 54, 67 | issue 17a | 45 | numerics §6.1 | 69 |
| C18 | 16, 80 | issue 18 | 17 | | |
| C19 | 67, 81 | | | | |

---

## A. Working rules

**1. Science is the maintainer's decision; where a choice comes up, copy CLM**
2026-10-29/30 · Phase 6b · maintainer · in force · Departure from Fortran: no
Bugs and science questions are diagnosed first with probes, without changing code, and brought
to the maintainer; no shortcuts or dropped patches; where a modelling choice arises, CTSM 5.4
(or CLM-ml v1/v2) is copied; each science change is recorded as a decision.
Reason: the model is a scientific tool and must be accurate and traceable.
Source: CLAUDE.md ("Bugs and science"); `global_input.md` "Implementation decisions" preamble.

**2. Every phase gives the same answer; adapters first; refactors and science apart**
2026-10-27 · plan · maintainer · in force · Departure from Fortran: no
Each phase reproduces the previous phase's results; new interfaces go around the translated code
first and internals are rewritten later; refactors and science changes are separate commits.
Reason: any change in results can then be traced to one deliberate science change.
Source: plan §3.2 principle 8; CLAUDE.md "Rules for changes".

**3. Branches, commits and pace**
2026-10-28/30 · all · maintainer · in force · Departure from Fortran: no
One branch per phase; commit and push when the required tests pass; never open PRs; stop before
a new phase to discuss it; a measured slowdown above ~1.5× (timing test or gradient) is
discussed before going on; no changes to the maintainer's Python environment without asking.
Reason: the maintainer reviews at phase boundaries and keeps control of performance and the
environment.
Source: CLAUDE.md "Standing preferences". (Note: no phase branch has been merged into `main`.)

**4. Vocabulary**
2026-10-27 · plan · maintainer · in force · Departure from Fortran: no
**gridcell** (own forcing), **patch** (one PFT's canopy with an area weight; the unit of
computation), **soil column**, **tower** (a named entry of `towers.yaml`); "site" only for
observation locations; "timing test" for wall-clock measurements ("benchmark" keeps its paper
meaning: the reference multilayer simulation).
Reason: precise terms avoid confusion with CLM's land hierarchy and with the papers.
Source: plan §3.1; CLAUDE.md.

**5. Where decisions are recorded**
2026-10-30 · Phase 7 · maintainer · revised by this register · Departure from Fortran: no
Maintainer decisions went to plan §0 (and §8), implementation decisions to the phase decision
log (C1, C2, ...), global-input choices to `global_input.md`; this register now collects the
meaningful ones.
Reason: one place to see what was decided and why.
Source: `phase7_decisions.md` header; CLAUDE.md.

**6. Phase 8 in two parts**
2026-11-01 · Phase 8 · maintainer · revised by 103 · Departure from Fortran: no
Phase 8a: housekeeping and clean-up (science issues, repository organization, one open-items
document, this register, a schematic of the model); Phase 8b: the documentation and release.
Reason: the model and repository should be in final shape before they are documented.
Source: maintainer, 2026-11-01 (this session).

**103. Phase 8 ends with a short 8b; formal documentation and the release move to Phase 9**
2026-11-01 · Phase 8b · maintainer · in force · Departure from Fortran: no
Phase 8b is only: a README that says how to install and run the CHATS tower; one page,
`docs/how_the_model_works.md` (how the model is organized, how it works, how the JAX version
differs from Fortran, and a skeleton of what runs when); and two scripts, `examples/run_tower.py`
(any tower, CHATS7 by default) and `examples/run_global.py` (the 1° grid, whole globe by
default). Phase 8 closes with them. The documentation site, the generated settings reference,
the guides, the further examples (calibration, ensemble), the Fortran-users page, the API
reference, the formatting clean-up and the 1.0.0 release are Phase 9
(open items O45-O52, O24).
Reason: the maintainer's decision: enough for a user to install and run now; the formal
documentation later.
Source: maintainer, 2026-11-01.

**110. The global example is a case-setup script**
2026-11-05 · after Phase 8 · maintainer · revised by 112 (revises 103's `examples/run_global.py`) · Departure from Fortran: no
`examples/run_global.py` reads as instructions for setting up a case: settings at the top
(case folder under `$SCRATCH`, start, length, calendar, region, GPUs, chunk), then create
the case from the compset, write the settings into its files (`Experiment.write_copy`), print
the check summary and run (or leave the case for `clm-ml run`). No command-line options,
functions or plotting.
Reason: quick to reuse by changing a few values; the case folder records the run.
Source: maintainer, 2026-11-05.

**128. Phase 9 starts with a clean-up (9.0): code comments describe the model, not its history**
2026-11-24 · Phase 9.0 · maintainer · in force · Departure from Fortran: no
Before the documentation, the repository is cleaned in three steps: 9.0a code comments,
docstrings, messages and option explanations; 9.0b documents and other files; 9.0c a
discussion of what documentation to write. In the code (`src/`): no references to phases,
decisions, open items, issues, rounds or the refactor, and no pointers to `docs/design/`;
comments say what the code does and why. Fortran is cited as module and subroutine
(`Fortran reference: Module::Subroutine`), without line numbers. A departure from CLM-ml v2
gets one short line saying what differs and the scientific reason, without a decision number.
Tests keep a decision number where a test checks that decision, without phase or refactor
wording. The development logs in `docs/design/` (phase, GPU and gradient logs, plan, input
notes, API sketch) are deleted, not archived: they stay in git history. The numbers 126 and
127 are used on branch `chats_demos` (not merged), so this is 128.
Reason: the code is read by scientists who need to know what it computes and where it comes
from in Fortran, not how it was developed; the history is in git and this register.
Source: maintainer, 2026-11-24.

**129. Phase 9 documentation is small: enough for colleagues to start quickly**
2026-11-24 · Phase 9.0c · maintainer · in force (narrows 103 and the Phase 9 scope) · Departure from Fortran: no
The goal is that colleagues can pick the model up and get started quickly, not a formal
release of a new model. Sphinx (MyST Markdown, the furo theme) in `docs/`, built by CI on
every push to `main` and published on GitHub Pages; warnings are errors. Six pages: home,
getting started, your own tower, a settings reference generated from the code's option
declarations and `PARAM_SPECS`, how the model works (the existing page, with known
limitations), and examples. Examples are plain scripts: `run_tower.py`, `run_global.py`
and `plot_global_diag.py` (kept apart: `run_global.py` only sets a case up, decision 110),
and a new `sensitivity_tower.py` (gradients of daily
latent heat and GPP with respect to a few parameters on a CHATS7 day, checked against finite
differences); the tower examples run in CI in a short version. Not done: a calibration
example, per-topic guides, a Fortran-users page (a paragraph on `clm-ml convert` instead),
an API reference, a changelog, a version tag or release (not yet). `sphinx`, `myst-parser`
and `furo` join the dev extras.
Reason: the audience is colleagues starting to use the model; a generated settings reference
cannot go out of date.
Source: maintainer, 2026-11-24.

**130. Python 3.11 or newer, JAX 0.10.2 or newer**
2026-11-24 · Phase 9 · maintainer · in force (revises 7's Python version) · Departure from Fortran: no
The package requires Python ≥ 3.11 and `jax`/`jaxlib` ≥ 0.10.2 (`pyproject.toml`); CI tests
Python 3.11 and 3.12; black and ruff target 3.11.
Reason: JAX 0.10.2, the version of the regression reference (decision 105), does not support
Python 3.10, so CI's 3.10 job installed JAX 0.6.2 and failed two tests; the old lower bound
(`jax>=0.4.30`) let any install pick a JAX the model is not tested with.
Source: maintainer, 2026-11-24 (CI of pull request 6).

**131. Predicted soil water is a translation of CLM, with `ctsm5.4.004` as the reference**
2026-11-24 · Phase 10 (scoping) · maintainer · in force · Departure from Fortran: n/a (CLM-ml v2 has no soil water movement)
The soil water equations are translated from CLM's own routines (the default CLM5/CLM6 path:
the adaptive moisture-form Richards solver, TOPMODEL saturated fraction, infiltration excess,
surface water, the theta-based water table and subsurface lateral flow), not taken from
another JAX land model. The reference source is the tag `ctsm5.4.004`
(`/glade/work/linnia/ctsm5.4.004`): golden data and the CLM run of the replay test are made
with that version. In it, `soilwater_moisture_form` has no over-saturation correction after
the solve, drainage of the surface water is `min(frac_h2osfc*qinmax, h2osfc/dtime)`, and
`baseflow_scalar` is a namelist value (0.001 with the zero-flux lower boundary); later tags
changed all three.
Reason: where a modelling choice comes up the model copies CLM; legoLAND's soil is a different
scheme (mixed-form Picard iteration, van Genuchten, free drainage) and would not reproduce
CLM. One pinned version keeps the translation, the golden data and the comparison run
consistent.
Source: maintainer, 2026-11-24; `docs/design/soil_water_plan.md`.

**132. The first version of predicted soil water is unfrozen and snow-free**
2026-11-24 · Phase 10 (scoping) · maintainer · in force · Departure from CLM: yes (temporary)
All soil water is liquid (ice 0, as with prescribed soil water) and there is no snowpack.
Ice is an argument of every translated routine, so frozen soil later changes values, not
function signatures. Freeze/thaw (part of CLM's soil temperature routine, which CLM-ml
replaces), the perched water table and its drainage, and snow are a later phase.
Reason: the soil water movement can be translated and tested on its own; freeze/thaw means
changing CLM-ml's soil temperature solution, a separate science change. O9 and O10 stay open.
Source: maintainer, 2026-11-24; `docs/design/soil_water_plan.md`.

**133. Ponded surface water is a store for hydrology only**
2026-11-24 · Phase 10 (scoping) · maintainer · in force · Departure from CLM: yes
CLM's surface water (`h2osfc`, its covered fraction, runoff and drainage into the soil) is
translated as a water store. It does not enter the ground's energy balance: the multilayer
canopy keeps one ground temperature and one ground evaporation flux, where CLM gives the
ponded fraction its own temperature and evaporation.
Reason: CLM's default hydrology with water conserved, and no change to the canopy model.
Source: maintainer, 2026-11-24; `docs/design/soil_water_plan.md`.

**134. Predicted soil water is evaluated at US-MMS, not at CHATS**
2026-11-24 · Phase 10 (scoping) · maintainer · in force · Departure from Fortran: n/a
The coupled evaluation (soil moisture and fluxes against measurements) is made at US-MMS
(Morgan-Monroe State Forest, rain-fed deciduous broadleaf forest), in periods without frozen
soil or snow (132). CHATS stays the test of prescribed soil water.
Reason: the CHATS orchard is irrigated; a soil water balance without irrigation would dry
below the observations for a reason that is not a model error.
Source: maintainer, 2026-11-24; `docs/design/soil_water_plan.md`.

**135. US-MMS runs with a 1-hour model step, over May to September 2012**
2026-11-24 · Phase 10 (10.1) · maintainer (step), implementation (year) · in force · Departure from Fortran: n/a
At US-MMS, CLM-ML runs with `numerics.step_seconds: 3600`, the interval of the tower's
PLUMBER2 forcing and the step of the CLM run, so that the replay test and the coupled runs
share CLM's step. The evaluation period is 1 May to 30 September 2012. The maintainer left
the year open; 2012 was chosen from the forcing: the 2012 Midwest drought gave 2 mm of rain
in June and 20 mm in July (a 43-day spell below 1 mm per day, the longest of 1999-2014 by far),
followed by a wet August and September, so the period holds a strong dry-down and a
rewetting. The season is free of frozen soil and snow (decision 132).
Reason: the step avoids interpolating hourly forcing; a drought year tests predicted soil
water where it matters most (water stress, the decline of latent heat).
Source: maintainer, 2026-11-24 ("1 hour steps is fine any year is fine");
`docs/design/soil_water_plan.md` section 7.1.

**136. Phase 10 is a code translation: the measure is agreement with CLM's Fortran, not with observations**
2026-11-24 · Phase 10 · maintainer · in force · Departure from Fortran: n/a
Predicted soil water is accepted when the JAX routines match CTSM `ctsm5.4.004` nearly bit
for bit: the routine-level golden data and the replay test (the hydrology driven with CLM's
own inputs) at round-off, not at a tolerance chosen to pass. There is no evaluation against
measurements in this phase (science applications come after it), so the US-MMS
measurements are not needed. Decision 134 is narrowed: US-MMS is the site of the CLM runs,
the replay test and the coupled runs, not of an evaluation. Where a CLM-ML run is set beside
the CLM run (US-MMS), its inputs are CLM's wherever the model allows: the same CO₂ and the
same soil at every level (plan step 10.1b).
Reason: the maintainer's priority is a faithful translation; science follows.
Source: maintainer, 2026-11-24 ("this is not a science application just a code translation.
The priority is to make the jax match the fortran nearly bit-for-bit ... Use identical CO2 and
soil texture if possible to ensure accuracy").

**137. CLM's soil and CO₂ beside a CLM run: texture per level by CTSM's mapping, CLM-ml's formulas**
2026-11-24 · Phase 10 (10.1b) · maintainer · in force · Departure from Fortran: options (CLM-ml v2 stays the default)
A tower's texture can be given by the layers of a CLM surface dataset (`texture: {given_as:
layers, sand_percent_layers, clay_percent_layers}`, `organic_matter` one value per layer).
Only CTSM's mapping of those layers to the soil levels is translated
(`setup.soil.texture_profile`, from `SoilStateInitTimeConstMod.F90` of `ctsm5.4.004`: each
level takes the layer whose interfaces bracket its node depth; below `nlevsoi` the bottom
layer's texture and no organic matter; organic matter capped at `organic_max`). The hydraulic
and thermal properties stay CLM-ml's formulas (`setup.soil.soil_properties`), with organic
matter at every level when given by layers, as CTSM (with one value it stays in the top
0.5 m, CLM-ml v2). With CTSM 5.4's default parameter file (scale factors 1, `organic_max`
130, no squared organic fraction) this gives CLM's porosity, saturated suction, `b` and
saturated conductivity at every level (US-MMS: equal to CLM's single-precision history).
CO₂ of tower runs: `run.yaml` `forcing.co2`, 383 ppm by default (CLM-ml v2's
`TowerMetCO2`), another constant, or a CO₂ time series file read as DATM's `co2tseries`
(global values linear in time at the start of each step; partial pressure from the step's
air pressure): at US-MMS CLM's monthly `PCO2` to single precision. Grid runs keep the top
level's texture (O88).
Reason: decision 136; the maintainer keeps CLM-ml's thermal properties and modular formulas
and translates only the pieces of `SoilStateInitTimeConst` needed for vertical texture
profiles.
Source: maintainer, 2026-11-24 ("keep CLM-ml thermal properties ... translate the Soil
StateInit pieces that are required to get vertical profiles of soil texture for clm-ml").

**138. The translated CLM soil water follows CLM-ml's style and modularity**
2026-11-24 · Phase 10 · maintainer · in force · Departure from Fortran: n/a (code structure)
CLM's soil water routines are rewritten in this repository's form, not mirrored module by
module: pure functions of one column by process in `processes/`, 0-based arrays, constants
and parameters as inputs, the `Fortran reference:` line on each translated function; CLM's
data types (`soilstate_inst`, filters, `bounds`) are not reproduced. The arithmetic is CLM's,
operation by operation, so that the golden and replay tests agree to round-off (136).
Reason: the maintainer values CLM-ml's modularity; one style across the model.
Source: maintainer, 2026-11-24 ("when we rewrite clm soil water routines we should use the
styling and modularity to match clm-ml").

**139. The golden data come from idealized sweeps of CLM's Fortran, not from a site run**
2026-11-24 · Phase 10 · maintainer · in force · Departure from Fortran: n/a (testing)
As CLM-ml was translated: a Fortran test harness built against `ctsm5.4.004`'s compiled code
sets up one CLM soil column and runs each soil water routine on idealized inputs that sweep
every case (dry to saturated, sand to clay and organic soils, shallow to deep bedrock, water
tables at every depth, ponding, `FMAX` and slope from zero to large, infiltration pulses that
force sub-step halving); the outputs are golden JSON, and the JAX functions must reproduce
them (rtol 1e-9). Private routines are reached through a copy of their module in which only
`private` becomes `public`, checked by a `diff`. Multi-step sequences of the whole hydrology,
driven by the same idealized inputs in the harness and in JAX, test the routines together
over time. Tracing CLM at US-MMS (the plan's earlier method) is dropped: one site visits only
its own states (US-MMS has no saturated-area runoff, no shallow bedrock, no sand), and
CLM-ML coupled to the translated hydrology is never expected to reproduce CLM's soil water,
since the canopies differ. The US-MMS runs serve the coupled runs (plan 6.4).
Reason: coverage of every case; the method that worked for CLM-ml.
Source: maintainer, 2026-11-24 ("for these we shouldn't have to stick to the single site,
you should be able to take the fortran and exercise it in idealized sweeps across all
scenarios and make sure the jax matches").

**140. The CTSM harness: extra tests in CTSM's unit-test framework, built from a checked copy of `src/`**
2026-11-24 · Phase 10 (10.2) · implementation · in force · Departure from Fortran: n/a (testing)
The harness of decision 139 is `tests/fortran_validation/ctsm_harness/` (its README has the
procedure). `build.py` copies `ctsm5.4.004`'s `src/` to scratch, adds five sources to the
test build's lists, turns `private` into `public` on a list of lines of
`SoilWaterMovementMod.F90`, adds the harness's files, and stops unless a file-by-file
comparison with the checkout shows nothing else (it also stops if the checkout is not at
the tag or has local changes). The changes are lists in `build.py`, not a patch file. A
driver reads its cases from a namelist file and writes `name=value` outputs with 17
significant digits; the work directory's path is compiled in (a module written by
`build.py`), so nothing depends on the batch job's environment. `generate_golden.py` holds
the case generators (300 random draws with a fixed seed plus edge values per routine),
runs the build and writes the JSON, whose `executable` key is `ctsm_harness:<routine>`
(the key the existing adapters are found by). The column's set-up is checked by two tests
without golden data (the water table routine, and the Richards solver conserving water).
Found while building it: assigning CLM's place-holder constructor to a retention-curve
object (a type without data) overwrites the memory after the object with this compiler;
the harness does not construct it. This, not `filter_from_range`, is the likely cause of
the wrong filter count seen in the feasibility probe.
Reason: lists that a script applies and then verifies independently are easier to read and
to extend routine by routine than a patch; CTSM's framework already provides the column.
Source: plan 6.1; the harness's README.

**141. The sweeps of the soil water golden data: the proposed scenarios, frozen cases, both step lengths**
2026-11-24 · Phase 10 (10.3) · maintainer · in force · Departure from Fortran: n/a (testing)
The idealized sweeps of decision 139 use the scenario list of the plan (6.1): soil water from
the dry bound to saturation and above, uniform and layered; soils from sand to clay and
organic; bedrock from shallow to below the column; root uptake small to large, from wet and
dry levels; infiltration from none (and negative) to pulses that force halved sub-steps;
later, water tables, ponding, `FMAX` and slope. Some cases have ice in the pores (the JAX
routines take the ice fraction as an argument, although the first version of the model runs
unfrozen, decision 132), and every sweep is made at both model steps, 1800 s (CHATS) and
3600 s (US-MMS).
Reason: the frozen path and both step lengths are then tested against the Fortran from the
start, at no cost to the model.
Source: maintainer, 2026-11-24 ("scenario list is fine, 2) yes 3) yes both").

**142. The Richards solver: CLM's adaptive sub-steps as one masked loop, LAPACK's pivoting solve, agreement judged against the solver's own round-off sensitivity**
2026-11-24 · Phase 10 (10.3) · implementation · in force · Departure from Fortran: form only
`processes/soil_water.py::soil_water_movement` translates
`SoilWaterMovementMod.F90::soilwater_moisture_form` for CLM's default settings (flux at the
surface, zero flux at the bottom, solved to the bedrock level), from `hydraulic_properties`,
`moisture_fluxes` and `richards_system`. Not yet in the time step.
- *The loop.* CLM's loop with exits is one loop whose passes are masked. With
  `fixed_trials=None` it ends when the step is covered (`lax.while_loop`: forward only);
  with an integer it makes that many passes, those after the end changing nothing
  (`lax.scan`: reverse-mode gradients work). The two give the same values bit for bit.
  `max_richards_trials(dtime, dtmin)` is the bound, `2·ceil(dtime/dtmin) − 1 +
  ceil(log2(dtime/dtmin))`: 64 trials for 1800 s and 125 for 3600 s (an enumeration of every
  accept/halve/double sequence gives 63 and 124). Which loop a run uses is chosen when the
  solver enters the step (10.6).
- *The linear solve.* CLM calls LAPACK `dgtsv` (elimination with row interchanges).
  `math.py::tridiag_pivoting` is that algorithm as two scans; the existing `tridiag` has no
  interchanges. Identity rows below the bedrock leave the rows above bit for bit unchanged.
- *Levels below bedrock* are computed in every slot and masked; `nbedrock` is data.
- *Agreement with the Fortran* (342 whole calls and 12 sequences of 120 steps, half at each
  step length): the number of trial sub-steps is CLM's in every case (1 to 66). The water
  agrees to better than 1e-12 of the column's largest value in 322 of 342 sweep cases and in
  all 1440 sequence steps taken one step ahead (largest 3e-16); free running, the sequences
  stay within 1e-6 with the same sub-step counts. In 5 sweep cases the water differs by 1e-9
  to 4e-6: columns with a nearly dry clay level beside a saturated one, where matric
  potentials differ by twenty orders of magnitude and the sub-step's matrix has a condition
  number up to 1e15. There the JAX solver's own answer moves by the same amount when its
  input water is changed by 1e-15 (twins), case by case, so the Fortran cannot be matched
  more closely by any arithmetic but its own. The golden test
  (`test_golden_soil_water.py`) therefore requires 1e-9, or up to 20 times the twins' own
  difference, with at most 6 % of the cases above 1e-9; fluxes are compared relative to the
  terms of Darcy's law (a flux between two nearly dry levels is a difference of huge
  potentials).
- *Found in CLM's solver* (kept, it is CLM's): at the shortest sub-step (60 s) a trial is
  accepted whatever its error estimate; and saturated levels have no potential gradient (the
  relative saturation is capped at 1), so water moves down through them at the saturated
  conductivity and gathers above saturation at the bottom, until the drainage routines pass
  it back up.
- *Cost* (one column, Derecho login node CPU): 0.06-0.15 ms with the ending loop, 0.18 ms
  (1800 s) and 0.3 ms (3600 s) with the fixed count, 1.3-3.1 ms for a reverse gradient;
  beside about 9 ms for a model step at CHATS and 47 ms for its gradient. Gradients match
  finite differences (soil properties, initial water, infiltration, root uptake, `e_ice`).
Reason: forward values are the solver's own (CLM's algorithm and stopping rule); a fixed
number of passes is what reverse-mode differentiation needs; the test's allowance follows
the regression policy's noise twin rather than a wider tolerance for every case.
Source: plan 5.1, 6.1-6.3; `tests/fortran_validation/test_golden_soil_water.py`;
`tests/clm_ml/test_processes_soil_water.py`.

**143. Runoff, pond, water table and drainage: translated routine by routine, with CLM's single-precision constants and without the branches a snow-free, unfrozen, non-hillslope column cannot reach**
2026-11-24 · Phase 10 (10.4) · implementation · in force · Departure from Fortran: no
The rest of CLM's soil hydrology, for the CLM6 defaults (TOPMODEL saturated fraction,
infiltration limited by the saturated conductivity, surface water active, no aquifer):
- `processes/surface_runoff.py`: `saturated_fraction`, `infiltration_capacity`,
  `pond_fraction`, `pond_runoff`, `pond_drainage`, `surface_fluxes` (CLM's chain from
  `SaturatedExcessRunoff` to `TotalSurfaceRunoff`), `renew_condensation`, and the constants
  of a column's surface, `microtopography` and `pond_threshold`.
- `processes/drainage.py`: `water_table_depth` (`ThetaBasedWaterTable`) and
  `subsurface_drainage` (`SubsurfaceLateralFlow`: baseflow, its removal level by level with
  the falling water table, water above saturation passed upward and to the pond, the
  minimum water of every level).
- `processes/soil_water.py::soil_water_fractions` (`SetSoilWaterFractions`).
- `processes/hydrology.py::soil_hydrology`: one model step in CLM's order (pond fraction,
  ice fractions, surface fluxes, Richards solver, water table, dew, drainage), with the
  water balance error of the step. Not yet in the time step.
Copied from CLM as they stand:
- Two constants that CLM writes without a kind, so that they are single-precision values:
  the saturation that defines the water table (`sat_lev=0.9`, in fact 0.89999998) and the
  smallest pond runoff kept (`1.0e-8`, in fact 9.9999999e-9).
- π is CLM's (`SHR_CONST_PI`); CLM-ml v2's `rpi = 3.141592654` (`processes/constants.py`)
  is not used in these modules.
- The level loops of the drainage routine run over all 20 soil levels, those below the
  bedrock included: they are given the minimum water (0.01 mm) from the levels above.
Not translated, with the reason:
- The perched water table and the frost table (`PerchedWaterTable`, and their use in the
  saturated fraction): for soil above freezing CLM's routine finds no perched table
  (decision 132; later, with frozen soil).
- The branch of the drainage routine for a rising water table: it needs water flowing in
  from a neighbouring column, which only hillslope columns have.
- Excess ice, urban columns, the VIC and hillslope options, flood water, snow.
Golden data (decisions 139-141; 1 316 cases at both step lengths): the surface chain with
the result of every routine (330), the pond fraction (212), the water table (316), dew
(60), the drainage routine (332), and the surface constants (66). Every output equals the
Fortran's to round-off (most values bit for bit; largest relative difference 1e-11, in the
pond fraction of very shallow ponds, otherwise 3e-14), tested
by `tests/fortran_validation/test_golden_soil_hydrology.py`, which also checks that the
sweeps reach each branch.
Two things about the golden data:
- The microtopography and the pond threshold are computed by CLM inside two initialization
  routines that read files and cannot be called for one column. The harness driver holds a
  copy of those statements (marked as such); every other driver calls CLM's routine.
- Two branches cannot be reached with realistic inputs and are covered by idealized ones
  only: drainage larger than the levels above the bedrock can give in a step (it needs a
  slope above about 80 degrees), and pond runoff limited by the pond's storage (it needs a
  model step longer than about 3 hours; not covered).
Water balance: the assembled hydrology closes the balance to round-off (1e-12 mm) on 200
random columns over two days, except in rare steps where the Richards solver's matrix is
ill-conditioned (a level dried to the minimum beside a wet one; decision 142): 3e-9 mm in
one step of 19 200. CLM's own Fortran has the same property: in the solver's golden sweep
its balance error exceeds 1e-9 mm in 19 of 342 cases and reaches 3e-4 mm in the most
extreme (CLM warns at 1e-9 and stops at 1e-5). The unit test allows 1e-7 mm, and requires
99.9 % of the steps below 1e-10.
Cost of a whole hydrology step (one column, login-node CPU): 0.16 ms (1800 s) to 0.35 ms
(3600 s) with the fixed-count solver loop, 1.5-3.6 ms for a reverse gradient: the Richards
solver is nearly all of it. Gradients with respect to the seven hydrology parameters, the
soil properties, the initial state, the rain, the slope and `FMAX` are finite in every
branch and match finite differences.
Reason: the Fortran is the reference, single-precision constants included (136); routines
that the first version cannot reach would be untested code.
Source: plan 3.2, 6.1; `tests/clm_ml/test_processes_hydrology.py`.

**144. The whole hydrology over time: 14 sequences of CLM's routines, compared one step ahead and free running**
2026-11-24 · Phase 10 (10.5) · implementation · in force · Departure from Fortran: n/a (testing)
A harness driver (`test_hydrology_sequence.pf`) calls CLM's soil hydrology routines step
after step in CLM's order (`UpdateFracH2oSfc` of `clm_driver`; `HydrologyNoDrainage` from
`SetSoilWaterFractions` to `RenewCondensation`, `PerchedWaterTable` included;
`SubsurfaceLateralFlow` of `HydrologyDrainage`), the state carried, driven by time series
of the water reaching the ground, evaporation from soil and pond, dew and root uptake.
Left out: the snow routines, CLM's root uptake routine (the uptake is given) and
`PerchedLateralFlow` (no flow in unfrozen soil). Seven scenarios of 160 steps at each of
1800 s and 3600 s (`golden_IO/test_Hydrology_sequence.json`, 1.4 MB): a rain pulse on dry
soil; a dry-down with strong root uptake, evaporation and dew; heavy rain on flat clay over
shallow bedrock until it ponds and runs off; a water table rising under rain and falling by
drainage on a slope; sand over very shallow bedrock under storms; clay with a pond under
storms; storms on soil with ice in its top levels.
`tests/fortran_validation/test_golden_hydrology_sequences.py` compares
`hydrology.soil_hydrology` with them in the two ways of plan 6.3:
- *One step ahead* (the acceptance test): each of the 2 240 steps starts from the Fortran's
  state of the step before. Required 1e-9; found: the solver's sub-step count equal in
  every step (1 to 66), 92 % of the 60 480 compared values bit for bit, the largest
  relative difference 3e-11 (a pond about to empty).
- *Free running*: JAX carries its own state for the 160 steps. Required 1e-8 and equal
  sub-step counts; found the same 3e-11, with 76 % of the values still bit for bit: no
  accept-or-halve decision flipped and round-off did not grow. The water balance closes to
  1.4e-12 mm in every step.
The ill-conditioned columns of the solver's sweep (decision 142) do not occur in these
scenarios, so no allowance for round-off sensitivity is needed here.
Reason: the routine tests check each piece; these check that the pieces are assembled in
CLM's order and work together over time (sub-step counts that vary, a water table moving
between levels, a pond that fills and drains).
Source: plan 6.3.

**145. Predicted soil water in the model: an option, the state, the inputs and the choices of how the canopy feeds the hydrology**
2026-11-24 · Phase 10 (10.6) · maintainer · in force · Departure from Fortran: yes (not in CLM-ml v2; optional)
`model.yaml` `soil.water: prescribed | predicted` (static; default `prescribed`, which is
unchanged: every field of the regression reference bit for bit). With `predicted`, the
step calls `hydrology.soil_hydrology` after the soil temperature, and the canopy of a step
sees the soil water left by the step before, as in CLM. The maintainer's choices (plan
section 8, accepted as recommended on 2026-11-24):
- *Solver loop:* the fixed count always (`StepOptions.richards_trials` =
  `max_richards_trials(step)`): one program for forward runs and gradients.
- *Ground evaporation and dew:* the canopy model's single ground water-vapour flux (step
  mean) is taken from the soil outside the pond and from the pond at the same rate per
  area when positive, and is dew on both when negative, so that all of it is accounted for.
- *Root uptake:* the transpiration (step mean) times the fraction taken from each soil
  level by CLM-ml's plant hydraulics (`soil_et_loss`); no CLM routine.
- *Conductivity and matric potential for the plants:* CLM-ml v2's form, unchanged; CLM's
  interface form only inside the Richards solver.
- *Snowfall reaching the ground* enters the soil as liquid water at once (water is
  conserved; the timing of melt is not represented; O10).
- *Runoff inputs:* per tower `soil.max_saturated_fraction` (CLM `FMAX`) and `soil.slope`
  (degrees, CLM `SLOPE`; at least 0.2 is used) in `domain.yaml`, null by default and
  required with predicted soil water; grids read `FMAX` and `SLOPE` of the surface data.
- *Parameters:* a section `hydrology` of `params.yaml` that is not per PFT (`e_ice`, `fff`,
  `pc`, `mu`, `baseflow_scalar`, `n_baseflow`, `aq_sp_yield_min`, `slopebeta`, `slopemax`;
  CLM's names and values), required in every params file (`clm-ml upgrade` adds it;
  `clm-ml params FILE.nc` reads it from a CLM parameter file; `--set
  params.hydrology.<name>=`). The compiled program takes it as a field of every PFT row of
  the parameter table, so the derivative with respect to a hydrology parameter is the sum
  over the rows.
Implementation:
- *State:* `SoilState` gains `liquid_water` (the 20 hydrologically active levels, kg m⁻²),
  `surface_water` (mm) and `water_table_depth` (m); with prescribed soil water the first
  holds the forcing's water of the last step and the others stay 0. Ice stays an argument
  fixed at 0 (decision 132). Restart files hold the three fields (format version 7; files
  of version 6 are refused, as older versions were).
- *Initial soil water:* what a prescribed run uses at the first step (the CLM history
  record or soil-water file, with its adjustment factor and the cap at porosity), no pond,
  and the water table diagnosed from it; or a restart.
- *Constants:* `PatchConstants.wtfact`, `topo_slope`; the microtopography and the pond
  threshold are computed in the step from the parameters (they are differentiable).
- *Check:* a 14th conservation check, the soil water balance of the step, with CLM's
  stopping threshold (1e-5 mm).
- *Outputs:* `soil_liquid_water`, `soil_water_content` (per soil level; also with
  prescribed soil water), and with predicted soil water `ground_water_input`,
  `ground_evaporation`, `root_water_uptake`, `infiltration`, `surface_runoff`, `drainage`,
  `saturated_fraction`, `surface_water`, `surface_water_fraction`, `water_table_depth`,
  `soil_water_substeps`, `soil_water_balance_error` (NaN with prescribed soil water).
- *Regression reference* regenerated for the added fields only (17 new step fields); the
  100 fields it held are bit for bit those of the reference before.
Status at this entry: one day at CHATS runs (the water balance closes to 3e-13 mm per
step; the first step equals the prescribed run's to round-off). Rain exposed a defect
of the canopy's interception with unused layer slots (O89), corrected by decision 146.
Completed 2026-11-25: two days at CHATS with 3 mm of rain keep the balance closed and
resume bit for bit from a restart written during the run; a grid run (two 1° gridcells in
Illinois, 11 patches of 6 PFTs, two days of July 2000 with rain) reads `FMAX` and `SLOPE`
and closes every patch's balance to 1e-12 mm per step
(`tests/regression/test_predicted_soil_water.py`); the option is documented for users
(`docs/how_the_model_works.md`, `docs/your_own_tower.md`) and in `model_overview.md`.
Reason: the maintainer's choices; a default that leaves every existing run unchanged.
Source: maintainer, 2026-11-24 ("accept all recommendations ... use fixed count always for
solver loop"); plan sections 4 and 8.

**146. The canopy's interception and the evaporation of intercepted water count only the layers in use**
2026-11-25 · correction (O89, found in Phase 10.6) · maintainer · in force · Departure from Fortran: no (restores Fortran's loop over the layers in use)
`canopy_water.interception` and `canopy_water.evaporation` take the mask of the layers in
use: a layer has plant area if it is in use and `dpai > 0`. The slots above the top layer,
which hold the fill value (1e36), no longer count as layers with plant area, receive no
intercepted water, do not drip, and keep their value.
Reason: with unused slots (`max_layers` larger than the layers in use) the intercepted rain
was divided by (leafy layers + unused slots), so every leafy layer received too little
(20/24 at CHATS) and the rest was lost, and the rain reaching the ground included a "drip"
of the unused slots without meaning (1e34 mm s⁻¹ at CHATS), which stopped predicted soil
water at the first rain. Fortran (`MLCanopyWaterMod.F90::CanopyInterception`,
`CanopyEvaporation`) loops over the layers in use.
Effect: none without rain or without unused slots; the regression reference (no rain) is
bit for bit unchanged and was not regenerated. On rainy steps of runs with unused slots
the results change, prescribed soil water included: at CHATS (four days from 1 May 2007,
rain on 2 May) the latent heat flux changes by up to 8.4 W m⁻² at a step and by +0.45
W m⁻² in the mean of the rainy day (sensible heat −0.43), and by less than 0.001 W m⁻² in
the daily means of the two days after.
Tests: rain on the same canopy with 0, 4 and 54 unused slots gives identical water on
every layer and identical throughfall (`tests/clm_ml/test_processes_canopy_water_hydraulics.py`).
There is no Fortran golden case for `CanopyInterception`.
Against Fortran's output (CHATS, May 2007, `tests/test_fortran_python_comparison.py`): the
correlation of the latent heat of evaporating intercepted water with Fortran's rises from
0.9968 (below the test's 0.9999; so it is on `main`) to above 0.99999.
Source: maintainer, 2026-11-25; open item O89.

**147. Predicted soil water: gradients through the whole model, and its cost**
2026-11-25 · Phase 10 (10.7) · implementation · in force · Departure from Fortran: n/a
*Gradients.* The derivatives of a model chunk with predicted soil water are those of the
forward values (with `numerics.water_stress_derivative: exact`), checked against central
finite differences in the gradient tier (`tests/test_gradient_accuracy_soil_water.py`,
three tests, about 3-5 min on a CPU):
- a wet column in rain (CHATS, night of 2 May 2007, soil water raised to near saturation:
  water table in the column, drainage, runoff, 6 to 18 Richards sub-steps through the
  fixed-count loop): `fff`, `baseflow_scalar`, `n_baseflow`, `hksat`, `bsw`, `sucsat`,
  the largest saturated fraction and the slope, on latent heat, runoff, drainage, water
  table, infiltration and the water stored at the end. Measured in the probe: agreement
  to 5e-5 relative or better, the accuracy of the finite difference itself.
- a dry day: `hksat`, `bsw`, `sucsat`, porosity, the soil water at the start, `vcmax25`,
  `psi50_gs`, `plant_conductance`, on latent heat, root uptake and ground evaporation.
- two days in reverse mode (95 steps, rain on the second): mean latent heat and the soil
  water at the end, within 2 % of a finite difference of 0.1 %.
The model is piecewise smooth, and a finite difference that straddles a kink is not a
derivative: at one step of the dry day the finite difference of latent heat with respect
to the soil water at the start was 6.6 against the derivative's 8.2, and a fine sweep
showed a kink of the canopy 4e-5 (relative) below the state, with slope 3.8 on one side
and 8.21 on the other, the derivative's side. The tests therefore take two finite
differences (steps 1e-5 and 2e-5) and compare no closer than these agree, and require
more than 90 % of the values to agree to 1e-3. With the default derivative rules the
derivatives through the water stress differ from the finite difference by a few percent,
as with prescribed soil water (decision 124). The pond's parameters (`pc`, `mu`,
`slopebeta`, `slopemax`) and `aq_sp_yield_min` do not act at CHATS (no pond); they are
checked at routine level (`tests/clm_ml/test_processes_hydrology.py`), as are the hazard
cases (dry top level, saturation, shallow bedrock, ice, halved sub-steps). The whole CPU
gradient tier passes (22 tests).
*Cost* (steady state, 8 to 47 steps of CHATS, `timing/results_model.jsonl`,
`timing/results_vmap.jsonl`), prescribed -> predicted, per model step:

| | forward | gradient |
|---|---|---|
| CPU, one patch | 10.4 -> 10.7 ms (1.03x) | 50.6 -> 51.3 ms (1.01x) |
| A100, 4 096 patches | 132 -> 164 ms (1.24x) | 825 -> 983 ms (1.19x) |
| A100, one patch | 42.9 -> 69.2 ms (1.61x) | 238 -> 362 ms (1.52x) |

Compile times and memory are unchanged (GPU gradient program about 8 min cold; 8.6 GB for
4 096 patches). On the GPU the hydrology adds about 30 ms per step whatever the number of
patches: the 64 trials of the fixed-count loop, each with a tridiagonal solve of 20
levels, are steps in sequence, which a GPU does slowly. So the relative cost falls as
patches are added; one patch on a GPU, above the 1.5x at which a slowdown is discussed,
is not a way the model is run (a tower is 4-5 times faster on a CPU). The fixed-count
loop stays the only form of the loop (decision 145). If the GPU cost ever matters:
writing out the tridiagonal solves on the GPU, as `numerics.solver_loops` does for the
canopy's solvers (not built).
`timing/time_vmap.py` takes `--set` overrides (as `time_model.py`).
Source: plan 6.5, 6.6; probes of 2026-11-25.

**148. Predicted soil water in coupled runs: US-MMS beside CLM, a year, the 1° globe**
2026-11-25 · Phase 10 (10.8) · implementation · in force · Departure from Fortran: n/a
Runs with `soil.water: predicted` at commit `dd3f803` (no evaluation against measurements,
decision 136). Outputs outside the repository
(`/glade/work/linnia/phase10_us_mms/`; scripts in `analysis_10_8/`); numbers and a figure
in the experiment folder's README. The folder (`experiments/us_mms_2012/`, with its forcing
and CLM history under `data/input_files/`) was taken out of the repository before the
phase was merged (maintainer, 2026-11-25) and is in git history:
`git show 89c2712:experiments/us_mms_2012/README.md`.
- *US-MMS, May-September 2012* (3 672 hourly steps, 3 min on a CPU), beside the prescribed
  run and CLM (`ctsm5.4.004`): the water balance closes to 1.4e-12 mm per step; drainage
  165.6 mm against CLM's 166.2, the same water table, the same pond after a storm (22.3
  against 22.2 mm, the same 125 hours); 1 Richards sub-step in 55 % of the steps, 2.1 on
  average, at most 28 (bound 125 at this step length). CLM-ML's fluxes change by less
  than 0.5 W m⁻² in the monthly mean between prescribed and predicted soil water (its soil
  water stress stays 1), and its transpiration (447 mm against CLM's 382) leaves the
  soil 54 mm drier than CLM's at the end, between 0.5 and 2 m (open item O93).
- *US-MMS, the whole of 2012* (8 784 steps): closes to 1.6e-12 mm per step; drainage 379.8
  mm against CLM's 380.0; no drift other than the canopy's larger transpiration (39 mm
  less water than CLM at the end of the year). Winter runs without snow or frozen soil
  water (decision 132).
- *A run of several years* was not possible at that commit: a tower run stopped at the
  first 31 December with a temperature blow-up, with prescribed soil water too (O92).
  After its correction (decision 149, commit `4f1645e`), 2010-2014 in one run (43 824
  steps, 27 min on a CPU): largest balance error 1.7e-12 mm per step, 2.4 sub-steps on
  average and 28 at most, no drift of the soil water from CLM's (within 41 mm at every
  year's end; the soil refills each winter), drainage 255 to 462 mm per year against CLM's
  298 to 461.
- *The 1° globe, ten days of July 2000* on one A100 (72 575 patches; 549 s with
  compilation): every patch runs, none is excluded, largest balance error 1.9e-12 mm per
  step, at most 35 sub-steps (bound 64), ponds on 415 patches. The start is not in
  balance where CLM's soil water is partly ice or the soil is organic (drainage up to 56
  mm per day at first, column water changing by −387 to +275 mm in nine days): O12, O9.
- *Against Fortran CLM-ml* (May 2007 at CHATS, prescribed soil water): every output column
  within 2.5 %; one column below the correlation of 0.9999, the leaf water potential of the
  top layer (0.999896), as on `main` (0.999854): open item O91.
Source: plan 6.4.

**149. The middle of a step where the calendar day starts again**
2026-11-25 · Phase 10 (10.8; O92) · maintainer · in force · Departure from Fortran: yes
`step.interpolation_days` takes a step's middle (the time of its forcing record in the
three-point interpolation) as the mean of the calendar days at its start and end, as
CLM-ml v2. Where the end's calendar day is below the start's, the end is now the start
plus a step. This happens at the step ending at 0Z 1 January (365.96 and 1.0: the middle
was day 183.5, and the forcing was extrapolated by 4 380 hourly steps, air at 70 K), and
at the first step of 31 December of a Gregorian leap year (CLM's calendar day falls from
366.0 to 365.04 there: the middle was half a day early, the forcing extrapolated by 12
steps; this one did not stop a run).
Reason: no run could continue past a new year (tower or grid, prescribed or predicted soil
water). Fortran CLM-ml has the formula but its runs do not cross a year.
Results: every other step bit for bit (the regression reference is unchanged). US-MMS
December 2010 to January 2011 runs with prescribed and with predicted soil water (it
stopped before).
US-MMS 2010-2014 runs in one piece (decision 148).
Tests: `tests/clm_ml/test_step.py` (the step's middle through both dates),
`tests/regression/test_new_year.py` (CHATS7 with its data dated from 31 December, beside
the run at its own dates; it stops in the two-stream radiation check without the change).
Source: maintainer, 2026-11-25; open item O92.

**150. With predicted soil water the canopy sees the soil by conductance; root redistribution is a switch**
2026-11-25 · Phase 11 (O93) · maintainer · in force · Departure from Fortran: yes (predicted soil water only)
With `soil.water: prescribed` the soil levels are combined as in CLM-ml v2 (Bonan et al.
2014, eqs. A27-A28: weighted by what each level can still supply above −2 MPa), always.
With `soil.water: predicted` they are weighted by their soil-to-stem conductance k
(`plant_hydraulics.soil_resistance(weighting="conductance")`): the soil water potential
is `sum(k psi) / sum(k)`, the roots' water potential without flow, as CLM's
(`PhotosynthesisMod.F90::getvegwp`); each level gives `k / sum(k)` of the transpiration
plus `k (psi - psis)`, which is CLM's uptake `k (psi - psi_root)`
(`SoilWaterPlantSinkMod.F90`). `model.yaml` `soil.root_redistribution` (default true, as
CLM): false leaves out the levels that would receive water and scales the others to the
transpiration (`plant_hydraulics.root_water_uptake`; CLM has no such switch). The
resistances stay CLM-ml's (eqs. A23-A25, the top level included, no gravitational term,
no loss of conductance in drying xylem): not CLM's `k_soil_root`.
Reason: at US-MMS in July 2012 the levels holding 71 % of the roots were at −1.7 to
−2.0 MPa, and CLM-ml's weighting gave the canopy −0.53 MPa (the wet levels below 1 m): the
stomata never closed (O93). The conductance weighting is also the potential that belongs
to CLM-ml's own belowground resistance (levels as parallel resistors).
Results (US-MMS, May-September 2012; latent heat June, July in W m⁻²; transpiration):
CLM 96, 59, 382 mm; CLM-ml's weighting 109, 92, 447 mm; redistribution on 113, 81,
430 mm; off 110, 70, 416 mm (a probe with the new potential and CLM-ml's uptake shares:
104, 64, 405 mm). May, August and September change by less than 1 W m⁻² except August
(97 to 91-92). Redistribution weakens the response: the roots bring water from below
1 m into the root zone. The water balance closes as before (1.5e-12 mm per step).
Prescribed runs are bit for bit unchanged.
Tests: `tests/clm_ml/test_processes_canopy_water_hydraulics.py` (the weighting as
parallel resistors, uniform soil, frozen levels, the switch, derivatives); the predicted
soil water tests and their gradient tests pass unchanged except the statement that a
predicted run's first step equals the prescribed run's (now within 1 %).
Source: maintainer, 2026-11-25; open item O93.

**151. CLM's root conductance and CLM's fine root biomass as options of predicted soil water**
2026-11-25 · Phase 11 (O93) · maintainer · in force · Departure from Fortran: yes (options, predicted soil water only)
Two `model.yaml` settings, used only with `soil.water: predicted`, both CLM-ml's by default:
- `soil.root_conductance: clm_ml | clm`. `clm_ml`: the inverse of CLM-ml's soil and root
  resistances (Bonan et al. 2014, eqs. A23-A24; `plant_hydraulics.soil_root_resistance`).
  `clm`: CLM's root-soil interface conductance as it is in `ctsm5.4.004`
  (`PhotosynthesisMod.F90`, `k_soil_root`; `plant_hydraulics.soil_root_conductance_clm`):
  the soil's conductance `min(hksat, hk)` over the mean distance between roots, in series
  with the root's, `plc(smp) × root area index of the level × krmax / (0.25 m + depth)`;
  floors of 1e-16; none in the top level; root biomass density at least 2 g m⁻³. With it
  the levels' potentials include gravity (`smp − 1000 z`), as in CLM's `getvegwp`.
- `soil.root_biomass: prescribed | from_leaf_area`. `prescribed`: the patch's
  `root_biomass` (CLM-ml). `from_leaf_area`: CLM's without its carbon cycle
  (`CNVegetationFacade.F90::get_froot_carbon_patch`), LAI / `sla_top` × `froot_leaf`, × 2 g
  biomass per g C (`plant_hydraulics.fine_root_biomass`).
Four PFT parameters, required in every `params.yaml`: `root_to_leaf_ratio` (CLM
`froot_leaf`), `root_conductance_max` (`krmax`), `root_psi50` (`psi50` of the root
segment, in MPa), `root_ck` (`ck`). `clm-ml params` reads them from a CLM parameter
file; `clm-ml upgrade` adds them at the values of `ctsm60_params.c251211.nc`; the
built-in tables took them from the files they were made from (`clm6`), or from
`clm5_params.c200717.nc` (`clm5_defaults`, `chats`).
Structure: `plant_hydraulics` has one function per piece (the level resistances or
conductances of each scheme, the vulnerability curve, the fine root biomass, the root
zone as parallel conductors `root_zone`, the uptake `root_water_uptake`);
`root_zone_by_conductance` selects the scheme; CLM-ml v2's `soil_resistance` is unchanged
and serves prescribed runs. Still CLM-ml's with `clm`: the stem and leaf path (a constant
`plant_conductance`, no loss of conductance in the xylem) and the stomata.
Reason: CLM's root conductance falls with depth and with drying; CLM-ml's depends only on
the level's root biomass, so its deep roots supplied much of the July 2012 transpiration
at US-MMS and, with redistribution, rewetted the root zone (decision 150).
Results (US-MMS, May-September 2012, redistribution on; latent heat May to September in
W m⁻², transpiration): CLM 101, 96, 59, 90, 64, 382 mm; `clm` roots 97, 90, 55, 85, 60,
366 mm; `clm_ml` roots 102, 113, 81, 92, 61, 430 mm. July GPP 6.4 µmol m⁻² s⁻¹ with
`clm` (CLM 4.4; `clm_ml` 8.0). Without redistribution, `clm`: July 52, 361 mm. The fine
root biomass from the leaf area (440-480 g m⁻² in summer against the prescribed 500)
changes July by 0.2 W m⁻² with `clm` and 2 with `clm_ml`. The water balance closes as
before. Prescribed runs are bit for bit unchanged (the regression reference is not
regenerated).
Not checked against running Fortran: CLM's conductance is inside
`PhotosynthesisHydraulicStress` and cannot be called by the harness; its test compares
the function with the formulas written out from the source.
Tests: `tests/clm_ml/test_processes_canopy_water_hydraulics.py`,
`tests/clm_ml/test_experiment.py` (the upgrade), `tests/regression/
test_predicted_soil_water.py::test_clm_roots_and_no_redistribution`;
derivatives with `clm` and `from_leaf_area` against finite differences on a dried soil,
`tests/test_gradient_accuracy_soil_water.py`.
Source: maintainer, 2026-11-25; open item O93.

**152. Freeze and thaw of soil water is an option of predicted soil water, off by default**
2026-11-26 · Phase 12 (scoping) · maintainer · in force · Departure from Fortran: yes (not in CLM-ml v2; optional)
`model.yaml` `soil.freeze_thaw: false | true` (static), allowed only with `soil.water:
predicted`: liquid water and ice are then both the model's own. `false` (the default) is the
model of Phase 11, bit for bit, prescribed and predicted. Whether it becomes the default of
predicted soil water is decided later (with a snowpack). Prescribed soil water keeps all its
water liquid (O9 stays open for prescribed runs).
The phase is a translation of CLM (`ctsm5.4.004`), judged as Phase 10 was (decision 136):
by agreement with CLM's Fortran on the same inputs, not by winter results, which need snow.
Reason: the maintainer's choice ("accept all recommendations", choices 1 and 9 of the plan).
Source: maintainer, 2026-11-26; the plan's section 8 (`git show ab826fa:docs/design/frozen_soil_plan.md`).

**153. Until there is a snowpack, snow reaching the ground lies in CLM's store for snow without layers**
2026-11-26 · Phase 12 (scoping) · maintainer · in force · Departure from CLM: yes (temporary)
With `soil.freeze_thaw: true` the snow that reaches the ground is added to a store
(`h2osno_no_layers` in CLM, kg m⁻²), as CLM's `UpdateState_AddNewSnow` does for a column
without snow layers (when in the step: decision 164). The phase change routine
melts it with the heat of the top soil level before that level's own ice (CLM's code in
`Phasechange_beta`), the melt reaches the soil as liquid water, and the store's heat capacity
is added to the top level's (CLM's `SoilThermProp`, already in the translation). Water and
energy are conserved.
Departure from CLM: CLM uses this store only until the snow is 1 cm deep and then builds
snow layers; here it holds all the snow. It has no albedo, covers no fraction of the ground
(CLM gives even unlayered snow a covered fraction with its own surface fluxes), does not
insulate, does not sublimate (in CLM too the vapour flux of a column without snow layers
is taken from the top soil level), and its depth is not tracked. Winter soil temperatures
are therefore those of bare ground. O10 stays open.
With `freeze_thaw: false`, as before (decision 145): snow enters the soil as liquid at once.
Reason: liquid water put on freezing ground would freeze in the top level and release heat
of fusion that the snow never had (5 mm of snowfall in a day: 19 W m⁻² that day); adding it
to the top level as ice would send most of the winter's snowfall to ice runoff. The store is
CLM's own code in the routine being translated, and the snowpack will replace it.
Source: maintainer, 2026-11-26 (choice 2).

**154. Ice at the start of a run**
2026-11-26 · Phase 12 (scoping) · maintainer · in force · Departure from CLM: n/a (initial state)
With `soil.freeze_thaw: true` a run starts from the liquid water and ice of the CLM history
(`SOILLIQ`, `SOILICE`) where the file has them; otherwise the total water (`H2OSOI`) is
divided by CLM's supercooled-water curve at the initial soil temperature: liquid up to the
amount that stays unfrozen at that temperature, the rest ice; all liquid above freezing. Or
a restart.
Reason: a start with all water liquid in frozen soil would free the heat of fusion of the
whole column in the first steps.
Source: maintainer, 2026-11-26 (choice 3).

**155. The canopy is not changed for frozen soil: heat of vaporization at the ground, CLM-ml's surface humidity**
2026-11-26 · Phase 12 (scoping) · maintainer · in force until Phase 14 builds decision 190 · Departure from CLM: yes
Two places where CLM treats a frozen surface differently are inside the multilayer canopy's
flux solution and stay CLM-ml v2's:
- *Latent heat of the ground's vapour flux.* CLM uses the heat of sublimation when the top
  level holds ice and no liquid water (`BiogeophysPreFluxCalcsMod`); here always the heat of
  vaporization. The water is still taken from ice and liquid as CLM takes it (decision 161),
  so the energy of sublimed ice is under-counted by the heat of fusion (12 % of that flux).
- *Humidity of the pore air at the surface.* CLM computes it from the matric potential of
  the top level's liquid water plus ice (`SurfaceHumidityMod`); here from its liquid water
  only (`soil.soil_hydraulic_properties`, `canopy.soil_surface_humidity`), which in a frozen
  level is the supercooled water: the pore air is drier and the evaporation smaller.
Reason: the soil is translated, the canopy model is not changed in this phase; the effect is
measured in the coupled runs.
Source: maintainer, 2026-11-26 (choices 4 and 5).

**156. Roots and ice**
2026-11-26 · Phase 12 (scoping, 12.1c) · maintainer · in force · Departure from CLM: yes with CLM-ml's roots, no with CLM's
With CLM-ml's roots (`soil.root_conductance: clm_ml`, the default, and every prescribed run):
CLM-ml v2's rule, no uptake from a level that holds any ice.
With CLM's roots (`clm`) and `freeze_thaw: true`: what CLM does. CLM has no such rule: a
freezing level counts through its matric potential (that of its liquid water, which in
frozen soil is the freezing-point depression, about −1.2 MPa per degree below freezing, so
that the root's vulnerability curve closes it) and through its conductivity, reduced by the
ice (`10^(−e_ice × ice fraction)`, in CLM the value of the soil water solution). Here the
level's conductivity for the plants is multiplied by that factor of the level's own ice
fraction (CLM: the mean of two levels, decision 145), and no level is excluded.
Reason: the maintainer's choice; the probe of CLM's `k_soil_root` (12.1c).
Source: maintainer, 2026-11-26 (choice 6); `PhotosynthesisMod.F90`,
`SoilWaterMovementMod.F90::compute_hydraulic_properties`.

**157. Phase 12 is evaluated at US-MMS and on the globe; soil properties on grids and a spun-up start stay out**
2026-11-26 · Phase 12 (scoping) · maintainer · in force · Departure from Fortran: n/a
Coupled runs: the winters of 2010-2014 at US-MMS beside CLM's soil ice, liquid water,
temperature and perched water table (the CLM case of Phase 10), and days of the 1° globe; no
new cold tower until there is snow. Soil properties per level on grids (O88) and a spun-up
initial state (O12) are not part of this phase.
Source: maintainer, 2026-11-26 (choices 7 and 8).

**158. The harness calls CLM's phase change and thermal properties in place**
2026-11-26 · Phase 12 (12.1a) · implementation · in force · Departure from Fortran: n/a (testing)
`SoilTemperatureMod.F90` is built in the harness's copy of CTSM's unit-test build (it was
not part of that build), with `BandDiagonalMod` and `UrbBuildTempOleson2015Mod`, and a
twelve-line stand-in for `UrbanTimeVarType` (CLM's reads urban data streams through ESMF;
only the type's two fields are named, and never read without an urban column).
`Phasechange_beta` and `SoilThermProp` are private: two more lines on which `private`
becomes `public`. No science line changes; `build.py` checks the copy against the checkout
as before. So the plan's fallback (a copy of the routine's statements) was not needed for
these two.
Statements are copied only where CLM's routine cannot be called for one column: the
division of the ground's vapour flux (inside `SoilFluxes`), the addition of new snow
(`UpdateState_AddNewSnow`) and the water reaching the soil without snow layers
(`SumFlux_AddSnowPercolation`), a few lines each, marked as copies in the drivers.
New golden data (`tests/fortran_validation/golden_IO/`), all compared at 1e-9:
| Routine | Cases | Bit for bit | Largest relative difference |
|---|---|---|---|
| `SoilThermProp` | 240 | 87 % | 3e-15 |
| `Phasechange_beta` | 448 | 98 % | 2e-14 |
| `PerchedWaterTable` | 392 | 96 % | 2e-14 |
| `SaturatedExcessRunoff` with a frost table | 127 | 91 % | 4e-16 |
| `PerchedLateralFlow` | 330 | 100 % | 0 |
| division of the vapour flux | 200 | 100 % | 0 |
Each test also checks that its sweep reaches the routine's branches
(`tests/fortran_validation/test_golden_frozen_soil.py`).
Source: plan 6.1, 9; probe of 2026-11-26.

**159. Freeze and thaw: CLM's routine as written, given CLM-ml's heat capacity factor and no surface feedback**
2026-11-26 · Phase 12 (12.2) · implementation · in force · Departure from CLM: in the two inputs named
`soil.phase_change` and `soil.supercooled_water` translate the soil part of
`Phasechange_beta` (melting, freezing down to the supercooled water of Niu and Yang 2006,
snow without layers, the "heat of the wrong sign" rule), with CLM's two inputs from its
temperature solution kept as arguments: `fact` (temperature change of a level per unit of
heat flux) and `dhsdT` (derivative of the surface heat flux with respect to the ground
temperature). The golden data sweep both over CLM's ranges. The model passes `fact = step /
heat capacity` and `dhsdT = 0`.
Reason for the two values: CLM's top soil level is also its surface, so that resetting its
temperature to the freezing point changes the surface fluxes (`dhsdT`), and CLM's `fact`
has a geometric factor in the top level that belongs to that solution. In CLM-ml the ground
heat flux is a result of the canopy's flux-profile solution, given to the soil, and the
surface has its own temperature. With these values the routine conserves energy exactly:
the heat lost by the levels equals the latent heat (`xmf`), every step. The soil energy
check of the step becomes ground heat flux − (change of heat content + latent heat).
Copied from CLM as they stand: the latent heat of fusion 3.337e5 J kg⁻¹ and CLM's gravity
9.80616 m s⁻² in the freezing-point depression (CLM-ml v2's `grav` is 9.80665); the
supercooled water taken at the temperature before the change (decision 163).
Not translated: snow layers, excess ice (corrected 2026-12-03: off in CLM5's defaults but on
in CTSM 5.4's `clm6_0` physics; decision 170), urban columns, and the
freezing of the pond (`PhaseChangeH2osfc` moves the pond's ice to a snow layer; the pond
has no temperature here, decision 133, and stays liquid).
Checks without a reference (`tests/clm_ml/test_processes_frozen_soil.py`): water of every
level and energy conserved on 400 random columns; Stefan's problem (a wet column at 0 °C
under a surface at −5 °C, CLM-ml's heat diffusion with CLM's phase change and frozen
thermal properties): the frozen depth within 7 % of the analytical solution over 40 days
(0.80 m against 0.84 m at the end; the levels there are 0.2 to 0.3 m thick) and growing as
the square root of time; derivatives against finite differences in nine regimes.
Source: plan 3.3; `SoilTemperatureMod.F90::Phasechange_beta`.

**160. Thermal properties of frozen soil: CLM-ml v2's copy equals CLM's**
2026-11-26 · Phase 12 (12.1b) · implementation · in force · Departure from Fortran: no
`soil.soil_thermal_properties` (from CLM-ml v2's `MLSoilTemperatureMod::SoilThermProp`,
which had no golden test of its own and was never run with ice) equals `ctsm5.4.004`'s
`SoilThermProp` for soil levels with liquid water, ice, bedrock, ponded water and snow
without layers: 240 cases at 1e-9. One constant was made CLM's: the factor 1e-3 in the
conductivity of the ponded water is written without a kind in CLM, a single-precision
number (the difference was 3e-8; that conductivity is not used by the model, which gives the
pond no temperature).
Source: plan 12.1(b).

**161. Frost table, perched water table, its drainage, and the ground's vapour flux divided between liquid and ice**
2026-11-26 · Phase 12 (12.3, 12.4) · implementation · in force · Departure from CLM: one case, named
Translated routine by routine and equal to CLM's Fortran (decision 158):
- `drainage.perched_water_table` (`PerchedWaterTable`): uses the water table of the step
  before, as CLM (it is called before `ThetaBasedWaterTable`), CLM's single-precision
  saturation threshold, and CLM's rule that a level exactly at freezing is frozen. It looks
  at all soil levels, below the bedrock too, as CLM.
- `surface_runoff.saturated_fraction` (`ComputeFsatTopmodel`): the perched water table of
  the step before where the frost table lies between it and the water table.
- `drainage.perched_drainage` (`PerchedLateralFlow`, the branch of a column that is not a
  hillslope), with the new parameter `perched_baseflow_scalar` in the `hydrology` section of
  `params.yaml` (1e-5, CLM's parameter file; `clm-ml upgrade` adds it, `clm-ml params` reads
  it).
- `surface_runoff.ground_vapor_fluxes` (`SoilFluxes`): evaporation taken from liquid water
  and ice of the top level in their proportion, sublimation at most the ice, frost instead
  of dew where the ground is below freezing.
`hydrology.soil_hydrology` calls them in CLM's order when given the soil temperature.
Differs from CLM in one case: where the two levels between which the perched water table
is interpolated are equally saturated, CLM divides by zero (in a run without floating-point
traps the result would be not-a-number); here the perched water table is then put at the
top of the upper level, CLM's result when that level is the wetter one.
Two things about the golden data: the drainage of the perched zone in a step is a small
fraction of a millimetre, so that it comes from more than one level only where the perched
water table lies a sliver above a level's bottom (covered by idealized cases); a number
written by `clm-ml params` or `upgrade` now keeps a decimal point before its exponent
(`1.0e-05`: YAML reads `1e-05` as text).
Source: plan 3.1 rows 8-12; `SoilHydrologyMod.F90`, `SaturatedExcessRunoffMod.F90`,
`SoilFluxesMod.F90`.

**162. Sequences of a freezing soil against CLM, and how the temperature solution is stood for**
2026-11-26 · Phase 12 (12.5) · implementation · in force · Departure from Fortran: n/a (testing)
A harness driver (`test_frozen_sequence.pf`) calls CLM's routines step after step in the
order of `clm_driver`: new snow, `UpdateFracH2oSfc`, `SoilThermProp`, the temperature
solution, `Phasechange_beta` (with `dhsdT = 0`, `fact = step / heat capacity`), the
division of the vapour flux, `HydrologyNoDrainage` (with `PerchedWaterTable`) and
`HydrologyDrainage` (`PerchedLateralFlow`, `SubsurfaceLateralFlow`). The temperature
solution is the multilayer canopy's own, so it is stood for by a relaxation of every level
toward a temperature given for each step, faster near the surface (`heat_rate exp(−z /
heat_depth) (target − T)`); the plan's first form, a given temperature change per step, let
temperatures run away once a level had frozen. Eight scenarios of 240 steps at each of 1800 s
and 3600 s (`golden_IO/test_FrozenSoil_sequence.json`, 5 MB): a wet loam freezing and
thawing from the top under rain (a perched water table forms, drains, disappears); rain on
frozen clay; cycles over ground frozen below 0.5 m; a nearly dry sand cooled to −25 °C (all
its water stays supercooled); a saturated organic soil freezing with frost (ice runoff);
frost and sublimation for days; daily cycles across freezing with snow at night; shallow
bedrock with snow at the start and rain on snow.
`tests/fortran_validation/test_golden_frozen_sequences.py`:
- *One step ahead* (the acceptance test): each of the 3 840 steps starts from the Fortran's
  state. Every one of 291 840 values within 1e-9 (96 % bit for bit), the Richards solver's
  sub-step count equal in every step (1 to 31), water balance closed to 2e-12 mm and the
  phase change's energy to 2e-11 W m⁻².
- *Free running*: 14 of the 16 sequences stay within 1e-8 over the 240 steps (most at 1e-15);
  the two others (frozen clay under rain and the saturated soil, at 3600 s) differ by up to
  1e-6 in a level's ice while it freezes. This is not a difference of the codes: a start
  perturbed by 1e-12 changes the same sequences by up to 7e-3 (decision 163), and the test
  requires the difference to stay under a tenth of that.
To do this the hydrology step takes the ponded fraction computed at the start of the step
(`soil_hydrology(pond=...)`): CLM computes it before the temperature solution, and it moves
a pond too small to keep into the top level, whose water the phase change then sees.
Source: plan 6.3.

**163. CLM's phase change amplifies small differences while a soil freezes; its derivative gets a stabilized rule**
2026-11-26 · Phase 12 (12.5) · implementation · in force (the maintainer may revise the default) · Departure from CLM: none in the results
*What was found.* When a level freezes down to its supercooled water, CLM takes the
supercooled amount at the temperature before the change and then warms the level with the
heat of fusion. The level ends warmer than the temperature its liquid water belongs to,
cannot melt again below freezing, and waits a step: a two-step overshoot. With respect to
the temperature before, the temperature after has the slope `1 − gain`, where `gain` is the
heat of fusion of the change of supercooled water per degree over the heat capacity: about 3
at −1 °C and 18 at −0.2 °C in a clay, below 1 only under about −3 °C. Consequences, the same
in CLM's Fortran and here (the one-step-ahead agreement is at round-off):
- *Forward:* a difference of 1e-9 K in the starting temperature changes later temperatures
  by up to 1e-2 K in a freezing clay, and a perturbation of 1e-12 changes a level's ice by up
  to 0.7 % within a hundred steps; afterwards the runs come together again. The size is
  bounded by the overshoot (hundredths of a degree). The noise-twin tolerance of the
  regression policy (4e-11) cannot hold for a run with freezing soil; the committed
  reference (CHATS in May) has none.
- *Derivatives:* the exact derivative of the forward values multiplies by `1 − gain` at
  every such step and grows without bound: up to 1e21 in the sequences of frozen clay.
*The rule.* `model.yaml` `numerics.phase_change_derivative: stabilized | exact` (default
`stabilized`; derivatives only, the forward values are bit for bit the same): for a level
frozen down to its supercooled water, the derivative is that of the state in which the
liquid water is the supercooled water of the temperature after the change (found by 50
bisections; slope `1 / (1 + gain)`, between 0 and 1). Every other regime keeps its exact
derivative. It is an approximation, in the manner of decision 124.
*Measured* (sequence means of total ice and of the temperature of the upper ten levels,
with respect to the driving temperature and `bsw`): the stabilized derivative is within 25 %
of finite changes of 0.01 to 0.05 (typically 3 to 10 %: −6.1 against −5.7 to −6.6 kg m⁻²
K⁻¹; −159 against −161; −175 against −176) where the exact derivative is 1e3 to 1e20 times
too large; in sequences that do not amplify, the two differ by 3 to 14 %.
In the model (three days of a cold tower): decision 166.
Tests: `test_golden_frozen_sequences.py` (the rule changes no value, is bounded, follows
finite changes; exact derivatives against finite differences in five quieter windows),
`tests/clm_ml/test_processes_frozen_soil.py` (the slope in the supercooled limit, the other
regimes unchanged).
Not done: a phase change without the overshoot (the supercooled water taken at the
temperature after the change) would be a different forward scheme from CLM's; open item O94.
Reason: the objective is CLM's soil as it is; a derivative of 1e21 is of no use, and the
repository's rule for such cases is a stated derivative-only approximation (decision 124).
Source: probes of 2026-11-26 (`test_golden_frozen_sequences.py` reproduces them).

**164. Freeze and thaw in the model: the state, the order of a step, the start of a run**
2026-11-26 · Phase 12 (12.6) · implementation · in force; frost or dew revised by 220 · Departure from CLM: in the points named
With `soil.freeze_thaw: true` (decision 152):
- *State:* `SoilState` gains `ice` (the 20 hydrologically active levels, kg m⁻²), `snow`
  (the store of decision 153, kg m⁻²), `frost_table_depth` and `perched_water_table_depth`
  (m; CLM computes the two tables in one step and uses them in the next, so they are
  carried). Without `freeze_thaw` they stay 0. Restart format version 8 (version 7 files are
  refused, as older versions were).
- *Order of a step* (CLM's, `clm_driver`): (1) the ponded fraction, which moves a pond too
  small to keep into the top level; (2) soil properties from liquid water and ice (the
  volumetric water of the albedo is liquid plus ice, as CLM's; the snow lying on the ground
  adds its heat capacity to the top level's); (3) the canopy's sub-steps; (4) the soil
  temperature (CLM-ml's), then the snow that reached the ground in the step joins the snow
  lying there, then the phase change (decision 159); (5) the ground's vapour flux divided
  between the top level's liquid water and ice (decision 161); (6) the hydrology with rain
  and meltwater.
- *Where the order cannot be CLM's:* CLM adds a step's snowfall before its fluxes; here the
  snow reaching the ground is known only after the canopy's sub-steps (the interception is
  inside them), so it joins the store before the phase change but its heat capacity counts
  from the next step.
- *Frost or dew:* by the canopy's ground (surface) temperature at the start of the step
  (revised by decision 220: by the surface temperature after the heat solve, CLM's rule).
- *Soil energy check* (W m⁻², 1e-6 as before): ground heat flux − change of the levels' heat
  − latent heat of the phase change.
- *Start of a run:* decision 154; the history's ice is taken as its share of the water's
  volume (so that the water volume a prescribed run would have, with the CHATS adjustment
  and the cap at porosity, is kept); the water table, the frost table and the perched
  water table are diagnosed from that state; no snow lies on the ground at the start
  (CLM's snowpack water is not read: there is no snowpack to put it in).
- *Outputs:* `soil_ice`, `snow_on_ground`, `snow_melt`, `soil_phase_change_heat`,
  `frost_table_depth`, `perched_water_table_depth`, `perched_drainage`, `ice_runoff`,
  `ground_sublimation` (NaN without `freeze_thaw`); `soil_water_content` is liquid plus ice.
- *Regression reference* regenerated for the added fields only (13 new step fields): the
  117 fields it held are bit for bit those of the reference before, except four padding
  slots of the intercepted water above the top canopy layer, which hold the fill value
  since decision 146 (the committed reference was older than that change; the test masks
  them).
Tests (`tests/regression/test_frozen_soil.py`):
- CHATS in May (no frost): the run equals the run without `freeze_thaw`, bit for bit for
  36 steps and to 5e-11 after (the two are different compiled programs, and the canopy
  amplifies a last-bit difference by that much: the noise twins of the regression policy
  differ by 4e-11).
- A cold CHATS (air and initial soil 18 K colder, snow in the first night, rain on the
  second day, three days looked at): the top level sits at 0 °C while 8 kg m⁻² of snow melt
  by day and refreezes at night, the frost table moves between the surface and 0.2 m, a pond
  forms on the frozen ground and runs off; the water balance closes to 3e-13 mm per step and
  over the run, the soil energy check passes at every step, and the run resumed from a
  restart written after its first day is bit for bit the uninterrupted one. The same with
  CLM's roots and with all precipitation as rain.
- A grid run (two 1° gridcells in Minnesota, two days of January 2000) starts from the
  history's ice (`SOILLIQ`, `SOILICE`), frozen from the surface, and closes every patch's
  water balance.
Source: plan section 4; `step.py`, `driver.initial_soil_water`.

**165. Towers can divide precipitation into rain and snow as CLM does**
2026-11-26 · Phase 12 (12.6) · implementation · in force · Departure from Fortran: yes (optional; not in CLM-ml v2)
`run.yaml` `forcing.meteorology.snowfall: none | by_temperature` (default `none`: all
precipitation is rain at any air temperature, CLM-ml v2's tower forcing).
`by_temperature`: CLM's division (`atm2lndMod::repartition_rain_snow`, a column that is not
a glacier): all snow at 0 °C and below, all rain at 2 °C and above, linear in between; what
grid runs already do.
Reason: found while testing freezing soil at a tower. Without it winter precipitation
reaches frozen ground as liquid water at −10 °C; it then freezes in the top level and
releases heat of fusion that the snow never had, which is what decision 153 set out to
avoid. A tower with frost should set it; the default keeps every existing run unchanged.
Source: `chunk_inputs.rain_and_snow`; `tests/clm_ml/test_frozen_soil_inputs.py`.

**166. Freezing soil: derivatives through the model, and its cost**
2026-11-26 · Phase 12 (12.7) · implementation · in force · Departure from Fortran: n/a
*Derivatives* (`tests/test_gradient_accuracy_frozen_soil.py`, in the gradient tier; the
cold CHATS of decision 164, exact water-stress derivative):
- *Ten steps of a thawing morning (snow melting, the top level at 0 °C) and of a freezing
  night:* forward-mode derivatives of the mean fluxes (latent heat, ground heat, phase
  change heat, snow on the ground) and of the ice, liquid water and temperature at the end,
  with respect to `e_ice`, `hksat`, `bsw`, `sucsat`, `watsat`, the liquid water and the ice
  at the start and `vcmax25`: equal to central finite differences to 4-5 digits. No level
  freezes down to its supercooled water in these windows, and the stabilized rule
  (decision 163) gives the same numbers as the exact one.
- *Three days in reverse mode* (143 steps): the exact derivative reaches 1e12 to 1e16 (the
  amplification of decision 163 occurs in the model too, not only in the idealized
  sequences). The stabilized rule is bounded; against finite changes of 1 %: mean latent
  heat with respect to `vcmax25` 12.4 against 12.3, with respect to `e_ice` −3.1 against
  −3.0, ground heat with respect to `e_ice` 3.82 against 3.81 (the tests require 10-15 %).
  The ice left at the end with respect to `bsw`, `watsat` and the water has the right sign
  and is about 4 times too small (−33 against −157 kg m⁻² per unit relative change of
  `bsw`).
- *Why too small:* below 0 °C a level freezes only once it is colder than the freezing
  point of its own water; with heat to spare it is then put back at 0 °C. It freezes in
  on-off pulses, and the retention curve decides in how many steps: a count, whose response
  no derivative sees (exact or stabilized). A wider rule was tried (every level below
  freezing given the derivative of the state with liquid water equal to the supercooled
  water): closer in some sequences, 10 to 1000 times off in others (where CLM's state is
  far from that curve), and was not kept.
- *The soil temperature at the start is not a useful input:* a level that is changing
  phase sits exactly at 0 °C, where CLM's thermal conductivity jumps from its thawed to its
  frozen form (`T >= tfrz`), so a finite difference in temperature there is the jump (it
  doubles when the step is halved); the derivative is the one-sided slope.
The plan's statement that the phase change needs no custom derivative rule (5.1) did not
hold: decision 163.
*Cost* (CHATS, steady state, per model step; `timing/results_model.jsonl`,
`results_vmap.jsonl`), predicted soil water -> with `freeze_thaw`:
| | forward | gradient |
|---|---|---|
| CPU, one patch (47 steps) | 11.8 -> 11.9 ms (1.01x) | 52.3 -> 54.2 ms (1.04x; 52.2 with the exact rule) |
| A100, 4 096 patches (8 steps) | 164.0 -> 165.5 ms (1.01x) | 987 -> 990 ms (1.00x) |
Memory unchanged (CPU 3.6 -> 3.7 GB; A100 8.76 -> 8.78 GB for 4 096 patches). The 1° globe
(ten days of January 2000 with their outputs): 559 s against 553 s without freezing, 6.8 GB
against 6.2 GB of device memory.
The timing scripts need the dependent settings spelled out since Phase 11 (`--set
model.soil.root_redistribution=true` and the two other root options with `--set
model.soil.water=predicted`).
Source: plan 6.4, 6.6; jobs of 2026-11-26.

**167. Freezing soil in coupled runs: US-MMS 2010-2014 beside CLM, the 1° globe in January and July**
2026-11-26 · Phase 12 (12.8) · implementation · in force · Departure from Fortran: n/a
Runs at commit `ab826fa` with `soil.freeze_thaw: true` (no evaluation against measurements,
decisions 136, 152). Outputs outside the repository:
`/glade/work/linnia/phase12_us_mms/` (`frozen/`, `unfrozen/`, `analysis/compare.py`,
`inputs/history_2010_2014.nc` with CLM's `SOILLIQ` and `SOILICE`); the globe in scratch.
- *US-MMS, 2010-2014* (43 824 hourly steps, 28 min on a CPU; CLM-ml's roots; tower snowfall
  by temperature, decision 165), beside the same run without `freeze_thaw` and CLM
  (`ctsm5.4.004`, which has a snowpack). The run completes; the soil energy check passes at
  every step; water balance 1.7e-12 mm per step; at most 30 Richards sub-steps (as without).
  - *Frost:* ice in the upper 0.09 to 0.6 m each winter (CLM: 0.16 to 0.8 m), on 32 to 81
    days (CLM: 48 to 89), column ice at most 31 to 137 kg m⁻² (CLM: 57 to 204).
  - *Not the deep frost expected without snow:* CLM-ML's winter soil is warmer than CLM's,
    with or without freezing: December-February mean at 1 cm 1.2 °C against CLM's 0.1 °C, at
    0.26 m 2.6 against 1.5, coldest day at 1 cm −9.6 against −13.0 °C. Little snow falls
    there (5 to 31 mm of water a year), so the snowpack matters little; the difference is
    the multilayer canopy's ground energy balance in winter (its nights are warmer near
    the ground, a known limitation of the canopy model). Freezing itself warms the coldest
    days (−9.6 against −11.5 °C without it) and takes 1.5 W m⁻² more heat out of the ground
    in winter (−9.8 against −8.3; CLM −11.7).
  - *Snow:* 5 to 29 mm a year reach the ground and melt (CLM's snowfall 6 to 31 mm; the
    rest is intercepted); at most 11.6 kg m⁻² lie on the ground, on 2 to 26 days a year.
  - *Water:* drainage 261 to 457 mm a year (CLM 298 to 461; without freezing 264 to 462);
    after the cold winter of 2013/14 the frozen run's 392 mm is nearer CLM's 390 than the
    unfrozen run's 411. Column water within 44 mm of CLM's at every year's end. No surface
    runoff (`FMAX` is 0 there). A perched zone on 8 days in the five years (CLM: 44); its
    drainage is nil in both (1e-5 and 1e-4 mm in five years: the size CLM's parameter
    gives it).
  - *Winter evaporation* (decision 155): soil evaporation December-February 0.21 mm per day
    (CLM 0.26; without freezing 0.17), a quarter of it sublimation.
  - *Summers are unchanged:* June-August daily latent heat within 0.6 W m⁻² of the run
    without freezing.
- *The 1° globe, ten days of January and of July 2000* on one A100 (72 575 patches, 9 min
  each): every patch runs in both; largest water balance error 2e-12 mm per step; at most 35
  sub-steps.
  - *January:* half the patches start with soil ice (from CLM's monthly `SOILLIQ` and
    `SOILICE`; median 197 kg m⁻²). Snow lies on 32 587 patches after ten days. Ponds on
    12 027 patches (297 without freezing): frozen ground does not take the water. Against
    the run without freezing, sensible heat 23.4 against 17.2 W m⁻² and ground heat −18.0
    against −11.4 (mean over all patches): freezing soil gives its latent heat upward.
  - *July:* 28 % of the patches hold ice (permafrost and deep seasonal frost), thawing
    (median −22 kg m⁻² in nine days); a water table perches on frozen soil on 6 515 patches.
  - *The start is not in balance* where the monthly means of CLM's soil temperature, liquid
    water and ice do not fit CLM-ML's soil properties (one texture per column and no
    organic matter on grids, O88; monthly means, O12): on the first day the phase change
    exchanges more than 300 W m⁻² in 1 % of the January patches (under 50 by day ten), and
    ice above the pore space leaves as runoff on 2 291 patches. The hydrology's own start
    imbalance of decision 148 is unchanged by the ice (largest first-day drainage 56 mm in
    July, as before).
- *Tests at the close:* 1 266 fast tests; all of `tests/regression` (288); the CPU gradient
  tier (26 tests, 3 of them new); the comparison with Fortran CLM-ml over May 2007, which
  fails in the one column it failed in before (O91: correlation 0.999896, the same number:
  prescribed runs are unchanged). Every golden file of the CTSM harness (18, Phase 10's
  included) was regenerated from the committed drivers: no value changed. The GPU gradient tier (19 tests on an A100, in two jobs: the first reached its 90 minutes after 17) passes. The documentation site was not built: Sphinx is
  not in the Derecho environment (CI builds it on `main`).
- *Found on the way:* with predicted soil water a padded run equals the unpadded one to
  round-off, not bit for bit, with or without freezing (O95).
Source: plan 6.5.


**168. Phase 13 completes the soil before the snowpack; the plans**
2026-12-03 · Phase 13 (scoping) · maintainer · in force · Departure from Fortran: n/a
Phase 13 (`docs/design/soil_completion_plan.md`, branch `phase13/soil` from
`phase12/frozen_soil`, not waiting for Phases 10-12 to be merged) takes per-level soil on
grids (O88), the start of grid runs from a CLM restart (O12), CLM's excess ice, and the
defaults of decisions 169-171. Phase 14 (`docs/design/snow_plan.md`) is CLM's snowpack under
the multilayer canopy, with a colleague's JAX port of CLM5.0 (`gentine/cesm-jax`) as a second
reference and cross-check, not as imported code. Also in Phase 13: O95 (padding round-off)
and a bisection of O91; not O94 (a stable phase change is a science change of its own).
Reason: CLM's soil hydrology on a vegetated column is translated (Phases 10, 12); what is left
of the soil is small and comes before snow, which depends on it.
Source: maintainer, 2026-12-03 (choices 7 and 8 of the soil plan; "short soil phase first,
then snow").

**169. Defaults of predicted soil water: CLM's roots and freeze and thaw**
2026-12-03 · Phase 13 (scoping) · maintainer · in force · Departure from CLM-ml v2: yes (predicted soil water only)
With `soil.water: predicted` the defaults become `soil.root_conductance: clm`,
`soil.root_biomass: from_leaf_area` (decision 151) and `soil.freeze_thaw: true` (decision
152). Prescribed soil water keeps CLM-ml v2's roots and liquid water (CHATS unchanged).
Predicted soil water becomes the default of grid runs only after the snowpack (Phase 14).
Reason: CLM's roots follow CLM through the 2012 drought at US-MMS (O93); a predicted soil
below freezing without phase change has no zero curtain; frozen soil without snow is not
realistic in winter on grids.
Source: maintainer, 2026-12-03 (choices 1 and 2 of the soil plan).

**170. Excess ice is translated as CLM does it, the levels thickened in the heat solve**
2026-12-03 · Phase 13 (scoping) · maintainer · in force · Departure from CLM-ml v2: yes (an option)
CTSM 5.4's `use_excess_ice` (on in `clm6_0`; decision 159 said otherwise, corrected) as an
option of freezing soil: the cold start of `WaterStateType::InitCold` from the 0.125° file
`exice_init`, or a CLM restart's `EXCESS_ICE`; the ice in the water fractions, thermal
properties and phase change; and, as CLM, the levels thickened by the excess ice above
them in the heat solve (CLM-ml's solve given CLM's thickened `dz`, `z`, `zi`).
Reason: CLM's physics; the canopy sees only the top level, which never holds excess ice.
Source: maintainer, 2026-12-03 (choice 3 of the soil plan).

**171. Grid runs take the soil of each level from the surface dataset**
2026-12-03 · Phase 13 (scoping) · maintainer · in force · Departure from CLM-ml v2: yes (grids; CLM's mapping)
Grid runs map the surface dataset's layers of sand, clay and organic matter to the soil
levels as towers can (decision 137, CTSM's mapping), by default; the top layer for every
level stays an option.
Reason: prescribed grid runs read CLM's soil water, which CLM computed with per-level soil.
Source: maintainer, 2026-12-03 (choice 4 of the soil plan); O88.

**172. Grid runs can start from a CLM restart; CLM-ML's own spin-up is a recipe**
2026-12-03 · Phase 13 (scoping) · maintainer · in force · Departure from CLM-ml v2: n/a (initial state)
A grid run can start from the column state of a CLM restart (temperature, liquid water, ice,
water table, perched water table, pond, excess ice; the snowpack in Phase 14), each natural
patch taking its gridcell's natural vegetated column. The globe starts from CTSM's `initdata`
`clm60` f09 restart of 2000-01-01 (permanent storage), not from the scratch run's restarts.
Spin-up of CLM-ML itself is a documented recipe with the restarts the model already writes,
no new code.
Reason: monthly means do not fit together (Phase 12's January globe, decision 167); a CLM
restart is a balanced CLM state, though not CLM-ML's own balance.
Source: maintainer, 2026-12-03 (choices 5 and 6 of the soil plan); O12. The 2000-01-01 file lacks
452 coastal gridcells of the grid (decision 177): which file, O97.

**173. Per-level soil on grids: CTSM's mapping of every surface-data layer, equal to CLM's properties**
2026-12-03 · Phase 13 (13.2) · implementation · in force · Departure from CLM-ml v2: yes (grids; decision 171)
`domain.yaml` `grid.soil_texture: layers | top_layer` (default `layers`): `grid.py` reads every
layer of `PCT_SAND`, `PCT_CLAY` and `ORGANIC` and the setup maps them to the soil levels with
`setup.soil.texture_profile` (decision 137). Checked against CLM: porosity, saturated suction,
`b` and saturated conductivity of all 20 soil levels of the 15 300 f09 cells equal CLM's
history values (`WATSAT`, `SUCSAT`, `BSW`, `HKSAT` of the CLM run whose land mask grid runs
use) to single precision (largest relative difference 9.5e-8); the regression test does the
same for the Hudson Bay lowlands, whose peat changes with depth
(`test_grid_setup.py::test_grid_soil_levels_equal_clm`). The test that builds tower runs from
a grid run's data gives the towers the same layers (still bit for bit).
Source: probe 13.1a (`/glade/derecho/scratch/linnia/tmp/p13/probe_a_soil.py`).

**174. Starting from a CLM restart: the natural vegetated column, what is read and what is not**
2026-12-03 · Phase 13 (13.3) · implementation · in force · Departure from CLM: in the points named
`run.yaml` `initial_conditions.source: clm_restart`, `clm_restart_file` (`io/clm_restart.py`).
Each gridcell takes its natural vegetated column (land unit type 1: one per gridcell in the
f09 `clm60` restart of 2000-01-01), matched by `grid1d_lat`/`grid1d_lon`: exactly on grids
(the restart's grid is the surface data's), the nearest gridcell within 1.5° for towers.
Read: soil temperature of the 25 levels; with predicted soil water the liquid water and ice
of the 20 active levels, the water table, the pond; with freeze and thaw also the frost table
and the perched water table (`FROST_TABLE`, `ZWT_PERCH`; diagnosed from the state if absent);
with excess ice `EXCESS_ICE`. Without freeze and thaw the ice is added to the liquid water (the
column's water is kept). Prescribed soil water takes only the temperature. Not read: the
snowpack (no snow layers until Phase 14; as decision 164, no snow at the start), the canopy
(from the first forcing record, as now). The restart's date is not checked against the run's
start. Tests: `tests/clm_ml/test_clm_restart.py` (reader), `tests/regression/
test_clm_restart_start.py` (Minnesota on 1 January: each patch's state equals its column
exactly; a day closes the water balance).
Source: probe 13.1b; decision 172.

**175. Excess ice: CLM's routines with the levels thickened, the cold start, and a melt kept as CLM has it**
2026-12-03 · Phase 13 (13.4) · implementation · in force · Departure from CLM: in the points named
`model.yaml` `soil.excess_ice` (with `freeze_thaw`; off by default); state `SoilState.excess_ice`
(20 levels, kg m⁻²; restart format 9); outputs `soil_excess_ice`, `excess_ice_melt`,
`ground_subsidence`. As CLM (decision 170): the thermal properties, the temperature solution
and the phase change see the levels thickened by the excess ice (`dz + excess/denice`, the
interfaces shifted by the ice above, nodes at the midpoints), the ice counts in the
saturation, liquid fraction and heat capacity (`SoilThermProp`), in the phase change
(`Phasechange_beta`: melts above freezing, below the top level, once the level's own ice is
gone; never forms again; subsidence) and in the ice fraction of the hydrology
(`SetSoilWaterFractions`). The canopy and the rest of the hydrology see the levels unthickened,
as in CLM. Equal to CLM's Fortran in 680 new golden cases of the CTSM harness (thermal
properties 160, phase change 320, water fractions 200; driver `test_excess_ice.pf`, the
thickening copied from `SoilTemperature`).
- *Start:* a CLM restart's `EXCESS_ICE`; otherwise CLM's cold start (`InitCold`): `dz × denice
  × EXICE` in the frozen levels from the one holding 0.5 m to the one above the bedrock level
  (exclusive), never the top level, with `EXICE` of `run.yaml` `initial_conditions.
  excess_ice_file` (CLM's 0.125° dataset). Departures: bilinear interpolation between cell
  centres instead of ESMF's bilinear weights; the cold-start rule also when CLM would use its
  restart rule (below last year's active layer, for a restart without excess ice).
- *Kept as CLM has it (O96):* once a level's own ice has melted, CLM melts excess ice by the
  step's whole melt `xm` (`xm2 = xm − h2osoi_ice`, the ice being 0), so more ice melts than
  the heat allows and the level ends below freezing; energy is conserved.
- *Checks:* a thawing column with lenses conserves water (1e-13) and energy (1e-6 W m⁻²) every
  step and subsides by the ice melted; a cold one keeps its ice; derivatives against finite
  differences in four regimes (`tests/clm_ml/test_processes_excess_ice.py`); North Slope grid
  runs start from the restart's and from CLM's cold start (`test_clm_restart_start.py`).
Found on the way: CLM's excess ice dataset runs from north to south (the reader sorts it).
Source: plan 3.C; probe 13.1c.

**176. The defaults of predicted soil water changed; who sees the change**
2026-12-03 · Phase 13 (13.5) · implementation · in force · Departure from CLM-ml v2: n/a (predicted soil water only)
Decision 169 carried out: `soil.root_conductance: clm`, `soil.root_biomass: from_leaf_area`
and `soil.freeze_thaw: true` are the defaults when `soil.water: predicted`. Experiment folders
are complete files, so existing folders (the US-MMS runs of Phases 10-12 included) keep the
values they hold; new folders and keys left out (`clm-ml upgrade`, test helpers that set
only `water: predicted`) take the new ones. No compset or `configs/` folder uses predicted
soil water: CHATS, the regression reference and every prescribed run are unchanged, bit for
bit. All tests pass with the new defaults (fast tier 1 276; `tests/regression` 298).
Source: decision 169.

**177. Phase 13 in coupled runs: the 1° globe from a CLM restart and from monthly means**
2026-12-03 · Phase 13 (13.6) · implementation · in force · Departure from Fortran: n/a
Ten days of January and of July 2000 on one A100 (72 575 patches; commit `badfd2e`; per-level
soil, CLM's roots, freeze and thaw, excess ice; outputs and `globe_stats13.py` in
`/glade/derecho/scratch/linnia/tmp/p13/`, scratch). Every patch runs; water balance error at
most 4e-12 mm per step; at most 35 Richards sub-steps.
- *The start.* Patches with a step of more than 300 W m⁻² of phase-change heat on day 1:
  Phase 12 (monthly means, top-layer soil) 33 %; Phase 13 from monthly means 24 %; Phase 13
  from a CLM restart 1.2 %. The most extreme single step: −37 678 to 30 840, −13 645 to
  31 047, and −1 406 to 560 W m⁻². Largest first-day drainage 72.6, 17.1 and 15.2 mm per
  day. A CLM restart removes most of the start's imbalance (O12); per-level soil and CLM's
  roots reduce it from monthly means.
- *The restart file.* CTSM's `initdata` `clm60` f09 restart of 2000-01-01 (decision 172) lacks
  452 of the 14 346 gridcells (2 116 patches, 3 %): coastal cells (median land fraction 6 %)
  of a newer land mask; the run stops with an error naming them. The restarts of the CLM run
  whose land mask and soil histories the grid runs use (`wetlands.n04.ctsm5.4.044`,
  1995-01-01 and 2005-01-01, scratch, 12 GB each) match every gridcell; the run above used
  the 1995 one. Which file to keep is the maintainer's (O97).
- *Excess ice.* From the restart 11.9 % of the patches hold excess ice (column median 261 kg
  m⁻², at most 1 600); from CLM's cold start 21.5 % in January (median 99) and 14.8 % in July.
  In July it melts in 220 patches (at most 16.5 kg m⁻² in nine days, subsidence at most
  0.43 mm); in January in 26 to 57.
- *Fluxes* (mean over patches and days, January from the restart / from monthly means /
  Phase 12): latent heat 30.2 / 31.4 / 33.6, sensible heat 25.5 / 25.9 / 23.4, ground heat
  −16.8 / −18.6 / −18.0 W m⁻²; July (monthly means / Phase 12): latent heat 67.1 / 71.2,
  sensible heat 49.7 / 46.5 W m⁻² (CLM's roots and per-level soil together).
- *Tests at the close:* fast tier 1 276; all of `tests/regression` (298); CPU gradient tier
  26 (the gradient windows of Phases 10 and 12 now set the roots and freezing they were made
  for, CLM-ml's: with CLM's roots the dry day's derivative of ground evaporation with respect
  to ψ₅₀ is 1e-14, at the finite differences' noise); GPU gradient tier 19 on an A100; the
  comparison with Fortran CLM-ml over May 2007 fails only in the column of O91, at 0.999896
  as before (prescribed runs unchanged). The documentation site was not built (no Sphinx on
  Derecho; CI builds it).
Source: plan 6 (13.6); the plan document was deleted at the close
(`git show 14567ad:docs/design/soil_completion_plan.md`).

**178. Phase 13 review: fixes, and two departures of the excess ice start recorded**
2026-12-03 · Phase 13 (review) · implementation · in force · Departure from CLM: in the start of excess ice (below)
An adversarial review of Phase 13 (three independent reviewers) found no error in the
translated physics (each branch of the excess ice routines against CTSM; mutations of the
phase change and thermal properties are caught by the golden tests) and these, now handled:
- *Fixed:* a run continued from its own restart with `soil.excess_ice` ran the excess ice
  start again (and needed `excess_ice_file`); it now takes the excess ice from the restart.
  The gridcells of a CLM restart are matched in blocks of 256 (all-pairs distances needed
  about 10 GB on the 1° grid; now 0.26 GB). With `excess_ice: false` a CLM restart's excess
  ice is left out with a note in the run's messages. `ground_subsidence` is a rate (m s⁻¹),
  so that its means over any period are meaningful.
- *Tests added:* the model step with ice lenses that melt, its soil temperature and excess
  ice equal to those recomputed with the thickened levels (`tests/regression/
  test_excess_ice_step.py`; it fails if the step's thickening is left out, which no test
  saw before). A gradient window with the defaults of predicted soil water (CLM's roots,
  freezing) and excess ice is not yet added: its exact derivatives disagree with finite
  differences in the cold CHATS windows, under diagnosis (open item O98).
- *Departures recorded:* (1) CLM's cold start sets the levels from 0.5 m down to −5 °C
  where there is excess ice, so they all receive it; here the run's initial temperatures
  decide, and a level thawed at the start (e.g. a summer start) gets none. (2) For an
  initial file without excess ice CLM puts it below last year's active layer
  (`WaterStateType::Restart`); here the cold-start rule is used (a CLM history has no
  active layer depth).
- *Left:* the grid and restart regression tests read files on another user's scratch
  space and skip if they are purged (with O97); the phase change's conversion of excess ice
  to liquid water is not inside a balance check (it conserves water; a future error would
  not be caught).
Source: review reports of 2026-12-03 (probes in `/glade/derecho/scratch/linnia/tmp/review13/`).

**179. A smoothed derivative of the overflow of saturated soil levels (`numerics.soil_overflow_derivative`)**
2026-12-03 · Phase 13 (review, O98) · maintainer · in force · Departure from Fortran: no (gradients only)
`numerics.soil_overflow_derivative: smoothed | exact` (default `smoothed`; not in CLM): the
derivative of step 3 of `drainage.subsurface_drainage` (water above a level's pore space passed
to the level above, CLM's hard limit `max(water - capacity, 0)`) is that of the limit with its
corner rounded over 0.05 mm of water (`w log(1 + exp((water - capacity)/w))`); forward values
are the hard limit's, bit for bit (as `water_stress_derivative` and `phase_change_derivative`).
Reason: with excess ice the level above the ice lenses is held brim-full (water perches on
them) and flips between overflowing and not as inputs change by tiny amounts; the forward
values become piecewise with many small kinks and the exact derivative is the slope of one
piece. Probes (O98): softening this limit removes the kinks, the thermal conductivity's
saturation cap does not matter. In the cold CHATS windows with the defaults and excess ice the
smoothed derivative is within 25 % of the trend of the forward values (least-squares slope over
±1e-4) for 95-96 % of the entries (exact: 89 %) and at most about 3 times off (exact: 6 to 13);
what remains are derivatives with respect to porosity, which moves the capacity itself and
enters other switches of a brim-full level (the thawing morning's ice at the end: −0.036
against a trend of 0.025; the table and the likely reasons in O98). Tests: a unit test (values
unchanged, the rounded limit's derivative); the gradient tier's window with the defaults
compares with the trend (`test_gradient_accuracy_frozen_soil.py`); the older windows keep the
exact rule.
Source: maintainer, 2026-12-03 ("use soil_overflow_derivative"); probes
`/glade/derecho/scratch/linnia/tmp/p13/graddef/probe{4,5,6}.py`.

**180. The soil work's open science questions settled for the merge to `main`**
2026-12-04 · soil work merged to `main` · maintainer · in force · Departure from Fortran: no (CLM's schemes kept)
- O93 (closed): that CLM-ML's July 2012 GPP at US-MMS falls less than CLM's is expected
  (CLM-ML's stomata and xylem are CLM-ml's, not CLM's); CLM's roots stay the default of
  predicted soil water (decision 169). No further change to the drought response.
- O94 (closed): CLM's phase change is kept, overshoot included; derivatives keep the
  stabilized rule (`numerics.phase_change_derivative: stabilized`, decision 163).
- O96 (closed): CLM's melt of excess ice is kept as CLM has it (decision 175).
- O97 (deferred): the CLM restart of the run the grid uses stays on scratch for now.
- O98 (deferred): the porosity derivatives with excess ice in freezing soil stay documented
  as they are; to be taken up later.
Reason: CLM-ML copies CLM where a modelling choice comes up; the differences left are
either CLM-ml's own canopy physics or documented properties of CLM's schemes.
Source: maintainer, 2026-12-04 (before the Phase 11-13 pull requests).

**181. Ready-made setups with predicted soil water; CHATS7 takes CLM's FMAX and slope**
2026-12-04 · after the soil merge (housekeeping) · maintainer · in force · Departure from Fortran: no (prescribed runs unchanged)
Two compsets: `chats7_1day_soil` (`chats7_1day` with `soil.water: predicted`) and
`grid_1deg_2000_soil` (`grid_1deg_2000` with `soil.water: predicted` and soil output
variables), both with the defaults of predicted soil water. The grid one starts from the
CTSM 5.4 run's monthly soil history, whose files are on permanent storage; the CLM restart
start (fewer patches out of balance at first, decision 177) is described in its comment,
because that run's restarts are on scratch (O97). The CHATS7 tower gets
`max_saturated_fraction: 0.384` and `slope: 0.073` from CTSM 5.4's 0.125° NLDAS2 surface
dataset (the cell at 38.44 N, 121.81 W, 6 km from the orchard; the f09 cell gives 0.402 and
0.715); they are used only with predicted soil water. The CHATS demonstration is not
a test of the hydrology: the orchard is irrigated, which the model does not have.
Reason: users could not run predicted soil water without assembling the settings
themselves (the US-MMS folder is not in the repository).
Source: maintainer, 2026-12-04 (choice of a grid and a CHATS compset, the start from monthly
means).

**182. Phase 14 adapts the colleague's JAX port of CLM where CLM5.0 and 5.4 agree**
2026-12-04 · Phase 14 (scoping) · maintainer · corrected by 249 (no code of the port was used) · Departure from Fortran: no
Phase 14 (a snowpack, `snow_plan.md`) is a translation of CTSM 5.4 (`ctsm5.4.004`), judged as
Phases 10 and 12 were (decision 136). Where a routine is unchanged between CLM5.0 and 5.4 but
for constants (snow hydrology, the snow-covered fraction, grain growth; the plan's 4.2), the
function of `gentine/cesm-jax` (CESM 2.2.2, CLM5.0) is the starting point: rewritten into
one column in this model's style (decision 138), with 5.4's constants as parameters and its
derivatives made safe. CTSM 5.4's Fortran through the harness stays the reference; the port
is a second check (probes, not committed tests). SNICAR-AD, the heat solve and the coupling
to the canopy are translated from 5.4. The port is credited in the documentation and here;
no lines in the code.
Reason: the port's snow hydrology is 5.4's arithmetic once the constants are given (23 of
43 routines identical, the others differ in constants, messages and routines not used) and
already solves the fixed-size layer arrays this model needs.
Source: maintainer, 2026-12-04 (the colleague's permission given; choice 11 of the plan,
credit in the documentation and the decision register only).

**183. The snowpack is an option of predicted soil water with freeze and thaw; Sturm's conductivity**
2026-12-04 · Phase 14 (scoping) · maintainer · in force · Departure from Fortran: yes (not in CLM-ml v2; optional)
`model.yaml` `snow.pack: store | layers` (static), default `store` (the model of Phase 13,
bit for bit). `layers` is allowed only with `soil.water: predicted` and `soil.freeze_thaw:
true`. Snow thermal conductivity is Sturm 1997 (CTSM 5.4's `clm6_0`), with no option for
Jordan 1991 (CLM5, and the formula in CLM-ml v2's soil temperature routine).
Reason: meltwater needs a soil that takes it and snow needs phase change; Sturm is the
physics of the CLM runs compared against.
Source: maintainer, 2026-12-04 (choices 1 and 5).

**184. One ground surface: snow, when present, covers the ground for the fluxes**
2026-12-04 · Phase 14 (scoping) · maintainer · in force · Departure from CLM: yes (CLM's default)
The ground fluxes come from the top snow layer whenever there is snow, as CLM's
`use_subgrid_fluxes = .false.` (`frac_sno_eff = 1`); the albedo and emissivity are weighted
by the covered fraction. CLM's default divides the ground into snow-covered and bare parts
with their own temperatures.
Reason: CLM-ml's flux-profile solution has one ground temperature, and CLM-ml v2's interface
to CLM is the first snow or soil layer; the canopy's equations stay unchanged. The two
differ most for thin, patchy snow; the effect is measured in the coupled runs.
Source: maintainer, 2026-12-04 (choice 2).

**185. The heat solve: CLM-ml's, with the snow layers above the soil levels**
2026-12-04 · Phase 14 (scoping) · maintainer · in force · Departure from CLM: yes (as decision 159)
CLM-ml's soil heat solve is extended upwards with the snow layers in use; the canopy's ground
heat flux enters the top snow layer and the sunlight absorbed in each layer is a source. Not
CLM's `SoilTemperature` (its surface energy balance and pond layer).
Reason: the surface energy balance is the canopy's flux-profile solution; as for the phase
change (decision 159).
Source: maintainer, 2026-12-04 (choice 3).

**186. Snow albedo: SNICAR-AD as in CTSM 5.4, clean snow**
2026-12-04 · Phase 14 (scoping) · maintainer · in force · Departure from CLM: yes (no aerosols)
CTSM 5.4's adding-doubling SNICAR with `clm6_0`'s settings (5 bands, hexagonal-plate grains,
mid-latitude winter spectrum), translated from 5.4 (the port's SNICAR is CLM5.0's older
solver). No aerosols in snow; the CLM run the translation is judged against is made with
`snicar_use_aerosol = .false.`. Aerosol deposition is an open item (O100).
Reason: towers have no deposition data; a like-for-like comparison first.
Source: maintainer, 2026-12-04 (choice 4).

**187. Burial of the canopy as CLM: plant area scaled by the fraction above the snow**
2026-12-04 · Phase 14 (scoping) · maintainer · in force · Departure from CLM: in the minimum named
Leaf and stem area are reduced by the fraction of the canopy's height under the snow
(`SatellitePhenology`'s `elai`, `esai`), the shape of the vertical profile kept. A wholly
buried canopy keeps a minimum plant area so that the canopy's equations stay defined (its
size set by probe 14.1).
Reason: CLM's rule; trees are rarely buried.
Source: maintainer, 2026-12-04 (choice 6).

**188. Snow on the canopy and the freezing pond stay as they are in Phase 14**
2026-12-04 · Phase 14 (scoping) · maintainer · in force · Departure from CLM: yes (as before)
CLM-ml's interception (one store for rain and snow, no unloading) and the liquid pond
(decision 159) are kept. Open items: O99 (canopy snow), O9 (the pond).
Reason: the snowpack on the ground first; both can be adapted later (the port has CLM's
unloading and `PhaseChangeH2osfc`, unchanged since CLM5.0 but for constants).
Source: maintainer, 2026-12-04 (choices 7 and 10).

**189. Ground roughness over snow: Meier 2022 as CLM's `clm6_0`; snow-free ground keeps 0.01 m**
2026-12-04 · Phase 14 (scoping) · maintainer · in force · Departure from CLM: yes (snow-free ground)
With snow on the ground its momentum roughness is CLM's Meier 2022 form from the melt
accumulated since the snow fell (`snomelt_accum`; `use_z0m_snowmelt`); snow-free ground keeps
CLM-ml's 0.01 m. Runs without snow are unchanged.
Reason: the physics of the CLM runs compared against, without changing snow-free runs. The
roughness drops about tenfold when snow appears (CLM's bare-soil value is also about 1 mm).
Source: maintainer, 2026-12-04 (choice 8).

**190. CLM's humidity and latent heat at a snow or frozen surface (replaces decision 155 when built)**
2026-12-04 · Phase 14 (scoping) · maintainer · in force from Phase 14 · Departure from CLM: no
Over snow: saturation humidity of the top snow layer and the heat of sublimation, as CLM.
Over frozen soil (with `soil.freeze_thaw`, snowpack or not): the heat of sublimation when the
top level holds ice and no liquid, and the pore humidity from liquid water plus ice, as CLM
(`BiogeophysPreFluxCalcs`, `CalculateSurfaceHumidity`). This changes runs with predicted soil
water whose ground freezes: a science change, in its own commit, with the references
regenerated.
Reason: a snowpack must be able to sublimate with the right energy; the same rule over
frozen soil for consistency.
Source: maintainer, 2026-12-04 (choice 9: "CLM's, snow and frozen soil").

**191. Derivatives of SNICAR's and grain growth's table lookups: interpolated by default**
2026-12-04 · Phase 14 (scoping) · maintainer · in force for the albedo; replaced for grain growth by decision 242 (no derivative through its table) · Departure from Fortran: no (derivatives only)
CLM reads SNICAR's optical tables at the grain radius rounded to a micrometre and the grain
growth table at rounded temperature, temperature gradient and density, so the exact
derivative is zero. `numerics.snow_table_derivative: interpolated` (default) keeps CLM's
values and takes the derivative from the slope between neighbouring table rows; `exact`
gives zero. The same form as the other derivative-only rules (decision 124).
Reason: the albedo must respond to grain size and grain-growth parameters be calibratable.
Source: maintainer, 2026-12-04 (choice 12).

**192. The snowpack is evaluated at US-UMB beside CLM**
2026-12-04 · Phase 14 (scoping) · maintainer · in force · Departure from Fortran: n/a
The coupled runs of Phase 14 (plan step 14.8): US-UMB (deciduous forest, Michigan; branch
`add-us-umb-site`) beside a CTSM 5.4 run at the same place, besides US-MMS's winters and the
1° globe.
Reason: seasonal snow under a deciduous canopy, with a tower set-up begun.
Source: maintainer, 2026-12-04 (choice 13).

**193. The routines that change the snow layers are our own translation, not the port's**
2026-12-04 · Phase 14 (step 14.2) · maintainer · in force · Departure from Fortran: no
Narrows decision 182. New snow, the first layer, combining, dividing and zeroing empty layers
are translated from CTSM 5.4 in this model's form: one column, 12 slots numbered from the
ground, the number of layers and masks, a `lax.scan` over the slots. Combining makes one pass
from the top down that merges a layer into its neighbour in place and empties its slot (the
neighbour above being the nearest slot still in use), then packs the layers back onto the
ground with one gather; dividing makes one pass from the top down on the layers in top-down
order, then one gather back. The layers are visited in CLM's order and CLM's decisions are
made on the same values, so the result is CLM's. The port's functions that act layer by
layer (`Combo`, compaction, percolation) are still adapted, and the port stays a second check.
Reason: the port's combining and dividing are its 12-slot loops written out over all 37
snow and soil levels, each pass shifting every field; in the probe of step 14.1 they made most
of a 485 000-line program (combining alone 209 000 lines, 17 s to compile). Fixing that, the
column form, the aerosol fields and the derivatives would rewrite them anyway.
Source: maintainer, 2026-12-04 ("yes, record decision 193 and start 14.2"); plan section 13.

**194. One ground surface (decision 184) is CLM's `use_subgrid_fluxes = .false.` in every snow routine**
2026-12-04 · Phase 14 (step 14.3) · implementation · in force · Departure from CLM: yes (CLM's default; follows decision 184)
Wherever CTSM 5.4's snow routines branch on `use_subgrid_fluxes`, the `.false.` branch is
translated, and only it: the covered fraction for the fluxes is 1 where there is snow
(`CalcFracSnoEff`); rain, dew and frost reach the snowpack over the whole column (none falls
on bare ground beside it); compaction during melt is the loss of the layer's ice fraction
since the start of the step (not CLM's default form from the covered fraction's
depletion). The covered fraction itself (Swenson and Lawrence 2012) is still computed, for
the albedo and emissivity. The harness runs CLM's routines with the same setting.
Reason: decision 184 chose CLM's own one-surface option; taking it only in the fluxes and
not in the routines that read it would mix two of CLM's configurations.
Source: implementation, Phase 14 step 14.3 (`processes/snow.py`, `processes/snow_cover.py`).

**195. How decision 190 is built: the ground's own latent heat in the canopy's solution**
2026-12-04 · Phase 14 (step 14.4) · implementation · in force · Departure from CLM-ml v2: yes (with `soil.freeze_thaw`)
With `soil.freeze_thaw`, the multilayer canopy's ground surface gets its own latent heat
(`flux_profile.Ground.lam`): the heat of sublimation when the top snow layer or soil level
holds ice and no liquid water, of vaporization otherwise (CLM's `htvp`); the leaves keep
CLM-ml v2's (that of the air at the reference height). The canopy-top latent heat counts
the ground's vapour flux with the ground's heat, so the canopy's energy checks stay closed
(as CLM's total counts `htvp`). The humidity of the pore air comes from the top level's
liquid water plus its ice taken as the liquid it melts to, in CLM-ml's form, so a level
without ice gives exactly today's value. Over snow (step 14.6) the air at the surface is
saturated at the snow's temperature. As CLM, the soil's evaporative resistance (Swenson and
Lawrence 2014, from the top soil level) still applies over snow. Not taken: CLM's limit of
the soil's surface humidity to the air's (`qsatg = forc_q`), which is not part of CLM-ml's
solution. Runs without freezing soil are unchanged bit for bit; runs with predicted soil
water whose ground freezes change (no committed reference holds such a run).
Reason: decision 190 asks for CLM's rule; the leaves' latent heat is CLM-ml's own physics.
Source: implementation, Phase 14 step 14.4 (`step.py`, `processes/flux_profile.py`,
`processes/canopy.py`, `processes/soil.py::surface_matric_potential`).

**196. How the snowpack enters the step (step 14.6)**
2026-12-04 · Phase 14 (step 14.6) · implementation · in force · Departure from CLM: as listed
`model.yaml` `snow.pack: store | layers` (default `store`, unchanged); `numerics.snow_table_derivative`
(decision 191); `params.yaml` gains a `snow:` section (CLM's `clm6_0` values; `clm-ml upgrade`
adds it); `domain.yaml` towers gain `soil.elevation_std` (CLM's `STD_ELEV`, at least 10 m; grids
read it from the surface data); restart format 10 (the pack: layers, depth, covered fraction,
integrated snowfall, melt since snowfall, last drainage). The order of a step with layers:
(1) from the pack at the step's start: SNICAR's albedo at the step's sun (CLM computes it at
the end of the step before, from the same pack), the ground surface of the canopy (the top
layer's temperature, half its thickness, its conductivity; saturated air; CLM's latent
heat), the ground's emissivity (0.96 soil, 0.97 snow, by the covered fraction) and Meier's
roughness over snow, the canopy buried by the depth; (2) the canopy's sub-steps; (3) the
step's snowfall joins the pack and the first layer starts at 1 cm (after the canopy, as the
store already did, because interception is inside the sub-steps; CLM adds it before); (4) the
thermal properties after the snowfall (as CLM), the snow layers and soil levels in one solve,
the sunlight absorbed below the top layer a source in each level (CLM's `sabg_lyr`, from the
albedo's absorption profile); (5) the phase change of the snow layers, then of the soil;
(6) the vapour flux over the top snow layer (all of it with layers: one surface), the water
in the snow, the soil hydrology under it (rain and dew enter the pack; what leaves its bottom
and the melt of snow without layers reach the soil); (7) capping, compaction, combining,
dividing, the empty slots zeroed (a vanished layer's water joins the top soil level); (8)
grain growth. Choices: the snow without layers stays `SoilState.snow` (the plan had it move
to the snow state; keeping it keeps the store mode's state and restarts as they were); the
canopy's lowest leaves are at the ground for burial (`hbot` = 0: CLM-ml's plant area profile
starts at the ground; CLM's satellite phenology reads `hbot` from the surface data, which the
model does not have), so trees lose the fraction of their height under the snow; towers read
the history's total leaf and stem area (`TLAI`, `TSAI`) and bury them themselves; the vapour
flux the top snow layer cannot give in a step (CTSM 5.4's limit) is reported
(`snowpack_unmet_evaporation`) but not taken back from the canopy's solution, which has
already given its latent heat (CLM moves it to sensible heat in its diagnostics); a new
conservation check: the snow's water. Runs without snow equal the store runs to round-off
(different compiled programs).
Reason: CLM's order and rules wherever the canopy's solution allows them; the store mode and
its restarts unchanged.
Source: implementation, Phase 14 step 14.6 (`step.py`, `config.py`, `params.py`, `state.py`,
`io/restart.py`, `outputs.py`).
*Revised 2026-12-16 (Phase 16):* in (1) the canopy's ground surface over snow layers is the
top layer itself (decision 224), and its surface balance takes only the top layer's sunlight
(decision 223).

**197. No derivative rule for the snow layers' phase change**
2026-12-04 · Phase 14 (step 14.4) · implementation · in force · Departure from Fortran: no
The plan (section 7.5) extended the stabilized phase-change rule (decision 163) to the snow
layers. It is not needed: a snow layer has no supercooled water, so its freezing has no
overshoot (decision 163's problem comes from the soil's supercooled water, taken at the
temperature before the change). The snow layers' melting and refreezing take their exact
derivative; the soil under the snow keeps `numerics.phase_change_derivative`.
Reason: the derivatives through the snow's phase change are finite for 0 to 12 layers and
equal to finite differences between events (step 14.4's tests).
Source: implementation, Phase 14 step 14.4.

**198. US-UMB is evaluated with CRUJRA's meteorology**
2026-12-05 · Phase 14 (step 14.8) · maintainer · in force · Departure from Fortran: n/a
Narrows decision 192. The snowpack's runs at US-UMB, CLM's and CLM-ML's, read one tower file
made from CRUJRA v4.10 (0.5°, 6-hourly; the TRENDY2026 three streams), 2000-2014: the four
cells around the tower weighted bilinearly, as CLM's data atmosphere maps CRUJRA to a
gridcell, and the 6-hourly records spread to hours as it does (temperature, humidity,
pressure, wind and longwave linear between records; precipitation from the nearest record;
sunlight by the cosine of the solar zenith angle). It has 690-990 mm of precipitation a year
and 90-300 mm of snow water; the tower's PLUMBER2 file has 8-66 mm (O101). CLM: a 45-year
spin-up cycling 2000-2014, then 2000-2014, clean snow; the experiment folders and scripts are
outside the repository (`/glade/work/linnia/phase14_us_umb/`).
Reason: the tower's own precipitation misses most of the snow (an unheated gauge), and a
thin, short-lived pack tests little of the snowpack; CLM and CLM-ML still share the forcing.
Source: maintainer, 2026-12-05 (O101).

**199. The ground's exchange with the air keeps CLM-ml v2's log profile, also under snow**
2026-12-05 · Phase 14 (step 14.8) · maintainer · in force · Departure from CLM: yes (CLM-ml v2's formulation)
The conductance between the ground and the lowest canopy layer stays `model.yaml`
`ground_conductance: log_profile` with snow too: a neutral log wind profile from the lowest
layer's wind down to the ground's roughness, Meier's over snow (decision 189). Over fresh
snow (z0 about 0.1 mm) its resistance is 150-250 s/m under the leafless canopy of US-UMB,
against about 30 s/m over soil. CLM's under-canopy resistance there is 1-5 s/m: its
bare-ground limit (`CanopyFluxesMod.F90`, `csoilb = vkc / (a_coef (z0mg uaf / nu)^a_exp)`) is
the interfacial sublayer term alone (kB⁻¹, Zeng and Dickinson), without the log layer, which
grows over a smoother surface; its stability correction acts only on the dense-canopy term.
With a leafless canopy (w = exp(-(elai+esai)) about 0.4) CLM puts 60-270 W m⁻² of sensible
heat into the snow in thaws of 1-4 °C, CLM-ML 4-25 W m⁻²; CLM-ML's pack survives them and
melts later (2008-09: 2 May against CLM's 8 April). Not taken: `extend_hf` (the Harman-
Finnigan exponential profile to the ground; it matches CLM's melt-out in 2008-09 but ignores
the surface layer, so the snow's smoothness does not count, and weakens the exchange in dense
canopies); the soil's roughness under snow (contradicts Meier et al. 2022); CLM's formula (a
big-leaf rule on top of a resolved canopy air space). Not in CLM-ml v2 either way: stability
and a roughness for heat below that for momentum, which would both weaken the exchange
further. Whether CLM-ML's snow is right is a question for observations (O102).
Reason: surface-layer physics over a smooth surface and CLM-ml v2's own formulation (the
CHATS configuration); CLM's strong exchange is not a physical target.
Source: maintainer, 2026-12-05 (diagnosis of the US-UMB runs, step 14.8).

**200. The snowpack in coupled runs: US-UMB and US-MMS beside CLM, the 1° globe January to April**
2026-12-05 · Phase 14 (step 14.8) · implementation · in force · Departure from Fortran: n/a
Runs at commit `d5fb0c4` (the code of `74192ec`) with `snow.pack: layers`; no evaluation
against measurements. Outputs outside the repository: `/glade/work/linnia/phase14_us_umb/`
(decision 198), `/glade/work/linnia/phase14_us_mms/`, the globe in scratch
(`/glade/derecho/scratch/linnia/phase14/globe_snow/`).
- *US-UMB, 2000-2014* (CRUJRA, decision 198; 55 min on a CPU for the 15 years) beside CLM
  (`clm6_0`, clean snow, `use_subgrid_fluxes` CLM's default) and the store: daily snow water
  correlates with CLM's at 0.83; CLM-ML keeps more snow (mean 29 against 17 mm; peaks 54-220
  against 47-160 mm) and is snow-free 1-3 weeks later in most years; December-February soil
  at 10 cm 0.0 °C (CLM −2.5, the store −4.0); March-April latent heat 18 W m⁻² (CLM 39, the
  store 37). The cause is the ground's exchange with the air (decision 199, O102).
  Snowfall, rain and sublimation agree within a few mm a winter. Radiation does not explain
  it: the snow's midday albedo with full cover in January and February is 0.97 visible and
  0.61-0.63 near-infrared (CLM 0.96, 0.60-0.62), and the net radiation at the ground in
  December to February is within about 3 W m⁻² of CLM's; CLM's darker ground in March and
  April (0.71, 0.43 visible) is its lower cover (71 %, 41 %), a consequence of its earlier
  melt.
- *US-MMS, 2010-2014* (Phase 12's frozen run with CLM-ml's roots, upgraded; 28 min on a CPU,
  as the store): little snow (5-31 mm of snowfall a year), at most 2 layers and 12 mm of snow
  water (CLM 35: CLM-ML's interception store, O99, and its warmer winter ground of decision
  167); the soil under the snow 0.1-0.2 °C warmer than with the store; summer fluxes within
  0.8 W m⁻² of the store's; water balance 1.7e-12 mm per step. CLM's US-MMS run of Phase 10
  was repeated from its start with `TLAI` and `TSAI` added to the hourly record (the case
  `US-MMS_ctsm54_SP.transient_tlai`): every other field identical.
- *The 1° globe, 1 January to 1 May 2000* (72 575 patches, one A100, 1 h 35 min: 7.4 min per
  ten days, 1.08 times Phase 12's frozen run; the 1995 restart of the run that gives the land
  mask, as decision 177; monthly restarts). The run starts without snow (a CLM restart's
  snowpack is not read, O103), so the snow mass of the northern hemisphere stays a third of
  CLM's (1 811 against 5 247 Gt in March); the snow-covered area catches up by March (31.1
  against 32.6 million km²) and is larger in April (23.2 against 20.5). Snow on 36 649
  patches, at most 907 mm, at most 11 layers, no capping; water balance 4.1e-12 mm per step;
  at most 36 Richards sub-steps. One patch excluded for the last ten days (a crop of weight
  1e-5 at 51.4°N 67.5°W, its canopy almost all buried): the shortwave balance missed by 2.8e-5
  W m⁻² on the GPU (Fortran's limit 1e-6); the same cell on the CPU follows the same snow and
  passes (O104).
Source: plan 8.5, step 14.8.

**201. The snowpack under a leafless canopy lasts longer than CLM's: recorded, left as is**
2026-12-05 · Phase 14 (step 14.8) · maintainer · in force · Departure from CLM: yes (decision 199)
At US-UMB (2000-2014, CRUJRA, decision 198) CLM-ML's snowpack holds more snow than CLM's
(mean 29 against 17 mm) and is gone 1-3 weeks later in most years. Finding: the cause is the
heat the snow takes from the air in mid-winter thaws. The resistance between the lowest
canopy layer (0.25 m) and the snow surface is 150-250 s/m in CLM-ML (CLM-ml v2's neutral log
profile down to Meier's roughness of snow, about 0.1 mm; over soil, z0 = 1 cm, about 30
s/m), 1-5 s/m in CLM (its under-canopy rule with a leafless canopy is close to its bare-ground
limit, the interfacial sublayer term `k / (a Re*^b)` without the log layer, and its stability
correction acts only on the dense-canopy term). In thaws of 1-4 °C the snow takes 60-270 W
m⁻² of sensible heat in CLM, 4-25 in CLM-ML; CLM drains 2-5 times more water from the pack
before February, and CLM-ML's pack survives to the spring. Ruled out: snowfall, rain and
sublimation (each winter's budgets agree within a few mm); radiation (with full cover the
snow's midday albedo is 0.97 visible against CLM's 0.96, and the net radiation at the ground
in December-February is within about 3 W m⁻²); CLM's division into snow and bare ground
(93-100 % covered in the thaws; it adds to CLM's latent heat only in patchy spring snow).
Consequences in CLM-ML: December-February soil at 10 cm 0.0 °C (CLM −2.5), March-April
latent heat 18 W m⁻² (CLM 39). With `ground_conductance: extend_hf` (a probe, 2008-09) the
melt-out date equals CLM's (8 April), which confirms the cause. Left as is: the formulation
is CLM-ml v2's (decision 199); which model is closer to the snow at US-UMB is a question for
observations (O102).
Reason: the difference is understood and follows from a recorded choice; an evaluation
against observed snow comes first.
*Revised 2026-12-05 (the phase's code review):* the attribution to the ground's resistance
alone is incomplete. Over melting snow the canopy's ground temperature runs up to 6 K above
0 °C (CLM-ml v2 solves a surface temperature and conducts across half the top layer; CLM's
surface is the top layer), and the sunlight absorbed below the top layer first warms that
surface; both slow the melt (O107).
*Revised 2026-12-16 (Phase 16):* O107 is corrected as CLM (decisions 223, 224): in 2008-09 the
snow is gone on 20 April instead of 2 May (CLM: 8 April); the rest is the ground's exchange.
Over 2000-2014 the snow now lasts on average 2.6 days longer than CLM's (11.6 before; range
−11 to +12 days), the largest snow water 18 mm more (31 before); spring latent heat stays
about half of CLM's (decision 224).
Source: maintainer, 2026-12-05; probes in `/glade/derecho/scratch/linnia/phase14/umb_diag/`.

**202. The checkpointed chunk gradient is compared within reverse mode's round-off**
2026-12-05 · Phase 14 (step 14.9) · maintainer · in force · Departure from Fortran: no
`test_model_chunk_gradient_same_with_substep_checkpoint` allows a relative difference of
1e-6 between the chunk gradient with and without a checkpoint on each sub-step (was 1e-9),
as `test_model_chunk_forward_mode_matches_reverse_mode` allows between forward and reverse
mode. Since decision 195 the two differ on the CPU by 2.3e-8 (O106): for a run that does not
freeze its exactly-zero term changes the compiled program and so the rounding of the reverse
pass; forward values and forward-mode derivatives are bit for bit those of before, and
forward and reverse mode already differed by 1.3e-8.
Reason: a checkpoint changes what is stored, not the derivative; the tolerance is the
round-off already accepted for the reverse pass, not a value that happened to be small.
Source: maintainer, 2026-12-05 (O106).

**203. CLM's snowpack is the default with predicted soil water that freezes**
2026-12-05 · Phase 14 (step 14.9) · maintainer · in force · Departure from Fortran: n/a (not in CLM-ml v2)
`model.yaml` `snow.pack` defaults to `layers` (was `store`). It is used only with
`soil.water: predicted` and `soil.freeze_thaw: true` (`ModelConfig.snowpack`); otherwise
snow reaching the ground enters the soil at once (`freeze_thaw: false`) or is not kept
(prescribed soil water), as before, so `snow.pack: layers` with other soil settings is no
longer an error. Prescribed runs (CHATS7, the default) are unchanged bit for bit. A tower run
with the snowpack reads CLM's total leaf and stem area (`TLAI`, `TSAI`) from its CLM history;
a history without them needs `snow.pack: store` (the compset `chats7_1day_soil` sets it: a May
day, its history has `ELAI` and `ESAI` only). The tests of the soil's physics with predicted
soil water (`test_frozen_soil`, `test_predicted_soil_water`, `test_excess_ice_step`,
`test_clm_restart_start`, `test_gradient_accuracy_frozen_soil`) set `snow.pack: store` and
test what they tested; the snowpack has its own (`test_snowpack`,
`test_gradient_accuracy_snow`).
Reason: the snowpack equals CTSM 5.4's routines and CLM's snow at US-UMB in its budgets,
albedo and radiation (decision 200); the store has no albedo and no insulation and makes the
soil under snow too cold (December-February at 10 cm −4.0 °C against the snowpack's 0.0 and
CLM's −2.5); the cost is 1.05 times. Phase 13 made CLM's processes the defaults of predicted
soil water likewise (decisions 169, 176).
Source: maintainer, 2026-12-05.

**204. The frozen-soil gradient tests compare with the trend of rough forward values**
2026-12-05 · Phase 14 (step 14.9) · maintainer · in force · Departure from Fortran: no
`test_gradient_accuracy_frozen_soil.py` (O105): the three-day gradient of the fluxes with
respect to the ice impedance is compared with the least-squares trend of 21 runs over ±1 %
(the same sign, within 50 %), not with one central difference of ±1 % (15 %); on the
freezing night the porosity's row is left out of the largest error (at most 5 times) and
kept in the share within 25 % (90 %). Probes: over three days the soil freezes in pulses, and
central differences of ±1 % to ±0.01 % range from −3.6 to +1.1 for the latent heat (before
decision 195 from −4.6 to +442); the derivative (−2.80; before −3.09) lies in that range,
the trend over ±1 % is −2.26 (before −3.06) and moves by up to 30 % with the range, and before
decision 195 the ground heat was already 18 % from it. On the freezing night the liquid water
at the end bends in a V at the unperturbed porosity (before decision 195 as well), where a
trend is about 0 (O98's brim-full level). The derivatives agree with narrow finite
differences; decision 195 changed the physics and so which values the single secants hit.
A derivative rule that smooths decision 195's switch (O105's option B) changes nothing:
probes with the latent heat's switch or the humidity's saturation cap smoothed give the
same failures (the switch is not crossed in these windows: frozen soil keeps supercooled
water).
Reason: the tests measure the derivative against a quantity that is defined for rough
forward values.
Source: maintainer, 2026-12-05 (O105, option A after the probes);
`/glade/derecho/scratch/linnia/phase14/close/o105_probe/`, `rule105/`.

**205. The snow's node depths follow its thicknesses after a snowfall**
2026-12-05 · Phase 14 (review) · maintainer · in force · Departure from CLM: yes
The heat solve takes the depths of the snow layers' nodes and interfaces from their
thicknesses after the step's snowfall (`snow.snow_node_depths`). CLM adds the new snow to the
top layer's thickness (`SnowHydrologyMod.F90::BulkDiag_NewSnowDiagnostics`) but leaves `z` and
`zi` as they were until the next combining or dividing, so its heat solve uses depths that do
not fit the thicknesses: with 8 cm of new snow on 5 cm over 2 cm, CLM's top node is at 6 cm,
this model's at 10 cm, and the conductance between the top two layers 1.78 against 0.78 W
m⁻² K⁻¹. Decision 196 and the docstring said "as CLM"; corrected.
Reason: depths consistent with the thicknesses; CLM's is a lag of its bookkeeping, not a
physical choice.
Source: maintainer, 2026-12-05 (the phase's code review).

**206. Fixes from the phase's code review that restore recorded decisions or CLM**
2026-12-05 · Phase 14 (review) · maintainer · in force · Departure from CLM: as listed
- *No 0.05 cutoff of leaf and stem area with the snowpack* (`snow.buried_plant_area`): it
  set them to 0 below 0.05 in every snowpack step, with or without snow, against decision 45
  (sparse patches lost their leaf area and its derivative on grids with predicted soil
  water). Departure from CLM as decision 45.
- *No soil resistance for vapour moving toward snow* (frost, dew): CLM applies `soilresis`
  only to evaporation (`CanopyFluxesMod.F90::CanopyFluxes`, `delq < 0`); the direction from
  the sub-step's start. Over snow-free soil CLM-ml v2's resistance both ways is kept.
  Decision 195's text ("still applies over snow") held only for sublimation. Science change
  for snowpack runs.
- *Snow without layers follows `numerics.snow_table_derivative`* for its radius
  (`snw_rds_min`), as the layers do (its derivative was 0; decision 191).
- *A 12-layer pack's division has finite derivatives*: the bottom slot's unbounded limit
  made infinities in a discarded branch (NaN reverse-mode gradients; forward unchanged).
Reason: the code did not do what the records or CLM say.
Source: maintainer, 2026-12-05 (the phase's code review).

**207. The snowpack's settings: required inputs, its cap a parameter, restarts that know it**
2026-12-05 · Phase 14 (review) · maintainer · in force · Departure from Fortran: no
`domain.yaml` `soil.elevation_std` (grids: `STD_ELEV`) is required with the snowpack, as FMAX
and SLOPE are with predicted soil water (it was silently 10 m, the steepest melt curve); the
CHATS7 tower has 4.72 m from the NLDAS2 surface data (CLM uses at least 10). `clm-ml check`
reports a CLM history without `TLAI`/`TSAI` for a snowpack run (it failed in the run).
`clm-ml upgrade` says when an older experiment's predicted, freezing soil water now forms the
snowpack. `params.yaml` `snow.h2osno_max` (CLM's namelist value, 10 000 mm) replaces a
constant, and the snow layers' thickness limits are checked as CLM's `InitSnowLayers` does.
Restarts record the run's snow (store or layers) and a run continuing with the other is
refused. The outputs `snow_on_ground` and `snow_melt` describe the snow without layers; the
`grid_1deg_2000_soil` compset writes the snowpack's outputs; the params files say their
snow values are CTSM 5.4's (`clm6_0`) physics.
Reason: the phase's code review (plumbing).
Source: maintainer, 2026-12-05.

**208. Phase 15 translates CLM's bare ground for the bare-soil patch (PFT 0) only**
2026-12-07 · Phase 15 (scoping) · maintainer · in force · Departure from Fortran: yes (versus CTSM 5.4, for sparse and buried canopies)
Phase 15 (`bare_ground_plan.md`) translates CTSM 5.4's `BareGroundFluxes` (with
`MoninObukIni` and `FrictionVelocity`) and the parts of `SurfaceRadiation`, `SoilTemperature`
and `SoilFluxes` a column without a canopy uses, judged as Phases 10, 12 and 14 were (decision
136). It applies to PFT 0 only. A vegetated patch whose exposed leaf and stem area falls below
0.05, or that snow buries, keeps the minimum plant area (decisions 30-31); CLM's per-step
switch to `BareGroundFluxes` is not translated. Where a routine of the colleague's port
(CLM5.0) equals 5.4's, it may be adapted as in decision 182, after the comparison of step 15.1.
Reason: the per-step switch would leave the layers' canopy state (canopy air, leaf
temperature and water potential, intercepted water) orphaned at each switch, with jumps in
the fluxes and no gradient (the reason layers are not switched on and off); sparse canopies
stay open as O54.
Source: maintainer, 2026-12-07 (choice B1 of the plan).

**209. The bare patch's heat solve: CLM-ml's, with CLM's linearized surface energy balance**
2026-12-07 · Phase 15 (scoping) · maintainer · in force · Departure from CLM: yes (as decision 185)
A bare patch uses CLM-ml's fully implicit heat solve of the snow layers and soil levels
(decision 185) with CLM's surface energy balance in the top row: the surface flux `hs` and its
slope `dhsdT = −cgrnd − 4 εσT³`, so the ground temperature and the fluxes are solved together;
the fluxes are then corrected by the change of ground temperature as CLM's `SoilFluxes` does.
Not CLM's `SoilTemperature` (Crank-Nicolson for the interior levels).
Reason: one heat scheme in the model; the two differ only in the time scheme of the interior
levels, small at 30 min.
Source: maintainer, 2026-12-07 (choice B2).

**210. The bare patch's fluxes: one solve per model step**
2026-12-07 · Phase 15 (scoping) · maintainer · in force · Departure from Fortran: no (CTSM 5.4)
A bare patch computes its fluxes once per model step with the step's forcing, as CLM; no
sub-steps and no forcing interpolation (the canopy keeps CLM-ml v2's six sub-steps).
Reason: it is CLM's code, and there is no canopy state that needs the short steps.
Source: maintainer, 2026-12-07 (choice B3).

**211. Grid runs include the bare-soil patch, with no option to leave it out**
2026-12-07 · Phase 15 (scoping) · maintainer · in force when built (revises 28 and 108) · Departure from Fortran: no (CLM's soil and crop land units)
Grid runs take PFT 0 of the natural vegetated land unit with its weight
(`PCT_NATVEG × PCT_NAT_PFT[0]`); gridcells that are all bare are run; the patch weights and the
gridcell outputs are per m² of CLM's soil and crop land units (no longer renormalized over the
vegetated patches). There is no setting to leave bare ground out. Glacier, lake, urban and
wetland land units stay out. The gridcell file keeps `vegetated_fraction` and gets the bare
fraction. Grid regression references are regenerated when this is built.
Reason: the gridcell then matches CLM's soil land unit, which the evaluation compares against;
an option to return to the old basis was not wanted.
Source: maintainer, 2026-12-07 (choice B4, without the plan's proposed `exclude` option).

**212. A tower can be bare ground**
2026-12-07 · Phase 15 (scoping) · maintainer · in force when built · Departure from Fortran: no
`domain.yaml` accepts `pft: not_vegetated` (CLM's name for PFT 0) for a tower patch.
Reason: single-point tests and comparisons with CLM single-point bare cases.
Source: maintainer, 2026-12-07 (choice B5).

**213. Bare ground is judged against CLM single-point bare cases and the 1° globe**
2026-12-07 · Phase 15 (scoping) · maintainer · in force · Departure from Fortran: n/a
Besides the routine-level golden tests, whole runs are compared with two CLM single-point
cases at bare gridcells (a hot desert and a cold bare point with snow), with PFT-level
history, and with the 1° globe beside CLM. An observed bare site waits for the evaluation
phase.
Reason: a translation is judged against CLM first; the two points test the dry and the snowy
limits.
Source: maintainer, 2026-12-07 (choice B6).

**214. The bare-ground parameters are in params.yaml with CTSM 6.0 values**
2026-12-07 · Phase 15 (scoping) · maintainer · in force when built · Departure from Fortran: no
`zlnd` (0.00085 m), `wind_min` (1 m/s), `a_coef` (0.13), `a_exp` (0.45), `zetamaxstable` (2.0
with Meier's roughness) and Meier's constants are `params.yaml` entries (differentiable),
with the values of the CTSM 6.0 parameter file and namelist defaults (`clm6_0`).
Reason: every numeric tunable is differentiable; the values are those of the CLM runs
compared against.
Source: maintainer, 2026-12-07 (choice B7).

**215. The ground under the canopy keeps CLM-ml's exchange**
2026-12-07 · Phase 15 (scoping) · maintainer · in force · Departure from Fortran: no (CLM-ml v2)
Vegetated patches keep CLM-ml v2's ground exchange (decision 199); only bare patches get
CLM's. A leafless deciduous patch and a bare patch on one gridcell therefore exchange heat
with the air differently (decisions 199, 201).
Reason: the canopy's ground exchange is CLM-ml's science, not changed while translating bare
ground.
Source: maintainer, 2026-12-07 (choice B8).

**216. Bare ground's code: two new process files and one ground column shared by both steps**
2026-12-07 · Phase 15 (scoping) · maintainer · in force · Departure from Fortran: no
Bare ground adds `processes/friction_velocity.py` (CLM's Monin-Obukhov theory, kept apart from
CLM-ml's canopy turbulence in `turbulence.py`) and `processes/bare_ground.py`; existing
process functions are reused unchanged, or gain optional arguments that leave their
arithmetic unchanged when not given (the surface-balance term of `soil_temperature`). Before
the translation, the ground column before and after the fluxes is moved out of
`step.py::step` into its own module (code only, bit for bit); the vegetated and the bare
step both call it and differ only in their fluxes. A bare patch has the same `State` as a
vegetated one (canopy fields held, unused); the driver's groups are C3, C4 and bare.
Reason: one copy of the soil and snow code for both kinds of patch, physics kept by process,
the driver's slice-and-join of groups and one restart format kept.
Source: maintainer, 2026-12-07 (the plan's section 5.5).

**217. Meier's thermal roughness takes no derivative with respect to T* at neutral air**
2026-12-07 · Phase 15.4 · implementation · in force · Departure from Fortran: no (gradients only)
In the bare ground's fluxes, Meier et al.'s (2022) roughness length for heat contains
``|T*|^0.25``, whose slope is infinite at T* = 0 (the ground at the air's potential
temperature). Its derivative with respect to T* is that of the power where ``|T*| > 1e-12`` K
and zero at and below; the values are CLM's everywhere. The convective velocity
``(-g u* θv* zi/θv)^0.333``, whose base is negative when the air is stable, is evaluated
with a valid base there (the stable branch does not use it), as are the stability forms
of the profile functions not selected.
Reason: an infinite slope multiplied through the stability iteration gives NaN gradients;
exactly neutral air occurs (dawn and dusk, the ground at the air's temperature), and the
power's derivative is not a useful sensitivity there.
Source: Phase 15.4 (plan section 6).

**218. The bare patch's step: CLM's order around one ground surface**
2026-12-07 · Phase 15.5 · implementation · in force · Departure from Fortran: yes (one surface, as decision 184)
`clm_ml/bare_step.py`: the ground column's start (`ground_column.column_start`), CLM's
bare-ground fluxes from the start-of-step surface temperature, the ground column's end with
CLM's linearized surface energy balance in the heat solve (`soil_temperature`'s and the
snowpack's `dhsdt`) and in the phase change, the fluxes corrected by the surface
temperature's change (`SoilFluxes`). With one ground surface (decision 184): the surface is
the top snow layer where there are layers, else the top soil level; the ponded water has no
temperature of its own, so the surface feedback is the whole top layer's (CLM reduces it by
the ponded fraction, whose own temperature it solves); the surface humidity is CLM's
(`CalculateSurfaceHumidity`) without the pond's. Frost or dew is decided by the surface
temperature after the heat solve (CLM's; vegetated patches: O110). The vapour flux the top
snow layer cannot give returns to the sensible heat (CLM's). Potential temperature at the
forcing height = air temperature (the forcing's pressure is the surface pressure); air
density from the vapour pressure (CLM's `atm2lnd`). Meier's roughness for heat is used (no
option for Zeng and Wang's, which `bare_ground_fluxes` also computes). The bare-ground
parameters are a `bare_ground` section of `params.yaml` (decision 214), in this step rather
than 15.6. Saturation humidity: CLM's `QSat` from CLM-ml's `sat_vap` (the same
polynomials). Open: O111 (the step that starts a snowpack).
Reason: CLM's arithmetic where the model's one-surface structure allows it.
Source: Phase 15.5 (plan section 5.2).

**219. A bare patch forms the step's snowfall before its fluxes (CLM's order); its ground heat flux is checked**
2026-12-07 · Phase 15.5 (O111) · maintainer · in force · Departure from Fortran: no (CTSM 5.4's order)
For a bare patch with the snowpack, the step's snowfall and a new pack's first layer are
formed at the start of the step (`ground_column.column_start(snowfall_first=True)`,
`snowpack.snowfall`; CLM's `HandleNewSnow` before `BiogeophysPreFluxCalcs`), so the surface
temperature, humidity, roughness, emissivity, the fluxes, their linearization and the heat
solve all refer to the pack after the snowfall. Vegetated patches keep forming it in the
column's end of step (the snow reaching the ground is known only after the canopy's
sub-steps). The bare patch's ground heat flux is checked against the heat the column took in
at its top (the soil energy balance check, CLM's `errsoi`, 1e-3 W m-2). With the old order
the US-UMB probe stopped on 2 January 2008 with an error of 93 W m-2; with CLM's order 2008
passes. Fixed on the way: in 15.5 (ced1d0f) the snowpack's heat solve did not receive the
bare patch's surface feedback, so with the snowpack the column took the flux as given while
the reported fluxes were corrected (the probe values of ced1d0f's plan section 12.2 are
replaced).
Reason: O111; the maintainer chose CLM's order for bare patches.
Source: maintainer, 2026-12-07 ("for 111 do (b) form new snow before the fluxes true to
CLM").

**220. Frost or dew by the surface temperature after the heat solve, under a canopy too (CLM's rule)**
2026-12-07 · Phase 15 (O110) · maintainer · in force (revises 164) · Departure from Fortran: no (CTSM 5.4)
With freeze and thaw, the ground's downward vapour flux is frost when the surface (the top
snow layer, or the top soil level) is below freezing after the step's heat solve and phase
change, dew otherwise, for vegetated patches as for bare ones: CTSM 5.4's `SoilTemperature`
sets `t_grnd` before `SoilFluxes` divides the flux. Before, vegetated patches used the
canopy's ground temperature of the start of the step (decision 164's text, which described
CLM wrongly). Effect measured at US-UMB (Phase 14 experiment, January to April 2008): none,
every daily output equal to the last digit (no step had condensation while the surface
crossed freezing). No reference changed (the freezing regression tests check properties).
Reason: CLM's rule; one rule for every patch.
Source: maintainer, 2026-12-07 ("110: do b use CLMs rule").

**221. Bare patches in runs: a third group, a placeholder layer grid, outputs by kind of quantity**
2026-12-07 · Phase 15.6 · implementation · in force · Departure from Fortran: no
- *Groups:* patches run in three groups, C3, C4 and bare ground (`driver.GROUPS`), each a
  contiguous range of slots with its own compiled step (`step.step`, `bare_step.step`). The
  device layout gets a bare-ground count only when the run has bare ground, so runs without
  it keep their layout, restarts and results.
- *Placeholder grid:* a bare patch has the arrays of every patch: a layer grid of two layers
  about 0.5 m (`setup.tables.BARE_GROUND_GRID_HEIGHT`, the PFT defaults of PFT 0) with no
  layer in use (`n_layers` 0, which marks it as bare in the outputs), no roots, and the
  canopy state of that grid, carried unchanged. Its parameters row (PFT 0) holds NaN for
  the PFT parameters, which its step does not read.
- *Domain:* grid runs take PFT 0 with its area (decision 211); its forcing height is the
  forcing height itself (the bare step adds the ground's roughness); towers accept
  `pft: not_vegetated`, whose root biomass and canopy settings are not used (root biomass is
  required for vegetated patches only).
- *Outputs:* a bare patch's ground and whole-patch quantities are its own; amounts of
  vegetation (GPP, leaf area, transpiration, canopy evaporation) are 0, so gridcell means
  per m2 of land include the bare ground; properties of a canopy (leaf temperatures,
  conductances, potentials, canopy-top air, profiles: `outputs.CANOPY_PROPERTIES`) are NaN,
  so gridcell means are the vegetation's. New outputs `air_temperature_2m` and
  `specific_humidity_2m` (CLM's TSA, Q2M) for bare patches (NaN for vegetated ones;
  `Diagnostics.t_ref2m_bare`, `q_ref2m_bare`); the CHATS7 reference was regenerated to hold
  the two new fields (spval there; every other field bit for bit).
- *Grid output:* the gridcell file holds `bare_fraction` beside `vegetated_fraction`; a
  total is value * area * landfrac * (vegetated_fraction + bare_fraction).
Reason: one state layout and one program per group; outputs that average correctly.
Source: Phase 15.6 (plan section 5).

**222. Bare ground beside CLM: two single points and the 1° globe**
2026-12-08 · Phase 15.8 · implementation · in force · Departure from Fortran: n/a
CTSM 5.4 single-point cases (f09 single-column mode, clm6_0, SP, clean snow, CLM's defaults
otherwise) at two all-bare gridcells, forced by TRENDY 2026's CRUJRA v4.10 as CLM-ML's grid
forcing (the data atmosphere reads the same files, direct and diffuse sunlight as given), spun
up 60 years (four cycles of 2000-2014), then 2000-2014 with hourly output; CLM-ML grid runs of
the one gridcell from the CLM run's restart of 1 August 2000 to 2014 (scripts and analysis
outside the repository: `/glade/work/linnia/phase15_bare/`). Hourly means, 1 August 2000 -
2014:
- *Sahara* (24.03° N, 17.5° E): daily means correlate at 1.000 for every energy flux; mean
  biases under 0.5 W m-2 (sensible heat 47.9 against 48.3), 2-m air +0.07 K, soil within
  0.07 K at every depth; the ground heat flux's diurnal cycle is a little larger in CLM-ML
  (morning +15, afternoon -10 W m-2: its implicit heat solve against CLM's Crank-Nicolson,
  decision 209).
- *Arctic* (80.58° N, 88.75° W): 2-m air +0.05 K, soil within 0.1 K, winter fluxes equal;
  the snowpack 10-20 % lighter and gone about 5 days earlier, July sensible heat +7 W m-2:
  O112.
- *1° globe*, 1 January - 1 May 2000 (86 605 patches, 14 030 bare), beside the CLM run that
  gives the land mask and the initial state: no patch excluded or NaN; in 668 all-bare
  gridcells CLM-ML's sensible heat is within 3 W m-2 of CLM's in January and February and
  8 W m-2 above in April (2-m air +0.6 K); this comparison starts from the 1995 restart of
  a BGC-crop run, unlike the single points, whose identical start shows no such bias.
Reason: decision 213; the translation is judged against CLM.
Source: Phase 15.8 (plan section 12.4).

**223. Under snow layers the canopy's ground balance takes only the top layer's sunlight**
2026-12-16 · Phase 16 (O107) · maintainer · in force · Departure from CLM: no
With snow layers at the step's start, the ground's surface energy balance in the canopy's
flux-profile solution takes only the top snow layer's share of the ground's absorbed sunlight
(CLM's `sabg_lyr(snl+1)` in `ComputeGroundHeatFluxAndDeriv`), found in each sub-step from the
start pack's absorption profile (`snow_albedo.surface_sunlight`); the rest is absorbed in the
layers below it and the soil in the heat solve, in that profile's proportions, scaled to what
the surface left out. Before, all of the ground's sunlight entered the surface balance and the
part absorbed below was taken back from the top layer's flux: energy was conserved but the
light first warmed the surface, which lost part of it as longwave and sensible heat. A step
whose snowfall starts the pack keeps all of the sunlight at the surface (the fluxes saw no
layers). Reported: the ground's net radiation and heat flux count all of its sunlight; the
canopy's energy check counts the part that bypasses the surface. Checked: the top layer's
share equals CTSM 5.4's `sabg_lyr` in every case of the snow albedo golden data.
Reason: O107; the maintainer chose CLM's rule ("copy CLM for both fault 1 and 2").
Source: maintainer, 2026-12-16; probes `/glade/derecho/scratch/linnia/phase16/probe/`.

**224. Over snow layers the canopy's ground surface is the top snow layer (CLM's surface)**
2026-12-16 · Phase 16 (O107) · maintainer · in force · Departure from CLM-ml v2: yes (no snow there)
With snow layers at the step's start, the ground's temperature in the canopy's flux-profile
solution is the top snow layer's (`flux_profile.Ground.on_layer`: the limit of a vanishing
distance to the layer's node; CLM's `t_grnd = t_soisno(snl+1)` with one ground surface), and
the heat into the layer is what the surface energy balance leaves. The heat solve linearizes
that flux in the layer's temperature, `dhsdT = -(cgrnds + lambda cgrndl) - 4 emg sb T^3`
(CLM's `ComputeGroundHeatFluxAndDeriv`; `cgrnds`, `cgrndl` the sub-step means of the
derivatives of the ground's sensible heat and vapour flux at fixed canopy air), as for bare
ground (decision 209); after the solve the ground's sensible heat, vapour flux and emitted
longwave are corrected by the surface's change over the step (CLM's `SoilFluxes`), and so are
the patch's sensible and latent heat, upward longwave and net radiation. The canopy air's
temperature and vapour keep the values of the canopy's solution (the corrections are not fed
back into the air layers). Before (decision 196, item 1): CLM-ml v2's interface, a surface
temperature of its own conducting across half the top layer, which over a melting layer held
at 0 °C ran up to 6 K above freezing (O107). Steps whose snowfall starts the pack keep CLM-ml
v2's surface (the fluxes saw no layers, O111). Runs without snow layers are unchanged, bit for
bit (CHATS reference). Probes at US-UMB, winter 2008-09 (CLM: snow gone 8 April, peak 117 mm):
the model before 2 May (peak 206 mm); decision 223 alone 28 April (199); this decision alone
or with 223, 20 April (188); with 223 the snow differs by under 0.001 mm (the sunlight below
the top layer melts the same snow), the soil under it by up to 0.5 K. The corrections after
the heat solve: mean 1.9, 99th percentile 10, at most 36 W m⁻² (hourly); the top layer's
hourly change at most 1.8 K (3.6 before). The 12 days left are the ground's weak exchange with
the air under a leafless canopy (decisions 199, 201; O102). Coupled runs (with decision 223;
the Phase 14 setups upgraded, `/glade/work/linnia/phase16_snow/`, `analysis/compare.py`):
at US-UMB, 2000-2014, the last day with snow is on average 2.6 days after CLM's (−11 to +12;
before 11.6, −4 to +21), earlier than before in 12 of 14 winters; the largest snow water
exceeds CLM's by 18 mm on average (31 before); the pack drains 39 mm October-January (33
before; CLM 77); soil at 10 cm in December-February −0.3 °C (0.0 before; CLM −2.5);
March-April latent heat 19.7 W m⁻² (18.4; CLM 38.9), sensible heat 57.0 (55.9; CLM 30.9);
summer unchanged. At US-MMS, 2010-2014 (thin, short snow) the results are nearly unchanged.
No conservation check failed.
Reason: O107; the maintainer chose CLM's surface ("copy CLM for both fault 1 and 2").
Source: maintainer, 2026-12-16; probes `/glade/derecho/scratch/linnia/phase16/probe/`.

## B. Configuration and user interface

**7. Names and platform**
2026-10-27 · plan · maintainer · in force (Python version revised by 130) · Departure from Fortran: no
Import as `import clm_ml`; install name `clm-ml-jax`; command-line tool `clm-ml`
(`run | check | convert | params`); Python ≥ 3.10.
Reason: short, conventional names; 3.10 is the oldest Python the dependencies support well.
Source: plan §0 1; §8 1.

**8. Readable option names**
2026-10-27 · plan · maintainer · in force · Departure from Fortran: no
Options are words (`stomatal_conductance: wue`); Fortran integer codes are accepted only by the
namelist converter.
Reason: configuration files should be readable without the Fortran source.
Source: plan §0 2.

**9. Configuration in YAML files**
2026-10-27 · plan · maintainer · in force · Departure from Fortran: no
`run.yaml` (the experiment: towers or grid, dates, forcing, initial conditions, output),
`model.yaml` (scheme choices and numerics: static), `params.yaml` (parameters per PFT:
differentiable), `towers.yaml` (tower descriptions; built-in or the user's); loaded into typed
objects that JAX runs on.
Reason: separates what changes the compiled program (model) from what can be differentiated
(params) and from the experiment (run).
Source: plan §0 8; §4.

**10. Plain YAML with our own validation**
2026-10-27 · plan · maintainer · in force · Departure from Fortran: no
Dataclasses with load-time validation whose messages name the file, key and allowed values; no
Hydra, no Flax.
Reason: few dependencies and clear errors for users who are not software engineers.
Source: plan §0 10; §6.8.

**11. Namelists: a permanent converter; the legacy driver retired**
2026-10-27, revised 2026-11-01 · plan, Phase 7.4f · maintainer · in force · Departure from Fortran: no
`clm-ml convert nl.*` writes run.yaml and model.yaml and stays permanently; the legacy
`clm-ml-offline` driver was kept until Phase 7 and then deleted (its namelists stay as test
data).
Reason: Fortran users can bring their namelists; one run path to maintain.
Source: plan §0 11; §8 4; C30.

**12. Parameters: a per-PFT table in YAML only**
2026-10-27, revised 2026-10-29 · plan, Phase 6b · maintainer · in force (revised by 89: no `extends`) · Departure from Fortran: no
Each patch looks up its PFT's row, so gradients come out per PFT; `params.yaml` used
`extends:` with overrides (until 89); params files are YAML only: a CLM parameter netCDF file is converted
once (`clm-ml params FILE.nc -o FILE.yaml`), which writes a complete table.
Reason: calibration targets PFT parameters; one format avoids two code paths.
Source: plan §0 9; G15; `phase6_progress.md` 2026-10-29 ("params files are YAML only").

**13. Built-in towers: CHATS7 only**
2026-10-27 · plan · maintainer · in force · Departure from Fortran: no
Only CHATS7 is in the built-in `towers.yaml`; other towers go in a user `towers.yaml` with
explicit layer counts where the default spacing gives too many layers.
Reason: CHATS7 is the only tower validated against Fortran with input data in the repository.
Source: plan §8 9 (and §8 2).

**14. Parameters for global runs: CLM6**
2026-10-29 · Phase 6b · maintainer · in force · Departure from Fortran: no (CTSM 6.0 values)
Global runs use `params: clm6` (the CTSM 6.0 parameter file converted) for every PFT, with the
CLM-ml-specific parameters (ι, plant hydraulics, ...) from `clm5_defaults`; CHATS keeps its
overrides (`params: chats`).
Reason: current CLM values for the CLM part; CLM has no values for the CLM-ml-specific part.
Source: plan §0 27 (first written "CLM5 defaults", corrected after review R11); input
decision 6; G15.

**15. Configuration passed explicitly; runs in-process**
2026-10-28, extended 2026-10-31 · Phase 5a, 7.4 · maintainer · in force · Departure from Fortran: no
No module globals hold configuration or model state: options are static arguments, tunable
numbers are differentiable parameters; a process can hold several models (any towers or soils);
the worker subprocess is gone and runs execute in-process.
Reason: several models per session (scheme comparisons, ensembles), in-process tests, and no
hidden state.
Source: plan §0 20; D11; plan §0 35; C28.

**16. Static choices versus differentiable numbers**
2026-10-27 · plan · maintainer · in force (one exception) · Departure from Fortran: no
Flags and scheme names that choose code paths are static; every numeric tunable is
differentiable and never hidden from `jax.grad`.
Reason: calibration and sensitivity analysis need gradients for every parameter.
Source: plan §3.2; CLAUDE.md (jax-gcm guidance). (Unclear: the nitrogen decay coefficient
`kn_val` is still a static option, C18, which this rule would make a parameter.)

**17. Unsupported variants are refused with a clear error**
2026-10-30 to 11-01 · Phase 6 review, 7.2, 7.4f · maintainer (D8, issue 18) and implementation · revised (code kept only in git history, C34) · Departure from Fortran: yes (variants not available)
These stay registered by name but stop at load with a `ConfigError`: Norman solar radiation,
the well-mixed flux-profile solution and the dataset profiles, Brent's method for the WUE
stomatal optimization (`wue_solver: brent`), two-point time interpolation (`met_type 2`, which
CLM-ml v2 itself refuses), and `mlcan_to_clm = 1` (writes CLM containers nothing reads
offline). Their legacy translations were deleted with the containers in 7.4f and are in git
history at `1f1b651`.
Reason: none was validated in the JAX translation (Norman fails at the first CHATS7 step;
Fortran itself stops after well-mixed); making them run compiled is work after Phase 8.
Source: D8; plan §0 35; C12; C13; C16 (issue 18); C17; C20; C21; C34. (Unclear: D8 said
"kept"; C34 asks whether that meant keeping the code in the tree.)

**18. `gs_solver` and `mlcan_to_clm` options kept**
2026-10-30 · Phase 7 scope · maintainer · revised by 17 · Departure from Fortran: no
The options stay in model.yaml.
Reason: they are Fortran options.
Source: D9. Revised: `brent` (C16) and `mlcan_to_clm = 1` (C21) are refused (entry 17).

**19. CLM soil only**
2026-11-01 · Phase 7 review · maintainer · in force · Departure from Fortran: no (CLM-ml v2
offers CLM4.5, never validated here)
One soil layer structure, CLM5's (20 hydrologically active, 25 ground levels), called "CLM";
model.yaml has no `soil.layer_structure`; CLM histories must have 20 `H2OSOI` levels;
`clm-ml convert` refuses `clm_phys = 'CLM4_5'`.
Reason: only CLM5 soil is ever used; the CLM4.5 path never ran (no reference).
Source: plan §0 37; C35; C31 (history validation); R8 (now obsolete).

**20. Errors and checks**
2026-10-27, revised 2026-10-31 · plan, 7.4 · implementation · in force · Departure from Fortran: no
YAML is validated at load (`clm-ml check` validates without running); model errors raise
`clm_ml.checks.ModelError` (a Python exception) instead of exiting the process as Fortran's
`endrun`.
Reason: runs are in-process (entry 15); a caller must be able to catch a failure.
Source: plan §6.8; C28.

**89. Params files are complete; every run names one**
2026-11-01 · Phase 8a · maintainer · in force (revised by 91: the run's params.yaml is a file of its folder) · Departure from Fortran: no
A params file gives every parameter of every PFT 1-16 itself: no `extends`, no values filled in
from another file (`extends` and missing values are errors; only the canopy roughness ratios,
used by grid runs alone, may be left out, and a grid run then refuses the file). `run.yaml`
must name a params file (no default). The built-in `chats` is now a complete table
(`clm5_defaults` with the walnut values; same numbers as before); a new parameter set is a
copy (`clm-ml params chats -o mine.yaml`) edited.
Reason: a run's parameters are all in the one file it names, so what a run used is never hidden
in a chain of files.
Source: maintainer, 2026-11-01 (open_items O17).

**90. `configs/`: runnable configurations with complete model.yaml files**
2026-11-01 · Phase 8a · maintainer · revised by 91 (to be implemented) · Departure from Fortran: no
Runnable experiments live in `configs/` (one folder each: `chats7_1day`, `chats7_may2007_fortran`,
`grid_1deg_2000`), replacing `docs/design/examples/`. `configs/model.yaml` lists every model
setting at its default with its explanation, generated from `clm_ml.config` (`clm-ml
model-yaml`; the explanations are in the code, field metadata); an experiment that changes
settings carries its own complete model.yaml; `clm-ml convert` writes a complete one; a test
checks every model.yaml in `configs/` is complete and current and every run.yaml loads. The
built-in params, towers and psihat files stay package data (used by name).
Reason: validated configurations as named, commented files (as jax-gcm); one source for the
defaults (the code), so the file cannot drift.
Source: maintainer, 2026-11-01 (open_items O17).

**91. Experiment folders: four complete files with fixed names, strict, with `clm-ml upgrade`**
2026-11-01 · Phase 8a · maintainer · in force (implemented 2026-11-01) · Departure from Fortran: no
An experiment is a folder with `run.yaml` (when, forcing, output), `domain.yaml` (towers or
grid), `model.yaml` (schemes, numerics) and `params.yaml` (every parameter of every PFT); a run
reads only these and the data files they name, never a compset by name. Every file is complete
(each key with its explanation, choices, default or REQUIRED); missing, unknown or misplaced
keys are errors, and `clm-ml upgrade DIR` rewrites a folder to the current layout keeping the
user's values. Folders are generated from compsets (`clm-ml new DIR --from COMPSET`); each setting
lives in one file; each run writes a copy of the four files into its output. Details:
`experiment_folders.md` (git history).
Reason: one start point where every user setting is visible and the required ones are marked,
for ecologists; one definition of every option in the code (as jax-gcm), so files, errors and
reference documentation agree.
Implemented (2026-11-01): `clm_ml.experiment` (load, new, upgrade, the configuration copy),
`run.py`/`domain.py`/`config.py` options declared with `yaml_schema.option`, compsets in
`clm_ml/compsets/`, `configs/` the compsets written out. Behaviour that changed with it: the
model step is `numerics.step_seconds` (default 1800 s; no longer "null = the forcing
interval"); the tower forcing interval is run.yaml `forcing.meteorology.interval_seconds`
(was run.yaml `time.step_seconds` and towers.yaml `forcing_step_minutes`); towers are written
in domain.yaml (no towers file, no registry at run time); `--set` keys name the file first
(`run.`, `domain.`, `model.`, `params.<pft>.<name>`); hidden test settings
(`execution.patch_count`/`gridcell_count`, `grid.max_gridcells`) are given only as `--set` or
from Python; `clm-ml model-yaml` and `configs/model.yaml` (decision 90) removed. CHATS7 bit for
bit and noise twin unchanged.
Source: maintainer, 2026-11-01 (strict with upgrade, fixed names; names kept, data interval in
run.yaml, test-only settings hidden).

**96. The public API: five names**
2026-11-01 · Phase 8a · maintainer · in force · Departure from Fortran: no
`import clm_ml` offers `load_experiment`, `new_experiment`, `upgrade_experiment`,
`Experiment` and `Model`; they are documented and stable from 1.0. Everything else
(`clm_ml.processes`, `driver`, `setup`, ...) is internal and may change.
Reason: enough for runs, compsets, upgrades and calibration; a small surface to keep stable.
Source: open_items O21.

**97. Authorship, citation and repository**
2026-11-01 · Phase 8a · maintainer · in force · Departure from Fortran: n/a
Authors: Linnia Hawkins (lead) and Aya Lahlou (the original translation); the canonical
repository is github.com/linniahawkins/clm-ml-jax. `CITATION.cff`, the README citation and
badges, `pyproject.toml` authors and the LICENSE copyright (2024-2026, both) say so; users
also cite the CLM-ml v2 papers (Bonan et al. 2021, 2026).
Reason: the maintainer's decision.
Source: open_items O23, O37.

**98. Release: `main` at the end of 8a, 1.0.0 at the end of 8b, GitHub only**
2026-11-01 · Phase 8a · maintainer · in force, revised by 103 (`main` moved at the end of 8a, 2026-11-01; 1.0.0 at the end of Phase 9) and 225 (1.0.0 at the end of Phase 17) · Departure from Fortran: n/a
`main` is fast-forwarded to the phase branch when 8a closes (no pull request; it holds nothing
of its own); version 1.0.0 is tagged at the end of 8b as a GitHub release; no PyPI for now
(install with pip from git).
Reason: the maintainer's decision.
Source: open_items O24.

**99. Stale files deleted**
2026-11-01 · Phase 8a · maintainer · completed · Departure from Fortran: n/a
`.github/copilot-instructions.md` (described deleted packages; CLAUDE.md is the guidance for
AI assistants) and the unused namelists `nl.CHATS7.debug`, `nl.CHATS7.test3`,
`nl.CHATS7.04.2007` and `nl.US-UMB.test` (scratch paths) are deleted; the tests use
`nl.CHATS7.1day`, `nl.CHATS7.50steps` and `nl.CHATS7.05.2007`.
Reason: the maintainer's decision.
Source: open_items O36, O40.

**107. The grid compset runs the whole globe; the region word is `global`**
2026-11-04 · after Phase 8 · maintainer · in force · Departure from Fortran: no
The compset `grid_1deg_2000` has no region, so it runs the whole globe (the default); a
box in `domain.yaml grid.region` runs a region. The named word for the whole globe is
`global` (was `whole_globe`, decision 93); `clm-ml upgrade` rewrites `whole_globe` and the
old null as `global`.
Reason: a global compset should run the globe; `global` is the plainer word (maintainer).
Source: maintainer, 2026-11-04.

**225. Release 1.0.0 with predicted soil water, after a check of the software's accuracy**
2026-12-17 · Phase 17 · maintainer · in force, the release itself postponed by 248 (revises 98 and 103: 1.0.0 at the end of Phase 17) · Departure from Fortran: n/a
Version 1.0.0 contains predicted soil water, frozen soil, CLM's snowpack and bare ground. It is
tagged when the software is shown to be accurate: every translated routine equal to its
Fortran, whole runs equal to CLM-ml v2's Fortran, derivatives equal to finite differences where
the model is smooth (and documented where not), runs independent of how they are divided, the
tests passing on CI and Derecho, the documentation current (plan `release_plan.md`). No
evaluation against observations before the release; the release notes say the new physics was
checked against CLM's code, not observations. A GitHub release, no PyPI (as decision 98).
Reason: the maintainer's decision; accuracy of the software first, evaluation after.
Source: maintainer, 2026-12-17.

**226. In 1.0.0 the soil water stays prescribed by default; predicted soil water is a supported option**
2026-12-17 · Phase 17 · maintainer · in force · Departure from Fortran: no
`model.yaml` `soil.water` keeps the default `prescribed` (CLM-ml v2's configuration, the one
compared with CLM-ml v2's Fortran end to end); `predicted`, with its defaults (CLM's roots,
freeze and thaw, the snowpack: decisions 169, 176, 203), is documented and tested as a fully
supported option.
Reason: the default stays the configuration checked against the Fortran of the papers.
Source: maintainer, 2026-12-17.

**227. Open items that block 1.0.0**
2026-12-17 · Phase 17 · maintainer · in force (O91 removed by 231; O90 by 236) · Departure from Fortran: n/a
Blockers (accuracy of the software): O91 (agreement with CLM-ml v2's Fortran), O90 (a run
continued from a restart equals the uninterrupted run), O4 (Fortran's checks of the
flux-profile solution run every step), O113 (CI), O114 (derivatives of the new physics), O115
(documentation); O103 (grid runs start without snow) blocks only if 1.0.0 offers global runs
with snow, otherwise it is documented. Documented as known limitations instead: O5, O6, O28,
O53, O54, O95, O104, O108, O109.
Reason: the maintainer's decision.
Source: maintainer, 2026-12-17.

**230. CLM-ml v2's canopy routines get routine-level golden tests before 1.0.0**
2026-12-17 · Phase 17 · maintainer · in force · Departure from Fortran: n/a
A Fortran harness for CLM-ml v2 (gbonan/CLM-ml_v2.CHATS built on Derecho, drivers that call
one routine and write golden JSON) and golden tests at rtol 1e-9 for the canopy routines that
have none (photosynthesis, stomatal optimization, plant hydraulics, radiation, the
flux-profile solution, the Obukhov length, wind profile and conductances, interception, soil
temperature). O116 is a blocker of 1.0.0, beside those of decision 227. Plan step 17.3.
Reason: the release requires every translated routine to equal its Fortran (decision 225);
these routines were compared only end to end, and that comparison fails (O91).
Source: maintainer, 2026-12-17.

**231. O91 (one column of the May 2007 comparison) is not pursued; documented**
2026-12-17 · Phase 17 · maintainer · in force (revises 227; O91 closed by 251) · Departure from Fortran: n/a
The top-layer leaf water potential of the May 2007 comparison with CLM-ml v2's Fortran
correlates at 0.99985 (required 0.9999; up to 0.17 MPa on a few dry afternoons) while every
other column passes. It is no longer a blocker of 1.0.0 and is not bisected further; it is
documented as a known limitation. The bisection job was stopped after three of its seven
commits had finished.
Reason: one column, differing in the fourth decimal of its correlation; the canopy routines
are checked against the Fortran routine by routine instead (decision 230).
Source: maintainer, 2026-12-17.

**232. The CLM-ml v2 golden data are captured from a Fortran run**
2026-12-17 · Phase 17 · maintainer · in force · Departure from Fortran: n/a
The CLM-ml v2 harness runs a copy of the Fortran (gbonan/CLM-ml_v2.CHATS, commit `8d1cc40`,
nvfortran with the repository's Makefile flags) over CHATS April-May 2007 with write
statements added around each routine call (no other change, checked line by line). On chosen
steps it records the whole canopy state for the patch just before and just after the routine;
the golden test gives the JAX routine the state before and requires the state after (rtol
1e-9). The steps are chosen to cover the regimes (day and night, stable and unstable air, dew,
rain, dry afternoons, low sun). Edge cases beyond what the two months contain are not
included. Which fields a golden file keeps follows the routine's `associate` block (inputs and
outputs).
Reason: real, mutually consistent inputs for routines that read most of the canopy state;
hand-set inputs for a 46-layer canopy would be laborious and could be physically inconsistent.
Source: maintainer, 2026-12-17 (option chosen among: capture, hand-set cases, capture with
edits).

**233. Golden tests of iterative solvers: within the Fortran's stopping tolerance**
2026-12-17 · Phase 17 · maintainer · in force · Departure from Fortran: no (decision 53's
deviations kept)
The Obukhov length (25 fixed secant steps) and the WUE unstressed stomatal conductance (20
halvings and a Newton step) are solved more closely than Fortran's solvers, which stop at
0.1 m (hybrid secant/Brent) and 0.001 mol H2O m⁻² s⁻¹ (bisection). Over the golden cases ours
are within 0.05 m and 0.00097 of the Fortran's. The golden tests require the solved value
within the Fortran's tolerance, and every other output computed from the Fortran's solved value
(`turbulence.harman_finnigan(obu=...)`, `photosynthesis.leaf_photosynthesis(gspot=...)`, an
argument added for this, default unchanged) at rtol 1e-9; these agree to 1e-13. The solvers
are not changed.
Reason: the two answers are equally valid roots at the Fortran's own accuracy; the test then
checks every other line of the routines exactly.
Source: maintainer, 2026-12-17 (option chosen among: test within the Fortran's tolerance,
adopt the Fortran's stopping rules).

**234. No free convection at the leaf unless the leaf is warmer than the air**
2026-12-17 · Phase 17 · maintainer (bug fix) · in force · Departure from Fortran: no (corrects one)
`leaf_boundary_layer.py`: the free-convection conductance is 0 where the Grashof number is 0
(leaf not warmer than the air), as in Fortran. The Grashof number was floored at 1e-30 for
finite gradients, which left a free-convection term of ~3e-10 mol m⁻² s⁻¹ (Gr^0.25 = 3e-8):
conductances at their minimum (0.2) were 1.7e-9 too large. Found by the CLM-ml v2 golden test
of `LeafBoundaryLayer` (decision 232). Results change at ~1e-9; the regression reference is
regenerated.
Reason: a translation defect; the routine now equals the Fortran.
Source: maintainer, 2026-12-17.

**235. Flux-profile fluxes that are differences compared against the size of their terms**
2026-12-17 · Phase 17 · maintainer · in force · Departure from Fortran: n/a
In the `FluxProfileSolution` golden test the layer-to-layer vapour and heat fluxes, the air
and the leaf heat storage (`etair`, `shair`, `stair`, `stleaf`) are compared with rtol 1e-9 of
the size of the terms they are differences of (`gac eair / pref`, `cpair gac tair`,
`rhomol cpair tair dz / dt`, `cpleaf tleaf / dt`), not of their own value. The states agree to
5e-14 and these fluxes to 5e-14 of their terms, but up to 2e-7 of their own small values
(cancellation). As decision 229.
Reason: round-off of a difference scales with its terms, not with the difference.
Source: maintainer, 2026-12-17.

**236. A run's last step reads the next forcing record when the file has one**
2026-12-17 · Phase 17 · maintainer · withdrawn 2026-12-17 (not done; O90 documented as a known
issue, not a blocker of 1.0.0) · Departure from Fortran: would be yes (CLM-ml v2 repeats the
last step's forcing, `itim_next = min(itim+1, ntim)` with `ntim` the run's steps)
The forcing of a run's last step is interpolated toward the next record of the forcing file
when there is one; only at the file's end is the step's own forcing repeated. A run continued
from its end-of-run restart then equals the uninterrupted run (O90).
Reason: a run gives the same answer however it is divided (release goal 4); the difference was
up to 4 W m⁻² of latent heat on the next day.
Source: maintainer, 2026-12-17 (option chosen among: read the next record, keep Fortran's rule).
Withdrawn the same day by the maintainer: the fix would also need the run's first step to read
the previous record when it starts from a restart (the tower and grid readers, the CLM history
indexing); not worth it now. O90 stays open as a documented issue.

**237. Fortran's checks of the implicit flux-profile solution recorded every step, in two groups**
2026-12-17 · Phase 17 · maintainer · planned (17.4.2) · Departure from Fortran: no (Fortran stops
on them)
The 15 checks of `ErrorCheck01` (the leaf and soil fluxes agree with the implicit solution) and
`ErrorCheck02` (energy and water vapour conserved) become two entries of `balance_error`, each
the largest error relative to the Fortran's limit (1 = at the limit); the host message names
the check. Closes O4 when done.
Reason: no JAX run had ever checked them.
Source: maintainer, 2026-12-17 (option chosen among: two groups, 15 entries).

**238. A balance check of the canopy's intercepted water**
2026-12-17 · Phase 17 · maintainer · planned (17.4.3) · Departure from Fortran: not in CLM-ml v2
Every sub-step: the intercepted water before, plus the precipitation intercepted, minus the
drip, minus evaporation, plus dew, equals the water after (tolerance 1e-5 mm, as the snow's).
Reason: the canopy's water was the one store without a balance check.
Source: maintainer, 2026-12-17.

**239. Soil evaporative resistance: Fortran's single-precision literals not copied**
2026-12-17 · Phase 17 · maintainer · in force · Departure from Fortran: yes (≤ 1.8e-8 relative)
`SurfaceResistanceMod.F90::calc_soil_resistance_sl14` (CLM-ml v2's copy; CTSM 5.4 has the same
`d0`) writes 0.8, 2.12e-5 and 273.15 without `_r8`, so Fortran uses their single-precision
values; `soil.py::soil_evaporative_resistance` uses the decimals. The dry surface layer and the
resistance differ from the Fortran by up to 1.8e-8 relative (with the single-precision values,
3e-16). Kept; the golden test compares these two at 2e-8.
Reason: the maintainer's choice; the difference is far below the physics' uncertainty.
Source: maintainer, 2026-12-17 (option chosen among: fix, keep and document); found by the
golden test of `calc_soilevap_resis` (decision 232).

**240. Canopy drip without precipitation falls as rain or snow**
2026-12-17 · Phase 17 · maintainer (bug fix) · in force · Departure from Fortran: yes (not in
CLM-ml v2)
`canopy_water.interception`: on a step without precipitation the water above a layer's
capacity drips to the ground as rain if the reference air temperature is above freezing, as
snow otherwise. CLM-ml v2 divides the drip in the shares of the step's rain and snow, both 0
then, so that water was lost. Found by the canopy-water check (decision 238) at a winter
gridcell of the 1° globe (51.4° N, 67.5° W, 1 March 2000): frost or dew beyond the capacity of a
short canopy partly under snow, up to 9e-4 mm per stage; with the fix every check passes. No
effect at CHATS in May (the canopy never holds more than its capacity without rain).
Reason: water must be conserved; the canopy-water check would otherwise stop such runs.
Source: maintainer, 2026-12-17 (option chosen among: fix, keep the leak and count it in the
check).

**241. Derivatives judged by their use for calibration; the calibrated parameters**
2026-12-18 · Phase 17 · maintainer · in force · Departure from Fortran: no
Step 17.5 tests not only that each derivative is exact but where it is useful for a
calibration: the exact slope of each output against its change over ±1, ±10 and ±25 % of
the parameter, over windows of a day to a season, at CHATS7, US-UMB (snow), US-MMS (drought)
and an Arctic bare gridcell; the pairs that fail are explained by the switches they cross and
brought to the maintainer before any adjustment (forward values unchanged). Calibrated: all
hydrology parameters, the snow parameters except the six layer thicknesses and
`h2osno_max`, the bare-ground parameters except `zetamaxstable`, `wind_min` and `nu`, and the
root parameters; `zeta_max_stable` is not (the table in `release_plan.md` 17.5). Targets:
latent and sensible heat, GPP, snow water and depth, soil water of the top 0.5 m, runoff, as
daily, monthly and seasonal means.
Reason: an exact derivative can still mislead an optimizer (zero across a threshold,
unbounded, growing with the window); numerical choices and limits are not fitted to
observations.
Source: maintainer, 2026-12-18 (lists proposed by Claude, accepted). Open: the soil's
hydraulic and thermal properties are not parameters (from the surface data).

## C. Spatial structure: gridcells, patches, layers, soil

**242. No derivative through grain growth's table; the albedo's stays interpolated**
2026-12-18 · Phase 17 · maintainer · in force · Departure from Fortran: no (derivatives only)
Replaces decision 191 for grain growth. The grain growth table (read at rounded
temperature, temperature gradient and density) has no derivative through it, always: not an
option. `numerics.snow_table_derivative` now acts on SNICAR's optical table only (the radius
rounded to a micrometre; default `interpolated`, unchanged) and is renamed
`numerics.snow_albedo_derivative` (`clm-ml upgrade` renames the old key). Forward values
unchanged.
Reason: at US-UMB (February 2000, `upplim_destruct_metamorph` and `rho_max`) the default
slopes of the fluxes were twice the response to a finite change and the albedo's of the wrong
sign and 15-20 times too large, growing with the window; with the growth table's derivative
zero they equal finite changes of 1 to 25 % for every output over 28 days. The cause: the
interpolated rule applies the slope between neighbouring rows of each of the table's three
quantities at CLM's rounded row, and the growth time scale tau changes several-hundredfold
between neighbouring rows of the temperature gradient (1.55 h to 0.003 h); at the small tau of
a thin top layer the growth is about 75 times more sensitive to tau, so the radius's
derivative was about 100 um K-1 against 1.7 um K-1 for a grain growth that truly
interpolates the table, and of the other sign. The albedo's table changes smoothly from row
to row: with its interpolated rule alone the fluxes and the snow agreed with finite changes
and the albedo's small derivative (1e-4 to 1e-3 per unit change) was within the factor of
two to three by which its finite differences scatter. What `exact` cannot see:
a change large enough to move layers to other rows of the growth table (rows 5 K,
10 K m-1 and 50 kg m-3 apart); it did not matter at US-UMB up to 25 %.
Source: maintainer, 2026-12-18 (option 1, growth table only, and "it should just always be
exact", no option; the alternatives were interpolating the growth itself between rows, or
tau on a log scale).

**243. Phase 17's usefulness work covers the snow only; soil and bare ground move to the next phase**
2026-12-18 · Phase 17 · maintainer · in force · Departure from Fortran: n/a
Step 17.5's usefulness for calibration (decision 241) is done in Phase 17 for the snow
parameters (US-UMB, and the snow of the Arctic gridcell if it is reached). The hydrology,
root and bare-ground parameters (US-MMS summer 2012, the Arctic gridcell's freeze and thaw,
CHATS7) and the two questions found with them (O117: soil temperature as a target; whether
the soil's hydraulic and thermal properties become calibratable) are for the next phase.
Their correctness tests (17.5 items 2-5) are not moved.
Source: maintainer, 2026-12-18 ("I'll do that in the next phase, let's just work on snow
for now").

**244. The snow derivative test leaves out the snow temperature where the pack starts at the melting point**
2026-12-18 · Phase 17 · implementation · in force · Departure from Fortran: no (a test only)
In `test_gradient_accuracy_snow.py` every derivative is still compared with finite
differences (allowing for an event within reach), but the count of close agreements (90 %
within 1e-3) leaves out the snow temperature when the pack starts at the melting point
(found by the test itself: an offset upward is clamped at 0 C and changes nothing).
Reason: the test failed in its freezing-night window from decision 224 (Phase 16) on, before
any change of Phase 17 (probes at `447d346` 93 %, `17bca3d` 96 %, `fb0c41b` 86 %, the
decision-242 code 82 %; the gradient tier was not run for Phase 16). Diagnosed: the window
starts with three wet layers held at exactly 273.15 K by the phase change, and since decision
224 the top layer is the canopy's ground surface, where the saturation vapour pressure
switches from water (at and above 0 C) to ice (below), as CLM-ml v2's `SatVap` and CLM's
`QSat`: 611.213 to 611.124 Pa and its slope 44.4 to 50.3 Pa K-1. An offset of the snow
temperature by -h for any h from 1e-9 to 1e-5 K moves the latent heat by the same -9e-5
W m-2: a jump, no derivative at that point (the forward-mode value is half the slope from
below, as JAX splits a tie of `min`). The other inputs agree as before (46 of 48 within
1e-3; the two others, `eta0_vionnet` for the sensible and latent heat, are within 1 %, where
the two finite differences disagree by 0.5 %). Not a defect of the model or its derivatives.
Source: implementation, 2026-12-18 (the maintainer asked for the issue to be worked through
without further input; to be reviewed). Probes:
`/glade/derecho/scratch/linnia/phase17/probes/snow_fd_fail/`.

**245. A committed US-UMB extract and a reverse-mode snow test with the default settings**
2026-12-18 · Phase 17 · maintainer and implementation · in force · Departure from Fortran: no (a test)
`data/input_files/tower-forcing/US-UMB/` (CRUJRA, hourly, 1 January - 9 March 2000, 121 kB)
and `data/input_files/ctsm5_4/US-UMB/` (the CTSM 5.4 SP history's ELAI, ESAI, TLAI, TSAI,
H2OSOI, SOILLIQ, SOILICE and TSOI over the same days, 1.2 MB), cut from the Phase 14 files
with NCO; with them the run's forcing, constants and initial state equal those of the
original files exactly. `tests/test_gradient_accuracy_snow_us_umb.py` (gradient tier, ~10
min): with the default settings, the reverse-mode slopes of 12 snow parameters for six
targets over 3 days of accumulation (1 February) and of melt before melt-out (26 February)
against secants of 1 and 10 %; a pair counts when a 10 % change moves its target by more
than a tenth of the usefulness probe's floor; each has the sign of a secant and lies within
a factor of two of it, 80 % within 30 %. Also the step in which the last snow melts (3 March),
with the exact rules, against central finite differences as the regimes of the snow step test.
Reason: the plan's chunk-level tests at more than one tower, with the defaults users get
(the snow's other reverse-mode tests checked only that the gradient is finite); US-UMB rather
than the cold CHATS (maintainer, 2026-12-18). The selection was first the floor itself
(fixed before running): no pair of the 3-day accumulation window passed it, as a 10 % change
of a snow parameter moves its fluxes by less than 0.5 W m-2 there; the slopes and secants
(probe `table.py`) agree closely wherever the target moves by more than a tenth of the floor,
and below it the secants of 1 % change sign with the rounding of the grain radius. The
first extract missed SOILLIQ and SOILICE (the initial soil ice), found by comparing the
initial states.
Source: maintainer, 2026-12-18 ("extract US-UMB forcing (don't do cold CHATS)"); the
selection rule, implementation (to be reviewed). Probes:
`/glade/derecho/scratch/linnia/phase17/probes/umb_extract/`.

**246. Decision 242 kept at the Arctic snow onset; the derivatives' limits documented for users**
2026-12-18 · Phase 17 · maintainer · in force · Departure from Fortran: no (derivatives only)
Grain growth keeps no derivative through its table (decision 242), though at the Arctic snow
onset it hides the albedo's response to `upplim_destruct_metamorph` (a tenth of it over 28
days: a change of 10 % moves a third of the layers to another density row; O118). This, the
other derivative rules and every known place where a derivative misleads a calibration
(melt-out, a thin new snow at the first layer's 1 cm, the grain growth rows, layers dividing
and merging, a wet pack at 0 C, the covered fraction near full cover, excess ice) are in a
table for users: `how_the_model_works.md` sections 6a and 6b (release plan 17.5 item 6).
Reason: the alternatives (interpolating the growth itself between rows, or tau on a log
scale) are new derivative designs; the limit matters only for large changes in low-density
new snow, and users can check it against a secant.
Source: maintainer, 2026-12-18 ("keep 242 and document it, then do item 6").

**247. Twin calibrations move to a later phase, for every process at once**
2026-12-19 · Phase 17 · maintainer · in force · Departure from Fortran: n/a
Step 17.5's usefulness steps 4 (twin calibrations: synthetic observations from perturbed
parameters, recovered with gradients) and 5 (adjustments chosen from their results) are not
done in Phase 17. They are done in a later phase for all processes and parameters together
(canopy, soil water, frozen soil, snow, bare ground; O119). Phase 17 keeps the snow's
usefulness probes (steps 1-3) and the users' table (decisions 241-246).
Reason: a calibration of the snow parameters alone, with the canopy and soil parameters
fixed, would not show how the processes trade off against each other in a real calibration.
Source: maintainer, 2026-12-19 ("save it for another phase where we do this for all
processes and parameters simultaneously").

**248. Phase 17 closes without a release**
2026-12-19 · Phase 17 · maintainer · in force (revises 225) · Departure from Fortran: n/a
Phase 17 ends with its documentation (step 17.6) and the end-of-phase tests; it does not
release 1.0.0. The version stays 0.1.0, no tag and no GitHub release; the CHANGELOG lists the
work since 0.1.0 under "Unreleased". The release (version, tag, release notes; O52) is for a
later phase. The accuracy checks of decision 225 done in this phase stand.
Reason: the maintainer's decision ("not ready for release").
Source: maintainer, 2026-12-19.

**249. No acknowledgement of `gentine/cesm-jax`: no code of it is in the model**
2026-12-19 · Phase 17 · maintainer · in force (corrects 182) · Departure from Fortran: n/a
The README, the documentation and `CITATION.cff` do not credit `gentine/cesm-jax`. Decision
182 planned to start the snow hydrology, covered fraction and grain growth from the port's
functions; in the event the snowpack was translated from CTSM 5.4's Fortran and tested
against it (Phase 14), and the port was read while planning and compared with in probes
(not committed), so nothing of it was used in the model.
Reason: credit for code that is not in the model would misstate where the code comes from.
Source: maintainer, 2026-12-19 ("we did not use anything from that model").

**250. The comparison with CLM-ml v2's Fortran compares every file**
2026-12-19 · Phase 17 · maintainer (test fix) · in force · Departure from Fortran: n/a
`tests/test_fortran_python_comparison.py` skipped half its checks without failing: for
`profile.out` and `fluxprofile.out` (one row per layer) it compared the number of time steps
matched (1 488) with the number of rows (68 448) and so skipped as "incomplete", and it took
the first column of `fsun.out` (data from 17 to 89) for a day of the year and matched 864
"steps". The files with a time column are now named (`TIMED_TAGS`), the others compared row
by row, the count compared in time steps, and an incomplete run fails instead of skipping.
How long the three files went unchecked was not traced. At 43ffd8f all 12 checks pass:
lowest correlation 0.999908 (`aux`, the top layer's leaf water potential), largest relative
error 0.062 % (`flux`).
Reason: a skipped check had read as a passed one.
Source: maintainer, 2026-12-19 ("fix the tests now"); found at the close of Phase 17.

**251. O91 closed: the May 2007 comparison passes**
2026-12-19 · Phase 17 · maintainer · in force (closes the issue of 231) · Departure from Fortran: n/a
At 43ffd8f the top layer's leaf water potential of the May 2007 comparison correlates with
CLM-ml v2's Fortran at 0.999908, above the required 0.9999 (0.999896 at Phase 10.8, 0.99985 on
2026-12-17), and every other column passes (decision 250). O91 is closed. The change since
2026-12-17 was not traced to a commit; the likeliest are the Phase 17 corrections found by the
CLM-ml v2 golden tests (decision 234). The margin is small: a later change that brings it
below 0.9999 fails the test.
Source: maintainer, 2026-12-19 ("close O91").

**252. Phase 17 closes with one GPU gradient test not run**
2026-12-19 · Phase 17 · maintainer · in force · Departure from Fortran: n/a
The GPU gradient tier (job 8597574, A100, at 7a0fb10) passed all ten files of the CPU
gradient tier (46 tests, 5 h 52 min) and was stopped by the develop queue's 6 h walltime in
its last file, `tests/regression/test_model_patches.py`. Of that file the patch-weight
gradient passes in the regression tests on the CPU; the PFT parameter gradient
(`test_model_patches_pft_gradient`, marked only `slow`) ran on neither device in Phase 17.
The phase closes without it; the tier's length is O120.
Reason: the canopy code it covers changed in Phase 17 only by decisions 234 and 240, each
tested; a rerun was offered and declined.
Source: maintainer, 2026-12-19 ("It's fine just close this phase").

**21. One tower up to global**
2026-10-27 · plan · maintainer · in force · Departure from Fortran: no
A run is one or many gridcells with no lateral exchange.
Reason: the same code serves towers and global runs.
Source: plan §0 3.

**22. The patch is the unit of computation**
2026-10-27 · plan · maintainer · in force · Departure from Fortran: no
Physics is written for one patch and batched with `vmap`; patches are a flat list with
`gridcell_index`/`column_index`; forcing is gathered from gridcells, parameters from the PFT
table; gridcell output is the area-weighted sum of its patches.
Reason: gridcells with different numbers of patches need no padded grid, and the same code runs
one patch or a globe.
Source: plan §0 4; §3.2 principles 4-5.

**23. Soil under patches: option A now, option B later**
2026-10-27 · plan · maintainer · in force · Departure from Fortran: no
Each patch has its own soil column (`soil.columns: per_patch`, as standalone CLM-ml); shared
columns (option B) are a later, separately validated science change.
Reason: option A reproduces CLM-ml exactly; B needs a new rule for per-patch ground
temperatures.
Source: plan §0 5; §6.7.

**24. Fixed layer slots with masks**
2026-10-27, 2026-10-28 · plan, Phase 5 · maintainer · in force · Departure from Fortran: no
Every patch has `max_layers` slots (default 50; Fortran's limit was 100) with masks for the
layers in use and the leafy ones; padding must not change results or give NaN gradients;
masks rather than grouping patches by layer structure, so one compiled program serves every
patch.
Reason: one program for mixed patches (simpler batching, sharding and gradients); the cost is
computing on padded slots.
Source: plan §0 6; §0 19; §8 2.

**25. C3/C4 as a static choice per group of patches**
2026-10-28 · Phase 5b/6 · maintainer · in force (to revisit with the GPU work) · Departure from Fortran: no
Patches are sorted into a C3 and a C4 group inside one compiled program; each patch computes
only its own pathway.
Reason: computing both pathways for every patch (tried, measured) wastes about half the
photosynthesis work on a GPU; masks stay for layer counts, which take many values.
Source: plan §0 22; D10; plan "After Phase 8: GPU performance".

**26. Design target: global runs**
2026-10-28, revised 2026-10-29 · Phase 6, 6b · maintainer · in force · Departure from Fortran: no
Phase 6 was designed for global runs with several patches per gridcell (first ~0.5°, then
changed to 1°, CESM f09, to match the surface data and soil moisture); real global input was
brought in before the Phase 7 restructure (Phase 6b). Tower runs stay supported as a special
case.
Reason: where the two pull apart the global run decides; Phase 7 was designed against real
requirements.
Source: plan §0 23; §0 26.

**27. Canopy layers and heights in global runs**
2026-10-29 · Phase 6b · maintainer · in force · Departure from Fortran: no (CLM-ml v2 profile)
Constant layer counts for every patch (10 within, 10 above the canopy; model.yaml
`canopy_layers.n_layers_within/above`); canopy top from the surface dataset's
`MONTHLY_HEIGHT_TOP` at the first step (layers fixed at setup); `MONTHLY_HEIGHT_BOT` read but
not used (the leaf-area profile is a beta distribution from the ground, as CLM-ml v2).
Reason: 5-10 within-canopy layers reproduce the multilayer benchmark (Bonan et al. 2021); using
the canopy bottom would be a science change.
Source: plan §0 28; input decision 7; G12; G13.

**28. Non-vegetated land left out**
2026-10-29 · Phase 6b · maintainer · revised by 211 (bare ground included when built) · Departure from Fortran: yes (versus CLM's gridcell)
Bare ground and other non-vegetated land units are skipped; each gridcell's vegetated patch
weights are renormalized to sum to 1; gridcell output is the area-weighted mean over vegetated
patches; gridcells without vegetation are left out.
Reason: CLM-ml has no bare-ground canopy model yet (new code, deferred).
Source: plan §0 29; G19.

**29. Minimum patch weight**
2026-10-27, 2026-10-29 · plan, Phase 6b · maintainer · in force · Departure from Fortran: no
`domain.min_patch_weight` (default 0: keep all); applied to the fraction of the vegetated area,
then renormalized; a gridcell keeps at least its largest patch.
Reason: dropping tiny patches is a science choice for the user, not a default.
Source: plan §8 8; G18.

**30. A patch that fails a conservation check**
2026-10-28 · Phase 6 · maintainer · in force · Departure from Fortran: no (default)
Failures are recorded per patch; default: stop and name the patches (as Fortran);
`numerics.on_patch_error: exclude` drops the patch from then on (fill values, left out of
gridcell sums with weights renormalized, zero gradient contribution) and stops only above a set
fraction of failures.
Reason: one bad patch must not end a global run, and a NaN must never reach a gridcell sum or a
shared PFT gradient.
Source: plan §0 25.

**31. Several devices only for towers sharing one meteorology file**
2026-10-30 · Phase 6 review · maintainer · in force · Departure from Fortran: no
`load_run` refuses `devices > 1` with towers of different meteorology files.
Reason: not a use case; a defect (review R1) made such runs read another tower's forcing.
Source: R1 (`phase6_progress.md`, review fixes).

**32. Global input choices**
2026-10-29 · Phase 6b · maintainer · in force · Departure from Fortran: no
1° (f09) grid; domain = the CLM run's land mask (14 346 gridcells, 72 575 vegetated patches);
soil texture from the top level of the surface data; year 2000 for forcing, soil moisture,
initial soil temperature and land cover.
Reason: matches the provided CLM inputs.
Source: input decisions 4, 5, 8 (`global_input.md`).

**33. Forcing height in global runs: CLM's rule**
2026-10-29 · Phase 6b · maintainer · in force · Departure from Fortran: no versus CLM5 (ZengWang2007); yes versus CLM6's default roughness (Meier2022, open issue 1)
Per patch `zref = 30 m + (z0mr + displar)·htop` with the PFT's ratios in params.yaml.
Reason: CLM's data atmosphere sets 30 m above the displacement height plus roughness length.
Source: input decision 2; G14.

**34. Root biomass in global runs**
2026-10-29 · Phase 6b · implementation (copying CLM-ml towers) · in force · Departure from Fortran: n/a (CLM has no fine-root biomass)
500 g m⁻² for every patch (`domain.grid.root_biomass`).
Reason: the value of every CLM-ml forest tower.
Source: G17.

**35. Organic matter capped**
2026-10-29 · Phase 6b · implementation (copying CLM) · in force · Departure from Fortran: yes (CLM-ml's formula has no cap)
Soil organic matter capped at CLM-ml's `organic_max` (130 kg m⁻³).
Reason: CLM caps the organic fraction at 1; 4 021 patches' soils exceed the cap.
Source: G16.

## D. Time, calendar, forcing and land data

**36. Memory does not depend on run length**
2026-10-27 · plan v4 · maintainer · in force · Departure from Fortran: no
Forcing comes from streams read in chunks with one halo record at each end; a run is a loop
over chunks carrying the state, reading the next chunk in the background and writing output per
chunk; never the whole run's forcing or per-step output in memory.
Reason: design target is a global run with 150 years of 6-hourly forcing.
Source: plan §0 12; §6.9.

**37. Chunks of calendar months**
2026-10-28 · Phase 4 · maintainer · superseded by 38 · Departure from Fortran: no
Chunks aligned to months; each distinct length compiled once.
Source: plan §0 17.

**38. Fixed-length chunks, one program per run**
2026-10-30, revised 2026-10-31 · Phase 6b, 7.4 · maintainer (implementation for counting) · in force · Departure from Fortran: no
`execution.chunk: N days` (default 10); a short last chunk is padded with inactive steps; output
buffers sized for the most records a chunk can touch; chunks counted from step 0 (the first step
is an ordinary step).
Reason: every month length compiled anew (~1000 s each on GPU) and a month of forcing ran a GPU
out of memory; chunk length barely changes throughput beyond a few days.
Source: plan §0 33; C28.

**39. One clock for the whole run**
2026-10-28 · Phase 6 · maintainer · in force · Departure from Fortran: no
All gridcells share calendar, start, model step and chunking; latitude and longitude are
per-gridcell data; towers with different periods are separate runs.
Reason: as in a global run.
Source: plan §0 24.

**40. Configurable model step with interpolated forcing**
2026-10-27, done 2026-10-28 · Phase 4b · maintainer · in force · Departure from Fortran: no at the forcing interval (CHATS7 unchanged); the interpolation itself is new
`numerics.step_seconds` independent of the forcing interval; tower forcing records are
interpreted as interval means: linear between midpoints for temperature, humidity, wind,
pressure, longwave; shortwave scaled by `cos(zenith)` conserving each interval's mean;
precipitation held constant.
Reason: long and global runs use 3- or 6-hourly forcing.
Source: plan §0 13; Phase 4b.

**41. Prescribed land data from daily or monthly files**
2026-10-27, done 2026-10-28 · Phase 4b · maintainer · in force · Departure from Fortran: no (CLM history still supported)
LAI, SAI and soil water from user files (linear between interval midpoints); the CLM history
file at the forcing step stays supported (CHATS7).
Reason: long runs cannot use a CLM history at every forcing step.
Source: plan §0 14; Phase 4b.

**42. Exact model calendar**
2026-10-30 · Phase 6 review · maintainer · in force (grid compset noleap: 109) · Departure from Fortran: yes (fixes CLM-ml's year counting; orbit kept fixed)
`time.calendar: gregorian` (default) or `noleap` (grid runs), with exact date arithmetic as
CTSM's clock; a Gregorian 29 February reads no-leap streams' 28 February. Orbital parameters are
those of the start year (not per year: D4), a known departure from CLM's historical runs
(~0.02° of declination over 150 years).
Reason: Fortran CLM-ml counted years with the start year's length (37 days off after 150 years);
TRENDY CLM runs use no-leap.
Source: plan §0 34; D4; G3; R2; open issue 2 (resolved).

**43. Gridded forcing copies CLM's data atmosphere (CDEPS)**
2026-10-29 · Phase 6b · maintainer (copy CLM) · in force · Departure from Fortran: no versus CDEPS, except planar bilinear weights (ESMF uses the sphere)
The step `[t, t+Δt]` uses the data atmosphere at its start (G1); per-stream time interpolation:
TPQW linear, precipitation nearest, shortwave `coszen` (G2); 0.5°→1° bilinear with nearest
valid point outside the source mask (G4); datm derivations (TBOT ≥ 180 K, QBOT capped at
saturation, half visible/half NIR, 30 m) (G5); rain/snow ramp and CLM's repartition, snowfall
intercepted by the canopy (G6); wind speed only (G7); TRENDY CO₂ read as CDEPS reads it, O₂ =
0.209 × pressure (G8); CRUJRA's direct/diffuse split as given.
Reason: the global runs should see the forcing CLM sees.
Source: input decisions 1, 3; G1, G2, G4-G8.

**44. LAI and SAI in global runs**
2026-10-29, revised 2026-10-30 · Phase 6b · maintainer (copy CLM) · in force · Departure from Fortran: no versus CTSM (except 45)
Monthly LAI/SAI per PFT and gridcell with CLM's satellite-phenology weights, evaluated at the
end of the step (CTSM's ordering) and with CLM's 28-day February; `elai = tlai`, `esai = tsai`
(no snow burial: no snow model).
Reason: copies `SatellitePhenologyMod`; review R9 found the weights one step early.
Source: G9; R9.

**45. CLM's 0.05 LAI/SAI cutoff not copied**
2026-10-29 · Phase 6b · maintainer · in force · Departure from Fortran: yes (versus CTSM)
Interpolated LAI and SAI are used as given (not below 0).
Reason: the cutoff guards CLM's big-leaf canopy against tiny plant area, which entry 49 does
here, and its jump blocks gradients with respect to LAI (values below 0.05 in ~8 % of
patch-months).
Source: plan §0 31; G9; issue 17a.

**46. Soil water and initial soil state in global runs**
2026-10-29 · Phase 6b · implementation (copy CLM) · in force · Departure from Fortran: yes (CLM would start from a spun-up restart)
`H2OSOI` (20 levels) from monthly history files, linear between their stamps at the step end;
initial `TSOI`/`H2OSOI` from the same interpolation at the end of the first step, then CLM-ml's
`SoilInit` (capped at porosity).
Reason: copies CTSM's soil-moisture stream; no spun-up restart exists for CLM-ml.
Source: G10; G11.

**47. Forcing prepared on the host, a chunk ahead**
2026-10-31 · Phase 7 · maintainer · in force (supersedes "meteorology built inside the compiled chunk", plan §0 35 / D3 first form) · Departure from Fortran: no
A background thread reads and builds the next chunk's forcing while the current chunk runs;
the chunk's inputs are 0-based arrays: meteorology per gridcell (`MetInputs`), land data per
patch (`LandInputs`).
Reason: measured on the global run: GPU time is the canopy physics, host forcing work is seconds
per chunk, and forcing memory is not the limit; moving it to the GPU would add GPU work and
change round-off.
Source: plan §0 36; D3 (revised); C24.

**102. Gridded streams: CDEPS's time axis (cycle over the data years)**
2026-11-01 · Phase 8a · maintainer · in force · Departure from CTSM/CDEPS: no (copies CDEPS)
The gridded meteorology and the monthly soil history each have `years: {taxmode, year_first,
year_last, year_align}` in run.yaml (CLM: `DATM_YR_START/END/ALIGN`,
`stream_year_first/last_soilm`, `model_year_align_soilm`; `taxmode = cycle`, as CLM runs
these streams): model year Y reads data year `year_first + (Y - year_align + 2n) mod n`, its
stamps moved to year Y, so a run in the first data year interpolates its first steps from the
last record of `year_last` (CDEPS `shr_stream_findBounds`: the greatest valid date shifted
back by the loop length), and runs past `year_last` start the loop again; `limit` stops
outside the data. Fixes "a grid run cannot start in the first forcing year" (open item O30).
Unchanged for runs inside the data years with `year_align: year_first` (bit for bit).
Reason: copy CLM's rule (maintainer).
Source: open_items O30; CDEPS `dshr_stream_mod.F90`; CTSM `stream_definition_datm.xml`,
`SoilMoistureStreamMod.F90`.

**109. Grid runs use the no-leap calendar by default**
2026-11-05 · after Phase 8 · maintainer · in force (revises 42's default for grid runs) · Departure from Fortran: no
The compset `grid_1deg_2000` sets `time.calendar: noleap`, so grid experiments made from it run
the no-leap calendar; the option's default stays `gregorian`, which tower runs need (their
forcing is a real time series).
Reason: CLM's TRENDY runs, the CRUJRA forcing and the CTSM run giving the soil moisture are all
no-leap.
Source: maintainer, 2026-11-05.

## E. Science changes and departures from Fortran

**48. Acclimation temperature: 10-day running mean**
2026-10-27, done 2026-10-28 · Phase 4b · maintainer · in force · Departure from Fortran: yes
The acclimation temperature is a 10-day running mean of air temperature carried in the state
(CLM's `runmean` accumulation); `physics.acclimation_temperature: run_mean` keeps Fortran's
whole-run mean for validation only.
Reason: the whole-run mean needs all forcing before the run starts, impossible for long runs.
Source: plan §0 15; Phase 4b (May 2007: max 0.95 % from Fortran, within the 2.5 % tolerance).

**49. Minimum plant area in every leafy layer**
2026-10-29 · Phase 6b · maintainer · in force · Departure from Fortran: yes (0 reproduces CLM-ml v2)
Every leafy layer keeps at least 0.01 m² m⁻² of plant area at every step, the missing part added
as stem area (`canopy_layers.min_layer_plant_area`).
Reason: CLM-ml's diffuse transmittance exceeds 1 in layers below ~0.005 m² m⁻², making the
longwave solution unstable (runaway leaf temperatures, energy created in winter); stems add no
photosynthesis or transpiration; the value is CLM-ml v1's `dpai_min`. CHATS7 unchanged.
Source: plan §0 30; G20; issue 14.

**50. Canopy-top latent heat averaged per sub-step**
2026-10-29 · Phase 6b · maintainer · in force · Departure from Fortran: yes (a diagnostic only)
The reported canopy latent heat is the sub-step average of `LatVap(tref)·etair(ncan)`, not the
averaged vapor flux times the last sub-step's latent heat.
Reason: the two differ when the air crosses 0 °C (vaporization vs sublimation), which failed the
canopy energy check; the state and budget were consistent. CHATS7 round-off only.
Source: plan §0 32; issue 12.

**51. Runge-Kutta update covers the top canopy-air layer**
2026-10-28 · after Phase 4 · maintainer · in force · Departure from Fortran: no (restores Fortran)
The translation skipped the top layer (`ncan`) and updated an unused level 0; fixed to Fortran's
layers 1..ncan.
Reason: a translation error; no effect on CHATS7 (no process reads that layer mid-step).
Source: numerics §4.4.

**52. Secant solvers take no step when two residuals are equal**
2026-10-27/28 · Phase 3 · implementation (bug fix) · in force · Departure from Fortran: no (Fortran's hybrid solver stops before this can happen)
In the fixed-step secant iterations (Obukhov length, intercellular CO₂), no step is taken when
`f1 == f0`.
Reason: dividing by a floor of 1e-30 threw converged values ~100 m away; this was the apparent
4.5 % round-off sensitivity; afterwards the noise twins differ by ≤ 4e-11.
Source: numerics §5.

**53. Known solver and translation deviations kept (not changed)**
2026-10-27/28, 2026-10-30 · Phase 3, 7.2 · implementation, recorded · in force (fidelity step not scheduled) · Departure from Fortran: yes
Pre-existing in the validated translation and kept: Obukhov length by 25 fixed secant steps
(Fortran: hybrid secant/Brent, tol 0.1 m); WUE stomatal conductance by 20 halvings plus one
Newton step (Fortran: bisection to 0.001); intercellular CO₂ by 40 secant steps plus a Newton step
(Fortran: hybrid, tol 0.1); the CO₂ profile reset covers levels 0..ncan−1 (no effect while CO₂ is
constant); the tridiagonal solver guards pivots with 1e-10 in solar radiation and soil
temperature (not in Fortran).
Reason: a refactor must not change results; changing them is a fidelity step with its own
validation (CHATS7 May 2007 within 2.5 % of Fortran, r ≥ 0.9999).
Source: numerics §2, §4.1-4.3, §4.5; C9.

**54. Conservation checks inside the compiled step**
2026-10-28, revised 2026-10-31 · Phase 5a, 7.2 · implementation · in force (issue 20 open) · Departure from Fortran: yes (when a run stops; which checks run)
Fortran's conservation checks (leaf and soil energy, longwave, nitrogen integral, ...) record
their largest error in the step (`Diagnostics.balance_error`); the host checks after each chunk,
so a run stops at the end of the chunk, not at the failing step; each step's errors start from
zero. Fortran's 15 checks of the implicit flux-profile solution (`ErrorCheck01/02`) exist as a
function but are not run in the step.
Reason: host callbacks made compiled programs uncacheable and paused the device every step;
adding the implicit-solution checks changes the recorded state (a decision for the maintainer).
Source: plan §6.8; C17; C21; open issue 20.

**55. Legacy translation quirks kept bit for bit, pending decisions**
2026-10-31 · Phase 7.2, 7.4 · implementation, recorded · closed (21 fixed by 92, 22 by 93, 19 by 95) · Departure from Fortran: yes
Kept unchanged in refactors and listed as open issues: soil ice read one level too deep in
`SoilResistance` (19; no effect while ice is 0); soil texture classes looked up one class too far
(21); a missing `organic_matter` read as −999, giving a negative organic fraction (22).
Reason: fixing them is a science change, not part of a refactor.
Source: C14; C27; `global_input.md` issues 19, 21, 22.

**92. Soil texture classes take their own values (issue 21 fixed)**
2026-11-01 · Phase 8a · maintainer · in force · Departure from Fortran: no (restores Fortran)
A tower given a USDA texture class (no sand and clay percentages) gets that class's sand,
clay and Clapp-Hornberger values (`SoilTexMod.F90`); the legacy translation indexed the
0-based tables with Fortran's 1-based class number, so each class got the next class's values
and "clay" failed. Changes only the soils of towers given a class (CHATS7 and grid runs give
percentages: unchanged, bit for bit).
Reason: a translation error; the model must compute what CLM-ml v2 computes.
Source: `global_input.md` issue 21; open_items O1; C27.

**93. One way to say each setting: `processes`, choice keys, named fallbacks**
2026-11-01 · Phase 8a · maintainer · in force · Departure from Fortran: no
model.yaml's scheme choices are `processes`, grouped by process (photosynthesis, stomatal
conductance, radiation, turbulence, canopy air), not "physics" (many are biological); the code
package `clm_ml/physics` is `clm_ml/processes`. Alternatives are one choice key whose
settings appear only with that choice (`yaml_schema.option(when=...)`; the loader refuses the
settings of a choice not made, the files show only those in use): run length is one key
(`time.length: 1 day | 48 steps | until <date-time>`), soil texture is `given_as:
percentages | class`, land-data files and the restart file appear only with their source,
grid CO2 is `source: file | constant`, the model's layer spacing only with `layer_counts:
from_spacing`, `wue_solver` only with the WUE scheme, `acclimation_days` only with the running
mean (`temperature_acclimation: running_mean | run_mean | none` replaces two keys). Nulls that
meant "taken from elsewhere" are named words (`canopy_height: pft_default`, `area_profiles:
pft_default`, `canopy_layers: from_model_yaml`, `nitrogen_profile: computed`, `region:
whole_globe`, `restart_every: end_of_run`) or plain defaults (forcing height 30 m); root
biomass and organic matter are required. The two thin-layer settings are named by when they
act (`merge_thin_layers_below`, at setup; `minimum_leafy_layer_plant_area`, every step).
`clm-ml check` prints each value the run uses and where it comes from (e.g. layer counts);
`clm-ml upgrade` moves earlier files to these forms.
Found while doing it (documentation only, no change to results): a missing canopy height took
the PFT's default height (CLM's `htop_pft`), not the CLM history file as the docs said; a
missing root biomass was an error at setup (as Fortran's `endrun`), not a PFT default; a leaf
or stem profile given alone was not used (Fortran needs both). Requiring organic matter
closes open issue 22 for the files (a missing value can no longer reach the -999 path).
Reason: one place and one form for each setting, so a user cannot set two things that
silently override each other (maintainer).
Source: maintainer, 2026-11-01; open_items O2.

**94. Group C code tidying: `checkpoint_steps` works, PFT optics 0-based, Euler weight**
2026-11-01 · Phase 8a · implementation · in force · Departure from Fortran: no
model.yaml `numerics.checkpoint_steps` now switches `jax.checkpoint` on the step (it was
ignored: the driver used a module constant; default true as before); a model with it off
does not share its compiled program with one with it on. The PFT optics of `CanopyParams`
(leaf/stem reflectance and transmittance) are `[vis, nir]`, 0-based as the rest of the model
(were `[unused, vis, nir]`). The Euler tableau's weight is `b = [1]` (was `[0]`, a trap: an
update would have reset the state; the canopy sub-step still skips the update for Euler, as
Fortran). Bit for bit; gradient tier passes.
Reason: a setting that does nothing, a leftover 1-based layout and a wrong constant are traps
for users and future code.
Source: open_items O33, O65, O67.

**95. Soil ice of the level itself stops its root uptake (issue 19 fixed)**
2026-11-01 · Phase 8a · maintainer · in force · Departure from Fortran: no (restores Fortran)
Root uptake from a soil level stops when that level holds ice (Fortran `SoilResistance`,
`h2osoi_ice(c,j)`); the translation read the level below it (`step.soil_level_ice`). Bit for
bit today: the prescribed soil water is all liquid (open issue 3).
Reason: a translation error; matters once frozen soil is represented.
Source: `global_input.md` issue 19; open_items O3.

**56. Soil colour class 0 refused**
2026-11-01 · Phase 7.4 review · implementation · in force · Departure from Fortran: (unclear: the legacy JAX code wrapped class 0 to class 20; whether Fortran does was not checked)
A soil colour class of 0 is an error.
Reason: a class outside 1-20 has no albedo values.
Source: C31.

**57. Soil thermal properties computed once per step**
2026-10-30 · Phase 7.2 · implementation · in force · Departure from Fortran: no (same values)
`SoilThermProp` is computed once and reused by the soil temperature solution (Fortran calls it
twice with identical inputs).
Reason: half the work, bit-for-bit results.
Source: C11.

**120. Two-stream `avmu` with phi2 as it is (negative leaf angle index)**
2026-11-14 · gradients round 3 (O77) · maintainer · in force · Departure from Fortran: no (restores Fortran)
`solar_radiation.py::canopy_optics` computes the average inverse diffuse optical depth
`avmu = (1 - phi1/phi2 ln((phi1 + phi2)/phi1)) / phi2` with phi2 = 0.877 (1 - 2 phi1) as it
is, as Fortran CLM-ml v2 (`MLSolarRadiationMod.F90` line 239) and CTSM
(`SurfaceAlbedoMod.F90` line 1446). The translation's guard `max(phi2, 1e-10)` against a
division by zero replaced every negative phi2, i.e. every leaf angle index below 0, by
1e-10: `avmu` was the limit 1/(2 phi1) (0.757 instead of 1.077 at chi_l = -0.3), formed as
a difference of nearly equal numbers, so with amplified rounding noise. The guard now keeps
the sign and only acts for |phi2| < 1e-10, which |chi_l| >= 0.01 excludes.
Affected: the five PFTs with chi_l = -0.3 (`c3_arctic_grass`, `c3_non-arctic_grass`,
`c4_grass`, `c3_crop`, `c3_irrigated`), so grass and crop patches of grid runs. Not CHATS7
(0.53) nor any tree or shrub: the regression reference is bit for bit unchanged and all of
`tests/regression` passes without a new reference (the grid tests compare outputs through
the night only).
Size: the CHATS7 patch run as `c4_grass`, one day: day-mean GPP 5.9 -> 10.5 umol m-2 s-1,
latent heat 61 -> 77 W m-2, sensible heat 18 -> 27, ground heat flux 30 -> 5.
Found because finite differences with respect to the leaf angle index did not converge (the
forward model was a sawtooth in it); with the fix all 158 parameter derivatives of that case
are within 0.1 % of finite differences. Not compared with a Fortran run of a grass patch
(the Fortran validation data are CHATS7 only). Global results computed before this decision
are wrong in their shortwave for grass and crop patches.
Tests: `test_processes_solar_radiation.py` (the formula for eight leaf angle indices,
energy conservation, smoothness at -0.3).
Source: maintainer, 2026-11-14; `gradient_progress.md` round 3; O77.

**121. No water stress at or above zero leaf water potential**
2026-11-14 · gradients round 4 (O79) · maintainer · in force · Departure from Fortran: yes (same values for the default parameters)
The water-stress factor of stomatal conductance is
`fpsi = 1 / (1 + max(psi_l/psi50, 0)^shape_gs)` (`photosynthesis.py::leaf_photosynthesis`):
at psi_l >= 0 there is no water stress. Fortran CLM-ml v2 (`MLLeafPhotosynthesisMod.F90`
line 438) has `(psi_l/psi50)^shape_gs` without a guard, as CTSM's vulnerability curve: no
CLM precedent. With dew the transpiration term is negative and leaf water potential rises
slightly above zero (seen: up to +0.03 MPa before dawn on 1 degree cerrado patches); the
base is then negative, its derivative with respect to `shape_gs` is NaN (logarithm of a
negative number), and one NaN made the gradient of every parameter NaN for the rest of
the chunk. A `shape_gs` that is not a whole number (a calibrated 39.5) would have given NaN
forward values there.
Forward values: unchanged for the default parameters (`fpsi` was already exactly 1 there:
0.02^40 = 1e-68); the regression reference is bit for bit the same. Derivatives of the
stress factor at psi_l >= 0: 0 (the true value) instead of NaN.
Checked: the cerrado box of round 4 again, 18 patches, 27 parameters: no NaN (9 patches
were all NaN). Not changed: that leaf water potential can exceed zero under dew
(`plant_hydraulics.py::leaf_water_potential`, as Fortran).
Tests: `test_processes_photosynthesis.py::test_no_water_stress_at_positive_water_potential`.
Source: maintainer, 2026-11-14; `gradient_progress.md` round 4; O79.

**122. Wetted fraction of the leaves from the water left at the end of the sub-step**
2026-11-15 · gradients round 7 (O76) · maintainer · in force · Departure from Fortran: yes (`numerics.wetted_fraction: explicit` reproduces CLM-ml v2)
The wetted fraction of a layer's plant area is the one that matches the intercepted water
left at the end of the 5-minute sub-step: the `fwet` with
`dewmx dpai fwet^(1/0.67) + demand fwet = water after interception`, at most 0.05
(`canopy_water.py::wetted_fraction_implicit`; `demand`: what the layer would evaporate in
the sub-step if all wet, from the stage's leaf temperature, vapour pressure and boundary
layer conductance, `wet_leaf_demand`; 12 Newton steps, gradient by the implicit function,
decision 59). The relation between water and wetted fraction, its exponent and its cap are
Fortran's; only the time at which the water is taken changes. Fortran
(`MLCanopyWaterMod.F90::CanopyWettedFraction`) takes the water at the start of each
Runge-Kutta stage and holds the wetted fraction through the sub-step: below about 1 % of
the capacity a sub-step evaporates more water than there is, the water turns negative
(no floor at 0), the next stage sees a dry leaf, and so on. `numerics.wetted_fraction:
explicit` keeps that (the Fortran comparison compset `chats7_may2007_fortran` uses it; on
CHATS7 it is bit for bit the code before this decision).
Reason: on days when leaves are almost dry (after rain, in drizzle, with dew) the explicit
form multiplied a small difference of the state by 100 to 36 000 at every step: derivatives
of 1e35 after one day (1e220 after five), two runs 1e-14 apart 11 W m-2 apart in latent
heat, and intercepted water down to -0.003 kg m-2. With the 0.67 exponent a leaf dries in
a finite time, which a scheme that looks at the starting water steps past with any
sub-step (Euler and 60 s sub-steps did the same). The implicit form is the model's own
treatment of leaf temperature applied to leaf water. Not CLM's limiter
(`CanopyFluxesMod.F90`, `min(fwet, water/(dtime demand))`, the two limits the implicit
solution joins smoothly): it would add a corner, and was not tested.
Size (1° boxes, one day, 2000): Great Plains 1 July: daily-mean latent heat 86.2 -> 84.0
W m-2 (worst patch -7.1), sensible heat 24.3 -> 25.7, twins 4e-10 W m-2 apart, no
exploding derivative (15 of 21 patches before), daily-mean AD within 0.7 % of a ±1 % change
of `iota`, least intercepted water -2e-9 kg m-2; with 60 s sub-steps 84.0, with Euler 84.2
(explicit: 84.1 to 86.2 with the time stepping). Cerrado 1 July -0.35 W m-2 (worst patch
-1.3); January days of both boxes 0.00. CHATS7 day: latent heat changes by 3e-10 W m-2
(dew), beyond the noise twins in three variables: the regression reference was recorded
again. Time (CHATS7 day, CPU): forward 9.1-9.5 -> 9.7-10.6 ms per step, gradient
47-53 -> 53-55.
Unchanged by it: leaf water potential still rises above zero under dew (+0.031 MPa on the
cerrado day with either form), so decision 121 stays as it is; the demand is the stage's,
not solved with the fluxes (hence the -2e-9); the 0.05 cap is still a corner.
Tests: `test_processes_canopy_water_hydraulics.py` (the water balance over 12 orders of
magnitude, the cap, the explicit value without demand, the gradient against finite
differences); all of `tests/regression` and the gradient tier pass.
Source: maintainer, 2026-11-15; `gradient_progress.md` round 7.

**123. A stable limit on zeta per PFT (`zeta_max_stable`)**
2026-11-15 · gradients round 6 (O76) · maintainer · in force · Departure from Fortran: yes (1e30, no limit, reproduces CLM-ml v2)
A PFT parameter `zeta_max_stable` (params.yaml) limits the stability at the reference
height in stable conditions: after the theory's limit L >= Lc, also
`L >= (zref - zdisp) / zeta_max_stable`, with the displacement height of the Lc-limited
length; beta and the displacement height are then those of the limited length
(`turbulence.py::obukhov_terms`). It is CLM's `zetamaxstable` (`FrictionVelocityMod.F90`:
`zeta = zldis/obu <= zetamaxstable`, 0.5 in CTSM 5.4), which CLM-ml v2 does not have.
Values in the three parameter compsets: 0.5 for shrubs, grasses and crops (PFTs 9-16);
1e30 (no limit) for trees (PFTs 1-8), so CHATS7 and the Fortran comparison are unchanged
(regression reference bit for bit the same). The parameter is differentiable and per PFT:
one compiled program runs any values. `clm-ml upgrade` adds it to older params files at
these values; a params file without it is refused (a params file is complete).
Reason: on calm evenings and nights short canopies had two states of turbulence (collapsed
at Lc/L = 1 with u* ~0.001 m/s, or recovered), and the Runge-Kutta stages alternated
between them: round-off amplified ~1e11 at the evening transition and the daily-mean
derivative of latent heat 10-40 % off a finite change (round 5). Only a tight limit helps:
0.5 removes the alternation (307 -> 1 stage alternations in the cerrado box with 0.5 for
all), 1 most of it, 2 and more none. A value calibrated upwards brings the roughness back.
Size (1° boxes, one day, daily means, change from no limit, with decision 122): cerrado
1 January latent heat +1.1 W m-2 (worst patch +3.5), sensible heat -1.2 (-2.8); cerrado
1 July +2.4 (+6.9), -3.4 (-7.9); Great Plains 1 July +5.5 (+11.8), -9.8 (-19); Great
Plains 1 January +2.4 (+5.1), -19 (-33), canopy-top air at night +3.7 K: there the limit
is purely a change of the science (no gradient problem without it). Night friction
velocity of short canopies rises from 0.002 to ~0.03 m/s (cerrado) and from 0.07 to 0.30
(Great Plains, January). Trees: no change. With 0.5 for trees too (CLM), the CHATS7 day
would change by +0.8 W m-2 in latent heat (its largest zeta is 0.95): not done.
Gradients with decisions 122 and 123 (daily-mean latent heat, AD against ±1 % of `iota`,
worst patch): cerrado 1 January 2.3 % (40 % before), cerrado 1 July 1.6 % (1e5 %), Great
Plains 1 July 0.7 % (exploding), 1 January 0.0 %.
Tests: `test_processes_turbulence.py::test_stable_zeta_limit`, `test_params.py`,
`test_experiment.py` (upgrade), and the gradient tier's `tests/test_gradient_accuracy_grid.py`
(a day of each box: bounded derivatives, daily mean within 3 % and 5 % of the finite change).
Source: maintainer, 2026-11-15 (the per-PFT parameter is the maintainer's idea);
`gradient_progress.md` rounds 5-6.

## F. Numerics, solvers and gradients

**58. One traceable implementation per process**
2026-10-27/28 · Phase 3 · implementation · in force · Departure from Fortran: no
Each process has one implementation that JAX can trace, computing what the validated model
computed; a traceable copy replaced the original only when equal on identical input to
round-off.
Reason: the gradient path and the forward run must be the same model.
Source: numerics §1.

**59. Implicit-function gradients never change forward values**
2026-10-28 · Phase 3 · implementation · in force (not yet for gs and ci: entry 53) · Departure from Fortran: no
Iterative solvers return the solver's own answer; gradients come from the implicit function
theorem applied as `x0 − (step − stop_gradient(step))` (forward exactly `x0`).
Reason: differentiating through iterations gives wrong or exploding gradients; a Newton step
would change the forward value.
Source: numerics §2; CLAUDE.md "Iterative solvers".

**119. Exact slope for the Obukhov gradient; `gs_min` keeps its gradient without a root**
2026-11-14 · gradients (O76) · maintainer · in force · Departure from Fortran: no
Two corrections to the gradients of iterative solvers (decision 59), neither changing a
forward value. (1) `turbulence.py::obukhov_length`: the slope of the residual at the
solution, which divides the implicit-function gradient, is the exact derivative
(`jax.jvp` of the residual, inputs held constant) instead of a central difference with a
fixed 1 m step. (2) `photosynthesis.py::solve_gs_bisection`: where the WUE optimization has
no root, the conductance `gs_min` is returned with its gradient, not through `stop_gradient`.
Reason: against finite differences over a CHATS7 day (7 outputs at 47 steps), only 20 of
161 parameter derivatives were within 0.1 %: the 1 m slope was up to 49 % off where |L| is
~10 m (stable nights, sunrise, strongly unstable afternoons; e.g. the sensitivity of latent
heat to vcmax25 at sunrise 3.6 times too small), and the sensitivity to `gs_min` was half
its value at every step. With both corrections all 161 are within 6e-5, forcing derivatives
within 1.9 % (from 20 %), and the forward values of the day are bit for bit the same.
Tests: unit tests of both (`test_processes_turbulence.py`, `test_processes_photosynthesis.py`)
and `tests/test_gradient_accuracy.py` (gradient tier: four steps at sunrise against finite
differences). Bit-for-bit and noise-twin tests unchanged.
Source: maintainer, 2026-11-14; `gradient_progress.md` round 2.

**60. Roughness length with Fortran's bisection stopping rule**
2026-10-28 · Phase 3 · implementation · in force · Departure from Fortran: no
The traceable bisection stops as Fortran's (bracket < 0.001 m, last midpoint), as a fixed-length
loop that stops updating.
Reason: 20 full iterations differed from CLM-ml v2 by up to 4e-4 relative.
Source: numerics §3.

**61. Gradients with respect to parameters, forcing and initial state**
2026-10-27 · plan · maintainer · in force · Departure from Fortran: no
Reason: calibration, sensitivity analysis and data assimilation.
Source: plan §0 7.

**62. psihat tables are data passed into the compiled step**
2026-10-31 · Phase 7.2 · maintainer · in force · Departure from Fortran: no
The roughness-sublayer ψ̂ tables (`psihat.nc`, package data) are read once and passed as an input
of every compiled chunk (not a module global, not a compiled-in constant).
Reason: another table file needs no recompilation, and the tables can be swapped or
differentiated.
Source: C15; C22.

**63. Patch constants are inputs of the compiled chunk**
2026-10-28, 2026-10-31 · Phase 5b, 7.4 · maintainer (C23 b) · in force · Departure from Fortran: no
The per-patch constants (layer grid, soil column, roots, location: `PatchConstants`, computed by
the setup) are an input of the compiled chunk.
Reason: other layer grids, soils or towers reuse the same program; data never trigger
compilation.
Source: C23 (b); C26; C28; plan Phase 5b.

**64. Rules for compiled code**
2026-10-28 · Phase 5a, 6 · implementation · in force · Departure from Fortran: no
No host callbacks (`jax.debug.callback`/`print`) in compiled code; every compiled program is
cached on disk; never scatter into a scan's carry with array indices (patch groups are
contiguous slices); `--xla_cpu_parallel_codegen_split_count=1` set on import (CPU compile crash);
stored values rounded as Fortran stores them where XLA would otherwise refold expressions
(`optimization_barrier`).
Reason: cacheable programs, and avoiding JAX 0.9.2 CPU defects that gave wrong states or crashes.
Source: numerics §6; plan §6.8; C15.

**65. 64-bit precision**
2026-10-27 · plan · maintainer · in force · Departure from Fortran: no
The model runs in float64 (data-center GPUs handle it; consumer GPUs are 30-60× slower).
Reason: Fortran double precision; a lower-precision option would need its own validation.
Source: plan §8 7.

**104. The coupled flux-profile solve differentiated as a linear solve (forward and reverse mode)**
2026-11-02 · after Phase 8 · maintainer (option C of three) · in force · Departure from Fortran: no
`tridiag_2eq` (the implicit air temperature and vapor solve) is written with
`jax.lax.custom_linear_solve`: the solve is Fortran's block Thomas algorithm (forward values
bit for bit), the transpose solve is the same algorithm on the transposed blocks (the former
custom-VJP backward rule), and the derivatives with respect to the coefficients come from the
operator `A x`. JAX then applies the implicit function theorem in either mode, so `jax.jvp`
and `jax.jacfwd` run through a chunk as well as `jax.grad`.
Reason: its reverse-only `custom_vjp` rule made forward-mode derivatives fail (O71); removing
the rule would differentiate the elimination again (huge coefficients, NaN gradients), and a
hand-written `custom_jvp` would change the reverse gradients' round-off and keep hand-derived
calculus. Reverse gradients are unchanged (identical on a unit system and on the CHATS7 chunk);
every other solver was already forward-mode safe (decision 59).
Source: O71; maintainer, 2026-11-02.

**124. Derivative-only treatments of the two lagged feedbacks: water stress adopted, the Obukhov rule a setting (off by default)**
2026-11-16 · gradients rounds 10-18 (O76) · maintainer · in force (built 2026-11-16) · Departure from Fortran: no (forward values bit for bit)
**History.** Decided 2026-11-16 and put on hold the same day: more feedbacks of this kind
are expected in other processes, parameters and regimes, one treatment per feedback and
regime was not wanted, and a general solution was looked for first. None was found
(`gradient_progress.md` rounds 14-17): other Runge-Kutta schemes do not remove the
explosions; an implicit derivative over the stages is biased where the exact one is right;
a blend of the two leaves patches exploding; the consistent forward forms give accurate
derivatives, but the Obukhov length solved together with the stage's air costs 4.6 times
forward (2.3 at the very least). **Built as decided (maintainer, 2026-11-16, evening)**,
the water stress as the derivative-only form (the consistent forward form, 1.23 times
forward with a faster solver, was the alternative). A detector of unreliable gradients
(a flag in the output, a check after each chunk) was left out and is open item O80.
**In the code.** `numerics.water_stress_derivative`: `stabilized` (default) or `exact`
(`photosynthesis.stress_potential`, a `jax.custom_jvp`; `leaf_photosynthesis(hydraulics=)`).
`numerics.obukhov_derivative`: `exact` (default) or `stabilized`
(`canopy._fluxes_stabilized_obukhov`, a `jax.custom_jvp` around `canopy._fluxes`, the
stage's processes from the turbulence to the flux-profile solution, which
`turbulence.harman_finnigan(obu=)` evaluates for a given length; the blend's gains are
`canopy.OBUKHOV_GAIN_BLEND`). `exact` is the exact derivative of the forward values, `stabilized` the rule. Neither is counted
as a non-default option by `clm-ml check` (forward results do not depend on them). Tests:
`tests/clm_ml/test_processes_photosynthesis.py` (the stress rule), `tests/test_model_api.py`
(forward values bit for bit with either setting changed; each step's derivative close to
a finite difference; forward equal to reverse mode; the tests of AD against a finite
difference use `exact`: with the default the first of their 8 CHATS7 steps is 0.6 % off,
the mildly stressed afternoon); the boxes by the probe
`gradbox.py` (not a pytest: 30 days of 1 degree patches; not in the repository,
`gradient_progress.md` "How to measure"). What was decided:
The forward model keeps Fortran's order (the stress function reads the leaf water potential
of the stage's start; the Obukhov length is solved from the canopy-top air of the stage's
start). Two quantities get another derivative, by a derivative rule (`jax.custom_jvp`):
(a) the leaf water potential the stress function reads, as if it were consistent with the
transpiration it gives (round 10's form): adopted; (b) the Obukhov length, as if it had
been solved with the air the stage gives, blended by the gain of the loop air -> L -> air
(the model's own derivative for gain >= -1, the consistent one for gain <= -2, linear in
between; round 13): a setting, off by default. Setting names are chosen when it is built.
With them the gradient is not the derivative of the forward values: a finite difference at
a single affected step disagrees by design.
Reason: the maintainer accepts approximate, linearized gradients if the forward model
stays fast and the gradients are smooth and cheap (2026-11-16; this revises "not adopted"
for round 10 of 2026-11-15, and sets aside the consistent forward forms of round 9, which
change forward results and cost 1.45 times forward). (a) costs nothing measurable and
brings stressed Great Plains patches from 35-360 % to within ~6 % over 30 days. (b)
removes derivatives of up to 1.6e9 (cerrado monthly means within 12 %, Great Plains within
0.5 % on the patches concerned) but costs 1.7 times the gradient (94-102 instead of 56-57
ms per step on CHATS7; memory 5-6 instead of 4 GB), above the 1.5 times of the working
rules: off by default keeps the default gradient at today's cost. Both together, 30 days,
latent heat against ±1 % of `iota`: Great Plains July worst patch 6.6 % (19 of 21 within
1.3 %), cerrado January worst 11.6 % (14 of 18 within 5 %; a third of the daily means more
than 5 % off). Alternatives measured: cutting the link from the air to L (free; biased by
5-20 %, round 12); the consistent derivative at every step (2 % off on a clean CHATS7 day);
a switch at gain -2 (as accurate as the blend, discontinuous).
Evidence is one parameter (`iota`), one output (latent heat), two 1° boxes, one month each.
Source: maintainer, 2026-11-16; `gradient_progress.md` rounds 10-13; the surrogate-gradient
design of jax-gcm (`docs/source/design/surrogate_gradients.md` there).

**125. The checkpoint on the sub-step is a setting that follows the device**
2026-11-16 · gradients rounds 15-16 (O76) · maintainer · in force · Departure from Fortran: n/a
`numerics.checkpoint_substeps` (`auto`, `always`, `never`): whether the six sub-steps of a
step each get a `jax.checkpoint` (`step.py::step`), besides the one on the step
(`numerics.checkpoint_steps`). With it a gradient keeps the intermediate values of one
sub-step instead of a whole step and recomputes each sub-step once more. `auto` (the
default) is `always` on a GPU and `never` on the CPU (`driver.checkpoint_substeps`). It
replaces the checkpoint that was always there (and the probes' environment switch
`CLM_ML_NO_CHECKPOINT`). Forward runs are not affected.
Reason: measured both ways. CPU, one day, reverse mode: a box of 18 cerrado patches takes
1150-1166 ms per step with it and 195 without (a factor 6), CHATS7 53-56 against 44-49,
and it saves no memory there that the runs show (round 15). On an A100 (8 steps, loops
written out) it costs no time and saves memory: 1 patch 240 against 209 ms per step and
0.005 against 0.10 GB; 1 024 patches 333 against 348 ms and 2.2 against 11.5 GB; 4 096
patches 791 ms and 8.3 GB with it, and without it the gradient does not fit on a 40 GB
A100 (an allocation of 42.7 GB fails).
Changed by it: CPU gradients are faster than before (the checkpoint was always on); GPU
gradients are as before.
Results: the gradient's value does not depend on it
(`tests/test_model_api.py::test_model_chunk_gradient_same_with_substep_checkpoint`, 1e-9).
Not measured: CPU gradients of many patches (thousands), where memory may ask for
`always`; the GPU numbers are of 8 steps and synthetic copies of the CHATS7 patch.
Source: maintainer, 2026-11-16; `gradient_progress.md` rounds 15 and 16
(`$SCRATCH/clm-ml-jax/probe_ckpt/results_mem.jsonl`).

## G. Regression and testing policy

**66. Bit for bit for refactors, noise twin for round-off changes**
2026-10-27 · Phase 3 · maintainer · in force (supersedes the plan's first `rtol = 1e-6`) · Departure from Fortran: no
Refactors must reproduce the reference bit for bit; every change must stay within 2× the model's
own round-off sensitivity, measured by two twin runs perturbed by 1e-12 (twins differ by
≤ 4e-11). A round-off-only change larger than ~1e-10 is investigated as a defect, not met with
wider tolerances.
Reason: the model's own sensitivity sets the only meaningful tolerance.
Source: plan §8 3; numerics §6. (Conflict: CLAUDE.md "Decisions" still says "Regression
tolerance is `rtol = 1e-6`".)

**67. Round-off-only reference re-recordings are allowed**
2026-10-27, 2026-10-30 · Phase 3, 7 · maintainer · in force · Departure from Fortran: no
A change that only alters round-off (compilation, operation order, vectorization) is its own
commit: it must pass the noise twin, the reference and twins are re-recorded, and the commit says
so. Done for: Phase 6 steps 2a and 3a; Phase 7 C10, C14, C16, C17, C19, C20, C21, C28 (and C33
re-recorded the reference in the new names with identical values). Science changes also
re-record, explicitly (48, 50).
Reason: compiled code cannot reproduce the last bits after legitimate restructuring.
Source: D7; numerics §6 (workflow); the C entries listed.

**68. Bit-for-bit tests and the reference run on the CPU**
2026-10-30 · Phase 7.1 · implementation · in force · Departure from Fortran: no
Tests and reference recordings force the CPU; on the GPU two fresh compiles of the same program
can differ by ~1e-11, so GPU results are checked with the noise twin.
Reason: CPU compiles are reproducible; the bit-for-bit gate stays meaningful.
Source: C4; numerics §6.

**69. Testing tiers**
2026-10-28, revised 2026-10-30 · Phase 5a, 7 · maintainer · in force (Phase 7 minimum ended with Phase 7) · Departure from Fortran: no
After each edit: unit and fast golden tests; before each commit: bit-for-bit + noise twin and the
changed feature's end-to-end test; at the end of a phase: all regression, slow and gradient
tests and the Fortran comparison. Phase 7 used a smaller per-commit set (lint, bit for bit +
noise twin, moved routines' golden tests).
Reason: end-to-end runs cost ~40-60 s each; the bit-for-bit test checks every field at every
step.
Source: numerics §6.1; C0.

**70. Gradient testing**
2026-10-30 · Phase 7 · maintainer · in force, revised by 105 (LLVM optimization on since JAX 0.10.2) · Departure from Fortran: no
CPU gradient tests run with LLVM optimization off (`tests/gradient_tier.py`; the optimized CPU
gradient segfaults, issue 16), after each move of a hand-written gradient and at package ends;
a GPU gradient job (`jobs/grad_gpu.pbs`) at the end of a phase.
Reason: gradients can change without forward values changing only where gradients are
hand-written.
Source: D12; C0; C3; plan §0 35.

**71. Fortran reference data are fixed**
2026-10-27 · Phase 0 · maintainer · in force · Departure from Fortran: no
The Fortran golden JSON files (rtol 1e-9) are never edited to make a test pass; the end-to-end
Fortran comparison (May 2007) must stay within 2.5 % per column with r ≥ 0.9999 (run with
`acclimation_temperature: run_mean`).
Reason: they are the link to CLM-ml v2.
Source: CLAUDE.md "Rules for changes"; Phase 4b.

**105. JAX 0.10.2**
2026-11-02 · after Phase 8 · maintainer · in force · Departure from Fortran: no
The model is developed and tested with JAX 0.10.2 (the environment rebuilt on 2026-11-01).
The regression reference and its noise twins are re-recorded with it (CPU, Derecho). Rechecked
under 0.10.2 with cold compilation caches: CPU gradients run with LLVM optimization on (9 of 9
gradient tests; O25 closed), so the gradient tier no longer turns it off; the mixed C3/C4
grid-box chunk compiles without `--xla_cpu_parallel_codegen_split_count=1` (5 of 5; O26 closed),
but the flag stays on import as a cheap precaution. The scatter rule of decision 64 is kept
(not rechecked).
Reason: the maintainer's choice (2026-11-02) over pinning 0.9.2; the bit-for-bit test needs a
reference from the JAX version in use.
Source: O72; maintainer, 2026-11-02.

**228. CI pins JAX 0.10.2; bit for bit is a Derecho test**
2026-12-17 · Phase 17 (O113) · maintainer · in force · Departure from Fortran: no
The required CI jobs install JAX 0.10.2 (the version of decision 105); the newest JAX runs
only in the weekly job, for information. On GitHub's machines the tests compare within the
noise twin and the golden tolerances; the bit-for-bit comparison with the committed reference
runs on Derecho, where the reference is recorded.
Reason: `jax>=0.10.2` gave Python 3.12 jobs JAX 0.12.1 (0.10.2 is the last JAX for Python
3.11), and GitHub's processors differ from Derecho's in the last bits: CI failed on every run
from 2026-12-04, at random, whatever the change.
Source: maintainer, 2026-12-17; O113.

**229. The soil-water golden test compares water against at least 1e-4 kg m⁻²**
2026-12-17 · Phase 17 (O113) · maintainer · in force · Departure from Fortran: no
`tests/fortran_validation/test_golden_soil_water.py` measures a level's water difference from
CLM's Fortran relative to the column's largest water, but never relative to less than
`LIQ_FLOOR` = 1e-4 kg m⁻²: a water difference below 1e-13 kg m⁻² (1e-16 mm) always passes.
Every other comparison keeps its tolerance.
Reason: in an idealized column with no water (lane 158 of the sweep) CLM's answer is round-off,
3e-30 kg m⁻² and less; ours equals it on Derecho, and on GitHub's processors differs by 6e-34
kg m⁻², which relative to 3e-30 counted as 1.9e-4 and failed the test (probe
`/glade/derecho/scratch/linnia/phase17/probes/lane158_values.py`). The frozen-soil sequence
test already has an absolute floor of 1e-13.
Source: maintainer, 2026-12-17; O113.

## H. Outputs, restarts and runs

**72. Configurable output streams, accumulated inside the compiled chunk**
2026-10-27 · plan v4, Phase 4 · maintainer · in force · Departure from Fortran: no
Output streams with their own variables, frequency, statistic (mean, instantaneous, min, max),
level (patch, gridcell) and file split, accumulated inside the compiled scan (nested scan over
records and steps, `jax.checkpoint` on the step), so memory scales with output records, not
steps.
Reason: memory independent of run length (36); output independent of forcing and model step.
Source: plan §0 16; §6.9.

**73. Restarts as netCDF**
2026-10-30, done 2026-11-01 · Phase 6 review, 7.5 · maintainer · in force · Departure from Fortran: no
One netCDF file per run (format 6): the state with units, `alive` per patch, the output records
in progress, layout and calendar; written beside the old one and renamed, the previous kept as
`.prev`; resume checks time, layout, calendar and stream identity; restarts hold only the state,
the record in progress and bookkeeping.
Reason: readable with standard tools, no pickled Python objects; restart size must not grow with
run length (review R6).
Source: D2; C32; R6; R3 (its `chunk_anchor` became unnecessary with chunks from step 0, C28).

**74. Legacy `.out` files only for the Fortran comparison**
2026-10-27, revised 2026-11-01 · plan, 7.4f · maintainer · in force · Departure from Fortran: no
The Fortran-format `.out` files are kept only while the Fortran comparison needs them; the run
writes them itself (`output.legacy_ascii`).
Reason: netCDF is the output format; the comparison test still reads `.out`.
Source: plan §8 6; C30.

**75. Output variables computed from the step's fields; internal names stay CLM-ml's**
2026-11-01 · Phase 7.6 · implementation · in force (supersedes the 7.1 plan to rename diagnostics, C6; the legacy view C2/C7) · Departure from Fortran: no
Output variables have readable names and are computed from a step's fields
(`diagnostics.<CLM-ml name>`, `state.<name>`, `layers.<name>`; 0-based), which validation
streams can also name; diagnostics keep their CLM-ml names.
Reason: internal names stay traceable to the Fortran; users see readable output names.
Source: C33.

**76. Diagnostics only as outputs and checks need**
2026-10-30 · Phase 7 · maintainer · in force · Departure from Fortran: no (values unchanged; fewer computed)
The step returns only diagnostics that outputs and checks read; every removed field is listed
(name, meaning, routine) in `phase7_removed_diagnostics.md` so it can be added back.
Reason: smaller compiled programs and memory.
Source: D6; C6; C8 (diffuse transmittance kept for the issue-14 test); plan §0 35.

**77. The first step is an ordinary step**
2026-10-31 · Phase 7.4 · implementation · in force · Departure from Fortran: no (round-off only)
The setup gives the state before the first step (acclimation count 0), and the first step runs
as step 0 of the first chunk: no separate first-step program. `Model` runs the first step at
setup, so its chunks start at step 1.
Reason: one compiled program per run, no special case.
Source: C25; C27; C28; C31.

**78. Health check by layer masks**
2026-10-31 · Phase 7.4 · implementation · in force · Departure from Fortran: no
The state health check (after each chunk) covers the layers in use, every soil level and scalar,
skipping temperatures of exactly 0 in leafless layers.
Reason: replaces a comparison with a template state that no longer exists.
Source: C28.

**108. A grid run's gridcell output on the latitude-longitude grid**
2026-11-05 · after Phase 8 · maintainer · in force; basis revised by 211 (per m² of soil and crop land when built) · Departure from Fortran: no
For a grid run, the gridcell level (the `*_gridcell.nc` files) is written on the surface
data's latitude-longitude grid, variables `(time, ..., lat, lon)`, instead of a flat
`gridcell` dimension: the whole grid for `region: global`, the grid's rows and columns inside
the box for a region (longitudes in the box's convention, increasing eastward), NaN where no
gridcell was run, and `run_mask` (1 where one was). Patch files stay per patch, and tower runs
keep the `gridcell` dimension. No separate level and no remapping command (runs are repeated).
The file also holds `area` (km2) and `landfrac`, from the CLM history file of `grid.land_mask`
(as in CLM's own history files), and `vegetated_fraction`: the fraction of the land covered by
PFTs 1-16 in the surface data, which the patches represent. Gridcell values are per m2 of
vegetated land (decision 28), not per m2 of land as in CLM: a total is
`value * area * landfrac * vegetated_fraction`, and `value * vegetated_fraction` is CLM's
per-m2-of-land basis for fluxes that bare ground does not have (e.g. GPP, transpiration).
Reason: maps are how gridded results are read and compared with CLM history files; totals and
the comparison with CLM need the vegetated fraction, which differs from CLM's land basis.
Source: maintainer, 2026-11-05.

**112. Derecho batch job with a new case; the global example only sets the case up**
2026-11-05 · after Phase 8 · maintainer · in force (revises 110) · Departure from Fortran: no
`new_experiment` (`clm-ml new`) takes the machine, the device (gpu or cpu), the number of
devices (written to `run.execution.devices`), the account and the walltime. On machine
`derecho` the account is required and the folder also gets `submit.pbs` (`clm_ml.batch`):
a PBS job on the `main` queue (1-4 GPUs of one node, or a CPU node) running `clm-ml run` on
the folder with the Python environment that created it, log in `run.log`. Other machines get
no job script. `examples/run_global.py` only sets the case up (no `RUN_NOW`): the user submits
it from the command line (`qsub CASE_DIR/submit.pbs`, or `clm-ml run CASE_DIR`).
Reason: a global run needs a GPU batch job; writing it with the case, as CESM's case setup
does, saves writing one by hand and keeps setup and running separate.
Source: maintainer, 2026-11-05.

## I. Code architecture

**79. 0-based indexing everywhere**
2026-10-30 · Phase 7 · maintainer · in force · Departure from Fortran: no (layout only)
Layers from the ground, `level` = ground + layer tops, leaf 0 sunlit / 1 shaded, band 0 visible /
1 near-infrared, soil levels from the top, Runge-Kutta stages from 0; unused slots hold `spval`
(outputs show NaN). Only the `.out` writer builds the legacy 1-based layout.
Reason: Python convention; removes a mixed 0/1-based code base.
Source: D1; plan §0 35.

**80. Physics organized by process, variants by name**
2026-10-28 (decided), 2026-10-30/31 (done) · Phase 5 plan, 7.2 · maintainer · completed · Departure from Fortran: no
Phase 5 made the existing modules mask-aware in place; Phase 7 moved the physics to
`clm_ml/processes/` (one module per process, pure functions on 0-based arrays, `Fortran
reference:` in each docstring), with variants in name registries chosen by model.yaml and
declared reads/writes (a lighter form of jax-gcm's composable terms); the soil routines moved
too (§8 5).
Reason: files by physical process, not by the Fortran module they came from.
Source: plan §0 18; §0 21; §6.6; §8 5; C9-C20.

**81. One pure step function**
2026-10-31 · Phase 7.2 · implementation · in force · Departure from Fortran: no
`clm_ml.step.step(state, inputs, constants, params, tables; options, c3) -> StepState` computes
one patch's step in the order of `clm_drv`.
Reason: everything the step depends on is an argument; `vmap`, `grad` and sharding apply
directly.
Source: C19; C21.

**82. The prognostic state**
2026-10-30 · Phase 7.1 · implementation · in force · Departure from Fortran: no
`State` = canopy (air temperature, vapor pressure, leaf temperature, leaf water potential,
intercepted water, ground temperature, acclimation mean and count, ...) and soil (temperature)
per patch, 0-based, no patch axis; batched runs add one leading patch axis.
Reason: the plan's layout (§6.7 keeps soil separate for option B).
Source: C5.

**83. Setup as pure functions**
2026-10-31 · Phase 7.4 · implementation · in force · Departure from Fortran: no (bit for bit with the legacy setup)
`clm_ml/setup/` computes every patch's constants and initial state from the `Domain`, `Params`
and `ModelConfig` objects (tower and grid runs alike).
Reason: no module globals; one setup path for towers and grids.
Source: C27; C29.

**84. Chunk inputs split by owner**
2026-10-31 · Phase 7.3 · implementation · in force · Departure from Fortran: no
`MetInputs` per gridcell (calendar days, meteorology, previous/next records), `LandInputs` per
patch (LAI, SAI, soil water, adjustment factor = 1 when absent), joined per patch inside the
chunk.
Reason: meteorology is sent once per gridcell, not once per patch.
Source: C24.

**85. Only `clm_ml` in `src/`**
2026-10-30 to 11-01 · Phase 7 · implementation (plan) · completed · Departure from Fortran: no
The Fortran-mirroring packages, the legacy driver and dead code were deleted; package data in
`clm_ml/data` (towers, params, psihat); CHATS7 forcing and namelists in `data/` (not
`examples/data/` as the plan said).
Reason: one package organized by process and role.
Source: C1; C30; C33; plan Phase 7b.

**86. No new unrolled Python loops in compiled code**
2026-10-30 · Phase 7 · maintainer · in force · Departure from Fortran: no
Loops over layers or levels are array operations or `lax.scan`, not Python loops unrolled into
the program.
Reason: program size and compile time (the GPU program went from 2.32 GB to 4 MB).
Source: D5; plan §0 35.

**100. One lock for netCDF reads and writes**
2026-11-01 · Phase 8a · implementation (maintainer approved) · in force · Departure from Fortran: no
Every netCDF file is opened through `clm_ml.io.netcdf.dataset` (and the output writers write
under its lock), so the forcing reader thread and the output writers never use HDF5 at the
same time (the HDF5 under netCDF4 here is built without thread safety). The device still runs
the chunk while the next chunk is read. Results unchanged.
Reason: a possible crash when output records complete while the next chunk is read.
Source: open_items O31.

**101. Padding slots on their copied patch's gridcell, and not checked**
2026-11-01 · Phase 8a · implementation (maintainer approved) · in force · Departure from Fortran: no
In multi-device layouts an empty slot copies a patch of the same pathway; it is now placed on
that patch's own gridcell when the gridcell is in the block (it sees its own forcing), and
padding slots are left out of the conservation and health checks (they have weight 0 and are
outside every output and gradient). A padding slot can no longer stop a run. Results
unchanged.
Reason: padding combined one gridcell's weather with another patch's data and was checked as
if real.
Source: open_items O29; Phase 6 review R5.

**106. The compilation cache on scratch by default**
2026-11-02 · after Phase 8 · maintainer · in force · Departure from Fortran: no
Without `JAX_COMPILATION_CACHE_DIR`, compiled programs are cached in `$SCRATCH/jax_compile_cache`
when the system defines `$SCRATCH` (NCAR's machines), and in `~/.cache/jax_compile_cache`
otherwise (`clm_ml.driver._default_cache_dir`).
Reason: the cache grows to gigabytes (2.1 GB in the home directory by 2026-11-02) and filled
the home quota; caches belong on scratch.
Source: maintainer, 2026-11-02.

**111. "Compset", not "preset"**
2026-11-05 · after Phase 8 · maintainer · in force · Departure from Fortran: no
What `clm-ml new DIR --from NAME` starts a folder from is called a compset (component set,
as in CLM/CESM): the package folder `clm_ml/compsets/` (experiments, params, towers),
`compset_names()`, `clm-ml new --from COMPSET`, and every message and document. The old word
is not accepted. Unlike a CESM compset, ours also fixes the grid (or tower) and input files.
Reason: CLM users' terminology.
Source: maintainer, 2026-11-05.

## J. Performance

**87. GPU optimization after the modernization; no science-adjacent speed-ups**
2026-10-28/30 · Phase 6, 6b · maintainer · in force · Departure from Fortran: no
"Modernize first, optimize the GPU later": the GPU work (kernels per step, scaling over GPUs,
the C3/C4 groups) is a separate effort after Phase 8; only arithmetic-preserving changes are
allowed for speed (no fewer solver iterations, fewer sub-steps or another integrator).
Reason: the science must not change for performance; structure first makes optimization easier.
Source: plan Phase 6 step 1c; Phase 6b step 7; "After Phase 8: GPU performance".

**113. GPU optimization targets global forward runs; round-off changes allowed**
2026-11-13 · GPU optimization (O55) · maintainer · in force · Departure from Fortran: no
The GPU effort (`gpu_optimization_plan.md`) optimizes global 1° forward runs on one A100.
Target: a 2× speed-up, 1.0 s per 30-min step (2.0 s on 2026-11-05; to be confirmed after the
plan's measuring step). Custom CUDA kernels are ruled out for now (the science would be
written twice; the package would no longer be pure Python). Timing jobs run on the `develop` queue. Gradients use the same code: they must keep working, and their time and
memory are reported at each step. Changes that alter only round-off (order of additions,
library solvers, fusion) are part of the effort under the regression policy (noise twin,
reference regenerated). This refines 87: "arithmetic-preserving" there means no
science-adjacent changes (no fewer solver iterations, sub-steps or another integrator), which
still holds. The compile-time and code-size budget for unrolling (plan §7): settled for the layer
and turbulence loops by decision 117; padded steps: decision 116.
Reason: global runs are the main use; calibration needs gradients.
Source: maintainer, 2026-11-13.

**114. The psihat table search is a setting chosen by device**
2026-11-13 · GPU optimization step 1 (O55) · maintainer · in force · Departure from Fortran: no
`numerics.table_search` (hidden; `auto`, `loop`, `unrolled`, `compare_all`): how
`turbulence.py::lookup_psihat` finds its place in the psihat tables. `auto` (the default) is
`unrolled` on a GPU (the binary search written out, no loop) and `loop` on the CPU
(`jnp.searchsorted`'s default, a compiled loop). Every method returns the same table indices
(unit test). Reason: on a GPU each loop iteration is a separate command, and these searches
were 89 % of a step's loop iterations and 94 % of its GPU commands: the 1 degree globe ran at
1.98 s per step with the loop and 1.06 s without (`gpu_progress.md`). On the CPU the loop is
faster (the unrolled search is 24 % slower), and keeping it there keeps the regression
reference bit for bit. With `unrolled` the CPU regression case differs from the reference at
round-off level (largest relative difference 2.8e-11; one field, `stflx_air_canopy`, at 1.2
times the noise-twin allowance), because the compiler arranges the surrounding arithmetic
differently.
Source: maintainer, 2026-11-13; `gpu_progress.md` step 0.

**115. The momentum and scalar psihat tables are on one pair of grids**
2026-11-13 · GPU optimization step 1 (O55) · maintainer · in force · Departure from Fortran: no
`RSLTables` holds the two grids once (`zdt`, `dtl`) with the two psihat arrays
(`psi_momentum`, `psi_scalar`); `read_rsl_tables` refuses a file whose momentum and scalar
grids differ. `turbulence.py::psi_rsl` finds the places of its two heights and of (h - d)/L
on the grids once and uses them for its four lookups: 3 searches per call instead of 8
(Fortran's `LookupPsihat` searches in each lookup; the places and the interpolated values are
the same: bit for bit on the CPU). A user-supplied table must therefore have one pair of
grids, as CLM-ml v2's `psihat.nc` has.
Reason: fewer GPU commands and less work (`gpu_progress.md`); no change of results.
Source: maintainer, 2026-11-13.

**116. Padded steps are not computed**
2026-11-13 · GPU optimization step 1 (O55) · maintainer · in force · Departure from Fortran: n/a
The padded steps of a short last chunk (decision 33: one program per run) are skipped with
`lax.cond` on the step's `active` flag (`driver.py`), where `jnp.where` computed the whole
step and discarded it. Still one program per run. A chunk that is half padding takes half
the time (GPU, 1 degree globe: 25.4 s instead of 50.6 s for 48 steps with 24 real); a full
chunk costs the same (1.061 against 1.057 s per step). The compiler arranges the step
inside the branch differently, so results change in the last bits (CPU regression case: 73 of
96 fields, largest relative difference 2.9e-11; noise twin passes): **the regression reference
and its twins were regenerated** (`record_run.py --update-reference`). A run in padded chunks
still equals the same run in one chunk bit for bit (`test_restart.py`). `Model` gradients do
not use the flag.
Reason: padding cost 25 % of a 31-day global run with 10-day chunks.
Source: maintainer, 2026-11-13 (the reference regeneration approved the same day).

**117. The layer and turbulence loops are written out on GPUs**
2026-11-13 · GPU optimization step 2 (O55) · maintainer · in force · Departure from Fortran: no
`numerics.solver_loops` (hidden; `auto`, `loop`, `unrolled`): how the fixed-length loops
inside the canopy sub-step are compiled. `unrolled` writes the iterations out one after
another in the compiled program (`unroll=` of `lax.scan` and `lax.fori_loop`; the Python
source keeps one loop): the same operations in the same order, without a loop counter, an
end test and copies of the carried values per iteration. It covers the loops over layers
(shortwave sweeps and the beam transmittance in `solar_radiation.py`, the longwave solve
`math.py::tridiag`, the flux-profile solve `math.py::tridiag_2eq`), the Obukhov iteration
(`turbulence.py::obukhov_length`, 25 secant steps) and the roughness-length bisection
(`turbulence.py::roughness_length`, 20 halvings). `auto` (the default) is `unrolled` on a GPU
and `loop` on the CPU. Always loops: the stomatal solvers (`photosynthesis.py`: unrolled, the
GPU program was still compiling after 34 minutes, and the bisection body is already one
kernel), the sub-steps and Runge-Kutta stages, the steps of a chunk, and the soil temperature
solve (once per step).
Reason: in the prototype the 1 degree globe ran at 0.695 s per step instead of 1.06 s
(2.85x the 1.98 s before the GPU work; layer loops alone 0.727 s), and a 21-patch box at 67 ms
instead of 189 (`gpu_progress.md`, step 2). On the CPU the loops are faster (the unrolled
small box ran 4 times slower) and keeping them keeps the regression reference bit for bit.
Cost: the forward GPU program compiles in ~115 s instead of ~38 s (once; then cached), which
the maintainer accepted (the compile budget of plan section 7 item 6 for this case).
Results: round-off only. GPU, globe, after 2 steps: 3.7e-16 from the baseline of the same
compile variant. CPU with `unrolled` forced: the regression case passes the noise-twin
criterion (largest difference 0.76 times the allowance, largest relative difference 5e-11;
32 of 96 fields bit for bit).
Measured with the change (`c7f4a20`): 0.696 s per step, 104 300 patch-steps/s, the 10-day
chunk in 334 s (508 s before), compile ~110 s; after one day the GPU results are 5e-16 from
the code before. Another fresh compile differed after two steps by up to 4.4e-8 in 199 of
72 575 patches (the compile variants of O27).
Gradients (corrected 2026-11-14, decision 118): with the loops written out a GPU gradient
is faster, 219 instead of 659 ms per step for one patch and 787 instead of 1294 for 4 096;
its program compiles in 6-8 min instead of ~80 s (once; then cached). The slowdown of
1.3-1.5x first written here came from timing the second gradient call. `auto` therefore
also serves gradient programs.
Source: maintainer, 2026-11-13; `gpu_progress.md` step 2a; `gradient_progress.md`.

**118. Gradient timings are of the steady state, from the third call**
2026-11-14 · gradients (O76) · implementation · in force · Departure from Fortran: n/a
`timing/time_model.py` and `timing/time_vmap.py` call the forward chunk and the gradient
four times and report the fastest of the third and fourth call as the steady cost (the
second call is kept as `*_second_s`).
Reason: the second call of an un-jitted `jax.grad` of `Model.run_chunk` is not steady: 1.7 s
against 0.39 s on the CPU (8 steps), 8.2 against 5.3 s and 11.5 against 1.75 s on an A100
(loops, loops written out); what it does was not tracked down, and a jitted gradient has no
such call. The scripts reported the second call, so every gradient time recorded before
2026-11-14 (the results files, the phase logs, `gpu_progress.md` steps 1 and 2a) is too
high, by a factor that differs between programs: comparisons of gradient times across code
versions made before that date are not reliable (the forward times are unaffected).
Source: `gradient_progress.md` round 1.

## K. Scope deferred

**88. Work deferred to after Phase 8**
2026-10-30/31 · Phase 6b, 7 · maintainer · open · Departure from Fortran: n/a
After Phase 8: issue 10 (round-off amplification in real 1° patches), issue 13 (bare-ground
patches, new code), GPU performance (87), the unsupported variants (17), option B shared soil
columns (23).
Reason: the modernization first; each is its own science or performance effort.
Source: plan "After Phase 8" sections.
