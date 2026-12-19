# Open items: tasks, decisions and issues

One list of everything still open after Phase 7, gathered from the design documents
(`global_input.md`, `phase6_progress.md`, `phase7_scope.md`, `phase7_progress.md`,
`phase7_decisions.md`, `modernization_plan.md`, `numerics_and_regression.md`, `timing.md`),
CLAUDE.md, the code, and the Phase 8 survey. Each item keeps its original IDs under
"Source" so its history can be traced. Items appearing in several places are merged.

**Status (2026-12-19): Phase 17 closed without a release** (branch `phase17/release`; plan
[`release_plan.md`](release_plan.md); decisions 225-252): a check of the software's accuracy
(no evaluation against observations); the version stays 0.1.0 (decision 248, O52). Closed:
O4, O50, O91, O115. Left open: O113 (a CI run of the branch to confirm), O114 (partly done:
the snow's derivatives; soil and bare ground in O117), O116 (the table of every function and
its test), O117, O119, O120, O90, O54, O103, O104.

**Status (2026-12-04): the soil work is on `main`** (Phases 10-13, predicted soil water,
drought response, frozen soil and the rest of the soil: decisions 131-180; pull requests
#8-#14). Next: the snowpack and bare ground (O10, O54), then an evaluation beside CLM. The snowpack's
plan is `snow_plan.md`, its choices settled on 2026-12-04 (decisions 182-192). Bare ground
(Phase 15, the bare-soil patch): `bare_ground_plan.md`, closed 2026-12-08 (decisions
208-222; open: O54, O112).

**Status (2026-11-24): Phase 9 closed** (a clean-up and a small documentation site:
decisions 128, 129); the scope document was deleted at its close (git history).

**Targets:** **8a** = housekeeping before the documentation; **9** = documentation and
release (was 8b; decision 103); **after 8** = after Phase 8 (already planned that way); **known** = a known model
limitation, not to be changed without discussion. **Decides:** **M** = maintainer (science
or project choice); **I** = implementation (can be done without a science decision, reviewed
as usual).

**How to use:** IDs are stable (never renumber). A new item gets the next free ID, in its
group and in the summary table. When an item is settled, move it to "Recently closed" with
the commit and, if a decision was made, its number in [`decisions.md`](decisions.md).
The model as it is now: [`model_overview.md`](model_overview.md).

**Sources:** the development logs named under "Source" (`global_input.md`,
`phase6_progress.md`, `phase7_*.md`, `gpu_progress.md`, `gradient_progress.md`, the plan) were
deleted in Phase 9.0 (decision 128); read them with `git show 4f33cd7:docs/design/<file>`.

## Summary

| ID | Title | Kind | Target | Decides |
|---|---|---|---|---|
| **1. Science issues needing the maintainer's decision** |||||
| O1 | ~~Soil texture class looked up one class too far~~ (closed: decision 92) | science issue (bug) | closed | M |
| O2 | ~~Missing `organic_matter` gives a negative organic fraction~~ (closed: decision 93, organic matter required) | science issue (bug) | closed | M |
| O3 | ~~Soil ice read one level too deep in `SoilResistance`~~ (closed: decision 95) | science issue (bug, latent) | closed | M |
| O4 | ~~Fortran's checks of the implicit flux-profile solution not run~~ (closed 2026-12-18, decision 237) | science issue | closed | M |
| O5 | ~~Solver stopping rules differ from Fortran (Obukhov, gs, ci)~~ (closed 2026-12-17: decision 233, kept and tested within the Fortran's tolerance) | science issue (fidelity) | closed | M |
| O6 | Latent heat outputs of transpiration and canopy evaporation use the last sub-step's latent heat (deferred, maintainer 2026-11-01) | science issue | after 8 | M |
| O7 | LAI and SAI gradients have a kink at the minimum plant area | science issue | after 8 | M |
| O8 | Minimum plant area protects radiation only for clumping above ~0.55 | science issue | after 8 | M |
| O9 | Frozen soil: all prescribed soil water is liquid (with predicted soil water it freezes and thaws as an option: `soil.freeze_thaw`, Phase 12, decisions 152-167) | science issue | prescribed runs, and the default: open | M |
| O10 | ~~No snowpack on the ground~~ (closed 2026-12-05: CLM's snowpack, the default with predicted soil water that freezes, Phase 14, decisions 182-204) | science issue | closed | M |
| O11 | Root biomass 500 g m⁻² everywhere; canopy bottom height unused (grid runs) | science issue | after 8 | M |
| O12 | Initial state from monthly means, not a spun-up restart (grid runs; a CLM restart start decided for Phase 13, decision 172) | science issue | Phase 13 | M |
| O13 | Forcing height fixed at setup; CLM6 uses Meier2022 roughness (varies with LAI) | science issue | after 8 | M |
| O14 | Very short canopies (down to 5 mm) not filtered | science issue | after 8 | M |
| O15 | Wet needleleaf canopies: large latent heat with CLM6's `dleaf` | science issue | after 8 | M |
| O16 | CO₂ profile reset covers the wrong levels (no effect today) | science issue (latent) | after 8 | M |
| O87 | ~~Tower runs use a fixed CO₂ of 383 ppm~~ (closed 2026-11-24: `forcing.co2`, decision 137) | science issue | closed | M |
| O88 | One soil texture per column; CLM's soil varies with depth (towers: decision 137; grids: decisions 171, 173) | science issue | closed | M |
| O89 | ~~Canopy interception counts unused layer slots: too little intercepted water per layer, wrong throughfall (found in Phase 10.6)~~ (closed 2026-11-25: decision 146) | science issue (bug) | closed | M |
| O99 | Snow on the canopy: CLM-ml's one interception store for rain and snow; CLM keeps canopy snow apart and unloads it by wind and warmth (decision 188) | science issue | after Phase 14 | M |
| O100 | Aerosols in snow: no black carbon or dust deposition, clean-snow albedo (decision 186) | science issue | after Phase 14 | M |
| O101 | ~~US-UMB's forcing misses most of its snow~~ (closed 2026-12-05: CRUJRA's meteorology, decision 198) | science issue | closed | M |
| O102 | CLM's ground exchange under a leafless canopy is far stronger than CLM-ML's (decision 199): at US-UMB CLM-ML's snow lasts weeks longer than CLM's; evaluate against observed snow | science issue | after Phase 14 | M |
| O103 | Grid runs started from a CLM restart start without snow: the restart's snowpack is not read | science issue | after Phase 14 | M |
| O104 | On the GPU the shortwave balance of a canopy almost all buried under bright snow can miss Fortran's limit (2.8e-5 against 1e-6 W m⁻²); the patch is excluded | bug (robustness) | after Phase 14 | M |
| O105 | ~~Frozen-soil gradient tests against wide secants fail since decision 195~~ (closed 2026-12-05: compared with the trend, decision 204) | bug (tests) | closed | M |
| O106 | ~~CPU: the checkpointed chunk gradient differs at 2.3e-8 since decision 195~~ (closed 2026-12-05: tolerance 1e-6, decision 202) | bug (tests) | closed | M |
| O107 | ~~Over melting snow the canopy's ground temperature runs up to 6 K above 0 °C, and the sunlight absorbed below the top snow layer first warms the surface: both slow the melt~~ (closed 2026-12-16: CLM's surface and sunlight share, decisions 223, 224) | science issue | closed | M |
| O108 | The snow-covered fraction's exact derivatives grow without bound as the cover nears 1 and at melt-out | gradient | after Phase 14 | M |
| O109 | The snow and ground albedo outputs at night are SNICAR's at a sun 0.01 above the horizon (CLM: 0) | output | after Phase 14 | M |
| O110 | ~~Under a canopy, frost or dew decided by the start-of-step ground temperature~~ (closed 2026-12-07: CLM's rule, decision 220) | science issue (fidelity) | closed | M |
| O111 | ~~A bare patch's step that starts a snowpack: fluxes about the soil's temperature, the heat solve's top row the new layer~~ (closed 2026-12-07: the snowfall before the fluxes, decision 219) | science issue (energy) | closed | M |
| O112 | On bare Arctic ground the snowpack holds 10-20 % less water than CLM's by late April and melts out about 5 days earlier: CLM's summer remnants and its fractional snow surface (`use_subgrid_fluxes`) | science issue | evaluation | M |
| **2. Other maintainer decisions pending** |||||
| O17 | ~~Repository organization: where the real configuration files live~~ (closed: decisions 89, 90) | maintainer decision | closed | M |
| O18 | Norman and well-mixed code in git history only (D8 said "kept") | maintainer decision | after 8 (maintainer 2026-11-01) | M |
| O19 | Options that only ever refuse (`wue_solver: brent`, `mlcan_to_clm`) | maintainer decision | after 8 (maintainer 2026-11-01) | M |
| O20 | `nitrogen_decay_kn` is a static option, not a differentiable parameter | maintainer decision | after 8 (maintainer 2026-11-01) | M |
| O21 | ~~Public API: which names `import clm_ml` offers~~ (closed: decision 96) | maintainer decision | closed | M |
| O22 | Review of Phase 7 behaviour changes and re-recorded references | maintainer decision | after 8 (maintainer 2026-11-01) | M |
| O23 | ~~Authorship, citation and canonical repository~~ (closed: decision 97) | maintainer decision | closed | M |
| O24 | Release logistics (decided: decision 98; `main` moved forward at the end of 8a, 1.0.0 tag at the end of Phase 9: decision 103) | maintainer decision | 8a (merge) / 9 (release) | M |
| **3. Bugs and robustness** |||||
| O25 | ~~XLA CPU gradient crash (issue 16)~~ (closed: decision 105, gone with JAX 0.10.2) | bug (upstream JAX) | closed | I |
| O26 | ~~XLA CPU compile crash (LLVM linker recursion)~~ (closed: decision 105, not seen with JAX 0.10.2; flag kept) | bug (upstream JAX) | closed | I |
| O27 | GPU: two fresh compiles can differ by ~1e-11 | bug (reproducibility) | after 8 (GPU work) | I |
| O28 | A patch failing a check still enters its chunk's gridcell sums | robustness | after 8 (maintainer 2026-11-01) | M |
| O29 | ~~Padding slots combine one gridcell's weather with another patch's data~~ (closed: decision 101) | robustness | closed | I |
| O30 | Smaller Phase 6 review items (R11): per-variable exclusion in gridcell sums, R7 check (first forcing year: closed, decision 102) | robustness | after 8 (maintainer 2026-11-01) | I |
| O31 | ~~netCDF read on a background thread while writing on the main thread~~ (closed: decision 100) | robustness | closed | I |
| O32 | `Model.chunks()` start at step 1 while runs chunk from step 0 | robustness (API) | after 8 (maintainer 2026-11-01) | M |
| O33 | ~~The `euler` tableau has `b = [0]` (trap for future code)~~ (closed: decision 94) | robustness | closed | I |
| O71 | ~~Forward-mode gradients (`jax.jvp`, `jax.jacfwd`) fail: `tridiag_2eq` has a reverse-only custom rule~~ (closed: decision 104) | bug (gradients) | closed | I (approach agreed with M) |
| O72 | ~~Environment now has JAX 0.10.2; the regression reference and the JAX workarounds are from 0.9.2~~ (closed: decision 105, keep 0.10.2) | testing / environment | closed | M |
| O73 | ~~The environment has no CUDA plugin: GPU jobs cannot see the GPUs~~ (closed: plugin 0.10.2 installed, `environment.yml`) | environment | closed | M |
| O75 | `jax.grad` of `tridiag_2eq` with respect to only some of its coefficients fails inside JAX (was a second O74 until 2026-11-14) | bug (gradients, latent) | after 8 | I |
| O76 | Gradients: speed, then quality and accuracy (branch `gpu_grad`) | performance / robustness (gradients) | after 8 | M |
| O80 | A detector of unreliable gradients (idea, not built) | robustness (gradients) | after 8 (idea) | M |
| O81 | The consistent forward forms of the water stress and the Obukhov length as settings (prototypes, not built) | science / gradients | after 8 (idea) | M |
| O86 | ~~A run with monthly output files stops with "need at least one array to stack" when a restart is written at a month's end~~ (closed 2026-11-17: `StreamFileWriter.add` writes a finished period only if it holds records; branch `bug_fix`) | bug (output) | closed | M |
| O78 | XLA aborts while writing the compilation cache when a second gradient test file compiles in one process | robustness (upstream JAX?) | after 8 | I |
| O79 | ~~NaN parameter gradients where leaf water potential is positive (dew): `(psi_l/psi50)^shape_gs`~~ (closed: decision 121) | science issue (differentiability) | closed | M |
| O77 | ~~Two-stream `avmu` wrong for PFTs with a negative leaf angle index (grasses, crops)~~ (closed: decision 120) | science issue (bug) | closed | M |
| O90 | A run continued from the end-of-run restart of a shorter run differs from the uninterrupted run: the last step of a run repeats its own forcing as the next one (found in Phase 10.6) | known issue (documented) | after 1.0.0 (decision 236 withdrawn) | M |
| O91 | ~~The comparison with Fortran over May 2007 fails in one column (top layer's leaf water potential)~~ (closed 2026-12-19: 0.999908, decision 251) | known limitation | closed | M |
| O92 | ~~A run stops at the first 31 December: the step that ends at midnight of 1 January takes its middle from the calendar days 365.96 and 1.0 (found in Phase 10.8)~~ (closed 2026-11-25: decision 149) | bug | closed | M |
| O93 | ~~US-MMS 2012: CLM-ML's transpiration hardly falls in the drought with CLM-ml's roots; with CLM's roots (decision 151) the latent heat follows CLM, GPP still falls less~~ (closed 2026-12-04: decision 180, the GPP difference is expected) | science question | closed | M |
| O94 | ~~CLM's phase change overshoots when a level freezes to its supercooled water: results sensitive to round-off while a fine soil freezes, exact derivatives unbounded (found in Phase 12.5)~~ (closed 2026-12-04: decision 180, CLM's scheme and the stabilized derivative kept) | science question | closed | M |
| O95 | With predicted soil water a padded run equals the unpadded one to round-off (1e-13 at the first step), not bit for bit as with prescribed soil water (found in Phase 12; also without freezing; diagnosed in Phase 13: XLA's compilation for the batch size, not the model's sums) | robustness | the maintainer: accept or pursue | I |
| O96 | ~~CLM's excess ice melt counts the melt twice when a level's own ice runs out: the level melts more ice than the heat allows and ends below freezing (energy conserved)~~ (closed 2026-12-04: decision 180, kept as CLM) | science question | closed | M |
| O97 | Which CLM restart starts the globe: CTSM's `initdata` 2000-01-01 file lacks 452 coastal gridcells of the grid's land mask; the matching restarts of the CLM run the grid uses are on scratch (decision 177; left on scratch for now, decision 180) | maintainer decision | deferred | M |
| O98 | Gradient windows with the defaults or excess ice disagree with finite differences: with CLM's roots on the freezing night O94; with excess ice the forward model is kinked by the overflow of a level perched brim-full on the ice (a smoothed derivative, decision 179); some porosity derivatives still off (documented, to come back to: decision 180) | robustness, mostly addressed | deferred | M |
| O113 | CI fails on every run since 2026-12-04, `main` included: JAX not pinned (Python 3.12 jobs get 0.12.1), GitHub's processors differ from Derecho's in the last bits, the coverage job cannot pass (`--no-cov` in `pytest.ini` with warnings as errors) | bug (testing) | Phase 17 (decision 228) | I |
| O114 | The derivatives of soil water, frozen soil, snow and bare ground are tested in narrow windows: 10-step windows at CHATS7 (and a cold CHATS7); multi-day reverse mode checked against finite differences for soil water only; snow and bare tests with the exact rules, not the defaults | robustness (gradients) | Phase 17 | M |
| O116 | CLM-ml v2's canopy routines (photosynthesis, stomatal optimization, plant hydraulics, radiation, flux-profile solution, Obukhov length, conductances, interception, soil temperature) have no routine-level golden test: compared with the Fortran only end to end; the generator of the CLM-ml v2 golden JSON is not in the repository | robustness (testing) | Phase 17 (decision 230) | M |
| O117 | The usefulness of the soil-water, frozen-soil and bare-ground derivatives for calibration is not studied (only correctness over 10 steps to 3 days, at CHATS7); soil temperature is not among the targets; the soil's hydraulic and thermal properties are not calibratable parameters | robustness (gradients) | next phase (decision 243) | M |
| O119 | No twin calibration with gradients for soil water, frozen soil, snow or bare ground (only the canopy's at CHATS, branch `chats_demos`); to be done for every process and parameter at once | robustness (gradients) | a later phase (decision 247) | M |
| O120 | The GPU gradient tier (`jobs/grad_gpu.pbs`) no longer fits the develop queue's 6 h: in Phase 17 it was stopped in its last file and the PFT parameter gradient of `test_model_patches.py` ran on neither device (decision 252) | testing | next phase | I |
| **4. Housekeeping and repository organization (8a)** |||||
| O34 | ~~`.gitignore` names absent directories (`docs/` rule removed)~~ (closed: pruned) | housekeeping | closed | I |
| O35 | ~~Empty `.gitmodules`; CONTRIBUTING describes a submodule~~ (closed: .gitmodules deleted) | housekeeping | closed | I |
| O36 | ~~`.github/copilot-instructions.md` describes deleted packages~~ (closed: deleted, decision 99) | housekeeping | closed | M (delete or rewrite) |
| O37 | ~~README out of date~~ (closed: badges, features, citation, contributing; decision 97) | housekeeping | closed | M (with O23) |
| O38 | ~~CONTRIBUTING out of date~~ (closed: rewritten) | housekeeping | closed | I |
| O39 | ~~`data/namelists/README.md` describes the retired `clm-ml-offline`~~ (closed: rewritten) | housekeeping | closed | I |
| O40 | ~~Namelists pointing to scratch or unused~~ (closed: deleted, decision 99) | housekeeping | closed | M |
| O41 | ~~Example files not checked~~ (closed: `configs/` checked by `test_configs.py`) | housekeeping | closed | I |
| O42 | ~~Stale design documents (plan header and §8, `api_sketch.py`, numerics §4 title, `timing.md`)~~ (closed: updated) | housekeeping | closed | I |
| O43 | ~~CI lint skips `timing/`~~ (closed: CI lints timing/) | housekeeping | closed | I |
| O44 | ~~One open-items list and one decision log~~ (done: this document, `decisions.md`, `model_overview.md`) | housekeeping | closed | I |
| O65 | ~~`numerics.checkpoint_steps` in model.yaml does nothing~~ (closed: decision 94) | housekeeping | closed | I |
| O66 | PFT parameters used only at setup have no effect through `Model.run_chunk` | maintainer decision | after 8 (maintainer 2026-11-01) | M |
| O67 | ~~PFT optics keep the old 1-based layout `[unused, vis, nir]`~~ (closed: decision 94) | housekeeping | closed | I |
| O68 | ~~Stale docstrings and comments (`model.py`, `legacy_ascii`, `clm_ml/__init__.py`, CLAUDE.md `rtol`)~~ (closed: updated) | housekeeping | closed | I |
| O69 | ~~Plan says output is a nested scan (records × steps); the code is one scan with a record slot per step~~ (closed: plan and CLAUDE.md corrected) | housekeeping | closed | I |
| O70 | ~~Implement experiment folders~~ (closed: decision 91 implemented) | housekeeping | closed | I |
| **5. Documentation (Phase 9)** |||||
| O45 | ~~Getting-started guide (a README version in 8b)~~ (closed 2026-11-24: getting started page; decision 129) | documentation | 9 | I |
| O46 | ~~Reference of every YAML key, generated from the code~~ (closed 2026-11-24: generated settings reference; decision 129) | documentation | 9 | I |
| O47 | ~~Examples: gradient calibration, ensemble, multi-tower (tower and global scripts in 8b)~~ (closed 2026-11-24: examples: tower, sensitivity, global; no calibration example; decision 129) | documentation | 9 | M (calibration target) |
| O48 | ~~Page for Fortran CLM-ml users (namelist and option codes to YAML)~~ (closed 2026-11-24: a `clm-ml convert` section in getting started; decision 129) | documentation | 9 | I |
| O49 | API reference from docstrings (not in Phase 9: decision 129) | documentation | 9 | I |
| O50 | ~~CONTRIBUTING: "add a process variant", testing tiers, regression policy~~ (closed 2026-12-19: tiers, the two Fortran harnesses, the gradient tier) | documentation | closed | I |
| O51 | ~~Output caveats for users (`soil_water_stress` = 1 with WUE; NaN above the top layer; `stem_area_added`)~~ (closed 2026-11-24: known limitations and output caveats in how_the_model_works.md; decision 129) | documentation | 9 | I |
| O52 | Release 1.0.0: version, tag, release notes (CHANGELOG and CITATION.cff done 2026-12-19; the release postponed by decision 248) | documentation | a later phase | M |
| O115 | ~~Documentation behind the model: README and front page without soil water, snow or bare ground; "No bare ground" still listed; gradient rules of the phase change and snow tables missing; no soil or snow example; CONTRIBUTING; citation of CTSM and acknowledgement of `gentine/cesm-jax`; CHANGELOG~~ (closed 2026-12-19, release plan 17.6) | documentation | closed | I |
| **6. Deferred to after Phase 8** |||||
| O53 | Round-off amplification in real 1° patches (issue 10) | science issue | after 8 | M |
| O54 | Sparse and buried vegetated canopies as bare ground (issue 13; PFT 0 in Phase 15) | deferred feature | after 8 | M |
| O55 | GPU performance | performance | after 8 | M |
| O56 | Unsupported variants: well-mixed, dataset profiles, Norman, Brent | deferred feature | after 8 | M |
| O57 | Option B: shared soil columns | deferred feature | after 8 | M |
| O58 | Orbital parameters of the start year only | known departure | after 8 (not scheduled) | M |
| O59 | Forcing preprocessed once to model-step files (repeated runs) | deferred feature | after 8 (idea) | M |
| O60 | Reduced-precision (float32) option | deferred feature | after 8 (idea) | M |
| O74 | Compsets separate from the grid, as CESM (`--compset` and `--grid`) | deferred feature | after 8 (idea) | M |
| **7. Known model limitations** |||||
| O61 | Strongly stable conditions: near-ground air too warm | known limitation | known | M |
| O62 | Daytime latent heat biased high (~70 W m⁻²) | known limitation | known | M |
| O63 | Soil heat flux biased high | known limitation | known | M |
| O64 | Soil moisture prescribed, not predicted | known limitation | known | M |

---

## 1. Science issues needing the maintainer's decision

### O1. Soil texture class looked up one class too far
- **Closed 2026-11-01:** fixed (decision 92; `tests/clm_ml/test_setup_soil.py`).
- **Kind:** science issue (translation bug) · **Target:** 8a · **Decides:** M
- **What:** a tower given only `texture_class` (no sand/clay percentages) gets the next
  class's sand, clay and Clapp-Hornberger values ("loam" gets "sandy clay loam"), and
  "clay" (class 11) crashes with an index error. Fortran indexes 1-based arrays, so it has
  no shift. Wrong soil hydraulic and thermal properties for those towers.
- **Now:** kept bit for bit in `clm_ml.setup.soil.soil_properties` (docstring flags it,
  `src/clm_ml/setup/soil.py:88`). CHATS7 and grid runs give percentages: not affected.
- **Next:** fix (index `tex - 1`), add a test with "loam" and "clay"; changes only those
  towers' soils.
- **Source:** `global_input.md` issue 21; C27; Phase 7 "Next".

### O2. Missing `organic_matter` gives a negative organic fraction
- **Closed 2026-11-01:** domain.yaml requires `organic_matter` (decision 93): a missing value
  can no longer reach the -999 path (grid runs always read it from the surface data).
- **Kind:** science issue (bug) · **Target:** 8a · **Decides:** M
- **What:** towers.yaml allows `organic_matter: null`; it becomes -999, and the setup
  divides by 130 kg m⁻³ (`om_frac` = -7.7), so porosity, suction, b, conductivities and
  heat capacity are extrapolated far outside their range.
- **Now:** kept bit for bit (`src/clm_ml/setup/patches.py:83`). CHATS7 (50 kg m⁻³) and
  grid runs (surface data) not affected.
- **Next:** choose: 0 (mineral soil) or an error asking for a value.
- **Source:** `global_input.md` issue 22; C27; Phase 7 "Next".

### O3. Soil ice read one level too deep in `SoilResistance`
- **Closed 2026-11-01:** fixed: the level's own ice (`step.soil_level_ice`; decision 95; bit for bit while soil water is all liquid).
- **Kind:** science issue (latent bug) · **Target:** 8a · **Decides:** M
- **What:** Fortran stops root uptake from a level holding ice; the JAX code tests the ice
  of the level below. No effect today (ice is always 0, see O9); would matter once frozen
  soil is represented.
- **Now:** kept (`src/clm_ml/step.py:290`, comment cites C14).
- **Next:** one index; bit for bit while ice is 0.
- **Source:** `global_input.md` issue 19; C14; C21.

### O4. Fortran's checks of the implicit flux-profile solution are not run
- **Closed 2026-12-18** (decision 237): every stage records them as two checks
  (`IMPLICIT_FLUXES`, `IMPLICIT_CONSERVATION`); CHATS7 day at 2e-5 and 6e-6 of the limits.
- **Kind:** science issue (checking) · **Target:** 8a · **Decides:** M
- **What:** Fortran `ErrorCheck01/02` stop the run if the implicit solution disagrees with
  the leaf and soil fluxes or does not conserve energy and water vapor (15 checks). No JAX
  run has ever checked them.
- **Now:** `clm_ml.processes.flux_profile.implicit_errors` computes all 15 and a unit test
  runs them; they are not in `BALANCE_CHECKS`.
- **Next:** decide whether every run records them (the state's `balance_error` grows; the
  reference is re-recorded).
- **Source:** `global_input.md` issue 20; C17.

### O5. Solver stopping rules differ from Fortran
- **Closed 2026-12-17** (decision 233): the solvers are kept (more converged, differentiable); the golden tests require their answers within the Fortran's stopping tolerance (0.1 m, 0.001 mol m⁻² s⁻¹) and every other output exact from the Fortran's solved value.
- **Kind:** science issue (fidelity) · **Target:** decide in 8a, fix after 8 · **Decides:** M
- **What:** three iterative solvers differ from Fortran's algorithms: Obukhov length (25
  fixed secant steps vs Fortran's secant/Brent hybrid, tol 0.1 m); stomatal conductance for
  WUE (20 halvings plus a Newton step vs Fortran's bisection to 0.001 mol m⁻² s⁻¹, so gs
  differs by up to ~1e-2 relative); intercellular CO₂ for Medlyn/Ball-Berry (40 secant steps
  plus Newton vs hybrid, tol 0.1). All within the validated agreement (CHATS7 ≤ 2.5 %).
- **Now:** unchanged since before the modernization; recorded as known deviations.
- **Next:** decide: keep (more converged, differentiable) and document, or a fidelity step
  matching Fortran's stopping rules (validated against Fortran; a science change).
- **Source:** `numerics_and_regression.md` §4.1-4.3; CLAUDE.md "Iterative solvers".

### O6. Transpiration and canopy-evaporation latent heat outputs use the last sub-step's latent heat
- **Deferred 2026-11-01:** deferred to after Phase 8 (maintainer): the two outputs keep Fortran's form (step-averaged water flux times the last sub-step's latent heat) and differ from `latent_heat_flux`'s sub-step accumulation (decision 32) only on steps where the air crosses 0 °C; to be documented in 8b as a known difference.
- **Kind:** science issue (diagnostic consistency) · **Target:** 8a · **Decides:** M
- **What:** decision 32 fixed the canopy-top latent heat (averaged sub-step by sub-step).
  The outputs `transpiration_latent_heat_flux` and `canopy_evaporation_latent_heat_flux`
  (and the legacy `.out` writer) still multiply the averaged water flux by the last
  sub-step's latent heat: slightly inconsistent on steps where the air crosses 0 °C. Not in
  any check; CHATS7 never crosses freezing.
- **Now:** unchanged.
- **Next:** decide whether to apply decision 32's treatment to these outputs too.
- **Source:** `global_input.md` issue 12 ("Still using the last sub-step's latent heat").

### O7. LAI and SAI gradients have a kink at the minimum plant area
- **Kind:** science issue (differentiability) · **Target:** after 8 · **Decides:** M
- **What:** in a layer held at 0.01 m² m⁻² (decision 30), the layer's total plant area does
  not respond to LAI or SAI, and the slope changes where a layer crosses the floor; the
  gradient with respect to SAI is zero in floored layers. Matters for calibration and
  sensitivity with respect to LAI/SAI.
- **Now:** the floor as decided (decision 30).
- **Next:** a smooth alternative would change forward values near the threshold: science
  choice. Related to O54 (bare ground).
- **Source:** `global_input.md` issue 17b; decision 30.

### O8. Minimum plant area protects radiation only for clumping above ~0.55
- **Kind:** science issue · **Target:** after 8 · **Decides:** M
- **What:** the 0.01 m² m⁻² floor keeps the diffuse transmittance below 1 only when
  `clumping_index` is above ~0.55. All built-in PFTs use 1.0, but a calibration could push
  it lower and bring back the runaway leaf temperatures of issue 14.
- **Now:** not guarded.
- **Next:** decide: bound the parameter, or a radiation formulation that stays well
  conditioned (see O54 option 1).
- **Source:** Phase 6 review R10; `global_input.md` issue 14.

### O9. Frozen soil: all prescribed soil water is liquid
- **Kind:** science issue · **Target:** after 8 · **Decides:** M
- **What:** `H2OSOI` is total water; CLM-ml puts it all in liquid, so frozen soils supply
  liquid water to roots and have the thermal properties of wet unfrozen soil. CLM keeps the
  model's ice fraction (`SOILLIQ`, `SOILICE` are in the history files).
- **Now:** ice always 0 (as Fortran CLM-ml).
- **Next:** science change for global/cold sites; also activates O3.
- **2026-11-26, Phase 12 (branch `phase12/frozen_soil`, decisions 152-167):** with
  predicted soil water the soil's water freezes and thaws as an option (`model.yaml`
  `soil.freeze_thaw`, off by default): CLM's phase change, supercooled water, frost table,
  perched water table and its drainage, each equal to CLM's Fortran; the run starts from
  CLM's `SOILLIQ` and `SOILICE`. The plan document was deleted at the close
  (`git show ab826fa:docs/design/frozen_soil_plan.md`).
- **Still open (the maintainer's):**
  - prescribed soil water keeps all its water liquid (the title of this item);
  - whether `freeze_thaw` becomes the default of predicted soil water (decision 152);
  - the canopy's side of a frozen surface: the heat of sublimation, and the humidity of
    the pore air from liquid water plus ice as in CLM (decision 155; decided 2026-12-04 to
    take CLM's, decision 190, built in Phase 14);
  - CLM-ml v2's rule that roots take no water from a level with any ice (decision 156);
  - the pond does not freeze (decision 159);
  - a stable phase change (O94).
- **Source:** `global_input.md` issue 3.

### O10. No snowpack on the ground
- **Closed 2026-12-05:** CLM's snowpack (CTSM 5.4), `snow.pack: layers`, the default with
  predicted soil water that freezes (Phase 14; decisions 182-204). Left open from it: O99,
  O100, O102, O103, O104.
- **Kind:** science issue · **Target:** after 8 · **Decides:** M
- **What:** snowfall is intercepted by the canopy but snow reaching the ground is not
  accumulated: no change of ground albedo, ground heat flux or LAI burial.
- **Now:** no snow model (towers: snowfall 0, as Fortran, unless `run.yaml`
  `forcing.meteorology.snowfall: by_temperature`, decision 165).
- **2026-11-26 (Phase 12):** with `soil.freeze_thaw` snow reaching the ground lies there as
  a store of water that the top soil level's heat melts (CLM's treatment of snow too thin
  for a snow layer, used for all snow; decision 153). It has no albedo, covers no fraction
  of the ground, does not insulate and does not sublimate. At US-MMS (5 to 31 mm of
  snowfall a year) the store holds at most 12 kg m⁻²; on the January globe it lies on
  32 587 patches after ten days. A snowpack would replace it.
- **2026-12-04 (Phase 14 scoping):** the plan's choices settled (decisions 182-192): CLM's
  snowpack as `snow.pack: layers`, adapted from the colleague's port where CLM5.0 and 5.4
  agree; one ground surface; CLM-ml's heat solve extended; SNICAR-AD with clean snow;
  evaluated at US-UMB.
- **Source:** `global_input.md` issue 4.

### O11. Root biomass 500 g m⁻² everywhere; canopy bottom height unused (grid runs)
- **Kind:** science issue · **Target:** after 8 · **Decides:** M
- **What:** satellite phenology has no fine-root biomass, so every grid patch uses
  500 g m⁻² (CLM-ml's forest-tower value). `MONTHLY_HEIGHT_BOT` is read but the leaf
  profile still runs from the ground to the top.
- **Now:** `domain.grid.root_biomass` (500); `Patches.canopy_bottom` kept, unused.
- **Source:** `global_input.md` issue 5, G13, G17.

### O12. Initial state from monthly means, not a spun-up restart (grid runs)
- **Kind:** science issue · **Target:** after 8 · **Decides:** M
- **What:** grid runs start from interpolated monthly `TSOI`/`H2OSOI`; expect a soil
  temperature drift over the first weeks.
- **Now:** as G11.
- **Next:** spin-up procedure (restarts exist since 7.5) or a CLM restart reader.
- **2026-12-03, Phase 13 (decisions 172, 174, 177):** grid runs (and towers) can start from a
  CLM restart's natural column (`initial_conditions.source: clm_restart`): on the January
  globe 1.2 % of the patches exchange more than 300 W m⁻² of phase-change heat in a step of
  day 1, against 24 % from monthly means (33 % in Phase 12). Which restart file: O97.
  Still open: the spin-up of CLM-ML itself (a recipe with its own restarts, decision 172).
- **Source:** `global_input.md` issue 6, G11.

### O13. Forcing height fixed at setup; CLM6 roughness is Meier2022
- **Kind:** science issue · **Target:** after 8 · **Decides:** M
- **What:** CLM6 computes `z0m` and displacement from LAI each step (so its forcing height
  varies in time); this model fixes the forcing height at setup with the ZengWang2007 rule
  (decision 2 of `global_input.md`).
- **Source:** `global_input.md` issue 1, G14.

### O14. Very short canopies not filtered
- **Kind:** science issue · **Target:** after 8 · **Decides:** M
- **What:** grass and crop tops go down to 5 mm in the surface data, still given 10 + 10
  layers.
- **Source:** `global_input.md` issue 9.

### O15. Wet needleleaf canopies
- **Kind:** science issue (observation) · **Target:** after 8 · **Decides:** M
- **What:** CLM6's needleleaf `dleaf` is 0.65 mm (CLM5: 4 cm); the leaf boundary-layer
  conductance grows as `dleaf` shrinks. South-eastern US needleleaf patches have January
  latent heat 16 W m⁻² (others 6.9), with wet days of 150-226 W m⁻² fed by negative
  sensible heat. To compare with CLM. Also the patch most sensitive in O53.
- **Source:** `global_input.md` issue 15, issue 10.

### O16. CO₂ profile reset covers the wrong levels (no effect today)
- **Kind:** science issue (latent) · **Target:** after 8 · **Decides:** M
- **What:** Fortran resets `cair` to the reference CO₂ in canopy layers 1…ncan; the
  translation reset levels 0…ncan−1. No effect: `cair` is never computed (no CO₂ profile).
- **Now:** kept through Phase 7 (0-based: layers 0…ncan−2, the top layer not reset;
  `src/clm_ml/processes/canopy.py:843`); fix with any change that makes `cair` vary.
- **Source:** `numerics_and_regression.md` §4.5.

### O87. Tower runs use a fixed CO₂ of 383 ppm
- **Kind:** science issue · **Target:** Phase 10 (10.1 discussion) · **Decides:** M
- **What:** `io/tower.py::TowerMetCO2` returns 383 ppm for every tower and year (as CLM-ml
  v2's `TowerMetCO2`, written for CHATS 2007). At US-MMS in 2012 the CLM run (DATM CO₂ time
  series) has about 394 ppm, so CLM-ML's photosynthesis and stomatal conductance there see
  about 3 % less CO₂ than CLM's.
- **Now:** as Fortran. A per-tower CO₂ (a `domain.yaml` value, or a CO₂ file as the grid
  runs have) would be a small configuration change.
- **Decided (2026-11-24, decision 136):** at US-MMS CLM-ML uses CLM's CO₂: the DATM CO₂ file
  (one global value a year, linear in time, times the surface pressure; about 393 ppm in
  mid-2012), as an option of tower runs; 383 ppm stays the default (CHATS, Fortran).
- **Closed (2026-11-24):** `run.yaml` `forcing.co2` (decision 137); at US-MMS CLM's monthly
  `PCO2` to single precision.
- **Source:** Phase 10 step 10.1 (US-MMS set up), 2026-11-24.

### O88. One soil texture per tower; CLM's soil varies with depth (US-MMS)
- **Kind:** science issue · **Target:** Phase 10 (10.1 discussion) · **Decides:** M
- **What:** a tower has one sand and clay percentage and one organic matter density for all
  levels (CLM-ml v2's `TowerDataMod`). CLM's surface dataset at US-MMS has 31 % sand and 19 %
  clay at the top, 40 % and 24 % at depth, and organic matter from 38 to 3 kg m⁻³. The
  prescribed soil water comes from that CLM run, so CLM-ML reads CLM's water with other
  hydraulic properties below the top levels; with predicted soil water the two models would
  also move water through different soils. CLM-ml v2's own table gives US-MMS the class
  "clay".
- **Now:** the `us_mms` tower compset uses the surface dataset's top level (31 % sand, 19 %
  clay, 37.9 kg m⁻³), as grid runs do (`grid.py`: the top level of `PCT_SAND`, `PCT_CLAY`,
  `ORGANIC`). The alternatives are CLM-ml v2's "clay", or a texture per level for towers and
  grids (a change of the soil set-up, which has one texture per column).
- **Measured (2026-11-24):** CLM-ML's properties from the top level equal CLM's at the top
  level only; below it porosity differs by up to 19 %, saturated suction by 34 %, `b` by 16 %
  and saturated conductivity by 27 %: CLM maps each level to the surface dataset's layer at
  its depth (sand, clay and organic matter), keeps organic matter below 0.5 m, and applies
  the parameter file's `om_frac_sf`, `watsat_sf`, `bsw_sf`, `sucsat_sf` and `organic_max`.
- **Decided (2026-11-24, decision 136):** at US-MMS CLM-ML uses CLM's soil: the properties
  of every level as `ctsm5.4.004` `SoilStateInitTimeConst` computes them from the surface
  dataset, as an option; CLM-ml v2's single texture stays the default (CHATS, Fortran).
- **Done for towers (2026-11-24, decision 137):** `texture: {given_as: layers}`; US-MMS
  equals CLM at every level. **Still open for grids:** grid runs take the surface dataset's
  top level (`grid.py`); the same mapping could serve them (a change of global results, the
  maintainer's decision).
- **Closed for grids 2026-12-03 (decisions 171, 173):** grid runs take every surface-data
  layer by default (`grid.soil_texture: layers`), equal to CLM's properties on the f09 globe.
- **Source:** Phase 10 step 10.1 (US-MMS set up), 2026-11-24.

### O89. Canopy interception counts unused layer slots
- **Closed 2026-11-25** (decision 146): `interception` and `evaporation` take the mask of
  the layers in use; the unused slots keep their value (not 0 as first proposed, so the
  regression reference stays bit for bit). The text below is the diagnosis as written.
- **Kind:** science issue (bug) · **Target:** Phase 10 (10.6) · **Decides:** M
- **What:** `processes/canopy_water.py::interception` shares the intercepted rain equally
  among the layers with plant area, which it finds as `dpai > 0`. The step passes the plant
  area with the fill value (1e36) in the unused slots above the top layer
  (`max_layers` > layers in use), so those slots count as layers with plant area. Fortran
  (`MLCanopyWaterMod.F90::CanopyInterception`) loops over the layers in use only.
- **Consequences:** (1) every leafy layer receives the intercepted water divided by (leafy
  layers + unused slots) instead of by the leafy layers: 20/24 of Fortran's at CHATS (46
  layers in use, `max_layers` 50), less the more slots are unused (grid runs: short canopies
  under a large `max_layers`); the unused slots' share is lost. This affects every run with
  rain and unused slots, prescribed soil water included: leaf wetness, evaporation of
  intercepted water and the transpiration it suppresses. (2) The rain reaching the ground
  (throughfall and drip, `qflx_tflrain`) includes the "drip" of the unused slots, whose
  intercepted water holds values without meaning (1e109): 1e34 mm s⁻¹ at CHATS on 2 May
  2007. Nothing used that flux before predicted soil water; with it the soil water balance
  check stops the run at the first rain.
- **Why the tests missed it:** the regression reference (50 steps from 1 May 2007) and the
  padding tests have no rain; the comparison with Fortran over May 2007 has a tolerance of
  2.5 % and little rain.
- **Measured (2026-11-24, probe of `interception` alone, CHATS's plant area, rain 1.41e-4
  mm s⁻¹, one 5-minute sub-step):** intercepted water of a leafy layer 2.099e-3 kg m⁻²
  without unused slots, 1.749e-3 with 4, 5.67e-4 with 54; rain reaching the ground 1.08e-6
  mm s⁻¹ without, 1.4e107 with 4 slots holding 1e109.
- **Proposed correction (not made):** count and fill only the layers in use (pass the
  layers-in-use mask to `interception`, as `wetted_fraction_implicit` already takes it),
  and keep the unused slots' intercepted water at 0; a test with rain and unused slots
  (results independent of `max_layers`), a Fortran golden case for `CanopyInterception`
  if one can be made. Expected effect: the regression reference stays bit for bit (no
  rain); results change on rainy steps of every run with unused slots, toward Fortran.
- **Blocks:** predicted soil water through rain (the restart test of
  `tests/regression/test_predicted_soil_water.py` is marked as expected to fail until then).
- **Source:** Phase 10 step 10.6, 2026-11-24.

### O99. Snow on the canopy
- **Kind:** science issue · **Target:** after Phase 14 · **Decides:** M
- **What:** CLM-ml's interception holds rain and snow in one store of water; CLM (5.x)
  keeps the canopy's snow apart (`snocan`) and unloads it by wind and by warmth
  (`CanopyHydrologyMod`), and in `clm6_0` snow on leaves changes their optics.
- **Now:** CLM-ml's one store, kept in Phase 14 (decision 188). The colleague's port
  (`gentine/cesm-jax`) has CLM's unloading, unchanged since CLM5.0 but for constants.
- **Source:** Phase 14 plan, choice 7 (2026-12-04).

### O100. Aerosols in snow
- **Kind:** science issue · **Target:** after Phase 14 · **Decides:** M
- **What:** CLM deposits black carbon, organic carbon and dust into the snow layers, moves
  them with meltwater and darkens the snow with them (SNICAR); CLM-ML's snow is clean
  (decision 186), so its spring albedo is higher than CLM's default runs.
- **Needs:** a deposition input (grids; towers have none) and eight masses per snow layer.
- **Source:** Phase 14 plan, choice 4 (2026-12-04).

### O101. US-UMB's forcing misses most of its snow
- **Closed 2026-12-05:** both runs read CRUJRA's meteorology at the tower (decision 198).
  Kept below as it was found.
- **Kind:** science issue · **Target:** Phase 14, before the coupled runs (14.8) · **Decides:** M
- **What:** the PLUMBER2 forcing of US-UMB (`CTSM_DATM_US-UMB_2000-2014.nc`,
  PLUMBER2.c20260729) has 470-730 mm of precipitation a year and 5-94 mm in December to
  February; only 10 % of the winter's precipitation falls in the 82 % of winter hours below
  0 °C. That is the mark of an unheated rain gauge, which records snow only when it melts.
  CTSM 5.4 at US-UMB with this forcing (2000-2014) has at most 63 mm of snow water and
  0.19 m of depth, layers in 9 906 of 131 496 hours, at most 3 of them; northern Michigan
  usually keeps a snowpack all winter.
- **Why it matters:** CLM and CLM-ML share the forcing, so the comparison of 14.8 stays
  fair, but a thin, short-lived pack tests little of the snowpack (few layers, little
  combining and dividing, short melt seasons).
- **Options:** keep US-UMB as it is; correct its winter precipitation from another source
  (a gridded product or a nearby station); or add a snowier tower.
- **Source:** Phase 14 step 14.2, the CLM runs at US-UMB (2026-12-04).

### O102. Snow under a leafless canopy: CLM-ML keeps it longer than CLM
- **Kind:** science issue · **Target:** after Phase 14 · **Decides:** M
- **What:** at US-UMB with CRUJRA's meteorology (decision 198), 2000-2014, CLM-ML's snowpack
  holds more snow than CLM's (mean 29 against 17 mm; peaks up to 220 against 160 mm) and
  is gone 1-3 weeks later; spring latent heat is lower (March-April 18 against 39 W m⁻²),
  sensible heat higher (56 against 31), soil under snow warmer (December-February at 10 cm
  0.0 against -2.5 °C). Snowfall, rain and sublimation agree within a few mm a winter; the
  difference is melt in thaws: CLM drains 2-5 times more from the pack before February.
  Cause: the ground's exchange with the air (decision 199): CLM-ML 150-250 s/m over snow,
  CLM 1-5 s/m under the leafless canopy. In the thaws CLM's ground is 93-100 % covered, so
  CLM's division into snow and bare ground (`use_subgrid_fluxes`, decision 184) is not the
  cause; it adds to CLM's latent heat in patchy spring snow.
- **Radiation checked (2026-12-05):** not a cause. With full cover the snow's midday albedo
  equals CLM's (0.97 against 0.96 visible), and the net radiation at the ground in
  December-February is within about 3 W m⁻² of CLM's (decision 200).
- **2026-12-05:** the finding is recorded and the snowpack left as is (decision 201).
- **2026-12-16:** with the warm surface over snow corrected (O107, decisions 223, 224) the snow
  ends on average 2.6 days after CLM's (−11 to +12 by winter; 11.6 before), the largest snow
  water 18 mm above CLM's (31 before); the pack still drains about half of CLM's water before
  February, and March-April latent heat is still about half of CLM's (19.7 against 38.9 W
  m⁻²): what remains is the ground's exchange.
- **Still to check:** observed snow at or near the tower (the University of Michigan
  Biological Station; Pellston's weather station), to tell whether CLM-ML or CLM is closer.
- **Probes:** `/glade/derecho/scratch/linnia/phase14/umb_diag/` (budgets; 2008-09 with the
  ground's energy terms, and with `extend_hf`).
- **Source:** Phase 14 step 14.8 (2026-12-05).

### O103. Grid runs from a CLM restart start without snow
- **Kind:** science issue · **Target:** after Phase 14 · **Decides:** M
- **What:** `initial_conditions.source: clm_restart` reads the soil of each gridcell's
  natural vegetated column (decision 172) but not its snowpack (`snl`, the layers'
  thickness, ice, liquid water, temperature and grain radius, `frac_sno`, `int_snow`), so a
  January run starts with bare ground. On the 1° globe from 1 January 2000 the northern
  hemisphere's snow mass is a third of CLM's through April, while the covered area catches
  up by March (decision 200).
- **Options:** read CLM's snow layers into the 12 slots (CLM numbers them from the top,
  `snl` negative); or start grid runs in autumn.
- **Source:** Phase 14 step 14.8 (2026-12-05).

### O104. GPU: shortwave balance of a canopy buried under bright snow
- **Kind:** bug (robustness) · **Target:** after Phase 14 (maintainer, 2026-12-05) · **Decides:** M
- **What:** on the January-April globe (decision 200) one patch (a crop of weight 1e-5 at
  51.4°N 67.5°W; exposed leaf area 0.04, stem area 0; 235 mm of snow in 5 layers, albedo
  about 0.95) missed the two-stream shortwave balance by 2.8e-5 W m⁻² on 21 April (Fortran
  stops above 1e-6) and was excluded for the last ten days (`numerics.on_patch_error:
  exclude`). The same gridcell on the CPU follows the same snow to 0.01 mm and passes: the
  GPU's arithmetic (written-out solver loops) amplified in an almost empty canopy over very
  bright snow.
- **Next:** a GPU probe that writes the balance error of that patch per step, to find the
  operation that amplifies it.
- **2026-12-18:** the gridcell alone on one A100, January-April 2000, with the drip fix
  (decision 240) and the check ignored: no patch above the limit, none excluded. Not
  reproduced; unknown whether the drip fix or the gridcell's smaller program removed it (the
  globe was not rerun). Documented, not pursued for the release (maintainer).
- **Probe:** `/glade/derecho/scratch/linnia/phase14/globe_snow/probe_cell/`;
  `/glade/derecho/scratch/linnia/phase17/o104/`.
- **Source:** Phase 14 step 14.8 (2026-12-05).

### O105. Frozen-soil gradient tests against wide secants fail since decision 195
- **Closed 2026-12-05:** the tests compare with the trend of the rough forward values
  (decision 204); a derivative rule does not help (the switch is not crossed). Kept below as
  it was found.
- **Kind:** bug (tests) · **Target:** Phase 14 · **Decides:** M
- **What:** the gradient tier's `test_gradient_accuracy_frozen_soil.py` fails two tests from
  commit `cbf9ad8` (decision 195) on: the defaults on the freezing night, where one
  derivative is 16 times off the trend of the forward values over ±1e-4 (the test allows 5),
  and the three-day gradient, whose latent heat derivative with respect to the ice is −2.80
  against −1.70 for a ±1 % secant (15 % allowed). The comparison with narrow finite
  differences (±1e-5, with an allowance for switches within reach) passes: the derivatives
  are right locally. Decision 195 added two non-smooth points of CLM's to the forward values:
  the heat of sublimation instead of vaporization when the top level has ice and no liquid
  water (a 13 % jump), and the surface humidity from liquid water and ice. With either one
  turned off (probes, not committed) the three-day test still fails, less (−3.09 against
  −2.31; −2.81 against −2.40); with both off it passes.
- **Options:** recalibrate the two tests for CLM's switches (the trend and the secant over
  ranges that do not cross them); or a derivative rule that smooths the switch, as for the
  phase change (decision 163).
- **Probes:** `/glade/derecho/scratch/linnia/phase14/close/probe195/`,
  `/glade/derecho/scratch/linnia/phase14/gradjobs/` (the commit-by-commit runs).
- **Source:** Phase 14 step 14.8 (2026-12-05); first seen at step 14.7.

### O106. Checkpointed chunk gradient differs at 2.3e-8 since decision 195 (CPU)
- **Closed 2026-12-05:** the test allows reverse mode's round-off, 1e-6 (decision 202). Kept
  below as it was found.
- **Kind:** bug (tests) · **Target:** Phase 14 · **Decides:** M
- **What:** `tests/test_model_api.py::test_model_chunk_gradient_same_with_substep_checkpoint`
  (gradient tier, CPU; it passes on the GPU) fails from commit `cbf9ad8` on: on CHATS7 the
  gradient with a checkpoint on each sub-step is −3.745564629e-4, without −3.745564714e-4
  (relative 2.3e-8; the test allows 1e-9). On `main` they were −3.7455647233e-4 and
  −3.7455647245e-4 (3e-10), and forward mode −3.7455646764e-4 (1.3e-8 from reverse mode;
  `test_model_chunk_forward_mode_matches_reverse_mode` allows 1e-6, "round-off amplified
  through the model, ~1e-8 relative on CHATS7").
- **Diagnosis:** at `cbf9ad8` forward mode and the finite difference are bit for bit those of
  `main`, and so are the forward values (regression tests); only the two reverse-mode values
  move, within the spread already accepted between forward and reverse mode. For a run that
  does not freeze decision 195 adds an exactly-zero term and an exact selection
  (`lhtop_ground`; `jnp.where(lhtop_ground == 0, lhtop, lhtop + lhtop_ground)`), which
  changes the compiled program and so the rounding of the reverse pass. No discrete defect.
- **Options:** set the checkpoint test's tolerance to the accepted round-off of reverse mode
  (1e-6, as the forward and reverse test); or leave the term out of the compiled program for
  runs that do not freeze.
- **Probes:** `/glade/derecho/scratch/linnia/phase14/close/ckpt_bisect/` (the commits, and
  the four values printed at `main` and `cbf9ad8`).
- **Source:** Phase 14 step 14.9 (2026-12-05); first seen at step 14.7.

### O107. The ground surface over melting snow is warmer than the snow
- **Closed 2026-12-16:** decisions 223 and 224 (Phase 16, branch `phase16/snow_surface`): the
  surface over snow layers is the top layer, with CLM's linearized balance, and takes only the
  top layer's share of the sunlight. At US-UMB, 2000-2014, the snow now ends on average 2.6
  days after CLM's (11.6 before); the rest stays under O102.
- **Kind:** science issue · **Target:** after Phase 14 · **Decides:** M
- **What:** the canopy's ground temperature `tg` (CLM-ml v2's surface energy balance, the
  heat conducted across half the top layer) runs up to 279.4 K over a top snow layer held at
  273.15 K while it melts (cold CHATS test case; probe of the phase's review). The warm
  surface radiates about 29 W m⁻² more and loses sensible heat; about half the energy that
  should melt snow is lost. CLM's surface is the top snow layer
  (`t_grnd = t_soisno(snl+1)`), at or below 0 °C while it holds ice. In addition the
  sunlight absorbed below the top layer enters the surface's balance (`rnsoi`) and is taken
  back from the top layer's flux (`step.py`); CLM puts only the top layer's share in the
  surface balance (`SoilTemperatureMod.F90::ComputeGroundHeatFluxAndDeriv`). Faithful to
  CLM-ml v2's interface, which never ran with melting snow; not recorded until now.
- **Effect:** contributes to the late melt-out at US-UMB (decisions 199, 201).
- **Probe (2026-12-05):** US-UMB 2008-09 (scratch code, not committed): with the surface
  over snow conducted across 1 mm (it follows the top layer, as CLM) the snow is gone on
  23 April instead of 2 May (CLM: 8 April; peak 193 against 206 mm); with only the top
  layer's share of the sunlight in the surface balance, 29 April; both, 22 April (peak 192;
  drained October-January 27 against 20 mm, CLM 106). So the warm surface accounts for
  about 10 of the 24 days; the ground's weak exchange with the air (decision 199) for the
  rest and for nearly all of the missing melt in mid-winter thaws (`extend_hf`: 8 April).
  `/glade/derecho/scratch/linnia/phase14/close/probe_a12/` (`compare.py`).
- **Source:** the phase's code review (2026-12-05).

### O108. Derivatives of the snow-covered fraction
- **Kind:** gradient · **Target:** after Phase 14 · **Decides:** M
- **What:** Swenson and Lawrence's covered fraction (`snow_cover.py`, CTSM's
  `SnowCoverFractionSwensonLawrence2012Mod`) has unbounded exact derivatives: d
  int_snow/d frac_sno as the cover nears 1 (`(1 - f)^(1/n_melt)` with `n_melt` = 20 on flat
  ground: −1.7e6 at f = 1 − 1e-6), which repeated snowfalls reach; d frac/d h2osno like
  1/√h at melt-out; near r → 1 when `n_melt` < 2. Only the exact end points are guarded. As
  O94 for the phase change: a derivative rule (bounded slopes) is the likely remedy.
- **Source:** the phase's code review (2026-12-05).

### O109. Snow albedo outputs at night
- **Kind:** output · **Target:** after Phase 14 · **Decides:** M
- **What:** the step's solar zenith angle has a cosine of at least 0.01 (CLM-ml v2's
  `GetCLMVar`), so SNICAR's night branch never runs and the outputs `snow_albedo_*` and
  `ground_albedo_*` hold the albedo of a sun 0.01 above the horizon at night (CLM: 0). No
  effect on energy (no sunlight); time means of these outputs include the night values.
- **Source:** the phase's code review (2026-12-05).

### O110. Frost or dew under a canopy: the start-of-step temperature
- **Closed 2026-12-07:** decision 220 (CLM's rule for every patch; no effect at US-UMB, January to April 2008).
- **Kind:** science issue (fidelity) · **Target:** after Phase 15 · **Decides:** M
- **What:** with freeze and thaw, the ground's vapour flux is divided into frost or dew by
  the canopy's ground temperature of the start of the step. Decision 164's text says CLM
  decides by the temperature the fluxes were computed with; in CTSM 5.4 `SoilTemperature`
  sets `t_grnd` after the heat solve and `SoilFluxes` (which divides the flux) runs after it
  (`clm_driver.F90`), so CLM uses the temperature at the end of the solve. The bare patch
  (Phase 15) follows CLM; the vegetated patches are unchanged. Changing them changes the
  results of runs whose ground freezes (references regenerated).
- **Source:** Phase 15.5 (reading CTSM's driver for the bare step), 2026-12-07.

### O111. A bare patch's step that starts a snowpack
- **Closed 2026-12-07:** decision 219 (CLM's order for bare patches; the ground heat flux checked).
- **Kind:** science issue (energy) · **Target:** Phase 15 · **Decides:** M
- **What:** in CLM a step's snowfall and the first snow layer are formed before the fluxes
  (`HandleNewSnow` before `BiogeophysPreFluxCalcs`), so the surface temperature, the fluxes
  and the heat solve all refer to the new layer. Here the ground column forms them in its end
  of step (as under a canopy, where the snow reaching the ground is known only after the
  canopy's sub-steps): the bare patch's fluxes are linearized about the top soil level's
  temperature, while the heat solve's top row is the new layer, so on that one step the
  reported ground heat flux differs from the heat the column receives by
  ``dhsdT (T_new layer - T_soil)``. For a bare patch CLM's order is possible (no
  interception): form the new snow before the fluxes. Not done in 15.5; to be decided.
- **Source:** Phase 15.5, 2026-12-07.

### O112. Bare Arctic ground: a lighter snowpack than CLM's
- **Kind:** science issue · **Target:** the evaluation · **Decides:** M
- **What:** at the all-bare gridcell 80.58° N, 88.75° W (decision 222), 2000-2014, CLM-ML's
  peak snow water is 0-16 mm (10-20 %) below CLM's in 12 of 14 seasons, the last snow day
  0-9 days earlier, and July's sensible heat 7 W m-2 higher (the ground bare sooner). The
  season's budget (September-April; probe
  `/glade/derecho/scratch/linnia/phase15/probes/scripts/arctic_snow_budget.py`): the same
  snowfall; CLM keeps thin snow through some summers (up to 11 mm on 1 September), which
  CLM-ML's one surface melts; in some seasons CLM-ML sublimates 2-4 mm more (or gains less
  frost), its snow taking the vapour flux of the whole surface where CLM's covers part of
  it; a little more melt in CLM-ML. Both are the one ground surface (decision 184, CLM's
  `use_subgrid_fluxes = .false.`) against CLM's default; the same side of CLM as under a
  leafless canopy (decision 201) but smaller.
- **Next:** a CLM case with `use_subgrid_fluxes = .false.` at the same point would separate
  the surface treatment from the rest; observations at a bare Arctic site in the evaluation.
- **Source:** Phase 15.8, 2026-12-07/08.

## 2. Other maintainer decisions pending

### O17. Repository organization: where the real configuration files live
- **Closed 2026-11-01:** `configs/` with complete, generated model.yaml files (decision 90);
  params files complete, no `extends`, `run.yaml` must name one (decision 89). Kept below
  as it was found.
- **Kind:** maintainer decision · **Target:** 8a · **Decides:** M
- **What:** a user cannot find "the" CHATS7 configuration. Today:
  - **model.yaml:** no file in the repo is used by the model; the defaults are in the code
    (`clm_ml/config.py` dataclasses; `model: null` in run.yaml means all defaults). Example
    files are in `docs/design/examples/` (`model.yaml`, `model_grid.yaml`), and `clm-ml
    convert` writes one (only `canopy_layers.min_plant_area_per_layer`).
  - **params.yaml:** built-in sets in the package, `src/clm_ml/data/params/`
    (`clm5_defaults.yaml`, `chats.yaml` = CHATS overrides via `extends`, `clm6.yaml`); an
    excerpt and a CHATS example in `docs/design/examples/`.
  - **towers.yaml:** built-in `src/clm_ml/data/towers.yaml` (CHATS7 only); example in
    `docs/design/examples/towers_example.yaml`.
  - **run.yaml:** none committed for CHATS7 except `docs/design/examples/run_chats7_1day.yaml`;
    the tests and CI create them with `clm-ml convert` from `data/namelists/`.
  - **Input data:** `data/input_files/` (Fortran's layout, `clm5_0/` kept by C35); plan 7b
    wanted `examples/data/` (not done).
- **Next:** decide the layout, e.g. a top-level `configs/` (or `examples/`) with validated,
  commented CHATS7 run/model files that CI runs `clm-ml check` on (jax-gcm's "named config
  files"), the package data staying the built-in defaults; design examples kept as history
  or removed.
- **Source:** maintainer question (2026-11-01); plan §4, plan 7b; Phase 7 "Not done"; C33.

### O18. Norman and well-mixed code in git history only
- **Kind:** maintainer decision · **Target:** 8a · **Decides:** M
- **What:** D8 said WellMixed, dataset profiles and Norman solar radiation stay "kept,
  registered as unsupported". The options are registered and refused with a clear error,
  but their translations went with the containers in 7.4f (git history, commit `1f1b651`).
- **Next:** accept (code from history when the variants are redone, O56) or restore as
  reference files that do not run.
- **Source:** C34; D8; C13, C17.

### O19. Options that only ever refuse
- **Kind:** maintainer decision · **Target:** 8a · **Decides:** M
- **What:** D9 kept `gs_solver` (`wue_solver: brent`) and `mlcan_to_clm`. Both now refuse
  their non-default value (`run.py:551`; `driver.py:360`); `mlcan_to_clm` is not a model.yaml
  key, only an `MLOptions` field (`options.py:43`).
- **Next:** keep (documented as planned variants) or remove until implemented.
- **Source:** D9; C16; C21; `global_input.md` issue 18.

### O20. `nitrogen_decay_kn` is static, not differentiable
- **Kind:** maintainer decision · **Target:** 8a · **Decides:** M
- **What:** the canopy nitrogen decay coefficient (`kn_val`) is a model.yaml option, so it
  cannot be calibrated with gradients, against the design rule "every numeric tunable must
  be differentiable".
- **Next:** decide whether to move it to params.yaml (per PFT) as a differentiable
  parameter (interface change; bit for bit for the default).
- **Source:** C18; `config.py:34`; CLAUDE.md design guidance.

### O21. Public API
- **Closed 2026-11-01:** the five names `load_experiment`, `new_experiment`, `upgrade_experiment`, `Experiment`, `Model` (decision 96; `tests/clm_ml/test_public_api.py`).
- **Kind:** maintainer decision · **Target:** 8a · **Decides:** M
- **What:** `clm_ml/__init__.py` exports nothing; users must import internal modules
  (`clm_ml.run.load_run`, `clm_ml.model.Model`, `clm_ml.config.ModelConfig`,
  `clm_ml.params.Params`). Documentation fixes what is public.
- **Next:** choose the public names (compare `docs/design/api_sketch.py`), re-export them,
  test the imports.
- **Source:** Phase 8 survey; plan §5.

### O22. Review of Phase 7 behaviour changes and re-recorded references
- **Kind:** maintainer decision · **Target:** 8a · **Decides:** M
- **What:** the maintainer's review of Phase 7 is pending: round-off-only reference
  re-recordings (C10, C14, C16, C17, C19-C21, C28); behaviour changes beyond round-off
  (chunks counted from step 0, restart format 6 netCDF, `ModelError` instead of
  `SystemExit`, health check by layer masks: C28, C32; CLM history validation and soil
  colour 0 refused: C31; raw validation fields renamed: C33; `clm-ml-offline` retired: C30);
  28 + 27 diagnostics no longer computed (`phase7_removed_diagnostics.md`; C19, C20).
- **Next:** accept, or name what to revisit.
- **Source:** `phase7_progress.md` "Next" and "Open for the maintainer".

### O23. Authorship, citation and canonical repository
- **Closed 2026-11-01:** Linnia Hawkins (lead) and Aya Lahlou; canonical repository linniahawkins/clm-ml-jax; CITATION.cff, README, pyproject, LICENSE (decision 97).
- **Kind:** maintainer decision · **Target:** 8a · **Decides:** M
- **What:** README badges, codecov, the citation ("Lahlou, Aya, 2024") and CONTRIBUTING's
  clone URL point to `AyaLahlou/clm-ml-jax`; the remote is `linniahawkins/clm-ml-jax`.
- **Next:** decide authors, canonical repo, licence holders (LICENSE is BSD-3).
- **Source:** Phase 8 survey.

### O24. Release logistics
- **Decided 2026-11-01:** decision 98: `main` fast-forwarded to the phase branch when 8a closes; version 1.0.0 tagged at the end of 8b; GitHub release only, no PyPI for now.
- **Kind:** maintainer decision · **Target:** 8a (merge), 9 (release; decision 103) · **Decides:** M
- **What:** `origin/main` (2026-05-26) is 156 commits behind `phase7/restructure`; no phase
  branch has been merged (plan risk "Every phase is merged on its own" not followed;
  standing rule: no PRs). Version is 0.1.0.
- **Next:** decide how `main` is updated (local merge and push, authorized explicitly), the
  1.0.0 tag, PyPI or GitHub only.
- **Source:** Phase 8 survey; plan §9; plan Phase 8.

## 3. Bugs and robustness

### O25. XLA CPU gradient crash
- **Closed 2026-11-02** (decision 105): with JAX 0.10.2 the gradient tier passes with LLVM
  optimization on (9 of 9, cold compilation cache); `tests/gradient_tier.py` no longer turns it off.
- **Kind:** bug (upstream, JAX 0.9.2) · **Target:** known; recheck at each JAX upgrade · **Decides:** I
- **What:** running compiled CPU gradients segfaults in LLVM-optimized code. Workaround:
  CPU gradient tests with LLVM optimization off (`tests/gradient_tier.py`); GPU gradients
  pass.
- **Next:** report upstream / retest with newer JAX; document for users computing CPU
  gradients.
- **Source:** `global_input.md` issue 16; D12; CLAUDE.md gotchas.

### O26. XLA CPU compile crash
- **Closed 2026-11-02** (decision 105): with JAX 0.10.2 the mixed C3/C4 grid-box chunk (130
  patches) compiled 5 of 5 times without the flag (cold caches); the flag stays as a precaution.
- **Kind:** bug (upstream, JAX 0.9.2) · **Target:** known; recheck at JAX upgrade · **Decides:** I
- **What:** large batched programs segfaulted while compiling (LLVM JIT linker recursion).
  Workaround: `clm_ml/__init__.py` sets `--xla_cpu_parallel_codegen_split_count=1`.
- **Source:** CLAUDE.md gotchas; `src/clm_ml/__init__.py`.

### O27. GPU compile-to-compile variation
- **Kind:** bug (reproducibility) · **Target:** after 8 (GPU work) · **Decides:** I
- **What:** on the GPU about one fresh compile in five gives a program whose results differ
  by ~1e-11 (within the noise twin). Diagnosis unfinished (setup programs get different
  cache keys in each process). Bit for bit is a CPU-only test. On the 1° globe (GPU steps
  1 and 2a, `gpu_progress.md`): two variants of the unchanged program are 5e-14 apart after
  two steps and more than 1e-6 apart after a day in 5.8 % of the patches; with the loops
  written out (decision 117) one variant differs after two steps by up to 4.4e-8 in 199
  patches.
- **Source:** C4 ("Open"); CLAUDE.md gotchas.

### O28. A failing patch still enters its chunk's gridcell sums
- **Kind:** robustness · **Target:** 8a · **Decides:** M
- **What:** with `on_patch_error: exclude`, a patch failing a check with finite values still
  enters the gridcell sums (and parameter gradients) for the chunk in which it fails (10
  days by default); only its patch output is filled.
- **Next:** decide whether that is acceptable (document) or fix (needs per-step exclusion).
- **Source:** Phase 6 review R4; decision 25.

### O29. Padding slots combine one gridcell's weather with another patch's data
- **Closed 2026-11-01:** the proposed fix (decision 101).
- **Kind:** robustness · **Target:** 8a (verify) · **Decides:** I
- **What:** padding slots (for equal device shares) on real gridcells combine one
  gridcell's meteorology with another patch's site data, and stop mode checked them as if
  real. Phase 7's health check by layer masks (C28) may have changed this: verify.
- **Diagnosis (2026-11-01, code reading):** still so. `Simulation.blocked` (multi-device
  runs) fills a device block's empty slots with weight-0 copies of a patch of the same
  pathway but puts them on the block's *last* gridcell, whose weather can differ from the
  copied patch's own gridcell (`padded()`, for `patch_count`, is consistent: the last real
  patch on the last real gridcell's forcing). Weight 0 keeps them out of every gridcell sum
  and gradient; but in stop mode `check_batch` checks every slot, so an unphysical padding
  slot that fails a conservation or health check would stop the run ("padding N"); in exclude
  mode it is excluded quietly (not counted). Only grid runs on several devices (towers on
  several devices must share one meteorology file, R1).
- **Proposed fix:** check only the real slots (`sim.real_index`) in `check_batch` and
  `batch_failures`, and put each padding copy on its source patch's gridcell when that
  gridcell is in the block. Results unchanged.
- **Source:** Phase 6 review R5.

### O30. Smaller Phase 6 review items
- **2026-11-01 (maintainer):** the first-forcing-year item is fixed with CDEPS's rule (decision 102); the per-variable exclusion in `gridcell_sum` and the rest are documented here and fixed after Phase 8.
- **Kind:** robustness · **Target:** 8a (verify each) · **Decides:** I
- **What:** per-variable exclusion in `gridcell_sum`; unmasked first-step gridcell sums
  (the first step is an ordinary step since C28: likely closed); `Model.weights()` in slot
  order with devices > 1; a run starting in the first forcing year cannot start; 184
  gridcells use the nearest point where ESMF may interpolate; R7 (tower setup not bit for
  bit when the porosity cap binds; setup rewritten in 7.4: likely closed).
- **Diagnosis (2026-11-01):**
  - *Per-variable exclusion in `gridcell_sum`* (`driver.py`, `make_runner`): still so. A
    patch is left out of a variable's gridcell sum when that variable is not finite, so in a
    step where a patch has NaN in one output but not another, the gridcell sums of different
    variables use different patches (the energy budget of the gridcell output can then fail
    to close for that step). Such a patch fails its checks in that chunk (stop mode stops;
    exclude mode excludes it from the next chunk). Proposed fix: leave a patch out of all
    sums of a step when any of its outputs is not finite.
  - *Unmasked first-step gridcell sums:* closed (the first step is an ordinary step of the
    first chunk since C28).
  - *`Model.weights()` in slot order with devices > 1:* documented (its docstring says
    "device blocks with execution.devices"; `run_chunk` outputs are in the same order).
    Proposed: document it in 8b.
  - *A grid run cannot start in the first forcing year:* confirmed by a probe (a 1-day grid
    run from 1901-01-01, the first CRUJRA year: "forcing stream: the files do not cover the
    model time"; from 1902-01-01 it reads). The first steps' time interpolation needs the
    record before 1 January. Proposed fix: CDEPS's rule at the edge of the data (datm
    `taxmode`: `extend` uses the first record, `cycle` wraps to the last year): a science
    choice for the maintainer.
  - *184 gridcells use the nearest point where ESMF may interpolate:* unchanged (a
    regridding difference from CTSM's mapping files; listed as a known departure).
  - *R7 (setup not bit for bit when the porosity cap binds):* the setup was rewritten in
    7.4 and `test_setup` compares every constant and the initial state bit for bit; not
    re-checked with a column whose cap binds. Proposed: close, or add such a column to
    `test_setup` in 8b.
- **Source:** Phase 6 review R7, R11.

### O31. netCDF read on a background thread while writing on the main thread
- **Closed 2026-11-01:** the proposed fix (decision 100).
- **Kind:** robustness · **Target:** 8a · **Decides:** I
- **What:** the forcing reader thread reads netCDF while the output writers write netCDF on
  the main thread; HDF5 builds without thread safety could crash. As since Phase 4.
- **Diagnosis (2026-11-01):** the risk is real in this environment: the netCDF4 1.7.4 wheel
  bundles HDF5 1.14.6 built with "Threadsafety: no" (its `libhdf5.settings` string), and
  netCDF4-python releases the GIL during library calls (per its release notes; not tested
  here), so the forcing reader thread and the output writers can be inside HDF5 at the
  same time. No crash has been seen (the reader reads while the device runs the chunk; the
  writers write after it), but nothing prevents the overlap when output records complete
  while the next chunk is read.
- **Proposed fix:** one lock (e.g. `clm_ml.io.netcdf_lock`) held by every netCDF read and
  write: reading and writing then never overlap, while the device still runs the chunk
  during the read. Results unchanged.
- **Source:** C31; Phase 7 "Not done".

### O32. `Model.chunks()` start at step 1, runs chunk from step 0
- **Kind:** robustness (API consistency) · **Target:** 8a or document in 8b · **Decides:** M
- **What:** `Model` runs the first step at setup, so its chunks start at step 1; `Run`
  chunks from step 0. A user comparing the two gets an offset.
- **Source:** C31; CLAUDE.md gotchas.

### O33. The `euler` tableau has `b = [0]`
- **Closed 2026-11-01** (Phase 8a group C; see "Recently closed").
- **Kind:** robustness · **Target:** 8a · **Decides:** I
- **What:** `runge_kutta_update` with the Euler tableau would reset the state; the model is
  right only because `canopy._stage` returns before calling it. A trap for future code.
- **Next:** a correct tableau or an assertion.
- **Source:** C23 (a).

### O71. Forward-mode gradients fail
- **Closed 2026-11-02** (decision 104; see "Recently closed").
- **Kind:** bug (gradients) · **Target:** now, branch `fix/o71-forward-mode` · **Decides:** I
  (approach discussed with the maintainer, 2026-11-02)
- **What:** `jax.jvp` / `jax.jacfwd` through `Model.run_chunk` stop with `TypeError: can't
  apply forward-mode autodiff (jvp) to a custom_vjp function`. The only cause is the coupled
  flux-profile solver `tridiag_2eq` (`src/clm_ml/processes/math.py`), which has a
  hand-written reverse-mode rule (`jax.custom_vjp`; the transpose system solved with the
  same block Thomas algorithm, to avoid differentiating through the elimination). Forward
  mode gives the sensitivity of whole output time series to one parameter or forcing
  direction in one run (reverse mode: one scalar with respect to everything).
- **Diagnosis (2026-11-02, scratch probes, no code change):** every other solver is
  forward-mode safe: the Obukhov secant, the WUE bisection, the ci secant and the roughness
  bisection use `x0 - (step - stop_gradient(step))` (decision 59), and `tridiag` (longwave,
  soil temperature) is differentiated directly. With `tridiag_2eq`'s rule removed, `jvp`
  runs through a 24-step CHATS7 chunk and agrees with `grad` (1e-8 relative) and with a
  centred finite difference (0.6 %, as `grad`).
- **Next:** write `tridiag_2eq` with `jax.lax.custom_linear_solve` (forward solve: the
  Fortran block Thomas algorithm, unchanged; transpose solve: today's backward rule;
  the operator `A x` for the coefficient derivatives). Prototype: forward values bit for
  bit (unit system and the CHATS7 chunk), reverse gradients identical to today's
  (difference 0.0 on a unit system; same digits and speed on the chunk), forward mode
  equal to a dense solve to 3e-16, jvp/vjp dot-product test to 2e-16.
- **Source:** maintainer request (2026-11-02, forward-mode sensitivity runs at CHATS).

### O72. JAX 0.10.2 in the environment; reference and workarounds from 0.9.2
- **Closed 2026-11-02** (decision 105): keep 0.10.2; reference re-recorded; O25, O26 rechecked.
- **Kind:** testing / environment · **Target:** now · **Decides:** M
- **What:** the conda environment `/glade/work/linnia/conda-envs/clm-ml-jax` has JAX and
  jaxlib 0.10.2 (installed 2026-11-01 17:37), and Python 3.11. The regression reference
  (`tests/regression/reference/CHATS7_50steps.npz`) was recorded with JAX 0.9.2 (commit
  dc7ac35). On `main`, unchanged code, the bit-for-bit test fails on 67 of 96 fields (largest
  relative difference 1.9e-9, `diagnostics.shair_profile`); the noise-twin test passes on all
  96. The JAX workarounds in CLAUDE.md and the code (O25 CPU gradient crash, O26 compile
  crash, decision 64's scatter rule) were found with 0.9.2 and were not rechecked.
- **Next:** the maintainer decides: keep 0.10.2 (recheck O25/O26, then regenerate the
  reference with `record_run.py --update-reference`, in its own commit) or pin 0.9.2.
- **Source:** found while testing O71 (2026-11-02).

### O73. No CUDA plugin in the environment
- **Closed 2026-11-02:** `jax[cuda12]==0.10.2` installed (maintainer); pinned in `environment.yml`.
  On nodes without a GPU, set `JAX_PLATFORMS=cpu` (the plugin otherwise prints a harmless
  `CUDA_ERROR_NO_DEVICE` traceback at import).
- **Kind:** environment · **Target:** now · **Decides:** M (install)
- **What:** the rebuilt environment (`/glade/work/linnia/conda-envs/clm-ml-jax`, JAX 0.10.2)
  has `jax` and `jaxlib` only; the Phase 6 environment had the CUDA 12 plugin. Without it
  JAX sees only the CPU, so `jobs/grad_gpu.pbs`, `jobs/program_gpu.pbs` and GPU runs
  (global grid, `execution.devices`) do not use the A100s.
- **Next:** install the plugin matching JAX (`pip install "jax[cuda12]==0.10.2"`), then run
  the GPU gradient tier (`jobs/grad_gpu.pbs`) once.
- **Source:** found while closing O72 (2026-11-02).

### O75. `tridiag_2eq`: gradient with respect to only some coefficients
- **Kind:** bug (gradients, latent) · **Target:** after 8 · **Decides:** I
- **What:** `jax.grad` of `math.py::tridiag_2eq` with respect to one coefficient array, the
  others held constant, raises inside JAX's `custom_linear_solve` (an `AssertionError` in its
  transpose rule for `a1` alone, a `TypeError` in its JVP for `d1` alone; JAX 0.10.2). With
  all coefficients differentiated together, as the model always does, both modes work and
  are tested (`test_processes_math.py`). Not diagnosed: seen while writing the decision-117
  test, with and without written-out loops. It would matter if a caller ever passed a
  constant coefficient array.
- **Source:** GPU step 2a, 2026-11-13 (`gpu_progress.md`). Numbered O74 at first, a number
  already taken by "Compsets separate from the grid"; renumbered O75 on 2026-11-14.

### O78. XLA abort while writing the compilation cache
- **Kind:** robustness · **Target:** after 8 · **Decides:** I
- **What:** with an empty compilation cache, the pytest process of the CPU gradient tier
  aborted ("Fatal Python error: Aborted" in `jax._src.compilation_cache`, inside
  `executable.serialize()`) when `tests/test_gradient_accuracy.py` compiled a chunk after
  `tests/test_differentiability.py` had run in the same process (3 of 3 times, 2026-11-14).
  Alone, or with the program already cached, it passes. Not diagnosed (compare O26).
- **Now:** `tests/gradient_tier.py` and `jobs/grad_gpu.pbs` run one pytest process per
  test file (13 pass, cold cache).
- **Source:** gradient accuracy round 4 (`gradient_progress.md`).

### O79. NaN parameter gradients where leaf water potential is positive
- **Closed 2026-11-14** (decision 121): no water stress at psi_l ≥ 0; forward values and the
  regression reference unchanged; the cerrado box has no NaN.
- **Kind:** science issue (differentiability) · **Target:** now · **Decides:** M
- **What:** `fpsi = 1 / (1 + (psi_l/psi50)^shape_gs)` (`photosynthesis.py`; Fortran
  `MLLeafPhotosynthesisMod.F90` line 438). With dew, leaf water potential rises above zero
  (seen: up to +0.03 MPa before dawn in 9 of 18 patches of a cerrado box, 1 January 2000);
  the base is then negative, the derivative with respect to `shape_gs` is NaN, and with it
  the gradient of every parameter, for the rest of the chunk. The forward run is finite
  only because 40 is a whole number: a non-whole `shape_gs` would give NaN forward values.
- **Proposed:** no water stress at psi_l ≥ 0, `(max(psi_l/psi50, 0))^shape_gs`: forward
  values unchanged for the default parameters (to be confirmed bit for bit), derivatives 0
  instead of NaN. A modelling choice: the maintainer's decision.
- **Related, not proposed now:** leaf water potential above zero under dew
  (`plant_hydraulics.py::leaf_water_potential`, as Fortran).
- **Source:** gradient accuracy round 4 (`gradient_progress.md`).

### O77. Two-stream `avmu` for a negative leaf angle index
- **Closed 2026-11-14** (decision 120): phi2 is used with its sign, as Fortran; CHATS7 and
  the regression references are unchanged.
- **Kind:** science issue (bug, forward model) · **Target:** now · **Decides:** M
- **What:** `solar_radiation.py::canopy_optics` guards φ2 with `max(φ2, 1e-10)` in the
  average inverse diffuse optical depth `avmu`. φ2 is negative for χ_l < 0, so for the five
  PFTs with χ_l = −0.3 (`c3_arctic_grass`, `c3_non-arctic_grass`, `c4_grass`, `c3_crop`,
  `c3_irrigated`) `avmu` is 0.757 instead of 1.077 and carries amplified rounding noise.
  Fortran CLM-ml v2 and CTSM use φ2 as it is. CHATS7 and all trees and shrubs (χ_l ≥ 0.01)
  are not affected.
- **Size:** the CHATS7 patch run as `c4_grass`, one day, with a signed guard: day-mean GPP
  5.9 → 10.5 µmol m⁻² s⁻¹, latent heat 61 → 77 W m⁻², ground heat flux 30 → 5 W m⁻².
- **Next:** the maintainer's decision; proposed: guard only against φ2 = 0, keeping its
  sign (as Fortran computes). Then the 1° regression references that hold grass or crop
  patches are regenerated.
- **Source:** gradient accuracy round 3, 2026-11-14 (`gradient_progress.md`): finite
  differences with respect to the leaf angle index did not converge.

### O76. Gradients: speed, then quality and accuracy
- **Kind:** performance / robustness (gradients) · **Target:** after 8 · **Decides:** M
- **What:** the maintainer's use is sensitivity experiments (parameters, states, forcings),
  at a tower first and globally later. Speed first, then the quality and accuracy of the
  gradients (zeros, NaNs, agreement with finite differences). Branch `gpu_grad` (from
  `gpu_opt`); log `gradient_progress.md` (git history).
- **Round 1 (2026-11-14, measurements only):** the gradient timings up to 2026-11-13 were of
  the second call, which is not steady (decision 118). Steady state: a tower on the CPU runs
  forward at 9.3 ms per step, one forward-mode derivative at 17, the reverse-mode gradient
  at 48; on an A100 the gradient is 3 times faster with the loops written out (219 ms per
  step) than with loops (659), not slower.
- **Round 2 (2026-11-14, measurements only):** over a CHATS7 day no NaN and reverse equal
  to forward mode, but AD is off against finite differences at stable-night, sunrise and
  strongly unstable steps (parameters 0.1–9 %, at single steps more) and by half for
  `gs_min`. Causes: the Obukhov solver's slope is a finite difference with a fixed 1 m step
  (wrong when |L| is ~10 m); `gs_min` passes through `stop_gradient` where the WUE
  optimization has no root. A prototype of both corrections (forward values bit for bit
  the same) brings every parameter derivative within 6e-5 of finite differences. **Both
  corrections made (decision 119)**, with unit tests and `tests/test_gradient_accuracy.py`.
- **Round 3 (2026-11-14):** the check passes for Medlyn, Ball-Berry, a coarse layer grid
  (36 padding slots) and invented rain and snow; the air-temperature leftover was the finite
  differences (corners of the model in the unstable afternoon). The C4 grass case found a
  forward-model error: O77, fixed (decision 120).
- **Round 4 (2026-11-14):** two boxes of real 1° patches. Great Plains in winter (21
  patches, LAI 0.00-0.85): no NaN, all parameter derivatives within 1.3 % of finite
  differences. Cerrado in the wet season (18 patches): 9 sound, 9 with NaN gradients: O79,
  fixed (decision 121): no NaN, AD is the local slope everywhere looked at.
- **Rounds 5-11 (2026-11-15/16):** decisions 122 and 123; over 30 days two defects are
  left, the water stress and the Obukhov length, both taken from the start of a stage.
  Prototypes in scratch (a consistent forward form of the water stress; derivative-only
  forms of both), none adopted. Summary at the top of `gradient_progress.md`.
- **Rounds 12-13 (2026-11-16):** the derivative of L without the air of the stage's start
  is free but biased by 5-20 % (not used); round 11's treatment as a derivative rule,
  blended by the loop's gain, with round 10's water stress: forward unchanged, gradient
  1.8 times, 30-day means within 7 % (Great Plains) and 12 % (cerrado). **Decision 124**
  (the water-stress derivative adopted, the Obukhov rule a setting, off by default) is
  **on hold** since the same day: a general solution is looked for first.
- **Rounds 14-15 (2026-11-16):** other Runge-Kutta schemes do not solve it; an implicit
  derivative over the stages is general and bounded at the exact gradient's cost, but
  biased in the morning transition and worse than rounds 10 + 13 over 30 cerrado days;
  the checkpoint on the sub-step costs a factor 6 in gradient time on a box of 18 patches.
- **Round 16 (2026-11-16):** on a GPU that checkpoint costs no time and saves a factor 5 in
  memory (4 096 patches do not fit on an A100 without it): **decision 125**, the setting
  `numerics.checkpoint_substeps` follows the device. The candidate of round 15 (exact
  derivative where the time stepping is stable, implicit where not) is exact on CHATS7
  and bounded in the cerrado but leaves three Great Plains patches exploding (prototype,
  not adopted).
- **Round 17 (2026-11-16, prototypes in scratch):** the consistent forward forms. The
  water stress with a faster solver costs 1.23 times forward and gives exact derivatives;
  the Obukhov length solved together with the stage's canopy-top air gives bounded,
  accurate derivatives but costs 4.6 times forward (2.3 at the very least), far above the
  1.5 of the working rules. No general or exact affordable solution exists as far as
  looked (rounds 14-17).
- **Round 18 (2026-11-16): decision 124 built** (maintainer): the derivative-only rules,
  `numerics.water_stress_derivative: stabilized` (default) and
  `numerics.obukhov_derivative: stabilized` (`exact` by default); forward bit for bit. A
  detector of unreliable gradients was left out (O80).
- **Open:**
  - the derivative rules are tested for one parameter (`iota`), latent heat, two 1°
    boxes, one month each; other parameters, states, forcings, seasons and regions are
    not; the blend's gains (-1 to -2) are not tuned; a cheaper Obukhov rule;
  - new feedbacks of the same kind get a rule when they show up (O80: how to notice);
  - the 1° check repeated in other seasons and regions, and for state and forcing
    derivatives;
  - which mode to support and tune: forward mode (every output, a few inputs; 88 ms per
    step for all 27 parameters on the CPU) or reverse mode (one number, every input);
  - the checkpoint layout as a setting (the step is computed three times for a gradient;
    without checkpoints the CPU gradient is 16 % faster and needs ~6 times the memory per
    step);
  - GPU measurements of checkpointing and of batched forward mode;
  - a jitted derivative (`jax.jit(jax.grad(...))`, `jax.jit(jax.jvp(...))`) of
    `Model.run_chunk` as the very first call on a model fails with a tracer error
    (`driver.output_shapes` fills its host cache inside the trace); it works after one
    plain call;
  - the CPU gradient with `numerics.solver_loops: unrolled` (not the default) ended without
    a result or a message; not investigated.
- **Source:** maintainer, 2026-11-14.

### O80. A detector of unreliable gradients (idea, not built)
- **Kind:** robustness (gradients) · **Target:** after 8 (idea) · **Decides:** M
- **What:** the derivative rules of decision 124 treat the two feedbacks that were found
  (water stress, Obukhov length). More of this kind are expected in other processes,
  parameters and regimes, and no general fix was found (O76, rounds 14-17). The idea
  (2026-11-16, maintainer: left out for now, documented): a general alarm instead of a
  general fix, in two parts. (a) A reliability flag in the output, per patch and record:
  water stress active; the Obukhov length changed sign between the stages of a sub-step
  (or the loop's gain was below -1): a sensitivity map then shows where a derivative is
  approximate. (b) A check on the host after each chunk, like the conservation checks:
  patches whose step derivatives exceed a threshold are reported (the probes use
  |d latent heat / d (relative change of iota)| > 1e4 at a step), so that an unknown
  feedback shows up as a named patch instead of a silently wrong sensitivity.
- **Not designed:** the threshold and its scaling per output and input; how a
  reverse-mode gradient (one number for all steps) exposes a growing step derivative
  (forward mode has it per step); the cost; where the flag is recorded (a diagnostic of
  the step, as `Diagnostics.balance_error`). A probe first.
- **Until then:** check a new case against finite differences of time means
  (the probe `gradbox.py`: `gradient_progress.md`, "How to measure").
- **Source:** maintainer, 2026-11-16; `gradient_progress.md` round 18.

### O81. The consistent forward forms as settings (prototypes, not built)
- **Kind:** science / gradients · **Target:** after 8 (idea) · **Decides:** M
- **What:** the derivative rules of decision 124 are the affordable approximation. The
  exact alternative changes the forward model: the two lagged quantities solved together
  with the stage, so that the model no longer overshoots and its exact derivative is
  usable. Prototyped in round 17 (`$SCRATCH/clm-ml-jax/trees/cons`), not built
  (maintainer, 2026-11-16: document only). Over 30 days they give clearly better
  derivatives than the rules: cerrado January 14 patch-days more than 5 % off instead of
  168 (of 522; worst patch 5.5 % instead of 11.4 %), Great Plains July every patch within
  0.2 % instead of 6.2 %.
  - *Water stress* (the leaf water potential the stress reads solved with its own
    transpiration, a bracketing solver): 1.23 times forward, 1.13 times the gradient;
    forward results change slightly (Great Plains 30 days -0.09 W m-2 latent heat).
    Ready to be built as a setting if wanted.
  - *Obukhov length* (solved together with the stage's canopy-top air): 4.6 times forward
    with 14 iterations, which are not enough (22 are; a twin run 29-46 W m-2 apart at a
    step with 14); about two stages' worth of the cost is unexplained; forward results
    change more (CHATS7 day -0.5 W m-2 latent heat). Needs another round before it could
    be a setting, and cannot meet the 1.5 times of the working rules.
- **When:** if the accuracy of the rules (about 10 % on monthly means, a third of the
  daily means more than 5 % off where stability flips often) limits an experiment.
- **Source:** `gradient_progress.md` round 17; maintainer, 2026-11-16.

### O90. Continuing a run from its end-of-run restart does not reproduce the longer run
- **Kind:** behaviour to decide · **Target:** after Phase 10 · **Decides:** M
- **What:** the forcing within a step is interpolated between the step before, the step
  and the step after. At the last step of a run there is no step after, so its own
  forcing is repeated (`forcing.chunk_run_steps`; Fortran: `itim_next = min(itim+1, ntim)`).
  The last step of a 1-day run therefore differs from step 48 of a 2-day run, and a run
  continued from the 1-day run's end-of-run restart differs from the uninterrupted 2-day
  run from there on. Restarts written during a run (at month or year boundaries) are not
  affected: resuming from them is bit for bit (`tests/regression/test_restart.py`,
  `test_predicted_soil_water.py`).
- **Measured (2026-11-25, CHATS, prescribed soil water):** latent heat flux of step 48
  191.06 W m⁻² in the 1-day run, 195.28 in the 2-day run; the continued run differs by up
  to 4.3 W m⁻² on the second day. Predicted soil water gives the same differences.
- **Options:** leave it (it is Fortran's rule, and a run meant to be continued can be
  one run with restarts); or read the next forcing record at a run's last step when the
  file has one, which changes the last step of every run (the regression reference too).
- **2026-12-17 (Phase 17):** not fixed for 1.0.0; documented as a known issue (maintainer;
  decision 236 withdrawn). A fix needs both ends: the last step reading the next record when
  the file has one, and a run started from a restart reading the previous record (tower and
  grid readers, the CLM history indexing). Workaround for users: one run with restarts
  written during it (`execution.restart_every`), which resume bit for bit.
- **Source:** Phase 10 step 10.6, the restart test of predicted soil water, 2026-11-25.

### O91. The comparison with Fortran over May 2007 fails in one column
- **Closed 2026-12-19** (decision 251): at 43ffd8f the column correlates at 0.999908 and all
  12 checks of the comparison pass (with the test corrected, decision 250).
- **Kind:** bug or known difference, not diagnosed · **Target:** after Phase 10 · **Decides:** M
- **What:** `tests/test_fortran_python_comparison.py` (slow; `configs/chats7_may2007_fortran`)
  fails `test_correlation[aux]`: the leaf water potential of the top layer (third data
  column of `aux.out`, written with three decimals) correlates with Fortran's at 0.999896,
  below the required 0.9999. Every column is within 2.5 %, and every other column passes.
- **Not from Phase 10:** `main` (a77c4f6) gives 0.999854 for the same column, and fails a
  second one (the latent heat of evaporating intercepted water, 0.9968), which the
  correction of the interception (decision 146) brought above 0.99999. So the test has
  failed since some earlier change; when it last passed was not looked for.
- **Where:** 23 of 1 488 steps differ by more than 0.01 MPa, in the afternoons of 7, 13,
  19 and 21-23 May (17 to 24 h UTC), by up to 0.17 MPa (-1.80 against Fortran's -1.64 on
  23 May 20:00), with the top leaves near their minimum water potential. The mid-canopy
  leaf water potential and all fluxes agree at those steps.
- **Next:** find the change that introduced it (bisect the May 2007 run), then decide
  whether it is a defect or a recorded departure (for example the wetted fraction or the
  minimum plant area, which this configuration sets as Fortran).
- **2026-12-03 (Phase 13, decision 168):** the column is below 0.9999 at Phase 8a (`e915db1`,
  0.999862) and on `main` (0.999854), and Phase 5's and Phase 6's logs already record 0.99984
  (`git show 7b08168`). The original translation passed: its own May 2007 outputs, committed
  in March 2026 (`94e1ba6`, `src/output_files/JAX_outputs_05_2007_31days`), correlate at
  0.999979 in this column and at least 0.999979 in every flux column. So the drop came in
  the modernization's Phases 1-5 (2026-10). A rerun of the original code (commit `92f85ba`)
  takes 10 s per step (4 hours for May) and was stopped at 88 % with its output unwritten.
- **2026-12-17 (Phase 17, decision 231):** not pursued; documented as a known limitation, no
  longer a blocker of 1.0.0. A bisection was started and stopped by the maintainer; three
  commits had finished (aux column 3 against Fortran, steps over 0.01 MPa): `f0907cc`
  0.999807 (30), `73de42e` 0.999726 (177), `76bd620` 0.999694 (181). Scripts and runs in
  `/glade/derecho/scratch/linnia/phase17/o91/`.
- **2026-12-17, the Fortran against itself:** CLM-ml v2's Fortran (gbonan/CLM-ml_v2.CHATS at
  `8d1cc40`, built on Derecho with nvfortran 25.9 and the repository's Makefile flags) run for
  May 2007 differs from the Fortran output the comparison uses (`tests/fortran_output_files`,
  identical to the output files in the Fortran repository) in the same column: 11 values of
  `aux.out`, up to 0.199 MPa in the top-layer leaf water potential, correlation 0.99992; every
  other `aux` column within 0.001. So that column is sensitive to the compiler and round-off in
  the Fortran itself, by as much as the JAX translation differs from it.
- **Left:** `tests/test_fortran_python_comparison.py` still fails this column; the
  maintainer decides how the test records it (see Phase 17).
- **Source:** Phase 10 step 10.8, 2026-11-25.

### O92. A run stops at the first 31 December
- **Closed 2026-11-25** (decision 149): where the calendar day at a step's end is below the
  one at its start, the end is the start plus a step. This also corrects the first step of
  31 December of a leap year (the Gregorian calendar day falls from 366.0 to 365.04; the
  forcing of that one step was extrapolated by 12 steps), not seen when this was written.
  The text below is the diagnosis as written.
- **Kind:** bug · **Target:** before any run across a new year · **Decides:** M
- **What:** the forcing within a step is interpolated in time around the step's middle,
  taken as the mean of the calendar days at the step's start and end
  (`step.interpolation_days`: `0.5 * (calday + calday_beg)`). For the step from 31
  December 23:00 to 1 January 00:00 these are 365.96 and 1.0, so the middle is day 183.5
  and the sub-steps (days 365.96 to 366) lie 4 380 steps beyond it: the forcing is
  extrapolated by 4 380 times its change to the next record (air temperature 289.4 K, next
  record 0.05 K lower: 70 K). The run stops with "unhealthy model state" after that chunk.
  Fortran CLM-ml has the same formula; its runs do not cross a new year.
- **Who is affected:** any run that continues past 31 December with `interpolation:
  three_point` (the default), tower or grid, prescribed or predicted soil water. A run
  that ends at 1 January 00:00 is not affected (its last step repeats its own forcing as
  the next record, so the extrapolated change is 0; O90).
- **Measured (2026-11-25, US-MMS):** December 2010 to January 2011 stops after the
  December chunk with air at 70.7 K and soil at -419 K, with prescribed and with
  predicted soil water; December 2010 alone, and October to December 2010, run.
- **Proposed correction (not made):** the step's middle as the day at its start plus half
  a step (or the end's calendar day raised by the year's length when it is below the
  start's). The second form leaves every other step bit for bit; a test of a run across
  1 January.
- **Source:** Phase 10 step 10.8 (the five-year run at US-MMS), 2026-11-25.

### O93. CLM-ML's transpiration hardly responds to the 2012 drought at US-MMS
- **Closed 2026-12-04** (decision 180): the maintainer: the GPP difference is expected (the
  stomata and xylem are CLM-ml's); CLM's roots stay the default. The text below is the record.
- **Kind:** science question · **Target:** after Phase 10 · **Decides:** M
- **What:** in July 2012 CLM's latent heat falls to 59 W m⁻² (from 96 in June); CLM-ML's
  stays at 92, with CLM's soil water and with its own predicted soil water alike: the
  soil water stress factor (`btran`) is 1 throughout, and the drought acts only through
  the leaf water potential. With predicted soil water the trees take 447 mm from May to
  September against CLM's 382, and the soil ends 54 mm drier than CLM's (0.215 against
  0.264 m³ m⁻³ at 1 m). Related: the daytime latent heat bias (O62).
- **Not a defect of the hydrology:** drainage, water table and pond equal CLM's
  (decision 148).
- **Next (the maintainer's):** comparison with the tower's measured fluxes and soil
  moisture, which this phase left out (decision 136); the plant hydraulic parameters of
  this forest (CLM6 defaults are used).
- **Diagnosis (probes of 2026-11-25, no code change):** in July 2012 CLM's root zone
  (0.05 to 0.7 m) is at −1.5 to −1.7 MPa, and so is CLM-ML's (the same water). CLM-ML's
  leaves see a soil water potential of −0.53 MPa at midday: the potential is weighted by
  what each level can supply (`plant_hydraulics.soil_resistance`, Bonan et al. 2014 eq.
  A27), so the wet levels below 1 m dominate. The leaf water potential at the canopy top
  is then −0.8 MPa on average and −1.27 at the lowest, and stomata close only near
  ψ₅₀ = −2.3 MPa (exponent 40: almost a threshold). CLM's stress curve is gradual (ψ₅₀ =
  −2.65 MPa, exponent 3.95) and its xylem loses conductance as it dries; CLM-ml's plant
  conductance is constant.
- **One parameter at a time does not give CLM's response** (May-September 2012, predicted
  soil water; latent heat June → July, W m⁻²): CLM 96 → 59; default 109 → 92; ψ₅₀ −1.2:
  85 → 57; plant conductance 2: 101 → 85; root resistivity 100: 87 → 70; exponent 4:
  101 → 86. The changes that lower July lower the wet months as well (May: 89 and 87
  against CLM's 101).
- **2026-11-25, decision 150 (branch `phase11/drought_response`):** with predicted soil
  water the levels are weighted by conductance, and root redistribution is a switch.
  July latent heat 81 W m⁻² with redistribution, 70 without (CLM 59; before 92); July
  GPP 8.0 and 7.5 µmol m⁻² s⁻¹ (CLM 4.4). Still open: the response remains weaker than
  CLM's, most of all in GPP and with redistribution on. Candidates not built: a gradual
  stomatal curve (exponent 40 against CLM's 3.95), xylem that loses conductance as it
  dries, CLM's root conductance (small for deep roots); a target from the tower's
  measurements.
- **2026-11-25, decision 151:** CLM's root conductance (`soil.root_conductance: clm`) and
  CLM's fine root biomass (`soil.root_biomass: from_leaf_area`) as options. With CLM's
  roots the latent heat follows CLM through the drought (July 55 W m⁻² against 59, the
  five months 3 to 6 W m⁻² below CLM; transpiration 366 against 382 mm). What remains:
  July GPP falls less than CLM's (6.4 against 4.4 µmol m⁻² s⁻¹): the stomata and the
  xylem are still CLM-ml's. Not run yet with CLM's roots: the five years, the globe.
- **Phase 11 closed 2026-11-25** with this item open. What remains is the maintainer's:
  whether CLM's roots become the default of predicted soil water; the GPP response (a
  gradual stomatal curve, xylem that loses conductance as it dries); a target from the
  tower's measurements. CLM's root conductance is tested against its formulas written
  out from the Fortran source, not against running Fortran (the routine is inside
  `PhotosynthesisHydraulicStress`, which the harness cannot call).
- **Source:** Phase 10 steps 10.1 and 10.8; decision 148 (the US-MMS experiment folder is
  not in the repository: `git show 89c2712:experiments/us_mms_2012/README.md`).

### O94. CLM's phase change overshoots where a level freezes to its supercooled water
- **Closed 2026-12-04** (decision 180): CLM's scheme is kept, with the stabilized derivative
  rule as the default. The text below is the record.
- **Kind:** science question · **Target:** after Phase 12 · **Decides:** M
- **What:** `Phasechange_beta` takes the liquid water that may stay unfrozen at the
  temperature *before* the change, freezes the rest, and then warms the level with the heat
  of fusion. The level ends warmer than its liquid water allows, cannot melt below 0 °C,
  and waits a step before it freezes again. The temperature after has the slope `1 − gain`
  with respect to the temperature before; `gain` (heat of fusion of the supercooled water's
  change per degree over the heat capacity) is above 2 from 0 °C to about −1.5 °C in loam
  and clay. The translation is CLM's, to round-off (decisions 159, 162).
- **Measured (sequences of decision 162):** two runs that start 1e-12 apart differ by up to
  0.7 % in a level's ice and 1e-2 K while a clay freezes, and agree again afterwards;
  exact derivatives reach 1e21. A run with freezing soil cannot meet the noise-twin
  tolerance of the regression policy (4e-11).
- **Now:** forward values are CLM's. Derivatives use a stabilized rule by default
  (`numerics.phase_change_derivative`, decision 163): bounded, within 25 % of finite
  changes of the sequence means.
- **Option not built:** a phase change in which the liquid water left is the supercooled
  water of the temperature *after* the change (one equation per level, the root that the
  stabilized rule already finds). No overshoot, a stable derivative that is the exact one,
  energy conserved as now; but not CLM's scheme, so results would differ from CLM's by the
  size of the overshoot. A science change: the maintainer's.
- **Source:** Phase 12 step 12.5, 2026-11-26; `tests/fortran_validation/
  test_golden_frozen_sequences.py`.

### O95. Padding with predicted soil water: equal to round-off, not bit for bit
- **Kind:** robustness, diagnosed · **Target:** the maintainer's choice · **Decides:** M
- **What:** a tower run with two padding patches on a padding gridcell (`execution.
  patch_count`, `gridcell_count`) gives the unpadded run's results bit for bit with
  prescribed soil water (`tests/regression/test_patch_padding.py`). With predicted soil
  water the fluxes of the first step already differ by 1e-13 (relative), with or without
  `soil.freeze_thaw`; the differences stay at round-off size (1e-11 in sensible heat after
  a day). The padding does not leak into the results; the arithmetic differs in the last
  digit.
- **Likely cause (not confirmed):** sums over the soil levels written as `jnp.sum`
  (`plant_hydraulics.root_zone`, the water balance), which a batch adds in another order
  than a single column; the hydrology's own sums are sequential.
- **Found:** Phase 12 step 12.8, while testing padding with freezing soil
  (`tests/regression/test_frozen_soil.py`, which compares to round-off).
- **Diagnosis (Phase 13, 2026-12-03, probes in `/glade/derecho/scratch/linnia/tmp/p13/`,
  no code change):** the likely cause above is ruled out. At the first step (CHATS,
  predicted soil water, without freezing) 45 outputs differ by 1e-11 to 1e-13 (relative),
  but the initial state, the constants and the soil water potential the canopy sees are
  identical; the first differences are inside the canopy's sub-steps (leaf sensible heat),
  whose code is the same with prescribed soil water, which is bit for bit under padding.
  `root_zone_by_conductance` and `soil_resistance` compiled alone give the same bits for one
  column and for a batch of four; the Richards solver already runs its fixed-length loop.
  So the difference comes from how XLA compiles the whole step for the two batch sizes
  (fusion of the canopy's arithmetic with the larger program), not from an order of sums in
  the model's code. Not fixed: a fix would mean controlling XLA's fusion (or making each
  sum and product order-independent), out of proportion to a 1e-13 effect; padded runs stay
  equal to round-off, as tested.

### O96. CLM's excess ice melt counts the melt twice when a level's own ice runs out
- **Closed 2026-12-04** (decision 180): kept as CLM has it. The text below is the record.
- **Kind:** science question (possible defect in CLM) · **Target:** after Phase 13 · **Decides:** M
- **What:** in `Phasechange_beta` (CTSM 5.4), once a melting level's own ice is gone, its excess
  ice melts by `xm2 = xm − h2osoi_ice`, and `h2osoi_ice` is then 0, so by the whole step's melt
  `xm`, though part of `xm` already melted the level's own ice. More ice melts than the heat
  allows; the heat left over is negative and cools the level below freezing; energy is
  conserved. `xm − wice0` (the melt left after the own ice) looks intended.
- **Measured (CLM's Fortran, the 320 golden cases of decision 175):** in 236 levels both melt
  in one step; 206 end below freezing (down to −22 K in idealized cases); the extra melt is
  4.4 kg m⁻² (median).
- **Now:** CLM's arithmetic (decision 175).
- **Options:** keep CLM's; or melt the excess ice by what is left (`xm − wice0`), a departure
  from CLM; or ask CTSM's developers.
- **Source:** Phase 13 step 13.4, 2026-12-03.

### O97. Which CLM restart starts the globe
- **Deferred 2026-12-04** (decision 180): the restart stays on scratch for now.
- **Kind:** maintainer decision · **Target:** Phase 13 · **Decides:** M
- **What:** decision 172 chose CTSM's `initdata` restart `ctsm53n04ctsm52028_f09_g17_
  BgcCrop_exice_hist.clm60.r.2000-01-01.nc` (permanent storage). Its land mask is older than
  the grid's (the grid takes `landmask` from the history of `wetlands.n04.ctsm5.4.044_
  f09BgcCrop_flat_174_Hist`): 452 of the 14 346 gridcells (2 116 patches, 3 %; coastal, median
  land fraction 6 %) have no column in it, and a run from it stops with an error naming them.
- **Options:** (1) copy a restart of the CLM run the grid uses (`rest/1995-01-01-00000` or
  `2005-01-01-00000`, 12 GB, on scratch) to permanent storage and start from it: every
  gridcell matches, same CTSM version as the soil histories (decision 177 used 1995);
  (2) keep the `initdata` file and start the 452 gridcells from monthly means (a code change;
  a mixed start); (3) the scratch restart as it is (may be purged).
- **Recommendation:** (1).
- **Source:** Phase 13 step 13.6, 2026-12-03.

### O98. Gradient windows with the defaults of predicted soil water or with excess ice
- **Deferred 2026-12-04** (decision 180): documented as it is; to come back to later.
- **Kind:** robustness, diagnosed · **Target:** the maintainer's · **Decides:** M
- **What:** the review (decision 178) asked for a gradient test with the defaults (CLM's
  roots, freezing) and excess ice. In the cold CHATS windows of
  `test_gradient_accuracy_frozen_soil.py`, exact forward derivatives disagree with central
  finite differences: with CLM's roots and no excess ice the thawing morning agrees and the
  freezing night does not (derivatives of 1e2-5e4, finite differences changing sign between
  steps of 1e-5 and 2e-5: the signature of O94); with excess ice both windows disagree by
  factors of 1.2-3 (mostly with respect to porosity, ice and liquid water at the start).
- **Next:** compare the exact with the stabilized rule in these windows (they are equal
  unless a level freezes down to its supercooled water); if they differ, choose windows
  without that freezing or compare the stabilized rule as the three-day test does; if they
  do not, look for an error in the derivative with excess ice.
- **Diagnosed (probes 2 and 3, same folder, no code change):**
  - *CLM's roots, no excess ice, freezing night:* the exact and stabilized rules differ (38
    entries, up to 123 %): a level freezes down to its supercooled water. O94; the window is
    unsuitable for exact derivatives with these settings (test design).
  - *With excess ice (either roots):* the two rules are identical (not O94), and the
    derivative is right: sweeping porosity over ±1e-4 (relative, 81 points) the outputs have
    no jumps but their local slope changes all along the sweep (phase-change heat −1.6 to
    +5.9; ice at the end −0.26 to +0.20); the exact derivative is the local slope at the
    centre. The forward model with excess ice in freezing soil is piecewise, with many small
    kinks; a finite difference of 1e-5 crosses several. Without excess ice the same sweep is
    smooth (exact derivative = fitted slope to 6 digits).
- **The switch (probe 4, 2026-12-03):** the level just above the first level with excess ice
  (the 6th, 0.32-0.48 m) is held exactly at saturation: the excess ice below fills the pores,
  water perches on it, and CLM's hard caps hold the level brim-full. As porosity moves by
  1e-6 (relative) the caps switch on and off at one step or another: the saturation cap of
  the thermal conductivity (`min(1, satw)`) flips beside every kink (20 of 20 in the thawing
  morning, 17 of 17 in the freezing night); the likely others are the overflow of water
  above the pore space in the drainage (`min(eff_porosity dz, liq)`) and the perched water
  table at 90 % saturation (not separated by the probe). Nothing else changes state: no
  level freezes or thaws, none sits at 0 °C, none is at its supercooled limit, the Richards
  sub-steps and the frost and water tables do not change.
- **Built (decision 179):** probe 5 separated the caps: softening the overflow of water above
  the pore space (drainage step 3) removes the kinks, the conductivity's cap does not matter.
  `numerics.soil_overflow_derivative: smoothed` (default) gives that limit's derivative a
  rounded corner; with it the derivatives follow the trend of the forward values (within
  25 % for 95 % of the entries, at most about 3 times off).
- **Still off with the smoothed rule (probe 6, 2026-12-03):** the largest differences from
  the trend (least-squares slope over ±1e-4 relative changes; 8 inputs × 7 outputs per
  window), all through the soil's water and ice:

  | Window | Derivative | Smoothed | Trend | Exact |
  |---|---|---|---|---|
  | thawing morning | ice at the end / porosity | −0.036 | +0.025 | +0.189 |
  | thawing morning | phase-change heat / porosity | +2.14 | +1.10 | −1.49 |
  | thawing morning | ice at the end / liquid water at the start | −0.105 | −0.133 | |
  | thawing morning | phase-change heat / ice at the start | +2.79 | +3.29 | |
  | freezing night | liquid water at the end / porosity | +0.060 | +0.014 | −0.183 |
  | freezing night | ice at the end / porosity | +0.118 | +0.164 | +0.360 |
  | freezing night | phase-change heat / porosity | −2.29 | −3.15 | −6.86 |
  | freezing night | phase-change heat / ice at the start | −2.83 | −2.31 | |

  The derivatives with respect to porosity are the worst, and one has the wrong sign (a small
  one: ice at the end on the thawing morning). The smoothed rule is much nearer the trend than
  the exact one in each case, and right in sign in all but that one.
- **Likely reasons (not separated):** porosity moves the limit itself (the level's capacity),
  not only the water against it, and enters the other switches of a brim-full level that the
  smoothing does not touch: the perched water table, found where saturation crosses 90 %
  (`perched_water_table`, by interpolation between levels); the ice fraction and effective
  porosity (`min(watsat, ice volume)`, `max(0.01, watsat − ice volume)`); the supercooled
  water (proportional to porosity) in the phase change. A trend over ±1e-4 also includes
  curvature that a derivative at one point does not see.
- **What it means for use:** forward values are unaffected. Gradients with respect to
  porosity (and to the water and ice at the start) in freezing soil with excess ice are
  indicative within a factor of about 3, occasionally of the wrong sign when small; the
  other inputs (hydraulic conductivity, `b`, suction, ice impedance, Vcmax) follow the trend.
  For a calibration of porosity in permafrost, check gradients against finite changes of the
  size the calibration will take.
- **Next, if wanted:** a probe softening each of the remaining switches in turn (as probe 5
  did for the overflow), to see which carries the porosity derivatives.
- **Open:** whether that matters for calibration in
  permafrost (the maintainer's); a gradient test of the defaults in windows where it can be
  compared (e.g. a thaw, or without excess ice outside a freezing night).
- **Source:** probes `/glade/derecho/scratch/linnia/tmp/p13/graddef/probe*.py`, 2026-12-03.

### O113. CI fails on every run
- **Kind:** bug (testing) · **Target:** Phase 17 · **Decides:** I (the approach: decision 228)
- **What:** no CI run has passed since 2026-12-04 (`main`, every phase branch); the weekly
  suite fails too. From the job results (the logs need the maintainer's login): `jax>=0.10.2`
  gives Python 3.12 jobs JAX 0.12.1 (0.10.2 is the last JAX for Python 3.11); the Fortran
  validation and the regression fail at random on Python 3.11 too (GitHub's processors are not
  Derecho's); the coverage job fails on every run: `pytest.ini` adds `--no-cov`, pytest-cov
  warns that coverage is disabled and `filterwarnings = error` turns the warning into a failure
  (reproduced on Derecho, 2026-12-17).
- **The logs (2026-12-17, run of `main` fb0c41b):** Python 3.11 (JAX 0.10.2) and coverage:
  the soil-water golden test, lane 158, a column with no water whose round-off differs
  (decision 229). Python 3.12 (JAX 0.12.1): the free-running frozen sequence 1, 0.12 K at step
  99, where starts 1e-12 apart spread by 0.075 K (CLM's phase change amplifying round-off, O94;
  on Derecho with 0.10.2 the sequence equals the Fortran to 6e-14 K). Regression: 58 failures,
  all `test_bit_identical_to_reference`, differences 1e-16 to 5e-10 relative (decision 228).
- **Done:** JAX pinned in CI; the coverage commands fixed; `CLM_ML_BIT_FOR_BIT=0` on GitHub
  skips the bit-for-bit test; the soil-water floor (decision 229).
- **Next:** a CI run of the branch (a draft pull request) to confirm; close this item then.

### O114. Derivatives of the new physics tested in narrow windows
- **Kind:** robustness (gradients) · **Target:** Phase 17 · **Decides:** M
- **What:** `tests/test_gradient_accuracy_{soil_water,frozen_soil,snow,bare}.py`: forward
  mode over 10 steps against central finite differences, at CHATS7 or CHATS7 18 K colder;
  reverse mode over days checked against finite differences for soil water only (snow and bare
  ground: finite and non-zero); the snow and bare tests take the exact table and phase-change
  rules, not the defaults; a subset of the parameters; routine-level derivative tests not
  known for every routine. Being right is not enough for calibration: a derivative can be
  exact and zero across a threshold, unbounded, or growing with the window (2026-12-18).
- **Next:** `release_plan.md` step 17.5, with its usefulness diagnosis (decision 241). First
  probe: US-UMB snow, `/glade/derecho/scratch/linnia/phase17/usefulness/`.
- **Found (2026-12-18):** the grain growth table's interpolated derivative was tens of times
  too large and of the wrong sign; it is now zero, not an option (decision 242). Still open at
  US-UMB: the melt window's derivatives across the date the snow disappears (a switch no
  derivative sees), to be re-classified with the new default.

### O116. CLM-ml v2's canopy routines without golden tests
- **Kind:** robustness (testing) · **Target:** Phase 17 (decision 230) · **Decides:** M
- **What:** found 2026-12-17: of CLM-ml v2 only the helpers have golden JSON (made in May 2026,
  `df6e299`, with Fortran test programs not in the repository); leaf photosynthesis, the
  stomatal optimization, leaf water potential, two-stream and Norman radiation, longwave, the
  flux-profile solution, `ObuFunc`/`GetObu`/`HF2008`, the wind profile and conductances,
  interception and CLM-ml's soil temperature are compared with the Fortran only end to end (the
  May 2007 comparison, O91). 121 of 194 functions with a `Fortran reference:` line are not
  called by name in a golden test.
- **2026-12-17, done:** the harness (`tests/fortran_validation/clmml_harness/`, decision 232)
  and 17 golden tests (`test_golden_clmml.py`): SoilResistance, PlantResistance,
  LeafHeatCapacity, GetAtmForcing, SolarRadiation, CanopyNitrogenProfile,
  CanopyWettedFraction, LongwaveRadiation, CanopyTurbulence, LeafBoundaryLayer,
  LeafPhotosynthesis, FluxProfileSolution, LeafWaterPotential, CanopyInterception,
  CanopyEvaporation, RungeKuttaUpdate, CanopyFluxesDiagnostics (the totals the JAX code
  computes). Found: a leaf boundary-layer defect (decision 234, fixed); the solver deviations of
  decision 53 within the Fortran's tolerance (decision 233).
- **2026-12-18, done:** the harness extended to the soil column routines called from
  `clm_driver` and to every sub-step of two steps; golden data regenerated (26 files). Seven
  more tests: SoilAlbedo, calc_soilevap_resis (at 2e-8, decision 239), SoilWater,
  SoilThermProp, SoilTemperature, MLTimeStepFluxIntegration, initVerticalStructure.
  `getPADparameters` and `initVerticalProfiles` have golden data but no test (no output of
  their own; the forcing they read is not recorded).
- **Next:** the inventory table.

## 4. Housekeeping and repository organization (8a)

### O117. Usefulness of the soil and bare-ground derivatives for calibration
- **Kind:** robustness (gradients) · **Target:** next phase (decision 243) · **Decides:** M
- **What:** the derivatives of predicted soil water, frozen soil and bare ground are tested
  for correctness in short windows (`tests/test_gradient_accuracy_{soil_water,frozen_soil,
  bare}.py`: 10 steps forward mode; reverse mode over 2-3 days), all at CHATS7 or a cold
  CHATS7; whether they are useful over the windows of a calibration (decision 241) is not
  studied. Hydrology parameters `pc`, `mu`, `slopebeta`, `slopemax`, `aq_sp_yield_min`,
  `perched_baseflow_scalar` and CLM-ml's root parameters have no model-level derivative test.
- **For the maintainer:** soil temperature (a few depths; the frost depth) as a target, beside
  the soil water of the top 0.5 m; whether the soil's hydraulic and thermal properties (from
  sand, clay and organic matter) become calibratable (for example as scale factors).
- **Next:** the usefulness probe of `release_plan.md` 17.5 at US-MMS summer 2012 (drought), the
  Arctic bare gridcell (freeze and thaw) and CHATS7, over windows of a day to a season.

### O118. Snow derivatives blind at the Arctic snow onset
- **Part (1) closed 2026-12-18** (decision 246): decision 242 kept, the limit documented
  (`how_the_model_works.md` 6b); part (2) documented there too, its science question open.
- **Kind:** robustness (gradients) · **Target:** 1.0.0 (document) or a later rule · **Decides:** M
- **What:** at the Arctic bare gridcell (80.6 N), from 8 September 2000 (a new, thin pack),
  two switches hide the response from the slopes (`release_plan.md` 17.5, probes
  `arctic_census.py`, `arctic_switch.py`). (1) Over 28 days the albedo's slope with respect
  to `upplim_destruct_metamorph` is a tenth of its response: a change of 10 % moves 30-35 % of
  the layer-steps to another density row of the grain growth table, whose derivative is zero
  (decision 242), and the grain radius by up to 50 um. At US-UMB it did not matter. (2) Over a
  day the snow without layers lies just under 1 cm deep; each step it reaches 1 cm a first
  layer forms (CLM's `use_subgrid_fluxes = .false.` path, decision 194: the covered fraction,
  0.29 there, does not enter the threshold) and is merged away by the step's end as thinner
  than 1 cm; in that step the canopy's ground surface is the layer and the fluxes change by
  15-40 W m-2. A change of 1 % of a compaction parameter moves which steps reach 1 cm.
- **For the maintainer:** (1) keep decision 242 and document the limit, or give grain growth
  a derivative that sees the rows (the alternatives of decision 242: interpolate the growth
  itself between rows, or tau on a log scale); (2) a switch of CLM's own path, to be
  documented (item 6); whether a single surface should cover the whole ground at a covered
  fraction of 0.29 is a science question (decisions 184, 194).

### O119. Twin calibrations for every process at once
- **Kind:** robustness (gradients) · **Target:** a later phase (decision 247) · **Decides:** M
- **What:** whether a calibration with gradients recovers known parameters (synthetic
  observations from a run with perturbed parameters, as the CHATS twin calibration on branch
  `chats_demos`, step 7) is tested for the canopy at CHATS only. Release plan 17.5's
  usefulness steps 4 (twin calibrations) and 5 (adjustments from their results) moved here.
- **Next:** one design for the canopy, soil water, frozen soil, snow and bare-ground parameters
  together: places and windows (the usefulness probes suggest US-UMB windows away from
  melt-out for the snow), the observations a tower can give (latent and sensible heat,
  albedo, snow depth, soil water), perturbations within and beyond the derivatives' local
  range (about ±10 %), and the soil and bare-ground probes of O117 first.

### O120. The GPU gradient tier exceeds the develop queue's walltime
- **Kind:** testing · **Target:** next phase · **Decides:** I
- **What:** job 8597574 (2026-12-19, A100, 7a0fb10) passed the ten files of the CPU gradient
  tier in 5 h 52 min (frozen soil 1 h 32 min, US-UMB snow 1 h 13 min, the model API 52 min)
  and was stopped at the 6 h limit in `tests/regression/test_model_patches.py`. Its PFT
  parameter gradient (`test_model_patches_pft_gradient`, marked only `slow`) is in neither the
  CPU gradient tier nor the regression tests, and did not run in Phase 17 (decision 252).
- **Next:** run the short file first, or split the tier into two jobs; add the PFT gradient
  test to the CPU gradient tier or the slow tests; run it once on the CPU.

### O34. `.gitignore` ignores `docs/`
- **Closed 2026-11-01** (Phase 8a group C; see "Recently closed").
- **What:** new documentation files are silently left out of commits (tracked files are
  added with `git add -u docs`/`-f`). It also lists directories that do not exist here
  (`CLM-ml_v1/`, `clubb_ML/`, `jax-agents/`, `Paper/`, `tests/integration/`, ...).
- **Now:** the `docs/` rule removed (2026-11-01, with this document).
- **Next:** prune the rest.
- **Source:** Phase 8 survey; `phase7_progress.md` practical notes.

### O35. Empty `.gitmodules`; CONTRIBUTING describes a submodule
- **Closed 2026-11-01** (Phase 8a group C; see "Recently closed").
- **What:** CONTRIBUTING says to clone `--recurse-submodules` (Fortran in `CLM-ml_v1/`);
  `.gitmodules` is empty. Fortran sources are outside the repo.
- **Next:** delete `.gitmodules`; say where the Fortran references are.
- **Source:** Phase 8 survey.

### O36. `.github/copilot-instructions.md` is stale
- **Closed 2026-11-01:** deleted (decision 99).
- **What:** 491 lines on deleted packages (`clm_src_main`, `clm_varpar`, ...).
- **Next:** delete (CLAUDE.md and CONTRIBUTING cover it) or rewrite.
- **Source:** Phase 8 survey.

### O37. README out of date
- **Closed 2026-11-01:** updated with O23 (decision 97).
- **What:** badges and citation (O23); features list "Namelist-driven configuration"; a
  generic fork/PR contributing section; no mention of grid runs, gradients, restarts.
- **Next:** short rewrite now; full guide in 8b.
- **Source:** Phase 8 survey.

### O38. CONTRIBUTING out of date
- **Closed 2026-11-01** (Phase 8a group C; see "Recently closed").
- **What:** clone URL, submodule, PR workflow; "Adding a Physics Module" should become "add
  a process variant" (8b, O50).
- **Source:** Phase 8 survey; plan Phase 8.

### O39. `data/namelists/README.md` describes `clm-ml-offline`
- **Closed 2026-11-01** (Phase 8a group C; see "Recently closed").
- **What:** 121 lines on the retired executable (C30).
- **Next:** rewrite: the namelists are inputs of `clm-ml convert` and the Fortran
  comparison.
- **Source:** C30.

### O40. Namelists of unclear status
- **Closed 2026-11-01:** the four unused namelists deleted (decision 99).
- **What:** `nl.US-UMB.test` points to files in the maintainer's scratch (unusable by
  others; US-UMB is not a built-in tower, decision §8.9); `nl.CHATS7.debug` and
  `nl.CHATS7.test3` have no documented purpose.
- **Next:** keep, fix or delete each.
- **Source:** Phase 8 survey.

### O41. Example files not checked
- **Closed 2026-11-01:** `docs/design/examples/` removed (the global example was
  hypothetical); `configs/` replaces it and `tests/clm_ml/test_configs.py` (run in CI) checks
  every model.yaml is complete and current and every run.yaml loads.
- **What:** `docs/design/examples/run_global_example.yaml` fails `clm-ml check` (`domain:
  unknown key 'surface_dataset'`). The plan's risk table says `clm-ml check` runs in CI on
  every example; it does not.
- **Next:** fix or retire the example; CI check of every shipped config (with O17).
- **Source:** Phase 8 survey; plan §9.

### O42. Stale design documents
- **Closed 2026-11-01** (Phase 8a group C; see "Recently closed").
- **What:** plan header "Status: v4. Phases 0–2 done"; plan §8 rows 4-5 still "Undecided,
  revisit at Phase 7" (row 4 settled by C30; row 5 by Phase 7's `physics/soil.py`);
  `api_sketch.py` (proposed API, pre-implementation); numerics §4 titled "not changed in
  Phase 3"; `timing.md` holds only the Phase 0 baseline (later results only in
  `timing/*.jsonl`).
- **Next:** update or mark as historical.
- **Source:** Phase 8 survey; plan §8.

### O43. CI lint skips `timing/`
- **Closed 2026-11-01** (Phase 8a group C; see "Recently closed").
- **What:** CI runs `black`/`ruff` on `src/ tests/`; CLAUDE.md's lint command includes
  `timing`.
- **Source:** `.github/workflows/ci.yml` l. 29-32.

### O44. One open-items list and one decision log
- **What:** decisions are spread over plan §0/§8, D1-D12, C0-C35, G1-G20 and the progress
  logs; open items over five files.
- **Next:** this document (open items) and a companion decision log; the old files keep
  their history.
- **Source:** maintainer request (2026-11-01).

### O65. `numerics.checkpoint_steps` does nothing
- **Closed 2026-11-01** (Phase 8a group C; see "Recently closed").
- **What:** the model.yaml key exists (`src/clm_ml/config.py:63`) but the driver always
  checkpoints the step (module constant `CHECKPOINT_STEP = True`, `src/clm_ml/driver.py:40`).
  A user setting it to false gets no effect and no warning.
- **Next:** remove the key, or make it work (it trades gradient memory for recomputation).
- **Source:** model map (2026-11-01).

### O66. PFT parameters used only at setup
- **What:** `root_profile_beta`, `c3_photosynthesis` and the PFT default canopy height and
  leaf/stem profiles are read once at setup (NumPy) into `PatchConstants`. Changing them in
  the parameters passed to `Model.run_chunk` has no effect, so a calibration of, say, the
  root profile would silently get zero gradient.
- **Next:** decide: document them as setup parameters, refuse them in calibration, or move
  the root fractions into the differentiable path.
- **Source:** model map (2026-11-01).

### O67. PFT optics in the old 1-based layout
- **Closed 2026-11-01** (Phase 8a group C; see "Recently closed").
- **What:** the spectral fields of `CanopyParams` (leaf/stem reflectance and transmittance)
  are `[unused, vis, nir]`; everything else is 0-based (decision on 0-based indexing).
- **Next:** convert (a refactor, bit for bit).
- **Source:** model map (2026-11-01).

### O68. Stale docstrings and comments
- **Closed 2026-11-01** (Phase 8a group C; see "Recently closed").
- **What:** the `model.py` header still shows "calendar-month chunks (decision 17)"
  (superseded by fixed-length chunks) and mentions several soil structures (C35);
  `clm_ml/__init__.py` says the public API "is re-exported here as it is built" (nothing
  is); CLAUDE.md said "Regression tolerance is `rtol = 1e-6`" (corrected 2026-11-01: the
  policy is bit for bit plus the noise twin).
- **Next:** correct them (with O42).
- **Source:** model map; decision register (2026-11-01).

### O69. Output accumulation differs from the plan's description
- **Closed 2026-11-01** (Phase 8a group C; see "Recently closed").
- **What:** the plan describes a nested scan (outer loop over output records, inner over
  steps); the code is one scan over steps, each step adding into a record slot chosen on
  the host. Memory still scales with output records, as intended.
- **Next:** update the plan text (no code change).
- **Source:** model map (2026-11-01).

### O70. Implement experiment folders
- **Closed 2026-11-01:** implemented (decision 91).
- **What:** decision 91: four complete files per experiment folder (`run`, `domain`, `model`,
  `params`), strict loading, `clm-ml new`/`upgrade`, compsets in the package, `configs/`
  regenerated as folders, configuration copied into each run's output.
- **Next:** the six steps of `experiment_folders.md` §12 (questions answered, §13).
- **Source:** maintainer, 2026-11-01.

## 5. Documentation (Phase 9)

Moved from 8b to Phase 9 (decision 103). Done in 8b: `README.md` (install, run CHATS7),
`docs/how_the_model_works.md` (organization, skeleton, differences from Fortran),
`examples/run_tower.py` and `examples/run_global.py`.

### O45. Getting-started guide
YAML first: install, convert a namelist, run one CHATS7 day, read the netCDF with xarray,
first plot. **Source:** plan Phase 8.

### O46. Reference of every YAML key, generated from the code
The settings' explanations are code comments; move them (with units and Fortran names) into
the dataclass fields' metadata, generate the reference, test it stays current (8a code
part, bit for bit). **Source:** plan Phase 8; plan §9 ("key reference generated").

### O47. Examples
Gradient calibration (twin experiment or CHATS observations: maintainer's choice; data
files needed for the latter), ensemble (`vmap` over parameters), multi-tower/multi-patch, a
grid run; short versions run in CI. **Source:** plan Phase 8.

### O48. Page for Fortran CLM-ml users
Namelist keys and option codes to YAML, generated from the converter's tables
(`clm_ml/io/namelist.py`, `config.to_fortran_codes`). **Source:** plan Phase 8.

### O49. API reference from docstrings
Plus a pass over docstrings still worded in legacy terms. Depends on O21. **Source:** plan
Phase 8.

### O50. CONTRIBUTING
- **Closed 2026-12-19** (release plan 17.6): the testing tiers with the gradient tier, the
  two Fortran harnesses and how golden data are made.
"Add a process variant" replaces "mirror the Fortran module"; testing tiers; regression
policy (bit for bit, noise twin). **Source:** plan Phase 8.

### O51. Output caveats for users
`soil_water_stress` (`btran`) is 1 everywhere with the WUE stomatal scheme (water stress
acts through leaf water potential, as Fortran); layer outputs are NaN above a patch's top
layer; `stem_area_added` (decision 30). **Source:** `global_input.md` regional test; CLAUDE.md
gotchas; G20.

### O52. Release 1.0.0
Version, CHANGELOG, `CITATION.cff` (O23), tag (O24). **Source:** plan Phase 8.
- **2026-12-19:** `CHANGELOG.md` (work since 0.1.0 under "Unreleased") and `CITATION.cff`
  (CLM, CTSM 5.4) written in Phase 17; the version, tag and release notes
  are for a later phase (decision 248).

### O115. Documentation behind the model
- **Closed 2026-12-19** (release plan 17.6): each point below corrected; new pages
  `docs/checks.md` (what the model contains and how it was checked) and `CHANGELOG.md`.
Found 2026-12-17: `README.md` and `docs/index.md` do not mention predicted soil water, frozen
soil, snow or bare ground; `how_the_model_works.md` section 7 still says "No bare ground",
section 6 lacks the phase-change and snow-table derivative rules; `docs/examples.md` has no
soil or snow example; `CONTRIBUTING.md` (O50); `numerics_and_regression.md` says nothing of
the snowpack or bare ground; `CITATION.cff` cites CLM-ml v2 only (CTSM 5.4, `gentine/cesm-jax`);
no CHANGELOG (O52). **Next:** `release_plan.md` step 17.6.

## 6. Deferred to after Phase 8

### O53. Round-off amplification in real 1° patches
A 1e-15 change of LAI moves latent heat by up to ~8 W m⁻² after sunrise in some patches
(largest: needleleaf, CLM6 `dleaf`): a discrete switch somewhere. Limits grid regression
tests to the night; will matter for gradients. Locate it routine by routine. **Source:**
`global_input.md` issue 10; plan "After Phase 8: science issues".

### O54. Sparse and buried vegetated canopies as bare ground
The bare-soil patch (PFT 0) is Phase 15 (`bare_ground_plan.md`, decisions 208-215). What
stays open: a vegetated patch that CLM treats as bare for a step (exposed leaf and stem area
below 0.05, or buried by snow) keeps the minimum plant area here, a sparse canopy (small
bias); CLM's per-step switch is not translated (decision 208). Options written up (preferred:
a canopy that behaves correctly as plant area → 0). New code. **Source:** `global_input.md`
issue 13; decisions 29, 208; plan "After Phase 8".

### O55. GPU performance
Kernel count per step (Phase 6 step 1c), C3/C4 groups traced twice in mixed batches
(decision 22, D10), the decision-33 GPU check, a full-year global run; a chunk is 11 %
slower than in Phase 6b (program 2.32 GB → 4 MB, compile 840 s → 61 s in Phase 7).
**Source:** plan "After Phase 8: GPU performance"; D10; `phase7_progress.md` timing.
Plan (2026-11-13, branch `gpu_opt`): `gpu_optimization_plan.md`; target and scope in
decision 113; open there: unrolling budget, padded-step skipping. Step 0 measured (2026-11-13,
`gpu_progress.md`): the psihat table search is 94 % of the GPU commands; a prototype reaches 1.86×.
Step 1 done (decisions 114-116): 1.87× (1.06 s per step, 68 500 patch-steps/s), padded steps
free. Paused 2026-11-13 by the maintainer and resumed the same evening. Step 2a done
(decision 117): the layer and turbulence loops written out on GPUs, **2.85× (0.70 s per
step, 104 300 patch-steps/s); the 2× target is met**. The forward work was
stopped there by the maintainer (2026-11-14); `gpu_opt` goes to `main` as a pull request
(2026-11-16). The
gradient slowdown reported with step 2a was a timing error (decision 118): with the loops
written out GPU gradients are 1.6–3× faster; their compile is 4–5× longer (6–8 min, once).
Gradient work continues as O76. Open (`gpu_progress.md` "Resume here"): the round-off amplification
between GPU compiles (O27), now also seen after two steps in 199 patches.

### O56. Unsupported variants
Well-mixed flux profile and dataset profiles (fail on traced layer counts), Norman solar
radiation, Brent's method for the WUE optimization: registered, refused; make them run
compiled and validate against Fortran. **Source:** plan "After Phase 8: unsupported
variants"; D8; C13, C16, C17, C34; issue 18.

### O57. Option B: shared soil columns
`soil.columns: shared` (refused today, `config.py:110`); a separate science change,
validated at mixed-vegetation towers. **Source:** plan §6.7, "After Phase 8: option B";
decision 5.

### O58. Orbital parameters of the start year only
CLM's historical runs update them each year (~0.02° of declination over 150 years).
**Source:** decision 34; D4.

### O59. Forcing preprocessed once to model-step files
For repeated runs over the same years (calibration, ensembles, spin-up); saves CPU time
only. **Source:** decision 36.

### O60. Reduced-precision option
float32 for consumer GPUs (float64 30-60× slower there); never done; needs its own
validation. **Source:** plan §8 row 7.

### O74. Compsets separate from the grid
A compset (decision 111) now bundles what CESM chooses separately: the component setup
(data atmosphere, land model version and modes such as satellite phenology or prescribed
soil water, time period) and the grid or tower with its input files and run dates. Splitting
them, e.g. `clm-ml new CASE --compset I2000_CRUJRA --grid f09`, would match CESM's meaning
exactly and let one compset run on several grids. Worth doing once there are several grids,
forcing sets or land modes (e.g. predicted soil water, a soil model) to combine.
**Source:** maintainer, 2026-11-05 (discussion of decision 111).

## 7. Known model limitations (not to be fixed without discussion)

### O61. Strongly stable conditions
Near-ground air several degrees too warm: first-order closure cannot represent non-local
within-canopy mixing. **Source:** CLAUDE.md; Bonan et al. (2026).

### O62. Daytime latent heat biased high
By about 70 W m⁻² at CHATS. **Source:** CLAUDE.md; Bonan et al. (2026).

### O63. Soil heat flux biased high
The point measurement is likely unrepresentative. **Source:** CLAUDE.md.

### O64. Soil moisture prescribed, not predicted
**Source:** CLAUDE.md; plan decision 14.
- **Now (2026-11-24):** being scoped as Phase 10 on branch `phase10/soil_water`:
  `docs/design/soil_water_plan.md` (what CLM does and what is needed of it, differentiability,
  tests without a CLM-ml reference). Decisions 131-134 taken; nothing implemented.
  Revised the same day after a review of the earlier translation (`AyaLahlou/clm-ml-dev`):
  golden and replay data recorded by tracing the hydrology routines in the US-MMS CLM case
  (plan 6.1, 6.3; choice 13 of section 8 open).
- **Now (end of 2026-11-24):** 10.1, 10.1b and the harness feasibility probe done; no soil
  water physics yet.
- **Now (10.2, 2026-11-24):** the Fortran harness is in the repository (decision 140) and
  the retention curve is translated and equals CLM's Fortran on 630 cases.
- **Now (10.8, 2026-11-25):** soil water can be predicted (`model.yaml` `soil.water:
  predicted`, decisions 142-148): CLM's soil hydrology, equal to CLM's Fortran routine by
  routine, in tower and grid runs, differentiable. The default stays prescribed. What
  the predicted mode does not have: frozen soil water and snow (O9, O10; snowfall enters
  the soil as liquid), irrigation, a spun-up start (O12), soil texture by level on grids
  (O88). At US-MMS it dries the soil more than CLM (O93).
- **Phase 12 (2026-11-26):** soil water freezes and thaws as an option of the predicted
  mode (O9), with a store for snow on the ground (O10). Grid runs with it start out of
  balance where CLM's monthly ice does not fit CLM-ML's soil (O12, O88; decision 167).
- **Phase 10 closed 2026-11-25.** The plan document (`soil_water_plan.md`: the assessment
  of CLM's code, the order of work, the US-MMS set-up) was deleted at the close and is in
  git history (`git show 2c7c2f0:docs/design/soil_water_plan.md`). This item stays as the
  record of what predicted soil water lacks.

---

## Recently closed (for reference, not open)

- The canopy's ground surface over snow layers: the top snow layer, with CLM's linearized
  balance and the top layer's share of the sunlight (O107; decisions 223, 224; 2026-12-16).

- JAX 0.10.2 kept, with its CUDA 12 plugin (O73, `environment.yml`): regression reference re-recorded; CPU gradients with LLVM optimization on
  (O25); compile crash not seen (O26) (O72; decision 105; 2026-11-02).

- Forward-mode derivatives (`jax.jvp`, `jax.jacfwd`) through the model: `tridiag_2eq` as a
  `custom_linear_solve` (O71; decision 104; 2026-11-02).

- netCDF lock (O31; decision 100); padding slots (O29; 101); gridded streams cycle over
  their data years, a run can start in the first forcing year (O30 part; 102) (2026-11-01).

- Soil ice of the level itself (O3, issue 19; decision 95); public API (O21; 96); authorship,
  citation, repository (O23, O37; 97); release logistics decided (O24; 98); stale files
  deleted (O36, O40; 99) (2026-11-01).

- Phase 8a group C (2026-11-01): `.gitignore` pruned (O34), `.gitmodules` deleted (O35),
  CONTRIBUTING (O38) and the namelists README (O39) rewritten, stale design documents
  updated (O42), CI lints `timing/` (O43), stale docstrings (O68), the plan's description of
  output accumulation (O69); `numerics.checkpoint_steps` works (O65), PFT optics 0-based
  (O67), Euler tableau weight b = [1] (O33) (decision 94). Diagnosed, for the maintainer:
  O29, O30, O31 (above).

- One way to say each setting (`processes`, choice keys, named fallbacks; `clm-ml check`
  shows where each value comes from); organic matter required (O2) (decision 93; 2026-11-01).

- Soil texture classes take their own values (O1, issue 21; decision 92; 2026-11-01).

- Experiment folders implemented: four complete files, `clm-ml new`/`upgrade`, compsets,
  configuration copy with each run's output (O70; decision 91; 2026-11-01).

- Configuration files: `configs/` with complete, generated model.yaml files; complete params
  files, `run.yaml` must name one (O17, O41; decisions 89, 90; 2026-11-01).

- One open-items list (this document), one decision register (`decisions.md`) and a map of
  the model (`model_overview.md`) (O44; maintainer request, 2026-11-01).

- CLM4.5 soil layer structure dropped; CLM soil only (decision 37, C35; also closes Phase 6
  review R8).
- Stray `lat.npy` deleted (C35).
- psihat tables an input of the compiled chunk (C22).
- Calendar: `time.calendar: gregorian | noleap` (decision 34; issue 2, review R2).
- Meteorology memory: forcing stays prepared on the host (decision 36; issue 7).
- Canopy energy balance when the air crosses freezing (decision 32; issue 12, except O6).
- Diffuse transmittance above 1 in thin layers (decision 30; issue 14).
- `wue_solver: brent` refused instead of silently ignored (C16; issue 18; see O19, O56).
- Phase 6 review: R1 (refused), R3, R6, R9 fixed (2026-10-30).
- Template compiled into programs as constants (C23 b; fixed in 7.4).
- Probably closed, to confirm in 8a: issue 8 (`forc_hgt_u_patch` written by the step: the
  containers were deleted in 7.4f; no `forc_hgt_u` in the step code); issue 11 (CPU cache
  loader crash of the batched first-step program: that program no longer exists since C28,
  and `without_persistent_cache_on_cpu` is gone from the code).
