# How CLM-ML-JAX works

This page describes the model as it is in the code: how it is organized, what runs when,
and how the JAX version differs from the Fortran CLM-ml v2 it translates. Paths are relative
to `src/clm_ml/` unless they start with the repository's top folders (`configs/`, `docs/`,
...). The development record behind every choice is in `docs/design/` (the decision register
`decisions.md`, open items `open_items.md`, and the longer `model_overview.md`).

**Contents:** 1. What the model computes · 2. How the code is organized · 3. Skeleton: what
runs when · 4. Three kinds of value · 5. How the JAX version differs from Fortran ·
6. Gradients · 7. Known limitations · 8. Where to read more

---

## 1. What the model computes

CLM-ML-JAX is CLM-ml v2, the multilayer canopy model of Bonan et al. (2021, 2026), written in
JAX. For every **patch** (one plant functional type's canopy on a gridcell) it solves the
canopy air space from the ground to the forcing height in layers (0.5 m for canopies taller
than 2 m, 0.1 m otherwise, or explicit layer counts): air temperature, water vapour, sunlit
and shaded leaf temperature and leaf water potential in each layer, intercepted water, ground
temperature and soil temperature. The processes are two-stream shortwave and Norman longwave
radiation, Harman–Finnigan roughness-sublayer turbulence, leaf boundary layer, Farquhar
photosynthesis with water-use-efficiency stomatal optimization constrained by plant
hydraulics (Medlyn and Ball–Berry are alternatives), an implicit flux–profile solution,
interception and soil heat diffusion.

The model runs **offline**: meteorology (tower or gridded), leaf and stem area and soil
water are prescribed. As options, the ground below the canopy is CLM's (CTSM 5.4, section
5b): the soil water is predicted with CLM's soil hydrology and roots
(`soil.water: predicted`), it freezes and thaws (`soil.freeze_thaw`) and snow on the ground
forms CLM's snowpack (`snow.pack: layers`); with predicted soil water the last two are on by
default. A patch without vegetation (PFT 0: `pft: not_vegetated` at a tower, always present
in grid runs) is CLM's bare ground (`bare_step.py`: CLM's surface-layer fluxes, no canopy
layers). Each 30-minute model step is split into six 5-minute sub-steps advanced
with 4th-order Runge–Kutta. Patches do not exchange anything with each other, so the same
code runs one tower or the whole globe; gridcell output is the area-weighted sum of its
patches.

The vocabulary used throughout: a **gridcell** has its own atmospheric forcing; a **patch** is
one PFT's canopy on a gridcell with an area weight, and is the unit of computation; a **soil
column** is the soil under a patch (one per patch); a **tower** is a named flux-tower location
in `domain.yaml` that defines a gridcell and its patches.

---

## 2. How the code is organized

### 2a. An experiment is a folder of four files

A run reads nothing but these four files and the data files they name. Every setting is
written out, with its explanation, in the files themselves (`clm-ml new` writes them from a
compset; `configs/` holds the compsets written out).

| File | Says | Becomes in Python |
|---|---|---|
| `run.yaml` | **when and with what**: dates and calendar, forcing files and their interval, land-data sources (leaf/stem area, soil water), initial conditions, output streams, chunk length, restarts, devices | `run.RunFile` |
| `domain.yaml` | **where**: towers (location, forcing height, soil, patches) or a grid (a CLM surface dataset and a region) | `domain.Domain` (gridcells, patches, soil columns) |
| `model.yaml` | **how**: the parameterization of each process (`processes`), numerics (model step, sub-step, integrator), canopy layers, soil | `config.ModelConfig` |
| `params.yaml` | **which plants**: every parameter of every PFT 1–16 | `params.Params` |

`experiment.load_experiment(folder)` reads and checks the four files (unknown, missing or
misplaced keys are errors that name the file and key) and returns an
`experiment.Experiment`. `Experiment.execute()` runs it. The command line (`cli.py`:
`clm-ml new | check | run | upgrade | convert | params`) calls the same functions.

### 2b. The source tree

The code is organized by role and, inside `processes/`, by physical or biological process
(not by the Fortran module it came from).

```
src/clm_ml/
  experiment.py     load an experiment folder, check it, run it (Experiment.execute)
  run.py domain.py config.py params.py grid.py
                    the four files' contents as typed Python objects
  io/yaml_schema.py every setting declared once (explanation, default, Fortran name);
                    the YAML files are generated from these declarations
  compsets/          the compsets `clm-ml new` copies (towers, PFT parameter sets, experiments)

  setup/            before the run, once (NumPy): each patch's layer grid, leaf/stem area
                    fractions, soil column, roots, and the initial state
                    (towers.py, grid.py, canopy.py, soil.py, patches.py)

  driver.py         the run: Simulation (everything set up), the compiled chunk
                    (make_runner), the loop over chunks on the host (run_streams)
  step.py           one model step of one patch (step), and its inputs
                    (MetInputs, LandInputs, PatchConstants)
  bare_step.py      one model step of one bare-ground patch (CLM's bare-soil patch, PFT 0)
  ground_column.py  the soil and snow under a patch, before the fluxes of the step
                    (column_start) and after them (column_end); both steps use it
  state.py          State (what is carried from step to step), Diagnostics (what a step
                    reports), PatchLayers (the layer grid and its masks)
  processes/        the science, as pure functions of arrays:
    canopy.py         one sub-step (substep), its Runge-Kutta stages, sums and totals
    atm_forcing.py    forcing within the step (3-point time interpolation, minimum wind)
    solar_radiation.py longwave.py  radiation
    turbulence.py     Harman-Finnigan roughness sublayer (with the psihat tables)
    friction_velocity.py bare_ground.py
                      bare ground: CLM's surface-layer (Monin-Obukhov) theory and its fluxes
    leaf_boundary_layer.py photosynthesis.py plant_hydraulics.py nitrogen_profile.py
    flux_profile.py   the implicit solution for air T, vapour, leaf T, ground T
    canopy_water.py   interception, wetted fraction of the leaves, evaporation
    soil.py           soil water from the prescribed record, soil properties, soil temperature,
                      freezing and thawing of soil water (CLM's)
    soil_water.py surface_runoff.py drainage.py hydrology.py
                      predicted soil water (CLM's soil hydrology): the Richards equation,
                      runoff and ponded water, water table and drainage, the frost table
                      and the perched water table, the assembled step
    integrators.py    Euler and Runge-Kutta tableaus and the state update
    constants.py orbit.py math.py layers.py water_vapor.py leaf_heat_capacity.py

  tower_forcing.py grid_forcing.py forcing.py forcing_interpolation.py chunk_inputs.py
                    reading forcing and land data a chunk at a time, on the host
  output_streams.py outputs.py   output variables, accumulation, netCDF files
  io/               readers (tower, CLM history), restart files, the legacy .out writer,
                    the namelist converter
  checks.py         the conservation checks (recorded in the step, tested after each chunk)
  model.py          Model: compiled chunks and gradients for calibration
  data/psihat.nc    the roughness-sublayer lookup table
```

---

## 3. Skeleton: what runs when

A run has two parts. The **host** (ordinary Python and NumPy on the CPU) sets things up,
reads forcing, checks results and writes files. The **compiled chunk** (one program that
JAX traces once and compiles with XLA for the CPU or GPU) advances all patches over many
steps. The loops nest like this; the left column says where each runs.

```
HOST      Experiment.execute()                                   experiment.py
HOST      ├─ load the four files, check them                     experiment.load_experiment
HOST      ├─ set up every patch once                             driver.simulation -> setup/
HOST      │    layer grid (heights, masks), leaf/stem area fractions, soil column,
HOST      │    roots -> PatchConstants;  initial State (from the CLM history or a restart)
HOST      │    patches ordered into C3, C4 and bare-ground groups, padded, split over devices
HOST      └─ run_streams: for each chunk (default 10 days)       driver.run_streams
HOST           ├─ forcing for the next chunk read on a background thread
HOST           │    tower files or CRUJRA streams -> MetInputs (per gridcell, per step)
HOST           │    CLM history or daily/monthly files -> LandInputs (per patch, per step)
COMPILED       ├─ run_chunk = jit(scan over the chunk's steps)    driver.make_runner
COMPILED       │   for each model step (30 min):
COMPILED       │   ├─ meteorology gathered from gridcells to patches
COMPILED       │   ├─ vmap over patches (each C3/C4/bare group):  driver.patch_step
COMPILED       │   │   bare-ground patches: bare_step.step (the step's snowfall, CLM's
COMPILED       │   │   bare-ground fluxes, then the same soil and snow code as below)
COMPILED       │   │   vegetated patches: step(state, inputs, constants, params, tables)
COMPILED       │   │                                                  step.step
COMPILED       │   │   ├─ acclimation temperature: 10-day running mean
COMPILED       │   │   ├─ column_start (ground_column.py): with the snowpack, the
COMPILED       │   │   │  step's new snow, the covered fraction, the canopy buried
COMPILED       │   │   │  by the snow, the snow's albedo (SNICAR-AD)
COMPILED       │   │   ├─ soil water from the prescribed record; soil albedo,
COMPILED       │   │   │  evaporative resistance, thermal and hydraulic properties
COMPILED       │   │   ├─ canopy forcing, solar zenith angle, plant area per layer
COMPILED       │   │   ├─ soil and plant resistance, leaf heat capacity
COMPILED       │   │   ├─ scan over 6 sub-steps (5 min):          processes/canopy.substep
COMPILED       │   │   │   ├─ forcing interpolated in time (previous, current, next record)
COMPILED       │   │   │   ├─ two-stream solar radiation, Vcmax25 profile
COMPILED       │   │   │   ├─ scan over 4 Runge-Kutta stages:     canopy._stage
COMPILED       │   │   │   │   Norman longwave -> net radiation
COMPILED       │   │   │   │   -> RSL turbulence (wind, u*, conductances, Obukhov length)
COMPILED       │   │   │   │   -> leaf boundary layer -> interception, wetted fraction
COMPILED       │   │   │   │   -> photosynthesis and stomata
COMPILED       │   │   │   │   -> implicit flux-profile solution (air T, vapour, leaf T,
COMPILED       │   │   │   │      ground T) -> leaf water potential -> leaf evaporation
COMPILED       │   │   │   │   -> Runge-Kutta update of the canopy state
COMPILED       │   │   │   └─ fluxes added to the step's sums
COMPILED       │   │   ├─ averages over the sub-steps, canopy totals, energy checks
COMPILED       │   │   ├─ sunlit/shaded leaves merged to the layer mean
COMPILED       │   │   └─ column_end (ground_column.py):
COMPILED       │   │      ├─ soil (and snow layers') temperature (heat diffusion); with
COMPILED       │   │      │  soil.freeze_thaw the freezing and thawing of soil water and
COMPILED       │   │      │  snow; the ground's fluxes corrected as CLM corrects them
COMPILED       │   │      ├─ the snowpack: water through the layers, compaction,
COMPILED       │   │      │  layers combined and divided, grain growth
COMPILED       │   │      └─ with predicted soil water: runoff, infiltration, the
COMPILED       │   │         Richards equation, water tables, drainage  processes/hydrology
COMPILED       │   │   -> new State + Diagnostics
COMPILED       │   ├─ every output stream accumulated into its record
COMPILED       │   │  (memory grows with output records, not with steps)
COMPILED       │   └─ gridcell values: area-weighted sums of the patches
HOST           ├─ conservation and health checks (stop, or exclude failing patches)
HOST           ├─ completed output records -> netCDF files (one per stream, level, period)
HOST           └─ restart file at the chosen boundaries and at the end
```

What is carried from one step to the next (`state.State`, the restart file's content):

| Field | Per patch | Units |
|---|---|---|
| `canopy.air_temperature`, `canopy.vapor_pressure`, `canopy.co2` | each layer | K, Pa, µmol mol⁻¹ |
| `canopy.leaf_temperature`, `canopy.leaf_water_potential` | each layer, sunlit/shaded | K, MPa |
| `canopy.intercepted_water` | each layer | kg m⁻² |
| `canopy.ground_temperature` | one value | K |
| `canopy.acclimation_temperature`, `canopy.acclimation_steps` | one value | K, steps |
| `soil.temperature` | 25 soil levels | K |
| `soil.liquid_water`, `soil.surface_water`, `soil.water_table_depth` | 20 soil levels, one value, one value | kg m⁻², mm, m |
| `soil.ice`, `soil.excess_ice` | 20 soil levels | kg m⁻² |
| `soil.snow` (snow lying on the ground with `snow.pack: store`) | one value | kg m⁻² |
| `soil.frost_table_depth`, `soil.perched_water_table_depth` | one value each | m |
| `snow.n_layers`, `snow.depth`, `snow.covered_fraction` | one value each | -, m, - |
| `snow.thickness`, `snow.ice`, `snow.liquid_water`, `snow.temperature`, `snow.grain_radius` | 12 snow layers | m, kg m⁻², kg m⁻², K, µm |
| `snow.integrated_snowfall`, `snow.melt_since_snowfall`, `snow.drainage` | one value each | m, m, mm s⁻¹ |

The soil water fields stay at their prescribed values without `soil.water: predicted`, the
ice at zero without `soil.freeze_thaw`, and the snow layers empty without
`snow.pack: layers`.

Everything else a step computes is in `state.Diagnostics` (about 95 fields with the
CLM-ml names), which the output variables (`outputs.VARIABLES`, 78 named variables) are
computed from.

**Layers and masks.** Every patch has the same number of layer slots (`max_layers`, 50
by default). A patch with 46 layers (CHATS7) uses the bottom 46; the slots above are padding,
filled with the top layer's values while computing and masked out of the results (NaN in the
output files). Every patch therefore has arrays of the same shape, which is what lets one
compiled program run every patch at once, whatever its canopy height.

**Chunks.** A run is a loop over chunks of fixed length (default 10 days; a short last chunk
is padded with inactive steps). The chunk length is host bookkeeping: how much forcing is in
memory, how often the checks run, when files are written. It does not change results. Memory
does not grow with run length, so a 150-year global run needs no more memory than a 10-day
one.

---

## 4. Three kinds of value

JAX compiles the model into a program before running it. That splits every input into one of
three kinds, and the split decides what you can change without recompiling and what you can
take gradients with respect to.

- **Static: chooses the code or the array sizes.** Everything in `model.yaml` (schemes,
  model step, sub-step, integrator, `max_layers`), the C3/C4 pathway of each group of patches,
  the number of steps in a chunk, the output stream definitions. Changing one compiles a new
  program (about 20–60 s on the CPU; compiled programs are cached on disk, so a repeated
  setting starts quickly). Static values cannot have gradients.
- **Data: any value, same program.** Forcing, leaf and stem area, soil water, the per-patch
  constants (layer grid, soil column, roots, location), patch weights, the psihat tables,
  the initial state. Another tower, soil, canopy height or date runs through the program
  already compiled.
- **Differentiable: data that `jax.grad` can follow.** The PFT parameters of `params.yaml`
  (`vcmax25`, `iota`, `psi50_gs`, optics, ...), the state, the forcing and the patch weights.
  A few PFT parameters act only at setup (root profile, default canopy height and area
  profiles) and so have no gradient through a run.

---

## 5. How the JAX version differs from Fortran

The JAX model computes what CLM-ml v2 computes. The Fortran results are reproduced routine
by routine (golden data recorded from CLM-ml v2's own Fortran, relative tolerance 1e-9) and
end to end: CHATS7, May 2007, every output column within 2.5 % of Fortran; every column but
one correlates at r ≥ 0.9999 (the top layer's leaf water potential: 0.99985, open item O91).
The soil, snow and bare-ground options are checked the same way against CTSM 5.4's Fortran
(a harness on CTSM's unit-test framework). [What the model contains and how it was
checked](checks.md) lists every test. What differs from CLM-ml v2 is mostly how the code is
written. The science departures are listed in 5b.

### 5a. How the code is written

| Fortran CLM-ml v2 | CLM-ML-JAX | Why |
|---|---|---|
| Module variables and derived types (`mlcanopy_inst`, `pftcon`, ...) read and written anywhere | Pure functions: everything a function uses is an argument, everything it changes is returned. The state is an immutable `State` | JAX can only compile and differentiate functions without hidden inputs; it also makes each process testable on its own |
| Loops over patches (`do fp = 1, num_filter`) and over layers (`do ic = 1, ncan`) | The step is written for **one patch** and `jax.vmap` runs it over all patches at once; layers are whole arrays with masks | One program for one tower or 70 000 patches, on CPU or GPU |
| Each patch has its own number of layers (`ncan`) | Fixed `max_layers` slots per patch, with masks | Arrays of equal shape are needed to batch patches; padding never changes the results |
| Time loop in the driver, one step at a time | `jax.lax.scan` over the steps of a chunk, compiled once; sub-steps and Runge–Kutta stages are scans too | The compiled program is reused for every chunk; scans can be differentiated |
| Iterative solvers stop at a tolerance (Obukhov length: hybrid secant/Brent; stomatal conductance: bisection; intercellular CO₂: hybrid) | Fixed numbers of iterations that stop updating when converged; gradients by the implicit function theorem, which does not change the forward value | Compiled code needs a known number of iterations; differentiating through every iteration gives wrong or exploding gradients. Within the validation tolerance |
| 1-based indexing (layers `1..ncan`, bands `1..2`, leaves `isun=1, isha=2`) | 0-based everywhere (layer 0 at the ground; band 0 visible, 1 near-infrared; leaf 0 sunlit, 1 shaded) | Python convention; only the legacy `.out` writer rebuilds the 1-based layout |
| Namelist (`nl.*`) with integer option codes | Four YAML files with named choices (`stomatal_conductance: wue`); `clm-ml convert` translates a namelist | Readable, complete and checked: a typo is an error, not a silent default |
| `.out` text files, every step | Output streams: chosen variables, frequency (step to yearly), statistic (mean, instantaneous, min, max), patch or gridcell level (a grid run's gridcell files on the latitude-longitude grid), one netCDF file per run, year or month; `output.legacy_ascii` still writes the `.out` files for one patch | Configurable output whose memory does not grow with run length |
| Conservation checks stop the run at the failing step (`endrun`) | The step records each check's largest error; the host tests them after each chunk and stops, or leaves the failing patch out (`on_patch_error`) | A host call inside compiled code pauses the device every step and prevents caching. Fortran's 15 checks of the implicit flux-profile solution are recorded as two checks |
| Forcing read record by record from whole-run arrays | Forcing streams read a chunk at a time (with one record either side for the time interpolation), on a background thread | Global, multi-decade runs need memory independent of run length |
| One tower per executable | Any number of towers or a grid in one run; patches grouped by C3/C4 pathway; split over several GPUs with `jax.shard_map` | Spatial scale from one tower to global |
| Double precision | float64 | Same precision as Fortran |

### 5b. Science departures (all recorded in `docs/design/decisions.md`)

- **Acclimation temperature**: a 10-day running mean of air temperature,
  carried in the state. Fortran uses the mean over the whole run, which needs all of the
  forcing before the run starts. `temperature_acclimation: run_mean` keeps Fortran's choice
  for validation (the May 2007 comparison uses it).
- **Minimum plant area in every leafy layer**: each leafy layer keeps at least
  0.01 m² m⁻², the missing part added as stem area. Without it, layers with almost no leaf
  area make the longwave solution unstable (diffuse transmittance above 1). Setting it to 0
  reproduces CLM-ml v2. CHATS7 is unchanged.
- **Canopy-top latent heat**: averaged per sub-step, so the reported value is
  right when the air crosses 0 °C. This changes a diagnostic only.
- **Wetted fraction of the leaves**: taken from the intercepted water left at
  the end of each 5-minute sub-step, so leaves cannot evaporate more water than they hold.
  Fortran takes it from the water at the start of each Runge–Kutta stage: almost dry leaves
  (after rain, in drizzle, with dew) then alternate between wet and dry, their water turns
  negative and latent heat flickers by several W m⁻². `numerics.wetted_fraction: explicit`
  keeps Fortran's choice (the May 2007 comparison uses it). Dry days are unchanged.
- **A stable limit on zeta for short canopies**: the PFT parameter
  `zeta_max_stable` limits how stable the surface layer can become, as CLM's `zetamaxstable`:
  0.5 for shrubs, grasses and crops, no limit (1e30) for trees. Without it the turbulence of
  short canopies collapses on calm nights (friction velocity near zero) and switches on and
  off within a time step. It raises their night-time friction velocity and warms their
  canopy air at night. Trees, and so CHATS7, are unchanged; 1e30 for every PFT reproduces
  CLM-ml v2.
- **No water stress at or above zero leaf water potential**: with dew, leaf
  water potential rises slightly above zero; the stress factor is then 1. Values are
  unchanged for the default parameters.
- **Configurable model step** with forcing interpolated to it, and **daily or monthly leaf
  area, stem area and soil water** files. The default (30-minute step, CLM history input) is
  the Fortran setup.
- **Predicted soil water** (`model.yaml` `soil.water: predicted`; the default
  `prescribed` is CLM-ml v2). The soil water is carried from step to step and moved by
  CLM's soil hydrology (CTSM 5.4), translated routine by routine and checked against CLM's
  Fortran: runoff from the saturated fraction of the surface, infiltration, ponded surface
  water, the Richards equation with CLM's adaptive sub-steps, the water table, and
  drainage. The canopy model gives it the rain reaching the ground (throughfall and
  drip), the evaporation or dew at the ground and the transpiration. With predicted
  soil water the canopy sees the soil levels weighted by their soil-to-stem conductance
  (the water potential of the roots, as in CLM's plant hydraulics), not by what each
  level can still supply as in CLM-ml v2: dry levels with many roots then count, and the
  stomata close in a drought. Each level gives its share of the transpiration, and the
  roots also move water from wetter to drier levels (`soil.root_redistribution`, on by
  default; off: no level receives water from the roots). Two more choices, both CLM's
  by default (decision 169): `soil.root_conductance` (`clm`: CLM's, in which a level's
  roots conduct less the deeper the level and the drier the root, and the top level gives
  no water; `clm_ml`: CLM-ml's soil and root resistances) and `soil.root_biomass`
  (`from_leaf_area`: CLM's, leaf area index / `sla_top` × `root_to_leaf_ratio` × 2;
  `prescribed`: the patch's fine root biomass). CLM's roots use four parameters of `params.yaml`
  (`root_to_leaf_ratio`, `root_conductance_max`, `root_psi50`, `root_ck`; `clm-ml
  upgrade` adds them to older files at CLM6's values). It starts from the soil water a
  prescribed run has at its first step, or from a restart. What it does not have:
  irrigation and any exchange between soil columns; soil water freezes and thaws by
  default (the next option), and snow on the ground forms CLM's snowpack by default
  (`snow.pack`, below). Its results are not CLM's soil moisture: the canopy
  that dries the soil is a different one. It needs two more inputs per tower (see
  [Your own tower](your_own_tower.md)); grids read them from the surface data.
- **Soil water that freezes and thaws** (`model.yaml` `soil.freeze_thaw`, with predicted
  soil water; on by default, decision 169). CLM's treatment (CTSM 5.4), translated and
  checked against CLM's Fortran as the soil water was. After the soil temperature of a
  step is solved, a level above 0 °C that holds ice melts and a level below 0 °C freezes;
  while its water changes phase the level stays at 0 °C, and the heat this takes or gives
  is counted in the soil's energy balance. Some water stays liquid below 0 °C (more in
  clay than in sand, less the colder), as in CLM. Ice slows the movement of water
  (infiltration, flow between levels, drainage), so rain on frozen ground ponds and runs
  off. Where thawed soil lies over frozen soil the water above can saturate: CLM's frost
  table and perched water table are computed, the perched zone drains
  (`perched_baseflow_scalar` in the `hydrology` section of `params.yaml`), and the
  saturated fraction of the surface follows the perched water table. Vapour is taken
  from the top level's liquid water and ice in their proportion, and dew on frozen ground
  is frost. The run starts from the ice of the CLM history (`SOILLIQ`, `SOILICE`) where
  the file has them; otherwise the water is divided by the soil temperature. Where this
  differs from CLM:
  - *Snow on the ground* forms CLM's snowpack by default (`snow.pack: layers`, below).
    With `snow.pack: store` it lies there as a store of water (`snow_on_ground`) until the
    top soil level's heat melts it, as CLM treats snow too thin for a snow layer. It has no
    albedo and does not insulate, so the soil in winter is colder and freezes deeper than
    under snow, and the surface is darker.
  - *The ground's latent heat and humidity are CLM's* (decision 190): the ground's vapour
    flux takes the heat of sublimation where the top level holds ice and no liquid water,
    and the humidity of the soil pores at the surface counts the ice. The leaves keep
    CLM-ml's latent heat.
  - *Roots.* CLM's roots (the default) keep a level with ice, as CLM does: its ice lowers
    its conductivity and its liquid water is held at a very negative potential. CLM-ml's
    roots (`soil.root_conductance: clm_ml`) take no water from a level with any ice
    (CLM-ml v2's rule).
  - *The pond does not freeze* (it has no temperature of its own).
  Towers: by default all precipitation is rain, at any temperature (CLM-ml v2); set
  `run.yaml` `forcing.meteorology.snowfall: by_temperature` for CLM's division (snow at
  0 °C and below, rain at 2 °C and above). Grids always divide it.
  Two things to know. CLM's freezing overshoots (a freezing level takes the water that
  may stay liquid at its temperature before the change, then warms): while a fine soil
  freezes, results are sensitive to differences in the last digit (two runs that start
  1e-12 apart can differ by hundredths of a degree for a while), and exact derivatives
  grow without bound. Derivatives therefore use a stable approximation by default
  (`numerics.phase_change_derivative: stabilized`); forward results are not affected.
- **CLM's snowpack** (`model.yaml` `snow.pack: layers`, with predicted soil water that
  freezes; the default there, `store` the alternative). CTSM 5.4's snowpack, translated and checked against
  CLM's Fortran routine by routine and in sequences of days: new snow and its density
  (Slater 2017, with wind), the covered fraction (Swenson and Lawrence 2012), up to 12
  layers started at 1 cm and combined, divided, compacted (Vionnet 2012, wind drift),
  percolated and capped; the layers' temperature solved together with the soil's, with
  the sunlight absorbed in each layer, then melting and refreezing; SNICAR-AD's albedo
  (clean snow: no black carbon or dust) and grain growth. Where there is snow it is the
  ground surface of the canopy's fluxes: its temperature, conductivity and saturated air,
  the ground's emissivity (0.97 over snow) and roughness (Meier et al. 2022, smoother when
  fresh). Over snow layers the surface's temperature is the top layer's, which takes only its
  own share of the sunlight (the rest is absorbed in the layers below and the soil), and the
  heat solve uses CLM's linearized surface balance; the ground's fluxes are corrected after
  the solve as CLM corrects them (the canopy air keeps its values). This is CLM's option without subgrid fluxes (one surface: CLM by default lets
  bare ground and snow have their own temperatures). The canopy is buried by the snow as
  CLM buries it (leaf and stem area times the fraction of its height above the snow); towers
  then read CLM's total leaf and stem area (`TLAI`, `TSAI`) from the history, which must
  have them. The parameters are in `params.yaml` `snow:` (CLM's values), the spread of the
  elevation (for the melt of the covered fraction) is `domain.yaml` `soil.elevation_std`
  (grids: the surface data's `STD_ELEV`). Outputs: `snow_water`, `snow_depth`,
  `snow_cover_fraction`, `snow_layers`, the ground's and the snow's albedo, melt,
  refreezing, drainage, sublimation, and each layer's temperature, thickness, water and
  grain radius. Derivatives: CLM reads SNICAR's and grain growth's tables at a rounded
  grain radius, temperature and density, whose exact derivative is zero. By default the
  albedo's derivative is the optical table's slope (`numerics.snow_albedo_derivative:
  interpolated`); grain growth has no derivative through its table (the table's slope,
  applied at CLM's rounded row, can be tens of times too large and of the wrong sign). Layers
  appear, merge and split at thresholds: there the results jump and have no derivative.
  Not included: snow on the canopy is CLM-ml's one interception store (O99), aerosols in
  snow (O100), a freezing pond.
- **Bare ground** (CLM's bare-soil patch, PFT 0: grid runs include it with its area;
  towers with `pft: not_vegetated`). Not in CLM-ml v2: a translation of CTSM 5.4's fluxes of
  a patch without vegetation, checked against CLM's Fortran. Each step: the sensible heat
  and water vapour fluxes from the ground's temperature and humidity (CLM's), with CLM's
  Monin-Obukhov theory iterated three times, Meier et al.'s (2022) roughness for heat and
  bare soil's roughness for momentum (`params.yaml` `bare_ground:`); the soil and snow's
  heat solved with CLM's linearized surface energy balance at the top, then the fluxes
  corrected by the surface's temperature change. One solve per model step (no sub-steps);
  the step's snowfall is formed before the fluxes, as CLM forms it. The soil water, freezing
  and the snowpack are the same code as under a canopy. A grid run's gridcell values are
  per m² of CLM's soil and crop land (vegetation and bare ground). Vegetated patches whose
  leaves and stems are sparse or buried keep their minimum plant area (CLM switches them to
  bare ground step by step; O54).
- **Excess ice** (`model.yaml` `soil.excess_ice: true`, with freezing soil; off by
  default): CLM's ice lenses in permafrost (CTSM 5.4, on in its `clm6_0` physics), ice
  beyond the pore space from 0.5 m down to the bedrock. It thickens the soil levels in
  the heat solution, adds heat capacity and conductivity, fills pores, and only melts: its
  water joins the level's liquid water and the ground subsides (`ground_subsidence`). It
  starts from a CLM restart's excess ice, or from CLM's 0.125° dataset
  (`run.yaml` `initial_conditions.excess_ice_file`) in the levels frozen at the start.
  CLM's code melts more excess ice than the heat allows in the step a level's own ice
  runs out (the level ends below freezing; energy is conserved); kept as CLM has it
  (open item O96). Water perches brim-full on the ice lenses, and CLM's limit on water
  above a level's pore space then makes results piecewise with many small kinks; gradients
  use a smoothed derivative of that limit by default (`numerics.soil_overflow_derivative`;
  results unchanged). Gradients with respect to porosity in freezing soil with excess ice
  remain indicative only (within about a factor of 3; open item O98).
- **Starting from a CLM restart** (`run.yaml` `initial_conditions.source: clm_restart`):
  each patch's soil (temperature; with predicted soil water its liquid water, ice, water
  tables, pond and excess ice) from its gridcell's natural vegetated column in a CLM
  restart file, instead of monthly means of a CLM history. The canopy starts as usual,
  and CLM's snowpack is not read (the run starts without snow).
- **Soil of grid runs**: the sand, clay and organic matter of every layer of the surface
  dataset, mapped to the soil levels as CLM maps them (`domain.yaml`
  `grid.soil_texture: layers`, the default; `top_layer`: the top layer at every level).
- **Runs across a new year**: the time of a step's forcing record is the middle of the
  step. Fortran takes it as the mean of the calendar days at the step's start and end,
  which is half a year off in the step that ends at midnight of 1 January (the calendar
  day starts again at 1); here that step's end is its start plus a step. Every other step
  is unchanged. Fortran's runs do not cross a year.
- **Not available** (refused with an error): Norman shortwave
  radiation, the well-mixed canopy air, profiles read from a dataset, and the Brent solver
  for stomatal conductance.

The model limitations of CLM-ml v2 itself (too-warm near-ground air in strongly stable
conditions, daytime latent heat biased high, prescribed soil moisture by default) are
unchanged; see
`open_items.md` §7.

---

## 6. Gradients

`Experiment.execute()` runs the model and writes files. For calibration and sensitivity
studies, `clm_ml.Model` exposes the pieces and one differentiable compiled chunk:

```python
import jax
import clm_ml
from clm_ml.output_streams import StreamSpec

model = clm_ml.Model.from_experiment(clm_ml.load_experiment("configs/chats7_1day"))
state = model.initial_state()            # after the first step
params = model.default_params()          # one row per PFT of the domain
first, n = model.chunks()[0]
forcing = model.forcing(first, n)
daily = StreamSpec("daily", "daily", "mean", ("latent_heat_flux",))

def loss(p):
    _, records = model.run_chunk(state, forcing, first, p, streams=[daily])
    return records["daily"]["latent_heat_flux"].mean()

grads = jax.grad(loss)(params)           # d(loss)/d(every PFT parameter)
```

That is **reverse mode**: one number (here the mean latent heat flux) differentiated with
respect to every parameter at once. **Forward mode** answers the opposite question: how every
output, at every step, changes along one chosen direction (here a 1 % change of Vcmax25),
in one run:

```python
import jax.numpy as jnp

halfhourly = StreamSpec("hh", "step", "mean", ("latent_heat_flux", "gpp"))

def outputs(p):
    _, records = model.run_chunk(state, forcing, first, p, streams=[halfhourly])
    return records["hh"]

direction = jax.tree.map(jnp.zeros_like, params)._replace(vcmax25=0.01 * params.vcmax25)
values, sensitivities = jax.jvp(outputs, (params,), (direction,))
# sensitivities["latent_heat_flux"]: change of each half-hour's latent heat for +1 % Vcmax25
```

Use reverse mode for calibration (one loss, many parameters) and forward mode for time series
of sensitivities to a few parameters or forcing directions (`jax.jacfwd` stacks several).

`run_chunk` is differentiable, in reverse and forward mode, with respect to the state, the
forcing, the PFT parameters and the patch weights. Gradients through iterative solvers come
from the implicit function theorem, so they never change the forward values.

### 6a. Where the derivative is not the exact one

A derivative is the slope of the model at one point. In a few places that slope is useless
for a calibration: it grows without bound over days, or it is zero while the response to a
realistic change is not. There the model uses a **derivative rule**: a bounded slope that
follows the response, but is not the exact derivative of the forward values. Every rule is a
setting in `model.yaml` `numerics` (gradients only: the forward results are the same, bit for
bit, either way), except grain growth's, which is fixed:

| Setting (`numerics`) | Default | Where the exact derivative fails | What the default does | When to change it |
|---|---|---|---|---|
| `water_stress_derivative` | `stabilized` | The stomata read the leaf water potential at the start of each Runge-Kutta stage; near the stress threshold a leaf alternates between open and closed and the exact derivative grows without bound over days | The derivative of the potential consistent with the transpiration it gives: 30-day mean derivatives of stressed patches within about 6 % of a finite change | `exact` only to check the exact derivative over a few steps |
| `obukhov_derivative` | `exact` | In stability transitions the Obukhov length overshoots from stage to stage; the exact derivative grows without bound over days (common in the wet-season cerrado, rare at a tower like CHATS7) | The exact derivative | `stabilized` for sensitivities over days where stability flips often: monthly means within about 12 % of a finite change; the gradient takes 1.7 times as long, with half as much memory again |
| `phase_change_derivative` | `stabilized` | A soil level that freezes down to the water that can stay liquid overshoots (CLM's scheme); exact derivatives reach 1e21 while a clay freezes | The derivative of the state whose liquid water is the amount that can stay liquid after the change: fluxes averaged over days within about 15 % of a finite change; the soil's ice with respect to its retention curve and water can be several times too small (a level freezes in on-off pulses, whose number no derivative sees) | `exact` only for windows without freezing down to the supercooled water |
| `soil_overflow_derivative` | `smoothed` | A brim-full level (water perched on frozen soil or excess ice) flips between overflowing and not; the forward values have many small kinks | The derivative of the limit with its corner rounded over 0.05 mm of water | `exact` only to check the exact derivative |
| `snow_albedo_derivative` | `interpolated` | CLM reads SNICAR's optical table at the grain radius rounded to a micrometre: the exact derivative is zero | The table's slope between its neighbouring rows (the optical properties change little from row to row) | `exact` (zero) only to compare with finite differences of tiny steps |
| (none: grain growth) | zero through the table | CLM reads the grain growth table at rounded temperature, temperature gradient and density; its time scale changes several hundredfold between neighbouring rows, so a slope between rows is tens of times off and of the wrong sign | No derivative through the table (the growth's other inputs keep theirs): at US-UMB the slopes then equal finite changes of 1 to 25 % over 28 days | See below: a change large enough to move layers to other rows is not seen |

### 6b. Where a derivative misleads a calibration

Some responses come from switches: a change of a parameter moves a discrete event (the day the
snow is gone, a layer forming), and the slope at one point cannot see that. These were found
by comparing slopes with secants over changes of 1, 10 and 25 % of each snow parameter, over
windows of a day to a season (US-UMB, winter 2000-2001; an Arctic bare gridcell, 2000-2001):

| Where | What the slope does | What to do |
|---|---|---|
| **Melt-out**: a window in which the snow disappears | The date the snow is gone moves with `b1_param`, `n_melt_coef`, `upplim_destruct_metamorph` and others (by up to two days for a 25 % change); window means then follow the date, which no slope sees: slopes several times too large or too small over 7 and 28 days | End snow windows before melt-out, or calibrate the melt-out date separately; before it the slopes are useful (at US-UMB, all 17 pairs that respond) |
| **A thin new snow** (about 1 cm, partly covering the ground) | Each step the snow reaches 1 cm a first layer forms and is merged away within the step; in that step the canopy's ground surface is the layer and the fluxes change by 15-40 W m-2. A 1 % change of a compaction parameter moves which steps reach 1 cm: over a day the slope is near zero while the response is not | Do not calibrate on the first days of a snow season; over 28 days the slopes recover (Arctic onset: 7 useful pairs) |
| **Grain growth table rows** (low-density new snow, large changes) | The derivative through grain growth's table is zero (above), so the albedo's response through the density moving layers to other rows is not seen: at the Arctic onset, the albedo's slope with respect to `upplim_destruct_metamorph` is a tenth of its response over 28 days (10 % moves a third of the layers to another row) | Check the albedo's slopes against a secant of 10 % in such windows; prefer fluxes and snow water as targets there |
| **Snow layers dividing and merging** | Each event is a switch of the forward model; the slopes on each side are right (tested step by step) | Windows of several days average over the events; check against secants |
| **A wet pack at 0 °C** | The ground's saturation vapour pressure switches from the water to the ice formula at 0 °C (CLM-ml v2 and CLM alike), a jump of 1.5e-4 of its value: no derivative with respect to the pack's temperature there | Use the pack's water or heat, not its temperature, as the quantity to change |
| **Snow-covered fraction near full cover** | The exact derivative of Swenson and Lawrence's fraction grows without bound as the cover nears 1 and at melt-out (no rule yet) | Check against secants where the cover is close to full or the snow is nearly gone |
| **Freezing soil with excess ice** (`soil.excess_ice`) | The forward model is piecewise with many small kinks; the exact derivative is the local slope, which changes all along a change of 1e-4 of the porosity | Use derivatives of means over days, checked against secants |

With these rules a gradient is the slope of a smoother model than the one that runs: a
finite difference at a single affected step disagrees by design. For a new case, compare the
gradient with secants of the time means over a 1 % and a 10 % change before trusting it.

---

## 7. Known limitations

What the model does not do, or does differently from what a user might expect:

- **Model limitations of CLM-ml v2** (science questions, unchanged): near-ground air several
  degrees too warm in strongly stable conditions (first-order closure cannot represent
  non-local mixing in the canopy); daytime latent heat biased high at CHATS (about
  70 W m⁻²); soil heat flux biased high; soil moisture prescribed by default.
- **Snow and frozen soil only with predicted soil water:** with prescribed soil water (the
  default) all soil water is liquid and there is no snow on the ground. With predicted
  soil water the soil water freezes and thaws as in CLM (`soil.freeze_thaw`, on by default)
  and snow reaching the ground forms CLM's snowpack (`snow.pack: layers`, the default), or
  lies there as a store of water until the soil's heat melts it (`snow.pack: store`;
  without the insulation of a snowpack, soil under lasting snow is colder in winter than
  CLM's). Under a leafless forest the snowpack lasts longer than CLM's: the heat it takes
  from warm air is CLM-ml v2's weak exchange with the ground (decision 201). Tower forcing has no snowfall unless `forcing.meteorology.snowfall` is set.
- **Sparse and buried canopies:** a vegetated patch with almost no leaves or stems, or
  buried by snow, keeps a minimum plant area and stays a canopy; CLM switches such a patch
  to bare ground step by step (open item O54). Only PFT 0 is bare ground.
- **Grid runs start without snow:** a CLM restart's snowpack is not read (open item O103).
- **Not CLM's ground everywhere:** no snow on the canopy beyond CLM-ml's interception store
  (O99), no aerosols in snow (O100), no freezing pond, no irrigation, no lateral exchange
  between soil columns.
- **A run continued from a restart** differs from the uninterrupted run in the step at the
  break: the last step of a run repeats its own forcing, as in CLM-ml v2 (open item O90).
- **Solvers** run a fixed number of iterations instead of Fortran's tolerances; results
  agree with Fortran within the validation tolerance.
- **Agreement with CLM-ml v2 end to end:** over May 2007 at CHATS one output column, the top
  layer's leaf water potential, correlates with the Fortran's at 0.99985, below the 0.9999
  required (up to 0.17 MPa on a few dry afternoons; open item O91, not diagnosed); every
  other column agrees, and the 24 canopy routines tested one by one equal their Fortran on
  the same input.
- **Transpiration and canopy-evaporation latent heat** outputs use the last sub-step's latent
  heat of vaporization; on steps where the air crosses 0 °C they are slightly off.
- **Not differentiable:** the nitrogen-profile coefficient (`nitrogen_profile`, a model.yaml
  setting) and the PFT parameters used only at setup (root profile, C3/C4 pathway, default
  canopy heights and leaf/stem profiles) give zero gradient through `Model`.
- **Gradients** over many days of water-stressed weather, freezing soil, perched water and
  snow use derivative rules that are not the exact derivative of the forward values, and
  some responses (melt-out, a thin new snow) come from switches no derivative sees
  (section 6).
- **Grid runs:** orbital parameters are those of the start year; real 1° patches amplify
  round-off (a 1e-15 change in leaf area can move latent heat by several W m⁻² in some
  patches after sunrise); a patch that fails a check still counts in its chunk's gridcell
  means.
- **Output caveats:** layers above a patch's top layer are NaN; `soil_water_stress` is 1
  with the WUE stomatal scheme (which uses leaf water potential instead);
  `stem_area_added` is the stem area added to keep every leafy layer above the minimum plant
  area.
- `Model.chunks()` starts at step 1 (the setup runs step 0).

The open issues are tracked in
[`docs/design/open_items.md`](repo:docs/design/open_items.md).

## 8. Where to read more

- [What the model contains and how it was checked](checks.md): every part and its tests.
- `README.md`: install and run CHATS7.
- `examples/run_tower.py`, `examples/run_global.py`: a tower run and a global run from Python.
- `configs/README.md`: the ready-made experiment folders.
- `docs/design/model_overview.md`: the same material in more detail, with every input and
  state field, and diagrams of the data flow and of one step.
- `docs/design/decisions.md`: every design and science decision, numbered.
- `docs/design/open_items.md`: open issues, known departures and limitations.
- `docs/design/numerics_and_regression.md`: solvers, round-off and the regression tests.
- `CONTRIBUTING.md`: adding a process or scheme, and the tests every change must pass.
