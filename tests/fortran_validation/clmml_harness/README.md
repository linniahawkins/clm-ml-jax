# CLM-ml v2 harness: golden data from CLM-ml v2's own Fortran

The golden files of CLM-ml v2's canopy routines (`../golden_IO/clmml/*.json.gz`) are made
here. CLM-ml v2's Fortran ([gbonan/CLM-ml_v2.CHATS](https://github.com/gbonan/CLM-ml_v2.CHATS),
commit `8d1cc40`) is run over CHATS April and May 2007 with the repository's namelists. On
chosen steps it records the canopy state of the patch just before and just after each
routine call. `../test_golden_clmml.py` gives the JAX routine the state before the call and
requires the state after it (relative tolerance 1e-9). Running the tests needs none of this;
the harness is only needed to remake the golden data, on Derecho.

## How it works

`build.py` clones the Fortran (if absent; `$CLMML_FORTRAN` or `$SCRATCH/CLM-ml_v2.CHATS`),
checks it is at `8d1cc40` without local changes, and copies it to a work directory
(`$SCRATCH/clmml_harness`). The checkout is never changed. In the copy:

1. `multilayer_canopy/MLCaptureMod.F90` is added. `build.py` writes it from the declarations
   of the canopy type (`MLCanopyFluxesType.F90`), the parameter modules and the constants
   and settings modules. It writes every canopy field of the patch, a few soil column
   fields (read by `SoilResistance`), the patch's PFT parameters, the constants and the
   settings.
2. `MLCanopyFluxesMod.F90`: one `use` line and a `call capture_state` line just before and
   just after each routine call of `CAPTURED_CALLS`. Nothing else changes.
3. `offline_executable/Makefile`: the new module added.

Before building, `build.py` compares the copy with the checkout file by file and stops
unless those are the only differences. It then builds with the repository's Makefile
(nvfortran 25.9, the Makefile's flags) and runs, in a batch job (`qcmd`, account P93300041,
about 10 minutes), each month twice:

- without recording: `choose_steps` picks 15 steps a month from that run's `.out` files
  (the most unstable step, the most stable and the calmest nights, the driest leaves, a wet
  canopy evaporating, dew forming, sunrise and sunset, midday, and six random steps with a
  fixed seed), each recorded at sub-step 1 stage 1 and sub-step 4 stage 3 (`STAGES`);
- with recording: `runs/<month>_capture/capture/n<step>_s<sub-step>_k<stage>.txt`.

`generate_golden.py` checks that recording did not change the model (the two runs' `.out`
files are identical) and writes one golden file per routine. A file keeps, for each call,
the fields the routine refers to: every `mlcanopy_inst%<field>` in its text and in the text
of the routines it names, followed through `multilayer_canopy/` (plus the layer grid); and
the parameters, constants and settings of each month (some are set at the run's start: the
acclimation terms follow the run's mean temperature).

| File | What it is |
|---|---|
| `build.py` | copies, instruments, checks, builds and runs (batch job) |
| `generate_golden.py` | builds and runs (unless `--no-run`), then writes `golden_IO/clmml/*.json.gz` |

## Remaking the golden data

    python tests/fortran_validation/clmml_harness/generate_golden.py            # build, run, write
    python tests/fortran_validation/clmml_harness/generate_golden.py --no-run   # write from the last run

The same commit, compiler and namelists give the same numbers.

## Record format

One line per variable: `name lower1 size1 lower2 size2 ... : values`, the values in Fortran
(column-major) order with 17 significant digits; the patch dimension is removed and layer
dimensions stop at the patch's `ncan`. A record starts with
`record <routine>[_sun|_sha] before|after nstep nstep_ml irk patch calday`.

## Adding a routine

1. Its call in `MLCanopyFluxes` to `CAPTURED_CALLS` (with where it is called: step,
   sub-step or stage); a routine called elsewhere needs its own capture lines.
2. An adapter and a test in `../test_golden_clmml.py`.

## Practical notes

- **The Fortran reads `../rsl_lookup_tables/psihat.nc`** relative to where it runs:
  `build.py` links that directory beside the run directories.
- **`get_curr_calday` of the offline stub reads its optional `offset` unconditionally:**
  pass `offset=0`.
- **The Fortran's own output depends on the compiler:** this build differs from the `.out`
  files in `tests/fortran_output_files` at 11 of 1 488 steps in the top-layer leaf water
  potential (up to 0.2 MPa; O91).
- **Solvers:** Fortran's Obukhov length and WUE stomatal conductance stop at 0.1 m and
  0.001 mol m⁻² s⁻¹; the tests require ours within those and test the other outputs from
  the Fortran's solved values (decision 233).
