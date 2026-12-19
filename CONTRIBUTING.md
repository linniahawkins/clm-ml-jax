# Contributing to CLM-ML-JAX

This guide is for land-surface scientists and developers who want to add a process or a
scheme, fix a bug, or improve the documentation. The model is a scientific tool: it must
reproduce the Fortran it translates (CLM-ml v2 for the canopy, CTSM 5.4 for the soil water,
frozen soil, snowpack and bare ground), so changes are tested against it.

## Development setup

```bash
git clone https://github.com/linniahawkins/clm-ml-jax.git
cd clm-ml-jax
pip install -e ".[dev]"      # dev extras: pytest, pytest-cov, black, ruff

clm-ml --help
clm-ml run configs/chats7_1day          # one day at CHATS7 (about a minute on a CPU)
python -m pytest tests/clm_ml tests/fortran_validation -m "not slow" -q
```

## Repository layout

```
src/clm_ml/
  processes/    the processes, pure functions on 0-based arrays   <- most contributions go here
  step.py       one time step of one patch (State + inputs + constants -> StepState)
  bare_step.py  one time step of one bare-ground patch (PFT 0), same signature
  ground_column.py  the soil and snow column before and after the step's surface fluxes
  state.py      State (prognostic), Diagnostics, PatchLayers
  setup/        every patch's constants and initial state (pure functions)
  driver.py     compiled chunks over all patches, output streams, checks, restarts
  experiment.py experiment folders: load, new, upgrade, run
  run.py, domain.py, config.py, params.py   the four files' settings (run, domain, model, params)
  compsets/      what `clm-ml new` copies (towers, parameter sets, experiments)
  io/           tower and CLM history readers, restarts (netCDF), legacy .out writer, YAML schema
configs/        the compsets written out as experiment folders
data/           CHATS7 forcing and the CLM-ml namelists (test and example data)
tests/
  clm_ml/              unit tests (fast)
  fortran_validation/  routine tests against Fortran golden values (rtol 1e-9), with the two
                       harnesses that make them: clmml_harness/ (CLM-ml v2's canopy routines)
                       and ctsm_harness/ (CTSM 5.4's soil, snow and bare-ground routines)
  regression/          end-to-end runs against committed references
  test_gradient_accuracy*.py, test_differentiability.py   the gradient tier
docs/design/    decisions.md (decision register), open_items.md, model_overview.md, numerics
```

## Adding a process or a scheme

1. **Write it by process** in `src/clm_ml/processes/`: pure functions on 0-based arrays (layers
   from the ground up, leaves sunlit/shaded, bands visible/near-infrared); everything read is an
   argument and everything changed is returned. No hidden globals.
2. **Name the Fortran source** in the docstring (`Fortran reference: MLFooMod.F90::Bar`) and the
   paper for any choice not in Fortran.
3. **Masks, not loops:** compute on every layer slot and keep results with the masks of
   `clm_ml.processes.layers`; no Python loops over layers inside the step, no `if` on traced
   values (`jnp.where`, `lax.cond`), no host callbacks in compiled code.
4. **Static choices vs numbers:** a scheme choice is a model.yaml option; every number that could
   be calibrated is a per-PFT parameter in params.yaml (`clm_ml.params.PARAM_SPECS`) and stays
   differentiable.
5. **64-bit precision:** `clm_ml` enables float64; constants are Python floats.

## Adding or changing a setting

Every setting of `run.yaml`, `domain.yaml` and `model.yaml` is declared once in the code with
`clm_ml.io.yaml_schema.option(...)`: its default (or required), its explanation, the Fortran
name it replaces, and when it applies (`applies="towers"`, `when={"source": "file"}`). The
generated files, the error messages and the reference documentation come from these
declarations. After adding or changing one:

- give the old form to `clm-ml upgrade` if a setting was renamed or regrouped
  (`clm_ml.experiment._migrate`);
- regenerate the folders in `configs/`:
  `clm-ml new configs/NAME --from NAME --force` for each compset
  (`tests/clm_ml/test_configs.py` checks they are current);
- record the decision in `docs/design/decisions.md`.

## Tests and the regression policy

End-to-end runs cost about a minute each, so test in tiers:

- **after each edit:** `python -m pytest tests/clm_ml tests/fortran_validation -m "not slow" -q`
  plus the test being written;
- **before each commit:** the bit-for-bit and noise-twin tests
  (`python -m pytest tests/regression/test_end_to_end_regression.py
  tests/regression/test_clm_ml_equivalence.py -m regression -q`), plus the changed feature's own
  end-to-end test;
- **at the end of a piece of work, before merging into `main`:** all of
  `tests/regression -m regression`, the slow tests (among them the comparison with CLM-ml
  v2's Fortran over May 2007, `tests/test_fortran_python_comparison.py`), the CPU gradient
  tier (`python tests/gradient_tier.py`, about an hour) and, for changes to compiled code,
  the same tier on a GPU (`jobs/grad_gpu.pbs` on Derecho).

A new derivative is checked against central finite differences, with the tolerance fixed
before running. The time of a run or a gradient is measured from the third call
(`timing/`).

A refactor that should not change the arithmetic must pass **bit for bit**. Every change must
pass the **noise-twin** test (within the model's own round-off sensitivity, twins perturbed by
1e-12). A science change is the maintainer's decision; it regenerates the reference
(`python tests/regression/record_run.py --update-reference`) explicitly, in its own commit,
recorded in `docs/design/decisions.md`. Never edit the Fortran golden JSON files to make a test
pass.

**Fortran golden tests.** A translated routine is tested against its Fortran on recorded
inputs and outputs (relative tolerance 1e-9). The golden files are made by running the
Fortran itself, never written by hand:

- CLM-ml v2's canopy routines: `tests/fortran_validation/clmml_harness/` builds CLM-ml v2
  with a capture module and records each routine's state before and after its call on
  chosen steps of CHATS (its `README.md`); the test is `test_golden_clmml.py`.
- CTSM 5.4's routines: `tests/fortran_validation/ctsm_harness/` adds drivers to CTSM's own
  unit-test framework (pFUnit) that call one routine on inputs sweeping its cases (its
  `README.md`); the tests are `test_golden_jax.py` and the `test_golden_*` files of each
  process (soil water, frozen soil, snow, bare ground).

Both harnesses run on Derecho and copy the Fortran checkout rather than change it. Every
translated function names its Fortran in its docstring (`Fortran reference:
Module.F90::Subroutine`).

## Code style

```bash
black --check --line-length 100 src tests timing examples && ruff check src tests timing examples
```

Both run in CI, as does the documentation build
(`sphinx-build -W --keep-going -b html docs docs/_build/html`; warnings are errors). The settings
reference is generated from the option declarations (`docs/_ext/settings_reference.py`), so a
new setting's explanation is its documentation.

## Workflow

Work happens on a branch per piece of work, merged into `main` by pull request; commits are
made when the tests of the tiers above pass. Record design decisions in `docs/design/decisions.md` and open
questions in `docs/design/open_items.md` in the same commit as the change.

## Reporting bugs

Open an issue at https://github.com/linniahawkins/clm-ml-jax/issues with:
- a minimal experiment folder or script that reproduces it;
- the Python and JAX versions (`python --version`, `python -c "import jax; print(jax.__version__)"`);
- the expected and actual output.
