"""
The conservation checks can fail: a check that never fires would hide an error.

- Every check of ``BALANCE_CHECKS``: an error just above its tolerance stops the run (the
  host's check of a chunk), naming the check; at the tolerance it does not.
- The checks added for the release, with an error put into the physics (``monkeypatch``) of a
  4-step CHATS7 run: intercepted water lost from the canopy (1e-4 mm per stage), and leaf
  fluxes that no longer agree with the implicit flux-profile solution (1e-2 W m-2 more
  sensible heat, Fortran's ``ErrorCheck01``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.regression

ROOT = Path(__file__).resolve().parents[2]


def _simulation_stub(n_patches: int):
    """The parts of a simulation the host's check reads."""

    class Sim:
        names = [f"patch{p}" for p in range(n_patches)]
        real_index = np.arange(n_patches)

    Sim.n_patches = n_patches
    return Sim()


@pytest.mark.parametrize("check", range(18))
def test_each_check_stops_the_run_above_its_tolerance(check):
    sys.path.insert(0, str(ROOT / "src"))
    from clm_ml import driver
    from clm_ml.checks import BALANCE_CHECKS, ModelError

    assert len(BALANCE_CHECKS) == 18
    name, tol = BALANCE_CHECKS[check]
    sim = _simulation_stub(2)
    errors = np.zeros((2, len(BALANCE_CHECKS)))
    errors[1, check] = tol
    driver.check_batch_balance(errors, sim, "test")  # at the tolerance: passes
    errors[1, check] = tol * (1.0 + 1e-6) if tol > 0 else 1.0
    with pytest.raises(ModelError, match="patch1"):
        driver.check_batch_balance(errors, sim, "test")
    with pytest.raises(ModelError) as raised:
        driver.check_batch_balance(errors, sim, "test")
    assert name in str(raised.value)


def _run_four_steps(tmp_path: Path):
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))
    from clm_ml.experiment import load_experiment
    from tests.experiment_tools import make_experiment

    work = tmp_path / "run"
    make_experiment(
        work,
        namelist=ROOT / "data" / "namelists" / "nl.CHATS7.1day",
        run={"time": {"length": "4 steps"}},
    )
    return load_experiment(work).execute(write=False, quiet=True)


def test_lost_intercepted_water_stops_the_run(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "src"))
    from clm_ml.checks import ModelError
    from clm_ml.processes import canopy_water

    evaporation = canopy_water.evaporation

    def leaking(h2ocan, dpai, *args):
        out = evaporation(h2ocan, dpai, *args)
        return out.at[0].add(-1.0e-4)  # 1e-4 mm vanishes from the lowest layer

    monkeypatch.setattr(canopy_water, "evaporation", leaking)
    with pytest.raises(ModelError, match="intercepted water balance"):
        _run_four_steps(tmp_path)


def test_leaf_fluxes_off_the_implicit_solution_stop_the_run(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "src"))
    from clm_ml.checks import ModelError
    from clm_ml.processes import flux_profile

    leaf_fluxes = flux_profile.leaf_fluxes

    def off(*args, **kwargs):
        f = leaf_fluxes(*args, **kwargs)
        return f._replace(shleaf=f.shleaf + 1.0e-2)

    monkeypatch.setattr(flux_profile, "leaf_fluxes", off)
    with pytest.raises(ModelError, match="ErrorCheck01"):
        _run_four_steps(tmp_path)
