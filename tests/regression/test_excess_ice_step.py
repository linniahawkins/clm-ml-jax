"""Excess ice in the model's step (``model.yaml`` ``soil.excess_ice``): a CHATS column given
ice lenses in warm soil melts them in its first step, and the step's soil temperature and
excess ice equal those recomputed from the step's ground heat flux with the levels
thickened by the excess ice, as CLM's ``SoilTemperature`` thickens them (and differ from
those of unthickened levels, so that the check would see the thickening left out); water
of the soil (liquid, ice, excess ice) is conserved.
"""

from __future__ import annotations

import sys
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pytest

pytestmark = pytest.mark.regression

ROOT = Path(__file__).resolve().parents[2]
LENS = 60.0  # kg m-2 of excess ice in each of levels 2-8 (0-based 1-7)


def _model(tmp_path):
    sys.path.insert(0, str(ROOT))
    import jax

    jax.config.update("jax_enable_x64", True)
    from clm_ml.experiment import load_experiment
    from clm_ml.model import Model
    from tests.experiment_tools import chats7_tower, make_experiment

    exice = tmp_path / "exice.nc"  # the cold start's dataset: none here
    with nc.Dataset(exice, "w") as ds:
        ds.createDimension("time", 1)
        ds.createDimension("lat", 2)
        ds.createDimension("lon", 2)
        ds.createVariable("lat", "f8", ("lat",))[:] = [-90.0, 90.0]
        ds.createVariable("lon", "f8", ("lon",))[:] = [0.0, 180.0]
        ds.createVariable("EXICE", "f8", ("time", "lat", "lon"))[:] = 0.0
    tower = chats7_tower()
    tower["soil"].update(max_saturated_fraction=0.4, slope=1.0)
    folder = make_experiment(
        tmp_path / "run",
        run=lambda d: d["initial_conditions"].update(excess_ice_file=str(exice)),
        domain=lambda d: d.update(towers={"CHATS7": tower}),
        model={  # snow as the store: the snowpack has test_snowpack.py
            "soil": {"water": "predicted", "freeze_thaw": True, "excess_ice": True},
            "snow": {"pack": "store"},
        },
    )
    return Model.from_experiment(load_experiment(folder))


def test_the_step_melts_excess_ice_on_thickened_levels(tmp_path):
    import jax.numpy as jnp

    from clm_ml.output_streams import StreamSpec
    from clm_ml.processes import soil
    from clm_ml.processes.constants import denice

    model = _model(tmp_path)
    state = model.initial_state()
    n_soil = state.soil.liquid_water.shape[1]
    lens = jnp.zeros(n_soil).at[1:8].set(LENS)[None]
    state = state._replace(soil=state.soil._replace(excess_ice=lens))
    t0 = np.asarray(state.soil.temperature)[0]
    assert np.all(t0[1:8] > 273.15) and np.all(np.asarray(state.soil.ice) == 0.0)

    names = ("soil_temperature", "soil_excess_ice", "ground_heat_flux", "excess_ice_melt",
             "ground_subsidence", "soil_liquid_water", "soil_ice", "soil_water_balance_error")  # fmt: skip
    stream = StreamSpec("s", "step", "instantaneous", names)
    end, out = model.run_chunk(state, model.forcing(1, 1), 1, streams=[stream])
    out = {k: np.asarray(v)[0, 0] for k, v in out["s"].items()}

    # the lenses melt in part
    melted = LENS * 7 - float(np.sum(out["soil_excess_ice"][:n_soil]))
    assert 0.0 < melted < LENS * 7
    dtime = float(model.run.step_seconds)
    np.testing.assert_allclose(out["excess_ice_melt"] * dtime, melted, rtol=1e-12)
    np.testing.assert_allclose(out["ground_subsidence"] * dtime, melted / denice, rtol=1e-12)
    # water of the soil kept: liquid + ice + excess ice changes only by the hydrology's net
    # input, which its balance check closes
    assert abs(out["soil_water_balance_error"]) < 1e-9

    # the step's soil temperature and excess ice, recomputed from its ground heat flux
    k = model.constants()
    c = {f: np.asarray(getattr(k, f))[0] for f in ("dz", "z", "zi", "watsat", "tkmg", "tkdry",
                                                    "csol", "sucsat", "bsw", "nbedrock")}  # fmt: skip
    n = c["dz"].size
    excess = np.concatenate([np.asarray(lens)[0], np.zeros(n - n_soil)])
    liq = np.concatenate([np.asarray(state.soil.liquid_water)[0], np.zeros(n - n_soil)])
    ice = np.zeros(n)

    def recompute(thicken: bool):
        dz, z, zi = c["dz"], c["z"], c["zi"]
        if thicken:
            dz = dz + excess / denice
            zi = zi + np.cumsum(excess) / denice
            z = 0.5 * (np.concatenate([[0.0], zi[:-1]]) + zi)
        th = soil.soil_thermal_properties(
            jnp.asarray(t0), liq, ice, 0.0, 0.0, dz, z, zi, c["watsat"], c["tkmg"], c["tkdry"],
            c["csol"], c["nbedrock"], excess_ice=jnp.asarray(excess),
        )  # fmt: skip
        t_new, _ = soil.soil_temperature(
            jnp.asarray(t0), th.tk, th.cv, z, out["ground_heat_flux"], dtime
        )
        change = soil.phase_change(
            t_new[:n_soil], liq[:n_soil], ice[:n_soil], 0.0, 0.0, dtime / th.cv[:n_soil], 0.0,
            0.0, c["watsat"][:n_soil], c["sucsat"][:n_soil], c["bsw"][:n_soil], dz[:n_soil],
            dtime, excess_ice=jnp.asarray(excess[:n_soil]),
        )  # fmt: skip
        return np.asarray(change.t_soisno), np.asarray(change.excess_ice)

    t_thick, ex_thick = recompute(True)
    np.testing.assert_allclose(out["soil_temperature"][:n_soil], t_thick, rtol=0, atol=1e-9)
    np.testing.assert_allclose(out["soil_excess_ice"][:n_soil], ex_thick, rtol=0, atol=1e-9)
    t_flat, ex_flat = recompute(False)
    assert np.max(np.abs(ex_flat - ex_thick)) > 1e-6 or np.max(np.abs(t_flat - t_thick)) > 1e-6
