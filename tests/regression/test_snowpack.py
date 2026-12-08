"""
CLM's snowpack, end to end (model.yaml ``snow.pack: layers``).

- At CHATS in May no snow falls: the run with the snowpack equals the run with snow lying
  on the ground (``store``) to the model's round-off sensitivity (the two are different
  compiled programs, whose roundings differ in the last bit; the canopy amplifies that),
  and its water bit for bit.
- A cold CHATS (the tower's air 18 K colder, its soil starting 18 K colder, 30 mm of
  snowfall in the first night): a pack of several layers forms and is bright, melts by
  day, water and energy are conserved at every step (the run checks the snow's water and
  the snow and soil's energy), the snow's water adds up over the run, and the run resumed
  from a restart written after its first day gives the same results, bit for bit: the
  snowpack is in the restart.
- ``snow.pack: layers`` (the default) is used with predicted soil water that freezes and thaws.

(The cold CHATS is not a site: it tests the code.)
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.regression

ROOT = Path(__file__).resolve().parents[2]
TOWER_FILE = ROOT / "data/input_files/tower-forcing/CHATS7/2007-05.nc"
HISTORY_FILE = ROOT / "data/input_files/clm5_0/CHATS7/CHATS_A15.clm2.h1.2007-04-01-00000_22Jul25.nc"
COLDER = 18.0  # K
SURFACE = {"max_saturated_fraction": 0.4, "slope": 1.0, "elevation_std": 10.0}
VARIABLES = [
    "snow_water", "snow_depth", "snow_cover_fraction", "snow_layers", "ground_albedo_direct",
    "snowpack_melt", "snowpack_drainage", "snowpack_sublimation", "ground_roughness",
    "exposed_leaf_area_index", "snow_layer_temperature", "snow_layer_grain_radius",
    "snow_on_ground", "latent_heat_flux", "sensible_heat_flux", "ground_heat_flux",
    "ground_water_input", "ground_evaporation", "soil_liquid_water", "soil_ice",
    "net_radiation",
]  # fmt: skip


def _files(folder: Path, cold: bool) -> tuple[Path, Path]:
    """Copies of the CHATS tower file and CLM history with the history's total leaf and stem
    area (the exposed ones: no snow at CHATS); cold: ``COLDER`` K colder (the longwave with
    the air's fourth power), 30 mm of precipitation in the first night (it falls as snow)."""
    import netCDF4

    folder.mkdir(parents=True, exist_ok=True)
    tower, history = folder / "tower.nc", folder / "history.nc"
    shutil.copy(TOWER_FILE, tower)
    shutil.copy(HISTORY_FILE, history)
    with netCDF4.Dataset(history, "a") as ds:
        for total, exposed in (("TLAI", "ELAI"), ("TSAI", "ESAI")):
            v = ds.createVariable(total, ds[exposed].dtype, ds[exposed].dimensions)
            v[:] = ds[exposed][:]
        if cold:
            ds["TSOI"][:] = ds["TSOI"][:] - COLDER
    if cold:
        with netCDF4.Dataset(tower, "a") as ds:
            air = ds["TBOT"][:]
            ds["FLDS"][:] = ds["FLDS"][:] * ((air - COLDER) / air) ** 4
            ds["TBOT"][:] = air - COLDER
            rain = ds["PRECTmms"][:]
            rain[:144] = 0.0
            rain[18:30] = 1.4e-3  # 30 mm in the first night
            ds["PRECTmms"][:] = rain
    return tower, history


def _experiment(workdir: Path, length: str, files, *, pack="layers", restart=None):
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))
    from clm_ml.experiment import load_experiment
    from tests.experiment_tools import make_experiment

    run = {
        "time": {"length": length},
        "execution": {"chunk": "1 day"},  # a restart continues at a chunk's start
        "output": {
            "directory": str(workdir / "out"),
            "streams": [{"name": "step", "frequency": "step", "statistic": "instantaneous",
                         "variables": VARIABLES + ["soil_temperature"]}],
        },
        "forcing": {
            "meteorology": {"files": [str(files[0])], "snowfall": "by_temperature"},
            "clm_history": {"file": str(files[1])},
        },
    }  # fmt: skip
    if restart is not None:
        run["initial_conditions"] = {"source": "restart", "restart_file": str(restart)}
    make_experiment(
        workdir,
        namelist=ROOT / "data" / "namelists" / "nl.CHATS7.1day",
        run=run,
        model={"soil": {"water": "predicted", "freeze_thaw": True}, "snow": {"pack": pack}},
        domain=lambda data: data["towers"]["CHATS7"]["soil"].update(SURFACE),
    )
    return load_experiment(workdir)


def test_without_snow_the_snowpack_run_equals_the_store_run(tmp_path):
    files = _files(tmp_path / "inputs", cold=False)
    layers = _experiment(tmp_path / "layers", "1 day", files).execute(quiet=True)["step"]
    store = _experiment(tmp_path / "store", "1 day", files, pack="store").execute(quiet=True)
    store = store["step"]
    for name in VARIABLES:
        if np.all(np.isnan(store.data[name])):  # only the snowpack has it
            continue
        scale = np.abs(store.data[name]).max()
        np.testing.assert_allclose(
            layers.data[name], store.data[name], rtol=1e-9, atol=1e-10 * scale, err_msg=name
        )
    np.testing.assert_allclose(layers.soil_temperature, store.soil_temperature, rtol=1e-12)
    for name in ("ground_water_input", "soil_ice", "snow_on_ground"):
        np.testing.assert_array_equal(layers.data[name], store.data[name], err_msg=name)
    assert np.all(layers.data["snow_water"] == 0.0)
    assert np.all(layers.data["ground_roughness"] == 0.01)


def test_a_cold_day_builds_a_snowpack_that_conserves_and_restarts(tmp_path, monkeypatch):
    from clm_ml import driver

    files = _files(tmp_path / "inputs", cold=True)
    full_run = _experiment(tmp_path / "full", "2 days", files)
    with monkeypatch.context() as patch:
        patch.setattr(driver, "restart_boundary", lambda start, end, every: True)
        outputs = full_run.execute(quiet=True)["step"]
    full = outputs.data
    after_first_day = Path(str(full_run.restart_path) + ".prev")
    assert after_first_day.exists()
    for name in VARIABLES:
        assert full[name].shape[0] == 96, name

    water, layers = full["snow_water"][:, 0], full["snow_layers"][:, 0]
    # the snowfall of the first night builds a pack of several layers, bright and smooth
    assert water.max() > 25.0 and layers.max() >= 3
    snowy = layers > 0
    after_snowfall = snowy & (np.arange(96) >= 30)
    assert np.all(full["ground_albedo_direct"][after_snowfall, 0, 0] > 0.85)
    # (the roughness of a step is that of the snow at its start)
    assert np.all(full["ground_roughness"][after_snowfall, 0] < 1.0e-3)
    assert np.nanmax(full["snow_layer_temperature"][:, 0]) <= 273.15 + 1e-9
    # it melts by day; the melt water drains to the soil
    assert full["snowpack_melt"].max() > 0.0
    assert full["snow_cover_fraction"][after_snowfall, 0].min() > 0.9
    # the snow's water over the run: the snowfall, less what drained, sublimed and
    # evaporated (no rain falls; the water written at a step is that of its end)
    snowfall = water[0] + 30.0
    assert water.max() <= snowfall + 1e-6
    # every layer's temperature is finite, and NaN above the top layer
    t = full["snow_layer_temperature"][:, 0]
    for k in range(96):
        n = int(layers[k])
        assert np.all(np.isfinite(t[k, :n])) and np.all(np.isnan(t[k, n:]))

    # resumed after the first day: the same second day
    resumed = _experiment(tmp_path / "resumed", "2 days", files, restart=after_first_day)
    second = resumed.execute(quiet=True)["step"]
    for name in VARIABLES:
        assert second.data[name].shape[0] == 49
        np.testing.assert_array_equal(second.data[name], full[name][-49:], err_msg=name)


def test_the_snowpack_is_the_default_with_predicted_soil_water_that_freezes():
    from clm_ml.config import ModelConfig

    assert ModelConfig().snow.pack == "layers"
    assert not ModelConfig().snowpack  # prescribed soil water (CHATS7): no snow kept
    assert ModelConfig.from_dict({"soil": {"water": "predicted"}}).snowpack
    assert not ModelConfig.from_dict(
        {"soil": {"water": "predicted", "freeze_thaw": False}}
    ).snowpack
    assert not ModelConfig.from_dict(
        {"soil": {"water": "predicted"}, "snow": {"pack": "store"}}
    ).snowpack
