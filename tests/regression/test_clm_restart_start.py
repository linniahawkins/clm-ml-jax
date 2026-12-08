"""Grid runs that start from a CLM restart (``run.yaml`` ``initial_conditions.source:
clm_restart``): every patch starts from its gridcell's natural vegetated column, and the
run conserves water from the first step.

Needs the 1° global input files and CTSM's initial-condition file on NCAR's GLADE file
system (skipped elsewhere).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.regression

ROOT = Path(__file__).resolve().parents[2]
CLM_RESTART = (
    "/glade/campaign/cesm/cesmdata/cseg/inputdata/lnd/clm2/initdata_esmf/ctsm5.3/"
    "ctsm53n04ctsm52028_f09_g17_BgcCrop_exice_hist.clm60.r.2000-01-01.nc"
)
REGION = {"lat": [45.5, 46.5], "lon": [-95.0, -93.0]}  # Minnesota, frozen on 1 January
PERMAFROST = {"lat": [69.0, 70.5], "lon": [-152.0, -148.0]}  # Alaska's North Slope
EXICE_FILE = "/glade/campaign/cesm/cesmdata/cseg/inputdata/lnd/clm2/paramdata/exice_init_0.125x0.125_c20220516.nc"


def _folder(tmp_path, soil: dict, region=REGION, source="clm_restart"):
    sys.path.insert(0, str(ROOT))
    from tests.experiment_tools import make_experiment
    from tests.regression.test_grid_setup import HIST, SURFACE, TRENDY

    if not all(Path(p).exists() for p in (SURFACE, TRENDY, f"{HIST}.2000-01.nc", CLM_RESTART)):
        pytest.skip("1° global input files or the CLM restart (NCAR GLADE) not available")

    def run(d):
        d["time"].update(start="2000-01-01T00:00", length="1 days", calendar="gregorian")
        d["forcing"]["gridded"]["co2"] = {"source": "constant", "ppm": 383}
        if source == "clm_restart":
            d["initial_conditions"] = {"source": "clm_restart", "clm_restart_file": CLM_RESTART}
        d["initial_conditions"]["excess_ice_file"] = EXICE_FILE
        d["output"] = {
            "directory": str(tmp_path / "out"),
            "streams": [{"name": "step", "frequency": "step", "statistic": "instantaneous",
                         "level": ["patch"],
                         "variables": ["soil_water_balance_error", "soil_ice",
                                       "soil_liquid_water", "latent_heat_flux",
                                       "soil_excess_ice", "excess_ice_melt"]}],
        }  # fmt: skip

    def model(d):
        d["numerics"].update(on_patch_error="stop", max_failed_patch_fraction=0.01)
        d["soil"].update(soil)
        d["snow"]["pack"] = "store"  # the soil's start; the snowpack has test_snowpack.py

    return make_experiment(
        tmp_path / "grid", compset="grid_1deg_2000", run=run, model=model,
        domain={"grid": {"surface_data": SURFACE, "land_mask": f"{HIST}.2000-01.nc",
                         "region": region}},
    )  # fmt: skip


def _clm_columns(experiment):
    """CLM's natural vegetated column of each patch's gridcell, read directly."""
    import netCDF4

    d = experiment.domain
    g = np.asarray(d.patches.gridcell_index)
    with netCDF4.Dataset(CLM_RESTART) as ds:
        lat, lon = ds["grid1d_lat"][:], ds["grid1d_lon"][:]
        natural = np.flatnonzero(ds["cols1d_ityplun"][:] == 1)
        grid_of = ds["cols1d_gridcell_index"][:][natural] - 1
        cols = []
        for la, lo in zip(d.gridcells.latitude[g], d.gridcells.longitude[g]):
            k = np.flatnonzero((lat == la) & (np.mod(lon, 360.0) == np.mod(lo, 360.0)))
            cols.append(int(natural[np.flatnonzero(grid_of == k[0])[0]]))
        get = {name: np.array([ds[name][c] for c in cols]) for name in
               ("T_SOISNO", "H2OSOI_LIQ", "H2OSOI_ICE", "ZWT", "ZWT_PERCH", "FROST_TABLE",
                "H2OSFC", "EXCESS_ICE")}  # fmt: skip
    return get


def test_grid_run_starts_from_clm_restart(tmp_path):
    """With predicted, freezing soil water each patch starts with its gridcell's natural
    column of the CLM restart exactly (soil temperature, liquid water and ice of the
    hydrologically active levels, water table, perched water table, frost table, pond), and
    a day of the run closes every patch's water balance."""
    from clm_ml import driver
    from clm_ml.experiment import load_experiment

    experiment = load_experiment(_folder(tmp_path, {"water": "predicted", "freeze_thaw": True}))
    clm = _clm_columns(experiment)
    soil = driver.simulation(experiment).state0.soil
    np.testing.assert_array_equal(soil.temperature, clm["T_SOISNO"][:, 12:37])
    np.testing.assert_array_equal(soil.liquid_water, clm["H2OSOI_LIQ"][:, 12:32])
    np.testing.assert_array_equal(soil.ice, clm["H2OSOI_ICE"][:, 12:32])
    for mine, theirs in (("water_table_depth", "ZWT"), ("perched_water_table_depth", "ZWT_PERCH"),
                         ("frost_table_depth", "FROST_TABLE"), ("surface_water", "H2OSFC")):  # fmt: skip
        np.testing.assert_array_equal(getattr(soil, mine), clm[theirs], err_msg=mine)
    assert np.all(soil.ice[:, 0] > 0.0)  # Minnesota on 1 January: frozen at the top

    out = experiment.execute(write=False, quiet=True)["step"].data
    assert np.all(np.isfinite(out["latent_heat_flux"]))
    assert np.max(np.abs(out["soil_water_balance_error"])) < 1e-9


def test_without_freeze_thaw_the_ice_is_counted_as_liquid(tmp_path):
    """Without freeze and thaw the restart's ice joins the liquid water (the water is kept);
    with prescribed soil water only the soil temperature is taken from the restart."""
    from clm_ml import driver
    from clm_ml.experiment import load_experiment

    experiment = load_experiment(_folder(tmp_path / "a", {"water": "predicted",
                                                          "freeze_thaw": False}))  # fmt: skip
    clm = _clm_columns(experiment)
    soil = driver.simulation(experiment).state0.soil
    np.testing.assert_array_equal(
        soil.liquid_water, clm["H2OSOI_LIQ"][:, 12:32] + clm["H2OSOI_ICE"][:, 12:32]
    )
    assert np.all(soil.ice == 0.0)
    prescribed = load_experiment(_folder(tmp_path / "b", {"water": "prescribed"}))
    soil = driver.simulation(prescribed).state0.soil
    np.testing.assert_array_equal(soil.temperature, clm["T_SOISNO"][:, 12:37])


def test_permafrost_starts_with_the_restart_excess_ice_or_clm_cold_start(tmp_path):
    """With ``soil.excess_ice`` a run from the CLM restart takes its ``EXCESS_ICE``; a run
    from the monthly history takes CLM's cold start (the 0.125° dataset, frozen levels from
    0.5 m down). A January day on the North Slope keeps the excess ice frozen and closes
    the water balance."""
    from clm_ml import driver
    from clm_ml.experiment import load_experiment

    soil = {"water": "predicted", "freeze_thaw": True, "excess_ice": True}
    experiment = load_experiment(_folder(tmp_path / "r", soil, PERMAFROST))
    clm = _clm_columns(experiment)
    state = driver.simulation(experiment).state0.soil
    np.testing.assert_array_equal(state.excess_ice, clm["EXCESS_ICE"][:, 12:32])
    assert np.all(state.excess_ice.sum(axis=1) > 0.0)
    out = experiment.execute(write=False, quiet=True)["step"].data
    assert np.max(np.abs(out["soil_water_balance_error"])) < 1e-9
    assert np.all(out["excess_ice_melt"] == 0.0)
    np.testing.assert_array_equal(out["soil_excess_ice"][-1][:, :20], state.excess_ice)

    cold = load_experiment(_folder(tmp_path / "c", soil, PERMAFROST, source="clm_history"))
    start = driver.simulation(cold).state0.soil
    shallow = np.asarray(cold.domain.patches.gridcell_index) >= 0  # every patch
    assert np.all(start.excess_ice[shallow][:, :6] == 0.0)  # above 0.5 m: none
    assert np.all(start.excess_ice.sum(axis=1) > 0.0)
