"""
Bare ground (CLM's bare-soil patch, PFT 0; ``clm_ml.bare_step``), end to end.

- At CHATS in May, a bare patch (weight 0.3) beside the walnut orchard (0.7), with predicted
  soil water: the bare patch's energy closes at every step (net radiation = sensible +
  latent + ground heat; the run itself checks its ground heat flux against the heat its
  soil took in), it has no vegetation (no GPP, no leaf temperature) but a 2-m air
  temperature, its midday ground is warm and gives sensible heat; the gridcell means weight
  the two patches for the fluxes and average the canopy's properties over the orchard; the
  orchard patch is the orchard of a run without the bare patch, to the model's round-off
  sensitivity (the two are different compiled programs).
- A cold CHATS (as ``test_snowpack``: 18 K colder, 30 mm of snowfall in the first night)
  with the bare patch alone: a snowpack forms on the bare ground (smooth and bright), every
  step conserves water and energy (the run checks them), and the run resumed from a restart
  written after its first day gives the same second day, bit for bit.

(The cold CHATS is not a site: it tests the code.)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from tests.regression.test_snowpack import SURFACE, _files

pytestmark = pytest.mark.regression

ROOT = Path(__file__).resolve().parents[2]
VARIABLES = [
    "net_radiation", "sensible_heat_flux", "latent_heat_flux", "ground_heat_flux", "gpp",
    "mean_leaf_temperature", "canopy_top_air_temperature", "air_temperature_2m",
    "friction_velocity", "snow_water", "snow_layers", "ground_roughness", "soil_liquid_water",
    "ground_albedo_direct",
]  # fmt: skip


def _experiment(workdir: Path, length: str, files, *, bare_weight, restart=None):
    """CHATS7 with predicted soil water that freezes (the snowpack): the orchard and a bare
    patch of ``bare_weight`` (0: the orchard alone; 1: bare ground alone)."""
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))
    from clm_ml.experiment import load_experiment
    from tests.experiment_tools import make_experiment

    def domain(data):
        tower = data["towers"]["CHATS7"]
        tower["soil"].update(SURFACE)
        orchard = tower["patches"][0]
        bare = {"pft": "not_vegetated", "weight": bare_weight}
        if bare_weight == 1.0:
            tower["patches"] = [bare]
        elif bare_weight > 0.0:
            orchard["weight"] = 1.0 - bare_weight
            tower["patches"] = [orchard, bare]

    run = {
        "time": {"length": length},
        "execution": {"chunk": "1 day"},  # a restart continues at a chunk's start
        "output": {
            "directory": str(workdir / "out"),
            "streams": [{"name": "step", "frequency": "step", "statistic": "instantaneous",
                         "variables": VARIABLES + ["soil_temperature"],
                         "level": ["patch", "gridcell"]}],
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
        model={"soil": {"water": "predicted", "freeze_thaw": True}},
        domain=domain,
    )
    return load_experiment(workdir)


def test_a_bare_patch_beside_the_orchard(tmp_path):
    files = _files(tmp_path / "inputs", cold=False)
    both = _experiment(tmp_path / "both", "1 day", files, bare_weight=0.3)
    out = both.execute(quiet=True)["step"]
    alone = _experiment(tmp_path / "alone", "1 day", files, bare_weight=0.0)
    orchard = alone.execute(quiet=True)["step"].data
    d, g = out.data, out.gridcell_data
    assert tuple(out.patch_pft) == ("broadleaf_deciduous_temperate_tree", "not_vegetated")

    # the bare patch: energy closes, no vegetation, a 2-m air temperature
    rn, h, le, gr = (d[n][:, 1] for n in ("net_radiation", "sensible_heat_flux",
                                          "latent_heat_flux", "ground_heat_flux"))  # fmt: skip
    np.testing.assert_allclose(rn, h + le + gr, rtol=0, atol=1e-9)
    assert np.all(d["gpp"][:, 1] == 0.0)
    assert np.all(np.isnan(d["mean_leaf_temperature"][:, 1]))
    assert np.all(np.isnan(d["canopy_top_air_temperature"][:, 1]))
    assert np.all(np.isfinite(d["air_temperature_2m"][:, 1]))
    assert np.all(np.isnan(d["air_temperature_2m"][:, 0]))
    assert np.all(np.isfinite(d["friction_velocity"][:, 1]))
    # sunny May afternoon in California: warm bare ground, upward sensible heat
    midday = slice(40, 46)
    assert np.all(h[midday] > 50.0)
    t_soil = out.soil_temperature
    assert np.all(t_soil[midday, 1, 0] > t_soil[midday, 0, 0])

    # gridcell means: the weighted fluxes; the canopy's properties over the orchard
    for name in ("sensible_heat_flux", "latent_heat_flux", "net_radiation", "gpp"):
        np.testing.assert_allclose(
            g[name][:, 0], 0.7 * d[name][:, 0] + 0.3 * d[name][:, 1], rtol=1e-12, atol=1e-12
        )
    np.testing.assert_allclose(
        g["mean_leaf_temperature"][:, 0], d["mean_leaf_temperature"][:, 0], rtol=1e-12
    )

    # the orchard patch is the orchard of the run without the bare patch
    for name in ("sensible_heat_flux", "latent_heat_flux", "gpp", "mean_leaf_temperature"):
        scale = np.nanmax(np.abs(orchard[name]))
        np.testing.assert_allclose(
            d[name][:, 0], orchard[name][:, 0], rtol=1e-9, atol=1e-9 * scale, err_msg=name
        )


def test_a_cold_bare_patch_builds_a_snowpack_that_conserves_and_restarts(tmp_path, monkeypatch):
    from clm_ml import driver

    files = _files(tmp_path / "inputs", cold=True)
    full_run = _experiment(tmp_path / "full", "2 days", files, bare_weight=1.0)
    with monkeypatch.context() as patch:
        patch.setattr(driver, "restart_boundary", lambda start, end, every: True)
        full = full_run.execute(quiet=True)["step"].data
    after_first_day = Path(str(full_run.restart_path) + ".prev")
    assert after_first_day.exists()

    water, layers = full["snow_water"][:, 0], full["snow_layers"][:, 0]
    assert water.max() > 25.0 and layers.max() >= 3
    after_snowfall = (layers > 0) & (np.arange(96) >= 30)
    assert np.all(full["ground_albedo_direct"][after_snowfall, 0, 0] > 0.85)
    assert np.all(full["ground_roughness"][after_snowfall, 0] < 1.0e-3)
    rn, h, le, gr = (full[n][:, 0] for n in ("net_radiation", "sensible_heat_flux",
                                             "latent_heat_flux", "ground_heat_flux"))  # fmt: skip
    np.testing.assert_allclose(rn, h + le + gr, rtol=0, atol=1e-9)

    resumed = _experiment(tmp_path / "resumed", "2 days", files, bare_weight=1.0,
                          restart=after_first_day)  # fmt: skip
    second = resumed.execute(quiet=True)["step"].data
    for name in VARIABLES:
        np.testing.assert_array_equal(second[name], full[name][-49:], err_msg=name)
