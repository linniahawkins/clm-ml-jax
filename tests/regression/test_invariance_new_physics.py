"""
A run gives the same answer however it is divided, with predicted soil water that freezes,
CLM's snowpack and a bare patch.

The cold CHATS of ``test_snowpack`` (18 K colder, 30 mm of snowfall in the first night) with
the orchard (weight 0.7) and a bare patch (0.3), predicted soil water that freezes and the
snowpack (the defaults with predicted soil water):

- in chunks of 1 day, of 2 days (the last one padded) and in one chunk (the calendar month),
  three days give the same values at every step, bit for bit;
- spread over four devices (two gridcells: that tower and a bare-only copy of it) the patch
  and gridcell outputs equal one device's to round-off (1e-9 of the largest value, as
  ``test_devices``).

The prescribed-soil-water versions of these are ``test_restart`` and ``test_devices``.
(The cold CHATS is not a site: it tests the code.)
"""

from __future__ import annotations

import copy
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.regression.test_snowpack import SURFACE, _files

pytestmark = pytest.mark.regression

ROOT = Path(__file__).resolve().parents[2]
VARIABLES = [
    "net_radiation", "sensible_heat_flux", "latent_heat_flux", "ground_heat_flux", "gpp",
    "snow_water", "snow_layers", "soil_liquid_water", "soil_temperature",
]  # fmt: skip


def _experiment(
    workdir: Path, files, *, chunk: str, length: str = "3 days", two_cells=False, devices=1
):
    """The cold CHATS with the orchard and a bare patch (and, with ``two_cells``, a second
    gridcell with bare ground alone)."""
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT))
    from clm_ml.experiment import load_experiment
    from tests.experiment_tools import make_experiment

    def domain(data):
        tower = data["towers"]["CHATS7"]
        tower["soil"].update(SURFACE)
        orchard = tower["patches"][0]
        tower["patches"] = [dict(orchard, weight=0.7), {"pft": "not_vegetated", "weight": 0.3}]
        if two_cells:
            bare = copy.deepcopy(tower)
            bare["patches"] = [{"pft": "not_vegetated", "weight": 1.0}]
            data["towers"]["CHATS7_BARE"] = bare

    run = {
        "time": {"length": length},
        "execution": {"chunk": chunk, "devices": devices},
        "output": {
            "directory": str(workdir / "out"),
            "streams": [{"name": "step", "frequency": "step", "statistic": "instantaneous",
                         "variables": VARIABLES, "level": ["patch", "gridcell"]}],
        },
        "forcing": {
            "meteorology": {"files": [str(files[0])], "snowfall": "by_temperature"},
            "clm_history": {"file": str(files[1])},
        },
    }  # fmt: skip
    make_experiment(
        workdir,
        namelist=ROOT / "data" / "namelists" / "nl.CHATS7.1day",
        run=run,
        model={"soil": {"water": "predicted", "freeze_thaw": True}},
        domain=domain,
    )
    return load_experiment(workdir)


def test_chunk_length_does_not_change_results(tmp_path):
    files = _files(tmp_path / "inputs", cold=True)
    runs = {
        chunk: _experiment(tmp_path / chunk.replace(" ", "_"), files, chunk=chunk).execute(
            quiet=True
        )["step"]
        for chunk in ("1 day", "2 days", "1 month")
    }
    one = runs["1 month"]
    assert one.data["snow_layers"].max() >= 1  # the snowpack is exercised
    for chunk in ("1 day", "2 days"):
        out = runs[chunk]
        for name in VARIABLES:
            # Soil temperature is kept apart from the other variables, with its soil levels.
            a = out.soil_temperature if name == "soil_temperature" else out.data[name]
            b = one.soil_temperature if name == "soil_temperature" else one.data[name]
            np.testing.assert_array_equal(a, b, err_msg=f"{chunk} {name}")


_SCRIPT = """
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, {root!r})
from tests.regression.test_invariance_new_physics import _experiment
files = (Path({met!r}), Path({hist!r}))
work = Path({tmp!r}) / "devices{devices}"
exp = _experiment(work, files, chunk="1 day", length="2 days", two_cells=True, devices={devices})
out = exp.execute(write=False, quiet=True)["step"]
np.savez({npz!r}, **{{n: np.asarray(out.data[n]) for n in {names!r}}},
         **{{"g_" + n: np.asarray(out.gridcell_data[n]) for n in {names!r}}})
"""


def _execute_in_process(tmp: Path, files, devices: int) -> dict:
    """A run in a fresh Python process with four CPU devices (XLA reads the flag when it
    starts)."""
    npz = tmp / f"out{devices}.npz"
    env = dict(os.environ)
    env["XLA_FLAGS"] = (
        env.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=4"
    ).strip()
    names = ["net_radiation", "sensible_heat_flux", "latent_heat_flux", "snow_water"]
    script = _SCRIPT.format(
        root=str(ROOT), met=str(files[0]), hist=str(files[1]), tmp=str(tmp), devices=devices,
        npz=str(npz), names=names,
    )  # fmt: skip
    run = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env)
    assert run.returncode == 0, run.stderr[-3000:]
    with np.load(npz) as data:
        return {k: data[k] for k in data.files}


def test_patches_spread_over_devices(tmp_path):
    files = _files(tmp_path / "inputs", cold=True)
    one, four = _execute_in_process(tmp_path, files, 1), _execute_in_process(tmp_path, files, 4)
    assert one.keys() == four.keys()
    for name, a in one.items():
        b = four[name]
        assert a.shape == b.shape, name
        scale = float(np.nanmax(np.abs(a)))
        assert np.nanmax(np.abs(b - a)) <= 1e-9 * scale + 1e-12, name
        assert np.array_equal(np.isnan(a), np.isnan(b)), name
