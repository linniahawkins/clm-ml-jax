"""Derivatives of one step of CLM's snowpack, assembled (``processes/snowpack.py``: the
start of the step, the snowfall, the ground surface, the heat solve with the soil and the
end of the step), on a bare-ground patch, where nothing else is solved in the step.

The cold CHATS of ``tests/regression/test_snowpack.py`` (18 K colder, 30 mm of snowfall in
the first night) with bare ground alone. Seven steps are found in a three-day run, each in
a regime of the pack or the soil under it: the step whose snowfall forms the first layer,
the first step that divides a layer, the first that merges layers, a step with melt water in
the pack, a cold night step of a pack of two or more layers, and steps in which the top soil
level freezes and thaws. At each, the forward and reverse derivatives of the step's results (the
pack's water, ice, depth, covered fraction and top temperature, the top soil level's
temperature, the step's fluxes and ground albedo) with respect to the pack at the start
(ice, liquid water, temperature, thickness), the snow on the ground without layers and six
snow parameters equal central finite differences (``_matches_finite_differences``), with
the exact rules for the snow's optical tables and the phase change.

Gradient tier (``tests/gradient_tier.py``): compiles one model.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

pytestmark = [pytest.mark.gradient, pytest.mark.slow]

ROOT = Path(__file__).resolve().parents[1]
PARAMETERS = ("ssi", "eta0_vionnet", "upplim_destruct_metamorph", "rho_max", "n_melt_coef",
              "b1_param")  # fmt: skip
FLUXES = ("sensible_heat_flux", "latent_heat_flux", "ground_heat_flux")
TFRZ = 273.15


@pytest.fixture(scope="module")
def model():
    sys.path.insert(0, str(ROOT))
    from clm_ml.experiment import load_experiment
    from clm_ml.model import Model
    from tests.experiment_tools import make_experiment
    from tests.regression.test_snowpack import SURFACE, _files

    def domain(data):
        tower = data["towers"]["CHATS7"]
        tower["soil"].update(SURFACE)
        tower["patches"] = [{"pft": "not_vegetated", "weight": 1.0}]

    work = Path(tempfile.mkdtemp())
    met, history = _files(work / "inputs", cold=True)
    folder = make_experiment(
        work / "bare_snow",
        namelist=ROOT / "data" / "namelists" / "nl.CHATS7.1day",
        run={
            "time": {"length": "3 days"},
            "forcing": {
                "meteorology": {"files": [str(met)], "snowfall": "by_temperature"},
                "clm_history": {"file": str(history)},
            },
        },
        model={"soil": {"water": "predicted", "freeze_thaw": True}, "snow": {"pack": "layers"}},
        domain=domain,
    )
    return Model.from_experiment(
        load_experiment(
            folder,
            ["model.numerics.snow_albedo_derivative=exact",
             "model.numerics.phase_change_derivative=exact"],
        )
    )  # fmt: skip


@pytest.fixture(scope="module")
def regimes(model):
    """``regime -> (run step, state before it)`` from one forward run, step by step."""
    state = model.initial_state()
    found: dict = {}
    for step in range(1, 144):
        forcing = model.forcing(step, 1)
        end, _ = model.run_chunk(state, forcing, step)
        n0, n1 = float(state.snow.n_layers[0]), float(end.snow.n_layers[0])
        liquid = float(jnp.sum(state.snow.liquid_water[0]))
        t_top = float(state.snow.temperature[0, max(int(n0) - 1, 0)])
        if n0 == 0 and n1 >= 1:
            found.setdefault("first layer", (step, state))
        if 1 <= n0 < n1:
            found.setdefault("division", (step, state))
        if 1 <= n1 < n0:
            found.setdefault("merging", (step, state))
        ice0, ice1 = float(state.soil.ice[0, 0]), float(end.soil.ice[0, 0])
        if ice1 > ice0 + 1e-6 and float(state.soil.liquid_water[0, 0]) > 0.0:
            found.setdefault("soil freezing", (step, state))
        if ice1 < ice0 - 1e-6:
            found.setdefault("soil thawing", (step, state))
        if n0 >= 1 and liquid > 0.01:
            found.setdefault("melt water", (step, state))
        if n0 >= 2 and liquid == 0.0 and t_top < TFRZ - 3.0 and step > 60:
            found.setdefault("cold night", (step, state))
        state = end
    return found


def _step_results(model, step, state):
    """``q -> results`` of the run step ``step`` from ``state``, the pack's ice, liquid water
    and thickness multiplied by ``1 + q[0..1, 3]``, its temperature offset by ``q[2]`` K
    (at most the freezing point), the snow without layers by ``1 + q[4]`` and the
    PARAMETERS by ``1 + q[5:]``."""
    from clm_ml.output_streams import StreamSpec

    forcing = model.forcing(step, 1)
    stream = StreamSpec("s", "step", "mean", FLUXES + ("ground_albedo_direct",))
    base = model.default_params()

    def results(q):
        pack = state.snow
        used = jnp.arange(pack.ice.shape[-1])[None, :] < pack.n_layers[:, None]
        pack = pack._replace(
            ice=pack.ice * (1.0 + q[0]),
            liquid_water=pack.liquid_water * (1.0 + q[1]),
            temperature=jnp.where(used, jnp.minimum(pack.temperature + q[2], TFRZ),
                                  pack.temperature),
            thickness=pack.thickness * (1.0 + q[3]),
        )  # fmt: skip
        soil = state.soil._replace(snow=state.soil.snow * (1.0 + q[4]))
        snow = base.snow._replace(
            **{n: getattr(base.snow, n) * (1.0 + q[5 + k]) for k, n in enumerate(PARAMETERS)}
        )
        end, out = model.run_chunk(state._replace(snow=pack, soil=soil), forcing, step,
                                   base._replace(snow=snow), streams=[stream])  # fmt: skip
        s, e = out["s"], end.snow
        top = jnp.maximum(e.n_layers[0].astype(jnp.int32) - 1, 0)
        return jnp.concatenate([
            jnp.stack([jnp.sum(e.ice[0]), jnp.sum(e.liquid_water[0]), e.depth[0],
                       e.covered_fraction[0], e.temperature[0, top], end.soil.temperature[0, 0],
                       end.soil.snow[0]]),
            jnp.stack([s[n][0, 0] for n in FLUXES] + [s["ground_albedo_direct"][0, 0, 0]]),
        ])  # fmt: skip

    results(jnp.zeros(5 + len(PARAMETERS)))  # fills the host's forcing caches outside a trace
    return results


@pytest.mark.parametrize(
    "regime",
    ["first layer", "division", "merging", "melt water", "cold night", "soil freezing",
     "soil thawing"],
)  # fmt: skip
def test_one_snow_step_matches_finite_differences(model, regimes, regime):
    from tests.clm_ml.test_processes_frozen_soil import _matches_finite_differences

    assert regime in regimes, f"no {regime} step in the three days: {sorted(regimes)}"
    step, state = regimes[regime]
    results = _step_results(model, step, state)
    _matches_finite_differences(results, jnp.zeros(5 + len(PARAMETERS)), f"{regime} (step {step})")
