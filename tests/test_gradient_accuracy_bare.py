"""Accuracy of the model's derivatives for bare ground (``clm_ml.bare_step``): CHATS7 with
its patch replaced by bare ground (``tests/regression/test_bare_ground.py``), predicted soil
water that freezes and the snowpack.

- *A May afternoon* and, on a cold CHATS (18 K colder, 30 mm of snowfall in the first
  night), *a day on the new snow*: forward-mode derivatives of ten steps with respect to the
  bare-ground parameters (bare soil's roughness, the stability limit, Meier's two
  coefficients) and the top soil level's temperature and liquid water at the start equal
  central finite differences (where the two step sizes of a finite difference disagree, an
  event within reach, the comparison allows the difference between them). The cold model
  takes the exact rules of the phase change and the snow's tables, whose default rules
  are not derivatives of the forward values.
- *Two days* on the cold CHATS in reverse mode, through the snowfall and the first layers:
  the gradient is finite.

Gradient tier (``tests/gradient_tier.py``): compiles two models, two forward derivatives and
one gradient.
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
INPUTS = ("zlnd", "zetamaxstable", "meier_beta", "meier_c", "soil_temperature", "soil_liquid")
FLUXES = ("sensible_heat_flux", "latent_heat_flux", "ground_heat_flux", "air_temperature_2m")
WINDOWS = {"May afternoon": ("warm", 38), "day on the new snow": ("cold", 60)}


@pytest.fixture(scope="module")
def models():
    sys.path.insert(0, str(ROOT))
    from clm_ml.experiment import load_experiment
    from clm_ml.model import Model
    from tests.experiment_tools import make_experiment
    from tests.regression.test_snowpack import SURFACE, _files

    def bare(d):
        tower = d["towers"]["CHATS7"]
        tower["soil"].update(SURFACE)
        tower["patches"] = [{"pft": "not_vegetated", "weight": 1.0}]

    work = Path(tempfile.mkdtemp())
    out = {}
    for kind in ("warm", "cold"):
        tower, history = _files(work / f"inputs_{kind}", cold=kind == "cold")
        folder = make_experiment(
            work / kind,
            namelist=ROOT / "data" / "namelists" / "nl.CHATS7.1day",
            run={
                "time": {"length": "2 days"},
                "forcing": {
                    "meteorology": {"files": [str(tower)], "snowfall": "by_temperature"},
                    "clm_history": {"file": str(history)},
                },
            },
            model={"soil": {"water": "predicted", "freeze_thaw": True}},
            domain=bare,
        )
        out[kind] = Model.from_experiment(
            load_experiment(
                folder,
                ["model.numerics.phase_change_derivative=exact",
                 "model.numerics.snow_albedo_derivative=exact"],
            )
        )  # fmt: skip
    return out


def _values(model, first: int, steps: int):
    """``scale -> outputs``: the means of ``FLUXES`` over ``steps`` steps from run step
    ``first`` and the top soil level's temperature at the end, with each bare-ground
    parameter of ``INPUTS`` multiplied by ``1 + scale[k]``, the top soil level's
    temperature at the start offset by ``scale`` K and its liquid water multiplied."""
    from clm_ml.output_streams import StreamSpec

    state = model.initial_state()
    if first > 1:
        state, _ = model.run_chunk(state, model.forcing(1, first - 1), 1)
    forcing = model.forcing(first, steps)
    stream = StreamSpec("s", "step", "mean", FLUXES)

    def values(scale):
        f = {name: 1.0 + scale[k] for k, name in enumerate(INPUTS)}
        params = model.default_params()
        bare = params.bare_ground._replace(
            **{n: getattr(params.bare_ground, n) * f[n] for n in INPUTS[:4]}
        )
        params = params._replace(bare_ground=bare)
        soil = state.soil._replace(
            temperature=state.soil.temperature.at[:, 0].add(scale[4]),
            liquid_water=state.soil.liquid_water.at[:, 0].multiply(f["soil_liquid"]),
        )
        end, out = model.run_chunk(state._replace(soil=soil), forcing, first, params,
                                   streams=[stream])  # fmt: skip
        s = out["s"]
        means = [s[name][:, 0].mean() for name in FLUXES]
        return jnp.stack(means + [end.soil.temperature[0, 0]])

    values(jnp.zeros(len(INPUTS)))  # fills the host caches outside a trace
    return values


@pytest.mark.parametrize("window", list(WINDOWS))
def test_bare_ground_derivatives_match_finite_differences(models, window):
    kind, first = WINDOWS[window]
    values = _values(models[kind], first, 10)
    zero, eye = jnp.zeros(len(INPUTS)), jnp.eye(len(INPUTS))
    ad = np.asarray(jax.jit(jax.vmap(lambda d: jax.jvp(values, (zero,), (d,))[1]))(eye))
    assert np.isfinite(ad).all()
    run = jax.jit(values)

    def central(h):
        return np.array([(np.asarray(run(h * d)) - np.asarray(run(-h * d))) / (2 * h) for d in eye])

    fd, fd_wide = central(1e-5), central(2e-5)
    scale = 1e-3 * np.abs(fd) + 1e-7 * (1.0 + np.abs(np.asarray(run(zero))))[None, :]
    kink = np.abs(fd - fd_wide)  # the two finite differences disagree: an event within reach
    assert np.all(np.abs(ad - fd) <= scale + 3.0 * kink), np.max(np.abs(ad - fd) / scale)
    assert np.mean(np.abs(ad - fd) <= scale) > 0.9
    # on bare soil the fluxes respond to the soil's start (under snow it is insulated)
    if kind == "warm":
        assert np.abs(ad[INPUTS.index("soil_temperature"), :3]).max() > 1.0


def test_two_cold_days_reverse_mode_is_finite(models):
    """Through the snowfall on bare ground, the first layers and their melt."""
    model = models["cold"]
    state = model.initial_state()
    forcing = model.forcing(1, 95)

    def loss(params):
        end, _ = model.run_chunk(state, forcing, 1, params)
        return end.snow.ice.sum() + end.soil.temperature[0, :5].sum()

    grad = jax.jit(jax.grad(loss))(model.default_params())
    bare = grad.bare_ground
    assert all(np.all(np.isfinite(np.asarray(getattr(bare, n)))) for n in bare._fields)
    assert float(np.abs(np.asarray(bare.meier_beta)).sum()) > 0.0
