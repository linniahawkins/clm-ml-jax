"""Accuracy of the model's derivatives with CLM's snowpack (model.yaml ``snow.pack:
layers``), on a cold CHATS (the tower's air and its initial soil 18 K colder, 30 mm of
snowfall in the first night: ``tests/regression/test_snowpack.py``).

- *A melting day* and *a freezing night* on the pack: forward-mode derivatives of ten
  steps with respect to snow parameters (the irreducible water of the snow, the overburden
  viscosity, the grain growth factor and the smallest grain radius), the pack's ice and
  temperature at the start, and a canopy parameter. With the albedo's exact table rule
  (``numerics.snow_albedo_derivative: exact``; grain growth has no derivative through its
  table) they equal central finite differences (where the two step sizes of a finite
  difference disagree, an event within reach, the comparison allows the difference between
  them). Where the pack starts at the melting point (the freezing night), the snow
  temperature sits on the saturation vapour pressure's switch from water to ice and has no
  derivative: it is left out of the count of close agreements. With the albedo's default
  interpolated rule the derivatives through the grain
  radius (which CLM rounds to a micrometre before reading SNICAR's table, so that a small
  change of an input does not change the albedo at all) are the table's slope: they follow
  a secant over a change of the grain-growth parameters that moves the radii by several
  micrometres.
- *Three days* in reverse mode, through the snowfall, the first layers and their merging
  and dividing: the gradient is finite.

Gradient tier (``tests/gradient_tier.py``): compiles two models, four forward derivatives
and one gradient.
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
INPUTS = ("ssi", "eta0_vionnet", "xdrdt", "snw_rds_min", "snow_ice", "snow_temperature",
          "vcmax25")  # fmt: skip
FLUXES = ("latent_heat_flux", "sensible_heat_flux", "ground_heat_flux", "snowpack_melt",
          "ground_albedo_direct")  # fmt: skip
OUTPUTS = FLUXES + ("snow water at the end", "snow depth at the end",
                    "soil temperature at the end")  # fmt: skip
WINDOWS = {"melting day": 32, "freezing night": 52}  # the first run step of ten


@pytest.fixture(scope="module")
def models():
    sys.path.insert(0, str(ROOT))
    from clm_ml.experiment import load_experiment
    from clm_ml.model import Model
    from tests.experiment_tools import make_experiment
    from tests.regression.test_snowpack import SURFACE, _files

    work = Path(tempfile.mkdtemp())
    tower, history = _files(work / "inputs", cold=True)
    folder = make_experiment(
        work / "snow",
        namelist=ROOT / "data" / "namelists" / "nl.CHATS7.1day",
        run={
            "time": {"length": "3 days"},
            "forcing": {
                "meteorology": {"files": [str(tower)], "snowfall": "by_temperature"},
                "clm_history": {"file": str(history)},
            },
        },
        model={"soil": {"water": "predicted", "freeze_thaw": True}, "snow": {"pack": "layers"}},
        domain=lambda d: d["towers"]["CHATS7"]["soil"].update(SURFACE),
    )
    return {
        rule: Model.from_experiment(
            load_experiment(
                folder,
                ["model.numerics.water_stress_derivative=exact",
                 f"model.numerics.snow_albedo_derivative={rule}"],
            )
        )
        for rule in ("exact", "interpolated")
    }  # fmt: skip


def _values(model, first: int, steps: int):
    """``scale -> outputs``: the means of ``FLUXES`` (the visible direct albedo) over
    ``steps`` steps from run step ``first``, the snow water and depth and the top soil
    level's temperature at the end, with each of ``INPUTS`` multiplied by ``1 + scale[k]``
    (the snow temperature: offset by ``scale`` K)."""
    from clm_ml.output_streams import StreamSpec

    state = model.initial_state()
    if first > 1:
        state, _ = model.run_chunk(state, model.forcing(1, first - 1), 1)
    assert float(state.snow.n_layers.max()) >= 2  # a pack to work on
    forcing = model.forcing(first, steps)
    stream = StreamSpec("s", "step", "mean", FLUXES + ("snow_water", "snow_depth"))

    def values(scale):
        f = {name: 1.0 + scale[k] for k, name in enumerate(INPUTS)}
        params = model.default_params()
        snow = params.snow._replace(
            **{n: getattr(params.snow, n) * f[n] for n in ("ssi", "eta0_vionnet", "xdrdt",
                                                            "snw_rds_min")}
        )  # fmt: skip
        params = params._replace(snow=snow, vcmax25=params.vcmax25 * f["vcmax25"])
        pack = state.snow
        in_use = jnp.arange(pack.ice.shape[-1])[None, :] < pack.n_layers[:, None]
        pack = pack._replace(
            ice=pack.ice * f["snow_ice"],
            temperature=jnp.where(
                in_use, jnp.minimum(pack.temperature + scale[INPUTS.index("snow_temperature")],
                                    273.15), pack.temperature
            ),
        )  # fmt: skip
        end, out = model.run_chunk(state._replace(snow=pack), forcing, first, params,
                                   streams=[stream])  # fmt: skip
        s = out["s"]
        means = [s[name][:, 0].mean() for name in FLUXES[:-1]]
        means.append(s["ground_albedo_direct"][:, 0, 0].mean())
        return jnp.stack(
            means + [s["snow_water"][-1, 0], s["snow_depth"][-1, 0], end.soil.temperature[0, 0]]
        )

    values(jnp.zeros(len(INPUTS)))  # fills the host caches outside a trace
    return values


def _forward(values, n):
    zero, eye = jnp.zeros(n), jnp.eye(n)
    return np.asarray(jax.jit(jax.vmap(lambda d: jax.jvp(values, (zero,), (d,))[1]))(eye))


@pytest.mark.parametrize("window", list(WINDOWS))
def test_snow_derivatives_match_finite_differences(models, window):
    values = _values(models["exact"], WINDOWS[window], 10)
    zero, eye = jnp.zeros(len(INPUTS)), jnp.eye(len(INPUTS))
    ad = _forward(values, len(INPUTS))
    assert np.isfinite(ad).all()
    run = jax.jit(values)

    def central(h):
        return np.array([(np.asarray(run(h * d)) - np.asarray(run(-h * d))) / (2 * h) for d in eye])

    fd, fd_wide = central(1e-5), central(2e-5)
    scale = 1e-3 * np.abs(fd) + 1e-7 * (1.0 + np.abs(np.asarray(run(zero))))[None, :]
    kink = np.abs(fd - fd_wide)  # the two finite differences disagree: an event within reach
    assert np.all(np.abs(ad - fd) <= scale + 3.0 * kink), np.max(np.abs(ad - fd) / scale)
    # A wet pack held at the melting point: an offset upward is clamped and changes nothing,
    # and one downward crosses the saturation vapour pressure's change from water to ice at
    # 0 C (CLM-ml's SatVap and CLM's QSat both switch there), a jump of 1.5e-4 of its value
    # at the canopy's ground surface. There is no derivative to compare at that point: the
    # snow temperature is left out of the count of close agreements.
    k = INPUTS.index("snow_temperature")
    at_melting = np.array_equal(np.asarray(run(1e-5 * eye[k])), np.asarray(run(zero)))
    rows = [i for i in range(len(INPUTS)) if not (at_melting and i == k)]
    assert np.mean((np.abs(ad - fd) <= scale)[rows]) > 0.9
    # the snow responds: its water to the pack's ice
    water = OUTPUTS.index("snow water at the end")
    assert abs(ad[INPUTS.index("snow_ice"), water]) > 0.5


@pytest.mark.parametrize("window", list(WINDOWS))
def test_interpolated_table_rule_follows_the_grain_radius(models, window):
    """The albedo's derivative with respect to the grain growth factor and the smallest
    radius: not zero (as the exact rule's), negative (coarser grains are darker), and within
    a factor of two of a secant over a change of 20 % (some micrometres of radius); both
    near zero where the input hardly matters."""
    values = _values(models["interpolated"], WINDOWS[window], 10)
    ad = _forward(values, len(INPUTS))
    assert np.isfinite(ad).all()
    run = jax.jit(values)
    albedo = OUTPUTS.index("ground_albedo_direct")
    for name in ("xdrdt", "snw_rds_min"):
        d = jnp.eye(len(INPUTS))[INPUTS.index(name)]
        secant = (np.asarray(run(0.2 * d)) - np.asarray(run(-0.2 * d)))[albedo] / 0.4
        slope = ad[INPUTS.index(name), albedo]
        if abs(secant) < 1e-6:  # (at night the fresh radius hardly matters, either way)
            assert abs(slope) < 1e-5, (name, slope, secant)
            continue
        assert slope < 0.0 and secant < 0.0, (name, slope, secant)
        assert 0.5 < slope / secant < 2.0, (name, slope, secant)


def test_three_days_reverse_mode_is_finite(models):
    """Through the snowfall, the first layers, their merging, dividing and melt."""
    model = models["interpolated"]
    state = model.initial_state()
    forcing = model.forcing(1, 143)

    def loss(params):
        end, _ = model.run_chunk(state, forcing, 1, params)
        return end.snow.ice.sum() + end.soil.temperature[0, :5].sum() + end.snow.depth.sum()

    grad = jax.jit(jax.grad(loss))(model.default_params())
    leaves = jax.tree.leaves(grad)
    assert all(np.all(np.isfinite(np.asarray(g))) for g in leaves)
    snow = grad.snow
    assert any(float(np.abs(np.asarray(getattr(snow, n))).sum()) > 0 for n in snow._fields)
