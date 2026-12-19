"""Reverse-mode derivatives of the snow parameters at US-UMB (a deciduous forest in
Michigan, CLM's snowpack under a leafless canopy), with the default settings users get.

The run starts on 2 January 2000 from the CTSM 5.4 history of the tower (CRUJRA forcing;
``data/input_files/tower-forcing/US-UMB``, ``data/input_files/ctsm5_4/US-UMB``) with
predicted soil water that freezes, and builds its own pack. Two windows of three days:
*accumulation* from 1 February (a cold pack) and *melt* from 26 February (a wet pack that
loses water, ending before the snow disappears, whose date no derivative sees).

For the snow parameters that respond in these windows, the reverse-mode slope of each
target (window means of the latent, sensible and ground heat and of the visible direct
albedo; the snow water and depth at the end) is compared with secants over changes of the
parameter of 1 and 10 %. With the default rules (the albedo's table read by its
interpolated slope, the phase change's stabilized derivative) the slope is not the exact
derivative of the forward values, so it is judged against these realistic changes, not
against finite differences of a tiny step. A pair responds when a change of 10 % moves its
target by more than a tenth of the target's ``FLOOR`` (the smallest change a calibration
could see; below it the secants mostly measure the rounding of the grain radius). Every
responding pair has the sign of its 1 % or its 10 % secant and lies within a factor of two
of it, and at least 80 % lie within 30 % of one of them.

Also the step in which the pack melts out, against finite differences with the exact rules.

Gradient tier (``tests/gradient_tier.py``): one spin-up, two models, two gradients.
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
FORCING = ROOT / "data/input_files/tower-forcing/US-UMB/CRUJRA_2000-01-01_2000-03-09.nc"
HISTORY = (
    ROOT
    / "data/input_files/ctsm5_4/US-UMB/US-UMB_ctsm54_SP_crujra.clm2.h2a.2000-01-01_2000-03-09.nc"
)  # noqa: E501
CO2 = ROOT / "data/input_files/ctsm5_4/fco2_datm_globalSSP3-7.0_simyr_1750-2501_CMIP6_c201101.nc"

# The snow parameters with a response at US-UMB in February 2000 (release plan 17.5).
PARAMETERS = ("ssi", "rho_max", "tau_ref", "upplim_destruct_metamorph", "snw_rds_min",
              "snw_rds_refrz", "xdrdt", "accum_factor", "n_melt_coef", "b1_param",
              "b4_param", "meier_param2")  # fmt: skip
MEANS = ("latent_heat_flux", "sensible_heat_flux", "ground_heat_flux")
TARGETS = MEANS + ("ground_albedo_direct", "snow water at the end", "snow depth at the end")
# The smallest change of each target that a calibration against observations could see.
FLOOR = np.array([0.5, 0.5, 0.5, 0.005, 1.0, 0.005])  # W m-2, W m-2, W m-2, -, mm, m
STEPS = 144  # three days
WINDOWS = {"accumulation": 30 * 48, "melt": 55 * 48}  # first run steps (1 and 26 February)
EXACT_RULES = ["model.numerics.snow_albedo_derivative=exact",
               "model.numerics.phase_change_derivative=exact"]  # fmt: skip

US_UMB = {
    "latitude": 45.5598,
    "longitude": -84.7138,
    "measurement_height": 30.0,
    "soil": {
        "texture": {
            "given_as": "layers",
            "sand_percent_layers": [54.0, 54.0, 54.0, 54.0, 58.0, 61.0, 65.0, 66.0, 68.0, 68.0],
            "clay_percent_layers": [6.0, 6.0, 6.0, 6.0, 5.0, 5.0, 6.0, 6.0, 6.0, 6.0],
        },
        "organic_matter": [115.57154, 115.57154, 115.57154, 115.57154, 39.250427, 23.685102,
                           4.5188794, 2.854741, 2.3367414, 2.3367414],  # fmt: skip
        "color_class": 16,
        "bedrock_depth": 27.751790058706234,
        "max_saturated_fraction": 0.0,
        "slope": 0.34551883,
        "elevation_std": 20.0,
    },
    "patches": [
        {"pft": "broadleaf_deciduous_temperate_tree", "weight": 1.0, "canopy_height": 20.0,
         "root_biomass": 500.0}
    ],  # fmt: skip
}


@pytest.fixture(scope="module")
def runs():
    """The model and its state at the start of each window."""
    sys.path.insert(0, str(ROOT))
    from clm_ml.experiment import load_experiment
    from clm_ml.model import Model
    from tests.experiment_tools import make_experiment

    def domain(d):
        d["towers"] = {"US-UMB": US_UMB}

    folder = make_experiment(
        Path(tempfile.mkdtemp()) / "us_umb",
        run={
            "time": {"start": "2000-01-02T00:00", "length": "until 2000-03-08T00:00"},
            "forcing": {
                "meteorology": {"files": [str(FORCING)], "interval_seconds": 3600,
                                "snowfall": "by_temperature"},  # fmt: skip
                "clm_history": {"file": str(HISTORY), "start": "2000-01-01T05:00"},
                "soil_water": {"adjustment": None},
                "co2": {"source": "file", "file": str(CO2)},
            },
        },
        domain=domain,
        model={"soil": {"water": "predicted"}, "canopy_layers": {"max_layers": 60}},
        params="clm6",
    )
    model = Model.from_experiment(load_experiment(folder))
    states, state, step = {}, model.initial_state(), 1
    for name, first in sorted(WINDOWS.items(), key=lambda w: w[1]):
        while step < first:  # in chunks of one day (one compiled program)
            n = min(48, first - step)
            state, _ = model.run_chunk(state, model.forcing(step, n), step)
            step += n
        states[name] = state
    # the step in which the last of the snow melts (the forward values do not depend on
    # the derivative rules, so the exact-rule model of the melt-out test starts from it)

    def snow(s):
        return float(s.snow.ice[0].sum() + s.snow.liquid_water[0].sum() + s.soil.snow[0])

    while step < 3072:
        end, _ = model.run_chunk(state, model.forcing(step, 1), step)
        if snow(state) > 0.0 and snow(end) == 0.0:
            states["melt-out"] = (step, state)
            break
        state, step = end, step + 1
    exact = Model.from_experiment(load_experiment(folder, EXACT_RULES))
    return model, states, exact


def _targets(model, state, first):
    """``x -> TARGETS`` over the window from run step ``first``, with each of PARAMETERS
    multiplied by ``1 + x[k]``."""
    from clm_ml.output_streams import StreamSpec

    forcing = model.forcing(first, STEPS)
    stream = StreamSpec(
        "s", "step", "mean", MEANS + ("ground_albedo_direct", "snow_water", "snow_depth")
    )
    base = model.default_params()

    def targets(x):
        snow = base.snow._replace(
            **{p: getattr(base.snow, p) * (1.0 + x[k]) for k, p in enumerate(PARAMETERS)}
        )
        _, out = model.run_chunk(state, forcing, first, base._replace(snow=snow),
                                 streams=[stream])  # fmt: skip
        s = out["s"]
        values = [s[name][:, 0].mean() for name in MEANS]
        values.append(s["ground_albedo_direct"][:, 0, 0].mean())
        values += [s["snow_water"][-1, 0], s["snow_depth"][-1, 0]]
        return jnp.stack(values)

    targets(jnp.zeros(len(PARAMETERS)))  # fills the host caches outside a trace
    return targets


@pytest.mark.parametrize("window", list(WINDOWS))
def test_snow_slopes_follow_finite_changes(runs, window):
    model, states, _ = runs
    targets = _targets(model, states[window], WINDOWS[window])
    n = len(PARAMETERS)
    zero = jnp.zeros(n)
    slope = np.asarray(jax.jit(jax.jacrev(targets))(zero))  # (target, parameter)
    assert np.isfinite(slope).all()
    run = jax.jit(targets)
    assert float(run(zero)[TARGETS.index("snow water at the end")]) > 5.0  # a pack to work on

    def secant(h):
        return np.stack(
            [(np.asarray(run(zero.at[k].set(h))) - np.asarray(run(zero.at[k].set(-h)))) / (2 * h)
             for k in range(n)], axis=1)  # fmt: skip

    s1, s10 = secant(0.01), secant(0.1)
    responds = 0.1 * np.maximum(np.abs(s1), np.abs(s10)) > 0.1 * FLOOR[:, None]
    assert responds.sum() >= 3, "the snow parameters should matter in this window"

    def either(test):
        """``test(secant)`` holds for the 1 % or the 10 % secant."""
        return test(s1) | test(s10)

    # the sign of a secant and within a factor of two of it
    within_two = either(lambda s: (slope * s > 0.0) & (np.abs(slope) <= 2.0 * np.abs(s))
                        & (np.abs(slope) >= 0.5 * np.abs(s)))  # fmt: skip
    close = either(lambda s: np.abs(slope - s) <= 0.3 * np.abs(s))
    bad = responds & ~within_two
    assert not bad.any(), [
        (PARAMETERS[k], TARGETS[j], slope[j, k], s1[j, k], s10[j, k]) for j, k in zip(*np.nonzero(bad))
    ]  # fmt: skip
    assert close[responds].mean() >= 0.8, close[responds].mean()


def test_melt_out_step_matches_finite_differences(runs):
    """The step in which the last of the snow melts (early March), with the exact rules: the
    forward and reverse derivatives of the step's results with respect to the pack at the
    start and six snow parameters equal central finite differences (as the regimes of
    ``tests/test_gradient_accuracy_snow_step.py``, whose results this step reuses)."""
    from tests.clm_ml.test_processes_frozen_soil import _matches_finite_differences
    from tests.test_gradient_accuracy_snow_step import PARAMETERS as STEP_PARAMETERS
    from tests.test_gradient_accuracy_snow_step import _step_results

    _, states, exact = runs
    assert "melt-out" in states, "the pack should melt out by 7 March"
    step, state = states["melt-out"]
    results = _step_results(exact, step, state)
    _matches_finite_differences(
        results, jnp.zeros(5 + len(STEP_PARAMETERS)), f"melt-out (step {step})"
    )
