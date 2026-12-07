"""The fluxes of bare ground: derivatives finite and equal to finite differences in unstable,
stable, dew, near-neutral and calm conditions, and none NaN at exactly neutral air (the
comparison with CLM's Fortran is in ``tests/fortran_validation/test_golden_bare_ground.py``).
"""

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from clm_ml.processes import bare_ground as bg  # noqa: E402

from .test_processes_frozen_soil import _matches_finite_differences  # noqa: E402

NAMES = (
    "forc_u", "forc_th", "forc_q", "forc_rho", "thm", "thv", "t_grnd", "qg", "dqgdt",
    "soilresis", "z0mg", "zetamaxstable", "wind_min", "meier_beta", "nu", "meier_c", "a_coef",
    "a_exp",
)  # fmt: skip


def _inputs(forc_u, tair, dt, q, dq, soilresis=150.0):
    """Inputs with the ground ``dt`` warmer and ``dq`` more humid than the air."""
    th = tair * (100000.0 / 98000.0) ** 0.2857
    return jnp.asarray(
        [forc_u, th, q, 98000.0 / (287.04 * tair), tair + 0.0098 * 30.00085,
         th * (1.0 + 0.61 * q), tair + dt, q + dq, 6.0e-4, soilresis, 0.00085, 2.0, 1.0, 7.2,
         1.5e-5, 70.0, 0.13, 0.45]
    )  # fmt: skip


def _fluxes(method):
    def function(x):
        v = dict(zip(NAMES, x))
        p = bg.BareGroundParameters(
            zlnd=0.00085, zetamaxstable=v["zetamaxstable"], wind_min=v["wind_min"],
            a_coef=v["a_coef"], a_exp=v["a_exp"], meier_beta=v["meier_beta"], nu=v["nu"],
            meier_c=v["meier_c"],
        )  # fmt: skip
        f = bg.bare_ground_fluxes(
            v["forc_u"], 0.0, v["forc_th"], v["forc_q"], v["forc_rho"], 30.0, 30.0, 30.0,
            v["thm"], v["thv"], v["t_grnd"], v["qg"], v["qg"], v["qg"], v["qg"], v["dqgdt"],
            2.501e6, v["soilresis"], v["z0mg"], p, method=method,
        )  # fmt: skip
        return jnp.stack(
            [f.ustar, f.eflx_sh_grnd, f.qflx_evap_soi * 1e3, f.cgrnds, f.cgrndl * 1e3,
             f.t_ref2m, f.q_ref2m * 1e3, f.z0hg * 1e3, f.taux]
        )  # fmt: skip

    return function


CONDITIONS = {
    "unstable day": (3.0, 300.0, 15.0, 0.008, 0.004),
    "stable night": (4.0, 275.0, -3.0, 0.003, -0.0005),
    "dew": (2.5, 283.0, -2.0, 0.0085, -0.002),
    "near neutral": (5.0, 290.0, 0.05, 0.008, 0.0001),
    "calm unstable": (0.3, 305.0, 10.0, 0.01, 0.005),
}


@pytest.mark.parametrize("method", ["Meier2022", "ZengWang2007"])
@pytest.mark.parametrize("condition", list(CONDITIONS))
def test_bare_ground_derivatives_match_finite_differences(condition, method):
    """With respect to the forcing, the ground's temperature and humidity, the soil
    resistance, the roughness and every parameter."""
    _matches_finite_differences(
        _fluxes(method), _inputs(*CONDITIONS[condition]), f"{condition} {method}", share=0.8
    )


def test_exactly_neutral_air_gives_finite_derivatives():
    """The ground at the air's temperature and humidity: T* = 0, where Meier's roughness has
    an infinite slope; the derivative there is set to zero, the values are CLM's."""
    x = _inputs(3.0, 290.0, 0.0, 0.008, 0.0)
    x = x.at[NAMES.index("t_grnd")].set(x[NAMES.index("thm")])
    jac = np.asarray(jax.jacrev(_fluxes("Meier2022"))(x))
    assert np.all(np.isfinite(jac))
    assert float(bg._quarter_power(jnp.asarray(0.0))) == 0.0


def test_fluxes_have_the_signs_of_the_gradients():
    """Heat and vapour flow from the warmer and wetter side; dew skips the soil resistance."""
    up = _fluxes("Meier2022")(_inputs(*CONDITIONS["unstable day"]))
    down = _fluxes("Meier2022")(_inputs(*CONDITIONS["stable night"]))
    assert up[1] > 0 and up[2] > 0 and down[1] < 0
    dry = _fluxes("Meier2022")(_inputs(*CONDITIONS["dew"], soilresis=1.0e6))
    wet = _fluxes("Meier2022")(_inputs(*CONDITIONS["dew"], soilresis=20.0))
    assert dry[2] < 0 and float(dry[2]) == float(wet[2])


def test_qsat_derivative_follows_its_value():
    """CLM's derivative of the saturation humidity is a fit of its own; it follows the
    value's slope over water and over ice."""
    for t in (250.0, 268.0, 280.0, 300.0):
        qs, dqs = bg.qsat(t, 95000.0)
        slope = jax.grad(lambda x: bg.qsat(x, 95000.0)[0])(t)
        np.testing.assert_allclose(float(dqs), float(slope), rtol=2e-3)
        assert 0.0 < float(qs) < 0.05


def test_ground_humidity_rules():
    """Saturated over snow; over soil the pore air's relative humidity times saturation; the
    air's humidity, with no derivative, when it lies between the two."""
    qs_snow, dqs_snow = bg.qsat(265.0, 95000.0)
    qg, dqg = bg.ground_humidity(270.0, -100.0, 265.0, True, 0.001, 95000.0)
    assert float(qg) == float(qs_snow) and float(dqg) == float(dqs_snow)
    qs, _ = bg.qsat(290.0, 95000.0)
    wet, _ = bg.ground_humidity(290.0, -10.0, 290.0, False, 0.001, 95000.0)
    np.testing.assert_allclose(float(wet), float(qs), rtol=1e-5)
    hr = float(jnp.exp(-1.0e8 / bg.ROVERG_CLM / 290.0))
    dry, ddry = bg.ground_humidity(290.0, -1.0e8, 290.0, False, 0.5 * float(qs), 95000.0)
    assert hr * float(qs) < 0.5 * float(qs)
    np.testing.assert_allclose(float(dry), hr * 0.5 * float(qs), rtol=1e-12)
    assert float(ddry) == 0.0


def test_heat_solve_with_the_surface_balance():
    """The flux into the top linearized in its temperature: energy is conserved, the top
    takes ``gsoi + dhsdt (T_new - T)``, and a zero derivative gives the solve of a given
    flux exactly."""
    from clm_ml.processes import soil

    n = 10
    dz = 0.05 * 1.3 ** np.arange(n)
    zi = np.cumsum(dz)
    z = jnp.asarray(zi - 0.5 * dz)
    t = jnp.linspace(268.0, 280.0, n)
    tk, cv = jnp.full(n, 1.2), jnp.full(n, 2.0e6) * jnp.asarray(dz)
    given, err0 = soil.soil_temperature(t, tk, cv, z, 40.0, 1800.0)
    zero_feedback, _ = soil.soil_temperature(t, tk, cv, z, 40.0, 1800.0, dhsdt=0.0)
    np.testing.assert_array_equal(np.asarray(given), np.asarray(zero_feedback))
    new, err = soil.soil_temperature(t, tk, cv, z, 40.0, 1800.0, dhsdt=-25.0)
    assert abs(float(err)) < 1e-9 and abs(float(err0)) < 1e-9
    flux = 40.0 - 25.0 * (float(new[0]) - float(t[0]))
    np.testing.assert_allclose(float(jnp.sum(cv * (new - t))) / 1800.0, flux, rtol=1e-10)
    # the feedback holds the surface back: a smaller warming than with the flux given
    assert 0.0 < float(new[0] - t[0]) < float(given[0] - t[0])
