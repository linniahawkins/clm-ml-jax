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
            v["zetamaxstable"], v["wind_min"], v["a_coef"], v["a_exp"], v["meier_beta"],
            v["nu"], v["meier_c"],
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
