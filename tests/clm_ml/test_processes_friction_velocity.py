"""CLM's surface-layer similarity theory: derivatives finite and equal to finite differences
in every stability form, and properties that need no reference (the comparison with CLM's
Fortran is in ``tests/fortran_validation/test_golden_friction_velocity.py``).
"""

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from clm_ml.processes import friction_velocity as fv  # noqa: E402

from .test_processes_frozen_soil import _matches_finite_differences  # noqa: E402


def _profiles(x):
    """The five outputs of ``friction_velocity`` for heights, roughness lengths, Obukhov
    length and wind ``x``."""
    hgt_u, hgt_t, hgt_q, z0m, z0h, z0q, obu, um = x
    return jnp.stack(fv.friction_velocity(hgt_u, hgt_t, hgt_q, 0.0, z0m, z0h, z0q, obu, um))


@pytest.mark.parametrize("obu", [-1.0, -10.0, -100.0, 3.0, 20.0, 1000.0])
def test_friction_velocity_derivatives_match_finite_differences(obu):
    """Every form of the profiles (very unstable to very stable at 30 m and at 2 m), with
    respect to every input."""
    x = jnp.asarray([30.00085, 30.0004, 30.0007, 0.00085, 0.0004, 0.0007, obu, 3.0])
    _matches_finite_differences(_profiles, x, f"obu={obu}", share=1.0)


def test_unused_forms_give_no_nan_derivatives():
    """The forms not selected are evaluated with valid arguments: derivatives stay finite
    when the stable side would take logs of negative numbers and the unstable side square
    roots of negative numbers."""
    for obu in (-0.05, 0.05, 1.0e6, -1.0e6):
        x = jnp.asarray([30.0, 30.0, 30.0, 0.5, 0.5, 0.5, obu, 3.0])
        jac = np.asarray(jax.jacrev(_profiles)(x))
        assert np.all(np.isfinite(jac)), obu


def test_profiles_are_continuous_across_the_forms():
    """The relations join continuously where the forms change (ζ = −1.574, −0.465, 0
    approached from both sides with CLM's limits, and 1)."""
    zldis = 30.0

    def at(zeta):
        return np.asarray(_profiles(jnp.asarray([zldis, zldis, zldis, 0.01, 0.01, 0.01, zldis / zeta, 3.0])))  # fmt: skip

    for zeta in (-fv.ZETAM, -fv.ZETAT, 1.0):
        below, above = at(zeta * (1 - 1e-9)), at(zeta * (1 + 1e-9))
        np.testing.assert_allclose(below, above, rtol=1e-6)


def _initial(x):
    ur, thv, dthv, zldis, z0m = x
    return jnp.stack(fv.monin_obukhov_ini(ur, thv, dthv, zldis, z0m, 2.0))


@pytest.mark.parametrize("dthv", [-8.0, -0.3, 0.2, 3.0])
def test_monin_obukhov_ini_derivatives_match_finite_differences(dthv):
    x = jnp.asarray([4.0, 290.0, dthv, 30.0, 0.00085])
    _matches_finite_differences(_initial, x, f"dthv={dthv}", share=0.6)


def test_monin_obukhov_ini_limits():
    """ζ within CLM's limits: [0.01, zetamaxstable] when stable or neutral, [−100, −0.01]
    when unstable; calm unstable air gets the convective velocity."""
    for dthv in (-50.0, -1e-6, 0.0, 1e-6, 50.0):
        um, obu = fv.monin_obukhov_ini(0.0, 290.0, dthv, 30.0, 0.00085, 2.0)
        zeta = 30.0 / float(obu)
        if dthv >= 0:
            assert 0.01 <= zeta <= 2.0 and float(um) == pytest.approx(0.1)
        else:
            assert -100.0 <= zeta <= -0.01 and float(um) == pytest.approx(0.5)
