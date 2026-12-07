"""CLM's surface-layer similarity theory against CLM's Fortran (CTSM ``ctsm5.4.004``): the
first guess of the Obukhov length (``MoninObukIni``) and the friction velocity with the
profile functions of heat and water vapour (``FrictionVelocity``).

Golden data from the harness in ``ctsm_harness/`` (idealized sweeps over every stability
form, heights and roughness lengths equal or not).
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from clm_ml.processes import friction_velocity as fv  # noqa: E402

from .test_golden_soil_hydrology import _assert_equal, _load  # noqa: E402

pytestmark = pytest.mark.fortran_validation


def test_monin_obukhov_ini_equals_the_fortran():
    inputs, golden = _load("test_FrictionVelocityMod_MoninObukIni.json")

    def case(i):
        um, obu = fv.monin_obukhov_ini(
            i["ur"], i["thv"], i["dthv"], i["zldis"], i["z0m"], i["zetamaxstable"]
        )
        return {"um": um, "obu": obu}

    _assert_equal(jax.jit(jax.vmap(case))(inputs), golden, "MoninObukIni")


def test_friction_velocity_equals_the_fortran():
    inputs, golden = _load("test_FrictionVelocityMod_FrictionVelocity.json")

    def case(i):
        return fv.friction_velocity(
            i["forc_hgt_u"], i["forc_hgt_t"], i["forc_hgt_q"], i["displa"], i["z0m"],
            i["z0h"], i["z0q"], i["obu"], i["um"],
        )._asdict()  # fmt: skip

    _assert_equal(jax.jit(jax.vmap(case))(inputs), golden, "FrictionVelocity")
