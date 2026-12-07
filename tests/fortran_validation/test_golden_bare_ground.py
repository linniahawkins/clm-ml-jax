"""CLM's surface-layer similarity theory and the fluxes of bare ground against CLM's Fortran
(CTSM ``ctsm5.4.004``): the first guess of the Obukhov length (``MoninObukIni``), the
friction velocity with the profile functions of heat and water vapour (``FrictionVelocity``),
and the bare ground's fluxes (``BareGroundFluxes``).

Golden data from the harness in ``ctsm_harness/`` (idealized sweeps over every stability
form, heights and roughness lengths equal or not).
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from clm_ml.processes import bare_ground as bg  # noqa: E402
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


def test_bare_ground_fluxes_equal_the_fortran():
    """The bare ground's fluxes with Meier's thermal roughness (CTSM 6.0) and with Zeng and
    Wang's (CLM5)."""
    inputs, golden = _load("test_BareGroundFluxesMod_BareGroundFluxes.json")
    meier = np.asarray(inputs["meier"]) == 1
    assert meier.any() and (~meier).any()

    def run(method):
        def case(i):
            p = bg.BareGroundParameters(
                zlnd=i["z0mg"], zetamaxstable=i["zetamaxstable"], wind_min=i["wind_min"],
                a_coef=i["a_coef"], a_exp=i["a_exp"], meier_beta=7.2, nu=1.5e-5, meier_c=70.0,
            )  # fmt: skip
            f = bg.bare_ground_fluxes(
                i["forc_u"], i["forc_v"], i["forc_th"], i["forc_q"], i["forc_rho"],
                i["forc_hgt_u"], i["forc_hgt_t"], i["forc_hgt_q"], i["thm"], i["thv"],
                i["t_grnd"], i["qg"], i["qg_snow"], i["qg_soil"], i["qg_h2osfc"], i["dqgdt"],
                i["htvp"], i["soilresis"], i["z0mg"], p, method=method,
            )  # fmt: skip
            return {
                "ustar": f.ustar, "zeta": f.zeta, "z0hg": f.z0hg, "ram1": f.ram,
                "forc_hgt_t_patch": f.forc_hgt_t, "cgrnds": f.cgrnds, "cgrndl": f.cgrndl,
                "cgrnd": f.cgrnd, "taux": f.taux, "tauy": f.tauy,
                "eflx_sh_grnd": f.eflx_sh_grnd, "qflx_evap_soi": f.qflx_evap_soi,
                "qflx_ev_snow": f.qflx_ev_snow, "qflx_ev_soil": f.qflx_ev_soil,
                "qflx_ev_h2osfc": f.qflx_ev_h2osfc, "t_ref2m": f.t_ref2m, "q_ref2m": f.q_ref2m,
            }  # fmt: skip

        return jax.jit(jax.vmap(case))(inputs)

    for method, chosen in (("Meier2022", meier), ("ZengWang2007", ~meier)):
        got = {k: np.asarray(v)[chosen] for k, v in run(method).items()}
        _assert_equal(got, {k: v[chosen] for k, v in golden.items()}, method)
