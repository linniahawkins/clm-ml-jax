"""The heat of a snowpack against CLM's Fortran (CTSM ``ctsm5.4.004``): the thermal
properties of snow layers above soil levels, the melting and refreezing of snow layers with
the phase change of the soil below, and the division of the snow's water vapour flux.

Golden data from the harness in ``ctsm_harness/`` (a column with CLM's 12 snow levels above
CLM's 25 ground levels; idealized packs of 0 to 12 layers, both model steps). Levels are in
CLM's order: the 12 snow levels from the highest slot down, then the 20 soil levels. Above
the top snow layer CLM leaves the values it was given, so only the levels in use are
compared.
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from clm_ml.processes import snow, soil  # noqa: E402
from clm_ml.setup.soil import soil_layers  # noqa: E402

from .test_golden_soil_hydrology import _assert_equal, _load  # noqa: E402

pytestmark = pytest.mark.fortran_validation

NSNO, NSOI, NGRND = 12, 20, 25
# HarnessColumnMod's soil
WATSAT, SUCSAT, BSW, TKMG, TKDRY, CSOL = 0.45, 230.0, 6.9, 3.0, 0.25, 2.2e6


def _layers(i) -> snow.SnowLayers:
    """The pack of a case: CLM's snow levels (the first 12 of each profile) into slots."""
    n = -i["snl"].astype(jnp.int32)
    return snow.SnowLayers(
        n,
        i["dz"][::-1],
        i["h2osoi_ice"][:NSNO][::-1],
        i["h2osoi_liq"][:NSNO][::-1],
        i["t_soisno"][:NSNO][::-1],
        jnp.zeros(NSNO),
    )


def _ground(x, fill):
    """A soil profile of the harness's 20 levels extended to its 25 ground levels."""
    return jnp.concatenate([x[NSNO:], jnp.full(NGRND - NSOI, fill)])


def _in_use(golden_like, snl) -> np.ndarray:
    """True for the levels in use: the snow layers and the soil levels."""
    rows = np.arange(NSNO + NSOI)[None, :]
    return rows >= (NSNO + np.asarray(snl))[:, None]


def test_snow_thermal_properties_equal_the_fortran():
    inputs, golden = _load("test_SoilTemperatureMod_SoilThermProp_snow.json")
    z, dz, zi = (jnp.asarray(x) for x in soil_layers())

    def case(i):
        t, liq, ice = (
            _ground(i["t_soisno"], 285.0),
            _ground(i["h2osoi_liq"], 0.0),
            _ground(i["h2osoi_ice"], 0.0),
        )
        props = soil.soil_thermal_properties(
            t, liq, ice, i["h2osfc"], 0.0, dz, z, zi[1:], jnp.full(NGRND, WATSAT),
            jnp.full(NGRND, TKMG), jnp.full(NGRND, TKDRY), jnp.full(NGRND, CSOL), NSOI,
        )  # fmt: skip
        column = snow.snow_column(_layers(i), i["frac_sno_eff"], t, props.thk, props.cv, z, zi[1:])
        rows = NSNO + NSOI
        return {"thk": column.thk[:rows], "tk": column.tk[:rows], "cv": column.cv[:rows]}

    got = jax.jit(jax.vmap(case))(inputs)
    use = _in_use(golden["thk"], inputs["snl"])
    _assert_equal(
        {k: np.where(use, np.asarray(v), 0.0) for k, v in got.items()},
        {k: np.where(use, golden[k], 0.0) for k in got},
        "snow thermal properties",
    )
    snl = np.asarray(inputs["snl"])
    rho = np.asarray(inputs["h2osoi_ice"])[:, :NSNO] / np.maximum(np.asarray(inputs["dz"]), 1e-9)
    snow_rows = use[:, :NSNO]
    assert (snl < 0).sum() > 300
    assert (snow_rows & (rho > 160)).sum() > 300 and (snow_rows & (rho < 150)).sum() > 300


def test_snow_phase_change_equals_the_fortran():
    """The snow layers' phase change, then the soil's under them, as Phasechange_beta."""
    inputs, golden = _load("test_SoilTemperatureMod_Phasechange_beta_snow.json")
    _, dz, _ = (jnp.asarray(x) for x in soil_layers())

    def case(i):
        layers = _layers(i)
        fact_snow = i["fact"][:NSNO][::-1]
        out = snow.snow_phase_change(
            layers, fact_snow, i["frac_sno_eff"], i["dhsdT"], i["snomelt_accum"], i["dtime"]
        )
        has = layers.n > 0
        change = soil.phase_change(
            i["t_soisno"][NSNO:], i["h2osoi_liq"][NSNO:], i["h2osoi_ice"][NSNO:], 0.0, 0.0,
            i["fact"][NSNO:], i["dhsdT"], i["frac_h2osfc"], jnp.full(NSOI, WATSAT),
            jnp.full(NSOI, SUCSAT), jnp.full(NSOI, BSW), dz[:NSOI], i["dtime"],
            snow_above=has, frac_sno_eff=i["frac_sno_eff"], xmf_above=out.xmf,
        )  # fmt: skip
        sl = out.layers
        return {
            "t_soisno": jnp.concatenate([sl.temperature[::-1], change.t_soisno]),
            "h2osoi_liq": jnp.concatenate([sl.liquid[::-1], change.h2osoi_liq]),
            "h2osoi_ice": jnp.concatenate([sl.ice[::-1], change.h2osoi_ice]),
            "imelt": jnp.concatenate([out.imelt[::-1], change.imelt]).astype(jnp.float64),
            "xmf": change.xmf,
            "qflx_snomelt": out.qflx_snomelt + change.qflx_snomelt,
            "qflx_snofrz": out.qflx_snofrz,
            "qflx_snow_drain": change.qflx_snomelt,
            "snomelt_accum": out.snomelt_accum,
        }

    got = jax.jit(jax.vmap(case))(inputs)
    use = _in_use(golden["t_soisno"], inputs["snl"])
    levels = ("t_soisno", "h2osoi_liq", "h2osoi_ice", "imelt")
    _assert_equal(
        {k: (np.where(use, np.asarray(got[k]), 0.0) if k in levels else got[k]) for k in got},
        {k: (np.where(use, golden[k], 0.0) if k in levels else golden[k]) for k in got},
        "snow phase change",
    )
    imelt = np.where(use[:, :NSNO], golden["imelt"][:, :NSNO], 0)
    assert (imelt == 1).sum() > 300 and (imelt == 2).sum() > 300
    assert (golden["qflx_snomelt"] > 0).sum() > 100 and (golden["qflx_snofrz"] > 0).sum() > 100


def test_snow_evaporation_split_equals_the_fortran():
    inputs, golden = _load("test_SoilFluxesMod_evaporation_split_snow.json")

    def case(i):
        out = snow.snow_vapor_fluxes(
            i["qflx_ev_snow"], i["h2osoi_liq_top"], i["h2osoi_ice_top"], i["t_grnd"],
            i["frac_sno_eff"], i["dtime"],
        )  # fmt: skip
        excess = i["frac_sno_eff"] * out.unmet
        return {
            **{k: getattr(out, k) for k in out._fields if k.startswith("qflx")},
            "qflx_evap_soi": jnp.where(
                out.unmet > 0.0, i["qflx_evap_soi"] - excess, i["qflx_evap_soi"]
            ),
            "eflx_sh_grnd": jnp.where(out.unmet > 0.0, excess * i["htvp"], 0.0),
        }

    _assert_equal(jax.jit(jax.vmap(case))(inputs), golden, "snow evaporation split")
    assert (np.asarray(golden["eflx_sh_grnd"]) > 0).sum() > 50
