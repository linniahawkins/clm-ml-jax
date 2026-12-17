"""Snow albedo and grain growth against CLM's Fortran (CTSM ``ctsm5.4.004``): SNICAR-AD
(direct and diffuse light), the ground's albedo with snow and the sunlight absorbed in each
snow layer, and the growth of snow grains.

Golden data from the harness in ``ctsm_harness/`` (``test_snow_albedo.pf``; the tables from
the model's copy of CLM's files). Snow levels in CLM's order (``j = -11 .. 0``, and ``j = 1``
for the ground under the snow).
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from clm_ml.io.snicar import read_snicar_tables  # noqa: E402
from clm_ml.processes import snow, snow_albedo  # noqa: E402

from .test_golden_soil_hydrology import _assert_equal, _load  # noqa: E402

pytestmark = pytest.mark.fortran_validation

NSNO = snow.NLEVSNO
SNW_RDS_MIN = 54.526
GROWTH = {
    "snw_rds_min": SNW_RDS_MIN,
    "snw_rds_refrz": 1500.0,
    "fresh_snw_rds_max": 400.0,
    "xdrdt": 5.0,
    "c2_liq_brun89": 4.22e-13,
}
TABLES = snow_albedo.SnicarTables(*(jnp.asarray(x) for x in read_snicar_tables()))


def _slots(x):
    return x[::-1]


def _clm_levels(flx):
    """(band, slot + soil) -> CLM's order j = -11 .. 1."""
    return jnp.concatenate([flx[..., :NSNO][..., ::-1], flx[..., NSNO:]], axis=-1)


def _in_use(snl, levels):
    """True for the snow levels in use (and the ground level after them)."""
    j = np.arange(levels) - NSNO + 1  # -11 .. levels - 12
    return j[None, :] >= (np.asarray(snl)[:, None] + 1)


def test_snicar_equals_the_fortran():
    inputs, golden = _load("test_SnowSnicarMod_SNICAR_RT.json")

    def case(i, direct):
        out = snow_albedo.snicar(
            i["coszen"], direct, _slots(i["h2osoi_ice"]), _slots(i["h2osoi_liq"]),
            -i["snl"].astype(jnp.int32), i["h2osno_total"],
            _slots(i["snw_rds"]).astype(jnp.float64), i["albsfc"], TABLES, SNW_RDS_MIN,
        )  # fmt: skip
        flx = _clm_levels(out.flx_abs)
        return {"albout": out.albedo, "flx_abs_vis": flx[0], "flx_abs_nir": flx[1]}

    direct = np.asarray(inputs["flg_slr"]) == 1
    got_d = jax.jit(jax.vmap(lambda i: case(i, True)))(inputs)
    got_i = jax.jit(jax.vmap(lambda i: case(i, False)))(inputs)
    got = {k: np.where(direct[:, None], got_d[k], got_i[k]) for k in got_d}
    # CLM leaves the levels above the top layer at 0
    use = _in_use(np.where(np.asarray(inputs["snl"]) == 0, -1, inputs["snl"]), NSNO + 1)
    for k in ("flx_abs_vis", "flx_abs_nir"):
        got[k] = np.where(use, got[k], 0.0)
        golden[k] = np.where(use, golden[k], 0.0)
    _assert_equal(got, golden, "SNICAR")
    coszen = np.asarray(inputs["coszen"])
    assert (direct & (coszen < 0.2588)).sum() > 30 and (~direct).sum() > 150
    assert (np.asarray(inputs["snl"]) == 0).sum() > 20


def test_ground_albedo_with_snow_equals_the_fortran():
    inputs, golden = _load("test_SurfaceAlbedo_snow.json")

    def case(i):
        n = -i["snl"].astype(jnp.int32)
        out = snow_albedo.ground_albedo(
            i["coszen"], _slots(i["h2osoi_ice"]), _slots(i["h2osoi_liq"]), n,
            i["h2osno_total"], _slots(i["snw_rds"]).astype(jnp.float64), i["frac_sno"],
            i["albsod"], i["albsoi"], TABLES, SNW_RDS_MIN,
        )  # fmt: skip
        sabg = (i["trd"][0] * (1.0 - out.albgrd[0]) + i["tri"][0] * (1.0 - out.albgri[0])) + (
            i["trd"][1] * (1.0 - out.albgrd[1]) + i["tri"][1] * (1.0 - out.albgri[1])
        )
        lyr = snow_albedo.absorbed_by_layer(
            n, out.flx_absd, out.flx_absi, i["trd"], i["tri"], sabg, i["snow_depth"]
        )
        d, f = _clm_levels(out.flx_absd), _clm_levels(out.flx_absi)
        return {
            "albgrd": out.albgrd,
            "albgri": out.albgri,
            "albsnd": out.albsnd,
            "albsni": out.albsni,
            "flx_absdv": d[0],
            "flx_absdn": d[1],
            "flx_absiv": f[0],
            "flx_absin": f[1],
            "sabg": sabg,
            "sabg_lyr": _clm_levels(lyr),
            "sabg_top": snow_albedo.surface_sunlight(
                n, out.flx_absd, out.flx_absi, i["trd"], i["tri"], sabg, i["snow_depth"]
            ),
        }

    got = jax.jit(jax.vmap(case))(inputs)
    snl = np.asarray(inputs["snl"])
    # the surface energy balance's sunlight is the top layer's (the soil's without layers)
    top = np.asarray(golden["sabg_lyr"])[np.arange(snl.size), NSNO + snl]
    np.testing.assert_allclose(np.asarray(got.pop("sabg_top")), top, rtol=1e-9, atol=1e-12)
    use = _in_use(np.where(snl == 0, -1, snl), NSNO + 1)
    for k in ("flx_absdv", "flx_absdn", "flx_absiv", "flx_absin"):
        got[k] = np.where(use, got[k], 0.0)
        golden[k] = np.where(use, golden[k], 0.0)
    _assert_equal(got, golden, "ground albedo with snow")
    depth = np.asarray(inputs["snow_depth"])
    assert ((snl < 0) & (depth < 0.1)).sum() > 50 and ((snl < 0) & (depth >= 0.1)).sum() > 50


def test_grain_growth_equals_the_fortran():
    inputs, golden = _load("test_SnowSnicarMod_SnowAge_grain.json")

    def case(i):
        layers = snow.SnowLayers(
            -i["snl"].astype(jnp.int32), _slots(i["dz"]), _slots(i["h2osoi_ice"]),
            _slots(i["h2osoi_liq"]), _slots(i["t_soisno"]), _slots(i["snw_rds"]),
        )  # fmt: skip
        rds = snow_albedo.snow_grain_growth(
            layers, i["t_soil_top"], 0.02, i["frac_sno_eff"], i["qflx_snow_grnd"],
            _slots(i["qflx_snofrz_lyr"]), i["forc_t"], i["h2osno_no_layers"], i["dtime"],
            TABLES, **GROWTH,
        )  # fmt: skip
        return {"snw_rds": rds[::-1]}

    got = jax.jit(jax.vmap(case))(inputs)
    snl = np.asarray(inputs["snl"])
    store = (snl == 0) & (np.asarray(inputs["h2osno_no_layers"]) > 0)
    use = _in_use(snl, NSNO) | (store[:, None] & (np.arange(NSNO) == NSNO - 1)[None, :])
    _assert_equal(
        {"snw_rds": np.where(use, got["snw_rds"], 0.0)},
        {"snw_rds": np.where(use, golden["snw_rds"], 0.0)},
        "grain growth",
    )
    assert (snl < 0).sum() > 300 and store.sum() > 10
