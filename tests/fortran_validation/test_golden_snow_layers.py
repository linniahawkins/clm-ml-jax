"""The routines that change the snow layers against CLM's Fortran (CTSM ``ctsm5.4.004``): the
density of new snow, the first layer, capping, combining, dividing, and combining, dividing
and zeroing in CLM's order.

Golden data from the harness in ``ctsm_harness/`` (a column with CLM's 12 snow levels;
idealized packs of 0 to 12 layers, both model steps). The harness writes snow levels in
CLM's order (``j = -11 .. 0``, the highest slot first); here they are turned into slots from
the ground up. Above the top layer CLM leaves whatever its routines left, so only the slots
in use are compared, except after zeroing. All the cases of a routine run in one vectorized
call, and every output must equal the Fortran's to ``REL_TOL`` of its value (``ABS_TOL``
near zero).
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from clm_ml.processes import snow  # noqa: E402

from .test_golden_soil_hydrology import _assert_equal, _load  # noqa: E402

pytestmark = pytest.mark.fortran_validation

# The harness's settings: ctsm60_params.c251211.nc and CLM's default thickness limits
SNW_RDS_MIN = 54.526
WIND_SNOWCOMPACT_FACT = 5.0
LIMITS = snow.thickness_limits()
LEVELS = ("dz", "h2osoi_ice", "h2osoi_liq", "t_soisno", "snw_rds")
FIELDS = ("dz", "ice", "liquid", "temperature", "grain_radius")


def _layers(i: dict) -> snow.SnowLayers:
    """The pack of one case: CLM's levels (j = -11 .. 0) reversed into slots from the ground."""
    return snow.SnowLayers(-i["snl"].astype(jnp.int32), *(i[name][::-1] for name in LEVELS))


def _levels(layers: snow.SnowLayers) -> dict:
    """A pack's outputs named as the harness writes them, in slots from the ground."""
    return {"snl": -layers.n, **{lv: getattr(layers, f) for lv, f in zip(LEVELS, FIELDS)}}


def _compare(got: dict, golden: dict, what: str, all_slots: tuple[str, ...] = ()) -> None:
    """Every output of ``golden``; the snow levels only in the slots in use (all slots for
    the names in ``all_slots``). The number of layers must be the same in every case."""
    n = -golden["snl"]
    np.testing.assert_array_equal(-np.asarray(got["snl"]), n, err_msg=f"{what}: layers")
    in_use = np.arange(snow.NLEVSNO)[None, :] < n[:, None]
    for name in LEVELS:
        expected = golden[name][:, ::-1]  # slots from the ground
        keep = np.ones_like(in_use) if name in all_slots else in_use
        golden = {**golden, name: np.where(keep, expected, 0.0)}
        got = {**got, name: np.where(keep, np.asarray(got[name]), 0.0)}
    _assert_equal(got, {k: v for k, v in golden.items() if k != "snl"}, what)


def test_new_snow_density_equals_the_fortran():
    inputs, golden = _load("test_SnowHydrologyMod_NewSnowBulkDensity.json")

    def case(i):
        return {"bifall": snow.new_snow_density(i["forc_t"], i["forc_wind"], WIND_SNOWCOMPACT_FACT)}

    _assert_equal(jax.jit(jax.vmap(case))(inputs), golden, "new snow density")
    t = np.asarray(inputs["forc_t"]) - 273.15
    assert np.sum(t > 2) > 20 and np.sum((t > -15) & (t <= 2)) > 20 and np.sum(t <= -57.55) > 10


def test_initialize_snow_pack_equals_the_fortran():
    inputs, golden = _load("test_SnowHydrologyMod_InitializeExplicitSnowPack.json")

    def case(i):
        out = snow.initialize_snow_pack(
            _layers(i), i["h2osno_no_layers"], i["snow_depth"], i["frac_sno_eff"],
            i["forc_t"], i["snomelt_accum"], LIMITS.dzmin[0], SNW_RDS_MIN,
        )  # fmt: skip
        return {
            **_levels(out.layers),
            "h2osno_no_layers": out.h2osno_no_layers,
            "snomelt_accum": out.snomelt_accum,
        }

    _compare(jax.jit(jax.vmap(case))(inputs), golden, "first snow layer")
    started = (np.asarray(inputs["snl"]) == 0) & (golden["snl"] == -1)
    assert started.sum() > 50 and ((np.asarray(inputs["snl"]) == 0) & ~started).sum() > 50


def test_snow_capping_equals_the_fortran():
    inputs, golden = _load("test_SnowHydrologyMod_SnowCapping.json")

    def case(i):
        out = snow.snow_capping(_layers(i), i["h2osno_no_layers"], i["dtime"])
        return {
            **_levels(out.layers),
            "qflx_snwcp_ice": out.qflx_snwcp_ice,
            "qflx_snwcp_liq": out.qflx_snwcp_liq,
            "qflx_snwcp_discarded_ice": jnp.zeros(()),
            "qflx_snwcp_discarded_liq": jnp.zeros(()),
        }

    _compare(jax.jit(jax.vmap(case))(inputs), golden, "snow capping")
    capped = golden["qflx_snwcp_ice"] > 0
    assert capped.sum() > 50 and (~capped).sum() > 50 and (golden["qflx_snwcp_liq"] > 0).sum() > 20


def _combined(i: dict, layers: snow.SnowLayers) -> snow.CombinedSnow:
    return snow.combine_snow_layers(
        layers, i["h2osno_no_layers"], i["snow_depth"], i["frac_sno"], i["frac_sno_eff"],
        i["int_snow"], i["soil_liq"], i["soil_ice"], LIMITS.dzmin, i["dtime"],
    )  # fmt: skip


def _combined_outputs(out: snow.CombinedSnow, layers: snow.SnowLayers) -> dict:
    return {
        **_levels(layers),
        "h2osno_no_layers": out.h2osno_no_layers,
        "snow_depth": out.snow_depth,
        "frac_sno": out.frac_sno,
        "frac_sno_eff": out.frac_sno_eff,
        "int_snow": out.int_snow,
        "soil_liq": out.soil_liquid_top,
        "soil_ice": out.soil_ice_top,
        "qflx_sl_top_soil": out.qflx_sl_top_soil,
    }


def test_combine_snow_layers_equals_the_fortran():
    inputs, golden = _load("test_SnowHydrologyMod_CombineSnowLayers.json")

    def case(i):
        out = _combined(i, _layers(i))
        return _combined_outputs(out, out.layers)

    _compare(jax.jit(jax.vmap(case))(inputs), golden, "combine snow layers")
    n_in, n_out = -np.asarray(inputs["snl"]), -golden["snl"]
    # the sweep removes layers, removes whole packs, sends a bottom layer's water to the soil
    assert np.sum((n_out < n_in) & (n_out > 0)) > 100
    assert np.sum((n_in > 0) & (n_out == 0)) > 20
    assert np.sum(golden["qflx_sl_top_soil"] > 0) > 10


def test_divide_snow_layers_equals_the_fortran():
    inputs, golden = _load("test_SnowHydrologyMod_DivideSnowLayers.json")

    def case(i):
        layers = snow.divide_snow_layers(
            _layers(i), i["frac_sno_eff"], LIMITS.dzmax_l, LIMITS.dzmax_u, SNW_RDS_MIN
        )
        return _levels(layers)

    got = jax.jit(jax.vmap(case))(inputs)
    _compare(got, {k: golden[k] for k in ("snl",) + LEVELS}, "divide snow layers")
    n_in, n_out = -np.asarray(inputs["snl"]), -golden["snl"]
    assert np.sum(n_out > n_in) > 100 and np.sum(n_out == snow.NLEVSNO) > 20


def test_combine_divide_and_zero_equal_the_fortran():
    """The three in CLM's order; after zeroing every slot is compared (but the grain
    radius, which CLM leaves in empty slots)."""
    inputs, golden = _load("test_SnowHydrologyMod_restructure.json")

    def case(i):
        out = _combined(i, _layers(i))
        layers = snow.divide_snow_layers(
            out.layers, out.frac_sno_eff, LIMITS.dzmax_l, LIMITS.dzmax_u, SNW_RDS_MIN
        )
        layers = snow.zero_empty_snow_layers(layers)
        return _combined_outputs(out, layers)

    got = jax.jit(jax.vmap(case))(inputs)
    _compare(got, golden, "combine, divide and zero", all_slots=LEVELS[:-1])


# The covered fraction's parameters and the snow water's (ctsm60_params.c251211.nc, clm6_0)
ACCUM_FACTOR, INT_SNOW_MAX = 0.1, 2000.0
WATER = {"wimp": 0.05, "ssi": 0.033}
COMPACTION = {
    "upplim_destruct_metamorph": 250.0,
    "eta0_vionnet": 7622370.0,
    "ceta": 358.0,
    "drift_gs": 0.00035,
    "rho_max": 350.0,
    "tau_ref": 172800.0,
}


def test_new_snow_equals_the_fortran():
    inputs, golden = _load("test_SnowHydrologyMod_UpdateQuantitiesForNewSnow.json")

    def case(i):
        out = snow.add_new_snow(
            _layers(i), i["h2osno_no_layers"], i["snow_depth"], i["frac_sno"], i["int_snow"],
            i["snomelt_accum"], i["qflx_snow_grnd"], i["qflx_snow_drain"], i["forc_t"],
            i["forc_wind"], i["dtime"], wind_snowcompact_fact=WIND_SNOWCOMPACT_FACT,
            n_melt=i["n_melt"], accum_factor=ACCUM_FACTOR, int_snow_max=INT_SNOW_MAX,
        )  # fmt: skip
        return {
            **_levels(out.layers),
            "h2osno_no_layers": out.h2osno_no_layers,
            "snow_depth": out.snow_depth,
            "frac_sno": out.frac_sno,
            "frac_sno_eff": out.frac_sno_eff,
            "int_snow": out.int_snow,
            "snomelt_accum": out.snomelt_accum,
            "swe_old": out.swe_old,
        }

    got = jax.jit(jax.vmap(case))(inputs)
    got["swe_old"] = got["swe_old"][:, ::-1]  # CLM's order, as the golden data
    _compare(got, golden, "new snow")
    snowed = np.asarray(inputs["qflx_snow_grnd"]) > 0
    melted = (np.asarray(inputs["qflx_snow_drain"]) > 0) & (np.asarray(inputs["frac_sno"]) > 0)
    assert snowed.sum() > 200 and melted.sum() > 100 and (~snowed).sum() > 100
    assert (golden["frac_sno"] > 0).sum() > 300 and (golden["int_snow"] > 0).sum() > 300


def test_snow_water_equals_the_fortran():
    inputs, golden = _load("test_SnowHydrologyMod_SnowWater.json")

    def case(i):
        out = snow.snow_water(
            _layers(i), i["h2osno_no_layers"], i["int_snow"], i["frac_sno"], i["snow_depth"],
            i["frac_sno_eff"], i["qflx_soliddew_to_top_layer"],
            i["qflx_solidevap_from_top_layer"], i["qflx_liq_grnd"],
            i["qflx_liqdew_to_top_layer"], i["qflx_liqevap_from_top_layer"],
            i["qflx_snow_drain"], i["qflx_snomelt"], i["dtime"], **WATER,
        )  # fmt: skip
        return {
            **_levels(out.layers),
            "int_snow": out.int_snow,
            "frac_sno": out.frac_sno,
            "snow_depth": out.snow_depth,
            "qflx_snow_percolation": out.qflx_snow_percolation,
            "qflx_snow_drain": out.qflx_snow_drain,
            "qflx_rain_plus_snomelt": out.qflx_rain_plus_snomelt,
        }

    got = jax.jit(jax.vmap(case))(inputs)
    # the percolation of the slots in use, in CLM's order
    n = -golden["snl"]
    in_use = np.arange(snow.NLEVSNO)[None, :] < n[:, None]
    perc = np.where(in_use, np.asarray(got.pop("qflx_snow_percolation")), 0.0)[:, ::-1]
    expected = np.where(in_use[:, ::-1], golden.pop("qflx_snow_percolation"), 0.0)
    np.testing.assert_allclose(perc, expected, rtol=1e-13, atol=1e-20, err_msg="percolation")
    _compare(got, golden, "snow water")
    assert (expected[:, -1] > 0).sum() > 50 and (expected[:, :-1] > 0).sum() > 200
    top = np.asarray(inputs["h2osoi_ice"])[:, ::-1]
    assert (n > 0).sum() > 300 and (top > 0).sum() > 0


def test_snow_compaction_equals_the_fortran():
    inputs, golden = _load("test_SnowHydrologyMod_SnowCompaction.json")

    def case(i):
        layers = _layers(i)
        return {
            "snl": -layers.n,
            "dz": snow.snow_compaction(
                layers, i["frac_sno_eff"], i["frac_iceold"][::-1], i["imelt"][::-1],
                i["forc_wind"], i["dtime"], **COMPACTION,
            ),  # fmt: skip
        }

    got = jax.jit(jax.vmap(case))(inputs)
    n = -np.asarray(inputs["snl"])
    in_use = np.arange(snow.NLEVSNO)[None, :] < n[:, None]
    expected = golden["dz"][:, ::-1]
    np.testing.assert_allclose(
        np.where(in_use, np.asarray(got["dz"]), 0.0), np.where(in_use, expected, 0.0),
        rtol=1e-13, atol=0.0, err_msg="compaction",
    )  # fmt: skip
    before = np.asarray(inputs["dz"])[:, ::-1]
    assert (np.where(in_use, expected < before, False)).sum() > 1000
