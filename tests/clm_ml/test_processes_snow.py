"""The snow layers: new snow, the first layer, capping, combining, dividing and zeroing.
Properties that need no reference (water, heat and thickness kept), derivatives that are
finite for packs of every size, and derivatives against finite differences (the comparison
with CLM's Fortran is in ``tests/fortran_validation/test_golden_snow_layers.py``).
"""

import functools

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from clm_ml.processes import snow, soil  # noqa: E402
from clm_ml.processes.constants import cpice, cpliq, tfrz  # noqa: E402
from clm_ml.processes.soil import HFUS  # noqa: E402

from .test_processes_frozen_soil import _matches_finite_differences  # noqa: E402

LIMITS = snow.thickness_limits()
SNW_RDS_MIN = 54.526
SLOT = np.arange(snow.NLEVSNO)


def _pack(dz, ice, liq, t, rds) -> snow.SnowLayers:
    """A pack from lists given from the ground up."""
    n = len(dz)

    def slots(x):
        return jnp.asarray(list(x) + [0.0] * (snow.NLEVSNO - n), dtype=jnp.float64)

    return snow.SnowLayers(jnp.int32(n), *(slots(x) for x in (dz, ice, liq, t, rds)))


def _random_pack(rng, n) -> snow.SnowLayers:
    dz = np.exp(rng.uniform(np.log(0.003), np.log(0.8), n))
    rho = np.exp(rng.uniform(np.log(30.0), np.log(550.0), n))
    wet = rng.random(n) < 0.3
    liq = np.where(wet, rng.uniform(0.0, 0.15, n), 0.0) * rho * dz
    ice = rho * dz - liq
    ice = np.where(rng.random(n) < 0.1, rng.uniform(0.0, 0.01, n), ice)
    t = np.where(wet, tfrz, rng.uniform(235.0, tfrz, n))
    return _pack(dz, ice, liq, t, rng.uniform(SNW_RDS_MIN, 1500.0, n))


def _enthalpy(layers: snow.SnowLayers) -> jnp.ndarray:
    """The pack's enthalpy about the freezing point (J m⁻²), as :func:`snow.combo` keeps it."""
    used = SLOT < layers.n
    h = (cpice * layers.ice + cpliq * layers.liquid) * (layers.temperature - tfrz)
    return jnp.sum(jnp.where(used, h + HFUS * layers.liquid, 0.0))


def _combine(layers, fse=1.0, soil_liq=10.0, soil_ice=0.0):
    depth = jnp.sum(jnp.where(SLOT < layers.n, layers.dz, 0.0))
    return snow.combine_snow_layers(
        layers, 0.0, depth, fse, fse, 100.0, soil_liq, soil_ice, LIMITS.dzmin, 1800.0
    )


def _divide(layers, fse=1.0):
    return snow.divide_snow_layers(layers, fse, LIMITS.dzmax_l, LIMITS.dzmax_u, SNW_RDS_MIN)


def test_thickness_limits_are_clm_defaults():
    np.testing.assert_allclose(LIMITS.dzmin[:4], [0.010, 0.015, 0.025, 0.055])
    np.testing.assert_allclose(LIMITS.dzmax_u[:4], [0.02, 0.05, 0.11, 0.23])
    np.testing.assert_allclose(LIMITS.dzmax_l[:4], [0.03, 0.07, 0.18, 0.41])
    assert LIMITS.dzmax_u[-1] == np.finfo(np.float64).max == LIMITS.dzmax_l[-1]


def test_combining_and_dividing_keep_water_heat_and_thickness():
    """Over random packs of 0 to 12 layers: combining keeps the water of the pack, the snow
    without layers and the top soil level together, and the depth is the sum of the
    thicknesses; dividing keeps water, enthalpy and the covered thickness, never makes more
    than 12 layers, and leaves no layer above its largest thickness that could be split."""
    rng = np.random.default_rng(1)
    combine, divide = jax.jit(_combine), jax.jit(_divide)
    for trial in range(200):
        layers = _random_pack(rng, int(rng.integers(0, snow.NLEVSNO + 1)))
        used = SLOT < layers.n
        water = jnp.sum(jnp.where(used, layers.ice + layers.liquid, 0.0))
        out = combine(layers)
        new = out.layers
        new_used = SLOT < new.n
        after = jnp.sum(jnp.where(new_used, new.ice + new.liquid, 0.0))
        total = after + out.h2osno_no_layers + out.soil_liquid_top + out.soil_ice_top
        np.testing.assert_allclose(total, water + 10.0, rtol=1e-12)
        if int(new.n) > 0:
            np.testing.assert_allclose(out.snow_depth, jnp.sum(jnp.where(new_used, new.dz, 0.0)))

        layers = _random_pack(rng, int(rng.integers(1, snow.NLEVSNO + 1)))
        layers = layers._replace(ice=jnp.maximum(layers.ice, 0.02))  # no layer to remove
        fse = float(rng.choice([1.0, rng.uniform(0.2, 1.0)]))
        out = divide(layers, fse)
        used, new_used = SLOT < layers.n, SLOT < out.n
        for a, b in ((layers.ice, out.ice), (layers.liquid, out.liquid), (layers.dz, out.dz)):
            np.testing.assert_allclose(
                jnp.sum(jnp.where(new_used, b, 0.0)), jnp.sum(jnp.where(used, a, 0.0)), rtol=1e-12
            )
        np.testing.assert_allclose(_enthalpy(out), _enthalpy(layers), rtol=1e-10, atol=1e-6)
        assert int(layers.n) <= int(out.n) <= snow.NLEVSNO
        if int(out.n) < snow.NLEVSNO:
            bottom_up = np.asarray(out.dz)[: int(out.n)] * fse  # covered thickness, ground up
            top_down = bottom_up[::-1]
            limit = np.asarray(LIMITS.dzmax_u)[: int(out.n)].copy()
            limit[-1] = LIMITS.dzmax_l[int(out.n) - 1]
            assert np.all(top_down <= limit * (1 + 1e-12)), trial


def test_combining_merges_in_place_as_clm_shifts():
    """A pack of four, from the ground up: the top layer has almost no ice and goes into
    the layer below; then the second layer (4 mm, under its minimum of 1.5 cm) joins the
    thinner of its neighbours, the one above; two layers are left."""
    layers = _pack(
        [0.05, 0.004, 0.03, 0.002], [12.0, 1.0, 6.0, 0.005], [0.5, 0.0, 0.1, 0.0],
        [270.0, 268.0, 265.0, 262.0], [300.0, 200.0, 100.0, 60.0],
    )  # fmt: skip
    out = _combine(layers)
    assert int(out.layers.n) == 2
    np.testing.assert_allclose(out.layers.dz[:2], [0.05, 0.036])
    np.testing.assert_allclose(out.layers.ice[:2], [12.0, 7.005])
    np.testing.assert_allclose(out.layers.liquid[:2], [0.5, 0.1])
    np.testing.assert_array_equal(out.layers.dz[2:], 0.0)
    rds = (200.0 * 1.0 + 100.0 * 6.105) / 7.105
    np.testing.assert_allclose(out.layers.grain_radius[1], rds)


def test_derivatives_are_finite_for_packs_of_every_size():
    """Gradients of the water, enthalpy, thickness and grain radius after combining,
    dividing, zeroing and capping, with respect to every input, are finite for packs of 0,
    1, 2 and 12 layers and random packs: the empty slots' arithmetic never reaches them."""
    rng = np.random.default_rng(2)
    packs = [_random_pack(rng, n) for n in (0, 1, 2, 12, 3, 5, 7, 9, 11)]
    packs.append(_pack([0.5], [100.0], [0.0], [265.0], [200.0]))  # splits
    packs.append(_pack([0.004, 0.003], [0.005, 0.5], [0.0, 0.0], [260.0, 260.0], [60.0, 60.0]))

    def scalar(fields, n, fse):
        layers = snow.SnowLayers(n, *fields)
        out = _combine(layers, fse)
        layers = snow.zero_empty_snow_layers(_divide(out.layers, out.frac_sno_eff))
        capped = snow.snow_capping(layers, out.h2osno_no_layers, 1800.0)
        layers = capped.layers
        return (
            jnp.sum(layers.ice + 2.0 * layers.liquid + 3.0 * layers.dz)
            + 1e-3 * jnp.sum(layers.temperature) + 1e-4 * jnp.sum(layers.grain_radius)
            + out.snow_depth + out.soil_liquid_top + capped.qflx_snwcp_ice
        )  # fmt: skip

    grad = jax.jit(jax.grad(scalar, argnums=(0, 2)))
    for layers in packs:
        for fse in (1.0, 0.7):
            g_fields, g_fse = grad(tuple(layers[1:]), layers.n, fse)
            for g in (*g_fields, g_fse):
                assert np.all(np.isfinite(np.asarray(g))), (int(layers.n), fse)

    # new snow density and the first layer
    for t in (200.0, 250.0, 265.0, 280.0):
        for w in (0.0, 0.1, 5.0):
            d = jax.grad(snow.new_snow_density, argnums=(0, 1, 2))(t, w, 5.0)
            assert all(np.isfinite(float(x)) for x in d)
    empty = _pack([], [], [], [], [])

    def first(h2osno, depth, forc_t):
        out = snow.initialize_snow_pack(empty, h2osno, depth, 1.0, forc_t, 0.1, 0.01, 54.526)
        return (
            jnp.sum(out.layers.ice + out.layers.dz + out.layers.temperature) + out.h2osno_no_layers
        )

    for depth in (0.005, 0.02):
        assert all(
            np.isfinite(float(x)) for x in jax.grad(first, argnums=(0, 1, 2))(5.0, depth, 260.0)
        )


def _fields_scaled(layers, q):
    """The pack with its ice, liquid, temperature (offset), thickness and grain radius
    scaled by ``q``; the covered fraction is ``q[5]``."""
    return snow.SnowLayers(
        layers.n, layers.dz * q[3], layers.ice * q[0], layers.liquid * q[1],
        layers.temperature + q[2] - 1.0, layers.grain_radius * q[4],
    )  # fmt: skip


def _outputs(layers):
    return jnp.concatenate(
        [layers.dz, layers.ice, layers.liquid, layers.temperature, layers.grain_radius]
    )


def test_combining_derivatives_match_finite_differences():
    """Between events (the same layers combined), derivatives of the combined pack with
    respect to its water, temperatures, thicknesses, grain radii and covered fraction."""
    cases = {
        "a thin middle layer": _pack(
            [0.06, 0.005, 0.03], [14.0, 1.5, 6.0], [0.0, 0.0, 0.5], [266.0, 262.0, tfrz],
            [500.0, 120.0, 60.0],
        ),
        "a light top layer, wet below": _pack(
            [0.05, 0.04, 0.03], [10.0, 9.0, 1.0], [1.0, 0.5, 0.0], [tfrz, tfrz, 255.0],
            [300.0, 200.0, 70.0],
        ),
        "the bottom layer with almost no ice": _pack(
            [0.03, 0.04, 0.02], [0.009, 8.0, 6.0], [0.3, 0.2, 0.0], [tfrz, 265.0, 260.0],
            [300.0, 150.0, 80.0],
        ),
    }  # fmt: skip
    for name, layers in cases.items():

        def function(q, layers=layers):
            out = _combine(_fields_scaled(layers, q), q[5])
            return jnp.concatenate(
                [_outputs(out.layers), jnp.stack([out.snow_depth, out.soil_liquid_top])]
            )

        _matches_finite_differences(function, jnp.asarray([1.0, 1.0, 1.0, 1.0, 1.0, 0.9]), name)


def test_dividing_derivatives_match_finite_differences():
    """Between events (the same splits and spills), derivatives of the divided pack."""
    cases = {
        "one deep layer split down": _pack([0.5], [100.0], [2.0], [268.0], [200.0]),
        "a cold top over a warm bottom": _pack(
            [0.2, 0.02], [50.0, 4.0], [0.0, 0.0], [262.0, 240.0], [300.0, 60.0]
        ),
        "thick upper layers spilling": _pack(
            [0.06, 0.08, 0.04], [15.0, 20.0, 9.0], [0.5, 0.0, 0.0], [tfrz, 260.0, 250.0],
            [400.0, 200.0, 80.0],
        ),
    }  # fmt: skip
    for name, layers in cases.items():

        def function(q, layers=layers):
            return _outputs(_divide(_fields_scaled(layers, q), q[5]))

        _matches_finite_differences(function, jnp.asarray([1.0, 1.0, 1.0, 1.0, 1.0, 0.9]), name)


def test_capping_derivatives_match_finite_differences():
    layers = _pack([25.0, 0.3], [10200.0, 60.0], [300.0, 0.0], [tfrz, 260.0], [800.0, 100.0])

    def function(q):
        out = snow.snow_capping(_fields_scaled(layers, q), 0.0, 1800.0)
        return jnp.concatenate(
            [_outputs(out.layers), jnp.stack([out.qflx_snwcp_ice, out.qflx_snwcp_liq])]
        )

    _matches_finite_differences(function, jnp.ones(6), "capping")


# ---------------------------------------------------------------------------
# New snow, water in the snow, compaction, the covered fraction
# ---------------------------------------------------------------------------

COVER = {"n_melt": 10.0, "accum_factor": 0.1, "int_snow_max": 2000.0}
WATER = {"wimp": 0.05, "ssi": 0.033}
COMPACTION = {
    "upplim_destruct_metamorph": 250.0,
    "eta0_vionnet": 7622370.0,
    "ceta": 358.0,
    "drift_gs": 0.00035,
    "rho_max": 350.0,
    "tau_ref": 172800.0,
}


def _new_snow(layers, h2osno=0.0, snowfall=1e-3, drain=0.0, frac=0.9, int_snow=50.0):
    depth = jnp.sum(jnp.where(SLOT < layers.n, layers.dz, 0.0)) + h2osno / 100.0
    return snow.add_new_snow(
        layers, h2osno, depth, frac, int_snow, 0.2, snowfall, drain, 265.0, 3.0, 1800.0,
        wind_snowcompact_fact=5.0, **COVER,
    )  # fmt: skip


def _snow_water(layers, fse=1.0, rain=1e-3, evap=1e-5, h2osno=0.0):
    return snow.snow_water(
        layers, h2osno, 100.0, fse, 0.3, fse, 2e-6, evap, rain, 1e-6, evap, 0.0, 0.0, 1800.0,
        **WATER,
    )  # fmt: skip


def _compaction(layers, fse=1.0, wind=6.0, melted=False):
    frac_iceold = snow.ice_fraction(layers)
    if melted:
        frac_iceold = jnp.minimum(1.0, frac_iceold + 0.05)
    imelt = jnp.where((SLOT < layers.n) & (layers.temperature >= tfrz), 1, 0)
    return snow.snow_compaction(layers, fse, frac_iceold, imelt, wind, 1800.0, **COMPACTION)


def test_new_snow_water_and_compaction_keep_water():
    """New snow adds the snowfall to the pack (or to the snow without layers); the water
    moved through the snow is what entered at the top less what left at the bottom;
    compaction changes only thicknesses, never below the water and ice packed solid."""
    rng = np.random.default_rng(3)
    for trial in range(100):
        n = int(rng.integers(0, snow.NLEVSNO + 1))
        layers = _random_pack(rng, n)
        h2osno = 0.0 if n else float(rng.uniform(0.0, 5.0))
        before = float(snow.total_snow_water(layers, h2osno))
        out = jax.jit(_new_snow)(layers, h2osno, 2e-3)
        after = float(snow.total_snow_water(out.layers, out.h2osno_no_layers))
        np.testing.assert_allclose(after - before, 2e-3 * 1800.0, rtol=1e-10, atol=1e-10)
        if n == 0:
            continue
        rain, evap = 1e-3, 1e-6
        water = jax.jit(_snow_water)(layers, 1.0, rain, evap)
        change = float(snow.total_snow_water(water.layers, 0.0)) - float(
            snow.total_snow_water(layers, 0.0)
        )
        inflow = (2e-6 - evap + rain + 1e-6 - evap) * 1800.0
        np.testing.assert_allclose(
            change, inflow - float(water.qflx_snow_drain) * 1800.0, rtol=1e-9, atol=1e-9
        )
        dz = jax.jit(_compaction)(layers)
        used = np.asarray(SLOT < layers.n)
        solid = np.asarray(layers.ice / 917.0 + layers.liquid / 1000.0)
        assert np.all(np.asarray(dz)[used] <= np.asarray(layers.dz)[used] + 1e-15)
        assert np.all(
            np.asarray(dz)[used] >= np.minimum(solid, np.asarray(layers.dz))[used] - 1e-15
        )


def test_snow_water_derivatives_are_finite_for_packs_of_every_size():
    """Gradients through new snow, the water in the snow and compaction are finite for
    packs of 0, 1, 2 and 12 layers and random packs, with and without melt."""
    rng = np.random.default_rng(4)
    packs = [_random_pack(rng, n) for n in (0, 1, 2, 12, 4, 8)]

    def scalar(fields, n, q):
        layers = snow.SnowLayers(n, *fields)
        new = _new_snow(layers, q[0], q[1] * 1e-3, q[2] * 1e-4, q[3], q[4])
        water = _snow_water(new.layers, new.frac_sno_eff, q[1] * 1e-3, q[2] * 1e-5)
        dz = _compaction(water.layers, new.frac_sno_eff, q[5], melted=True)
        return (
            jnp.sum(water.layers.ice + 2.0 * water.layers.liquid + 3.0 * dz)
            + new.snow_depth
            + new.frac_sno
            + 1e-3 * new.int_snow
            + water.qflx_snow_drain
        )

    grad = jax.jit(jax.grad(scalar, argnums=(0, 2)))
    for layers in packs:
        for q in ([0.0, 1.0, 0.0, 0.9, 50.0, 6.0], [3.0, 0.0, 2.0, 1.0, 1.0, 0.0]):
            g_fields, g_q = grad(tuple(layers[1:]), layers.n, jnp.asarray(q))
            for g in (*g_fields, g_q):
                assert np.all(np.isfinite(np.asarray(g))), (int(layers.n), q)


def test_snow_cover_derivatives():
    """The depletion curve and the integrated snowfall have finite derivatives where the
    snow has not melted yet (r = 1), where it is gone (r = 0) and between, and match
    finite differences between."""
    from clm_ml.processes import snow_cover

    def curve(q):
        return snow_cover.frac_snow_during_melt(q[0], q[1], q[2], 2000.0)

    for q in ([10.0, 10.0, 10.0], [0.0, 10.0, 10.0], [12.0, 10.0, 5.0], [0.0, 0.0, 10.0]):
        g = jax.grad(curve)(jnp.asarray(q))
        assert np.all(np.isfinite(np.asarray(g))), q
    assert float(curve(jnp.asarray([10.0, 10.0, 10.0]))) == 1.0
    assert float(curve(jnp.asarray([0.0, 10.0, 10.0]))) == 0.0

    def both(q):
        return jnp.stack(
            [
                snow_cover.frac_snow_during_melt(q[0], q[1], q[2], 2000.0),
                snow_cover.add_newsnow_to_int_snow(q[3], q[0], q[4], q[1], q[2]),
            ]
        )

    _matches_finite_differences(both, jnp.asarray([6.0, 10.0, 4.0, 2.0, 0.7]), "snow cover")
    for frac in (1.0, 1e-7):
        g = jax.grad(lambda f: snow_cover.add_newsnow_to_int_snow(2.0, 6.0, f, 10.0, 4.0))(frac)
        assert np.isfinite(float(g))


def test_snow_water_and_compaction_derivatives_match_finite_differences():
    """Between events, derivatives of new snow, the water in the snow and compaction with
    respect to the pack and the snowfall."""
    layers = _pack(
        [0.08, 0.05, 0.03], [18.0, 9.0, 4.0], [3.0, 1.5, 0.0], [tfrz, tfrz, 262.0],
        [300.0, 200.0, 80.0],
    )  # fmt: skip

    def function(q):
        new = _new_snow(_fields_scaled(layers, q), 0.0, q[5] * 1e-3)
        water = _snow_water(new.layers, new.frac_sno_eff, q[5] * 1e-3)
        dz = _compaction(water.layers, new.frac_sno_eff, 6.0, melted=True)
        return jnp.concatenate(
            [
                _outputs(water.layers), dz,
                jnp.stack([new.snow_depth, new.frac_sno, new.int_snow, water.qflx_snow_drain]),
            ]
        )  # fmt: skip

    _matches_finite_differences(function, jnp.asarray([1.0, 1.0, 1.0, 1.0, 1.0, 0.5]), "snow water")


# ---------------------------------------------------------------------------
# Heat: the column with snow, melting and refreezing
# ---------------------------------------------------------------------------


@functools.lru_cache
def _soil_column():
    """A soil column's temperature and thermal properties (computed once, as constants)."""
    from clm_ml.setup.soil import soil_layers

    z, dz, zi = (jnp.asarray(x) for x in soil_layers())
    n = z.shape[0]
    t = 272.0 + 3.0 * jnp.tanh(z)
    liq = 0.2 * dz * 1000.0
    ice = 0.05 * dz * 917.0
    props = soil.soil_thermal_properties(
        t, liq, ice, 0.0, 0.0, dz, z, zi[1:], jnp.full(n, 0.45), jnp.full(n, 3.0),
        jnp.full(n, 0.25), jnp.full(n, 2.2e6), 20,
    )  # fmt: skip
    return t, props, z, zi[1:]


def _heat(layers, gsoi=-20.0, absorbed=5.0, fse=1.0):
    t, props, z, zi = _soil_column()
    col = snow.snow_column(layers, fse, t, props.thk, props.cv, z, zi)
    sources = jnp.where(jnp.arange(col.t.shape[0]) > col.first, absorbed, 0.0)
    return col, soil.soil_temperature(
        col.t, col.tk, col.cv, col.z, gsoi, 1800.0, first=col.first, sources=sources
    )


def test_heat_solve_without_snow_is_the_soil_solve():
    """With no snow layers the column's solve is CLM-ml's soil solve, bit for bit: the
    twelve empty slots above keep their values and change nothing below."""
    t, props, z, _ = _soil_column()
    empty = _pack([], [], [], [], [])
    col, (t_col, err) = _heat(empty, absorbed=0.0)
    t_soil, err_soil = soil.soil_temperature(t, props.tk, props.cv, z, -20.0, 1800.0)
    np.testing.assert_array_equal(np.asarray(t_col[snow.NLEVSNO :]), np.asarray(t_soil))
    assert float(err) == float(err_soil)


def test_heat_solve_with_snow_conserves_energy():
    """The heat taken up by the levels in use is the ground heat flux plus the heat
    absorbed below the top level; the slots above the pack are unchanged."""
    rng = np.random.default_rng(5)
    for n in (1, 2, 5, 12):
        layers = _random_pack(rng, n)
        layers = layers._replace(ice=jnp.maximum(layers.ice, 0.5))
        col, (t_new, err) = jax.jit(_heat)(layers)
        assert abs(float(err)) < 1e-8, (n, float(err))
        first = snow.NLEVSNO - n
        np.testing.assert_array_equal(np.asarray(t_new[:first]), np.asarray(col.t[:first]))


def test_snow_phase_change_conserves_water_and_energy():
    """Each layer keeps its water; with the heat flux given (no surface feedback) the heat
    change of the layers plus the latent heat is zero."""
    rng = np.random.default_rng(6)
    for trial in range(50):
        n = int(rng.integers(1, snow.NLEVSNO + 1))
        layers = _random_pack(rng, n)
        layers = layers._replace(
            temperature=jnp.where(SLOT < n, tfrz + jnp.asarray(rng.uniform(-3, 3, 12)), 0.0),
            liquid=layers.liquid + jnp.where(SLOT < n, 2.0, 0.0),
        )
        _, cv = snow.snow_thermal_properties(layers, 1.0)
        fact = 1800.0 / cv
        out = snow.snow_phase_change(layers, fact, 1.0, 0.0, 0.0, 1800.0)
        used = np.asarray(SLOT < n)
        np.testing.assert_allclose(
            np.asarray(out.layers.ice + out.layers.liquid)[used],
            np.asarray(layers.ice + layers.liquid)[used],
            rtol=1e-13,
        )
        heat = float(
            jnp.sum(jnp.where(SLOT < n, cv * (out.layers.temperature - layers.temperature), 0.0))
        )
        assert abs(heat / 1800.0 + float(out.xmf)) < 1e-6 * (1.0 + abs(float(out.xmf)))


def test_heat_derivatives_are_finite_and_match_finite_differences():
    """Through the thermal properties, the column's solve and the phase change: finite
    derivatives for packs of 0, 1, 2 and 12 layers, and equal to finite differences for a
    melting pack between events."""
    rng = np.random.default_rng(7)

    def scalar(fields, n, q):
        layers = snow.SnowLayers(n, *fields)
        col, (t_new, _) = _heat(layers, -20.0 * q[0], 5.0 * q[1], q[2])
        first = col.first
        snow_t = t_new[: snow.NLEVSNO][::-1]
        heated = layers._replace(temperature=jnp.where(SLOT < n, snow_t, layers.temperature))
        _, cv = snow.snow_thermal_properties(heated, q[2])
        out = snow.snow_phase_change(heated, 1800.0 / cv, q[2], 0.0, 0.1, 1800.0)
        return (
            jnp.sum(out.layers.liquid)
            + out.xmf * 1e-3
            + jnp.sum(jnp.where(jnp.arange(t_new.shape[0]) >= first, t_new, 0.0)) * 1e-2
        )

    grad = jax.jit(jax.grad(scalar, argnums=(0, 2)))
    for n in (0, 1, 2, 12):
        layers = _random_pack(rng, n)
        g_fields, g_q = grad(tuple(layers[1:]), layers.n, jnp.asarray([1.0, 1.0, 1.0]))
        for g in (*g_fields, g_q):
            assert np.all(np.isfinite(np.asarray(g))), n

    melting = _pack(
        [0.1, 0.06, 0.03], [25.0, 12.0, 5.0], [1.0, 0.5, 0.0], [tfrz, tfrz, tfrz - 0.5],
        [300.0, 200.0, 80.0],
    )  # fmt: skip

    def function(q):
        layers = _fields_scaled(melting, q)
        col, (t_new, _) = _heat(layers, 60.0, 10.0, q[5])
        heated = layers._replace(
            temperature=jnp.where(SLOT < layers.n, t_new[: snow.NLEVSNO][::-1], 0.0)
        )
        _, cv = snow.snow_thermal_properties(heated, q[5])
        out = snow.snow_phase_change(heated, 1800.0 / cv, q[5], 0.0, 0.1, 1800.0)
        return jnp.concatenate(
            [
                _outputs(out.layers),
                jnp.where(jnp.arange(t_new.shape[0]) >= col.first, t_new, 0.0),
                jnp.stack([out.xmf, out.qflx_snomelt]),
            ]
        )

    _matches_finite_differences(function, jnp.asarray([1.0, 1.0, 1.0, 1.0, 1.0, 1.0]), "heat")


def test_dividing_twelve_layers_has_finite_derivatives():
    """The bottom slot's limits are unbounded (CLM's ``huge``): a full pack's division must
    not turn them into infinities in its discarded branch."""
    limits = snow.thickness_limits()
    dz = jnp.full(12, 0.5)
    layers = _pack(dz, dz * 300.0, jnp.zeros(12), jnp.full(12, 260.0), jnp.full(12, 60.0))

    def total(ice, liq, t):
        out = snow.divide_snow_layers(
            layers._replace(ice=ice, liquid=liq, temperature=t),
            1.0, limits.dzmax_l, limits.dzmax_u, 54.5,
        )  # fmt: skip
        return jnp.sum(out.temperature) + jnp.sum(out.ice)

    grads = jax.grad(total, argnums=(0, 1, 2))(layers.ice, layers.liquid, layers.temperature)
    for g in grads:
        assert np.all(np.isfinite(np.asarray(g)))


def test_buried_plant_area_keeps_small_areas():
    """CLM sets leaf and stem area under 0.05 to 0; this model keeps them (and their
    derivative), with or without snow."""
    args = dict(snow_depth=0.0, frac_sno=0.0, htop=20.0, hbot=0.0, short=False)
    elai, esai = snow.buried_plant_area(0.03, 0.04, **args)
    np.testing.assert_allclose([float(elai), float(esai)], [0.03, 0.04], rtol=1e-15)
    d = jax.grad(lambda x: snow.buried_plant_area(x, 0.04, **args)[0])(0.03)
    assert float(d) == 1.0
    # under snow: the fraction of the canopy's height above it, on the covered part
    elai, _ = snow.buried_plant_area(0.03, 0.04, 2.0, 1.0, 20.0, 0.0, False)
    np.testing.assert_allclose(float(elai), 0.03 * 0.9, rtol=1e-12)
