"""The snow layers: new snow, the first layer, capping, combining, dividing and zeroing.
Properties that need no reference (water, heat and thickness kept), derivatives that are
finite for packs of every size, and derivatives against finite differences (the comparison
with CLM's Fortran is in ``tests/fortran_validation/test_golden_snow_layers.py``).
"""

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from clm_ml.processes import snow  # noqa: E402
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
