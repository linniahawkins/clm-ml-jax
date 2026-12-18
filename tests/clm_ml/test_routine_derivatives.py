"""Derivatives of the small routines of the soil, snow and bare-ground physics that no other
test differentiates: forward and reverse mode agree and equal central finite differences
(``_matches_finite_differences``) in each regime of the routine (both sides of each switch
and clamp), and are finite at the switches themselves.
"""

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from clm_ml.processes import (  # noqa: E402
    bare_ground,
    snow,
    snow_albedo,
    snow_cover,
    soil,
    surface_runoff,
)
from clm_ml.processes.constants import tfrz  # noqa: E402

from .test_processes_frozen_soil import _matches_finite_differences  # noqa: E402

DTIME = 1800.0


def _finite_gradient(function, x):
    """Forward and reverse derivatives of ``function`` at ``x`` are finite."""
    x = jnp.asarray(x, dtype=jnp.float64)
    for jac in (jax.jacfwd(function)(x), jax.jacrev(function)(x)):
        assert np.all(np.isfinite(np.asarray(jac))), x


# ---------------------------------------------------------------------------
# Snow: vapour fluxes, roughness, emissivity, covered fraction
# ---------------------------------------------------------------------------


def _vapor(q):
    """q: the snow's vapour flux (mm s-1), the top layer's liquid and ice (mm), the ground
    temperature (K), the covered fraction."""
    out = snow.snow_vapor_fluxes(q[0], q[1], q[2], q[3], q[4], DTIME)
    return jnp.stack(list(out))


def test_snow_vapor_flux_derivatives():
    """Evaporation within the top layer's water, evaporation limited by it, dew on warm
    ground, frost on cold ground, a partly covered ground."""
    regimes = {
        "evaporation": [1.0e-5, 2.0, 10.0, 268.0, 1.0],
        "limited": [1.0e-2, 2.0, 10.0, 268.0, 1.0],
        "dew": [-1.0e-5, 2.0, 10.0, 275.0, 1.0],
        "frost": [-1.0e-5, 2.0, 10.0, 265.0, 1.0],
        "partly covered": [1.0e-5, 2.0, 10.0, 268.0, 0.4],
    }
    for name, q in regimes.items():
        _matches_finite_differences(_vapor, jnp.asarray(q), f"snow vapour: {name}")
    _finite_gradient(_vapor, [0.0, 0.0, 0.0, tfrz, 0.0])  # no flux, no water, no cover


def test_snow_roughness_derivatives():
    """Fresh snow (no melt yet) and snow after some melt: the roughness against the melt and
    the four parameters of Meier et al. (2022)."""

    def z0(q):
        return snow.snow_roughness(q[0], q[1], q[2], q[3], q[4])[None]

    params = [1.4, -0.31, 0.23, 0.08]
    for melt in (0.0, 1.0e-4, 1.0e-3, 0.05):
        _matches_finite_differences(z0, jnp.asarray([melt] + params), f"snow roughness {melt}")
    _finite_gradient(z0, [1.0e-5] + params)  # the switch to melted snow


def test_snow_cover_small_routines():
    """The emissivity is linear in the covered fraction; the melt curve's shape follows the
    elevation's spread above 10 m (none below); the effective fraction is a step (zero
    derivative, finite)."""

    def emissivity(q):
        return snow.ground_emissivity(q[0])[None]

    _matches_finite_differences(emissivity, jnp.asarray([0.3]), "emissivity")

    def shape(q):
        return snow_cover.melt_shape(q[0], q[1])[None]

    for std in (25.0, 5.0):
        _matches_finite_differences(shape, jnp.asarray([200.0, std]), f"melt shape {std}")
    g = jax.grad(lambda f: snow_cover.effective_fraction(f))
    for frac in (0.0, 0.3, 1.0):
        assert float(g(frac)) == 0.0


# ---------------------------------------------------------------------------
# Snow: sunlight absorbed by the layers
# ---------------------------------------------------------------------------


def _absorbed(n, snow_depth, consistent):
    """``q -> (profile, surface sunlight)``: q scales the direct and diffuse profiles of the
    two bands (4 entries), the light reaching the ground (4 entries) and the ground's
    absorbed sunlight. ``consistent``: the absorbed sunlight is the profile's sum (CLM's
    normal case); otherwise 5 W m-2 more (its rule for a changed layering)."""
    levels = np.arange(snow.NLEVSNO + 1)
    shape = np.where((levels < n) | (levels == snow.NLEVSNO), 1.0 + 0.3 * levels, 0.0)
    shape = jnp.asarray(shape / shape.sum())

    def outputs(q):
        flx_absd = jnp.stack([0.6 * q[0] * shape, 0.4 * q[1] * shape])
        flx_absi = jnp.stack([0.5 * q[2] * shape, 0.3 * q[3] * shape])
        trd = jnp.stack([300.0 * q[4], 200.0 * q[5]])
        tri = jnp.stack([80.0 * q[6], 60.0 * q[7]])
        profile = (
            flx_absd[0] * trd[0] + flx_absd[1] * trd[1] + flx_absi[0] * tri[0]
            + flx_absi[1] * tri[1]
        )  # fmt: skip
        in_use = (jnp.arange(snow.NLEVSNO + 1) < n) | (jnp.arange(snow.NLEVSNO + 1) == 12)
        total = jnp.sum(jnp.where(in_use, profile, 0.0))
        sabg = (total if consistent else total + 5.0) * q[8]
        args = (jnp.int32(n), flx_absd, flx_absi, trd, tri, sabg, snow_depth)
        layers = snow_albedo.absorbed_by_layer(*args)
        return jnp.concatenate([layers, snow_albedo.surface_sunlight(*args)[None]])

    return outputs


def test_absorbed_sunlight_derivatives():
    """Deep snow of three layers (the profile), thin snow of one and of three layers (CLM's
    fixed shares), a profile that does not add up (CLM's rule), no snow layers (all to the
    soil). The scale of the ground's absorbed sunlight is left out when the profile must add
    up to it (a switch within any finite difference)."""
    ones = jnp.ones(9)
    for n, depth, consistent in ((3, 0.4, True), (1, 0.05, True), (3, 0.05, True),
                                 (3, 0.4, False), (0, 0.0, True)):  # fmt: skip
        f = _absorbed(n, depth, consistent)
        what = f"absorbed sunlight: {n} layers, {depth} m, consistent {consistent}"
        if consistent:
            _matches_finite_differences(lambda q: f(jnp.concatenate([q, ones[8:]])), ones[:8], what)
        else:
            _matches_finite_differences(f, ones, what)


# ---------------------------------------------------------------------------
# Soil: albedo, evaporative resistance, matric potential, hydraulic properties
# ---------------------------------------------------------------------------


def test_soil_albedo_derivatives():
    """Wet soil (the saturated albedo), drier soil (brighter as it dries), dry soil (the dry
    albedo, the limit)."""

    def albedo(q):
        alb, _ = soil.soil_albedo(q[0], q[1:3], q[3:5])
        return alb

    for vwc in (0.35, 0.15, 0.0):
        x = jnp.asarray([vwc, 0.12, 0.24, 0.24, 0.48])
        _matches_finite_differences(albedo, x, f"soil albedo {vwc}")


SOIL_TOP = dict(dz=0.02, watsat=0.45, sucsat=100.0, bsw=5.0)  # a loam's top level


def test_soil_evaporative_resistance_derivatives():
    """A wet, a moist and a dry top level, and one with ice, against the water, ice,
    temperature, thickness and the soil's three properties."""

    def resistance(q):
        dsl, rs = soil.soil_evaporative_resistance(q[0], q[1], q[2], q[3], q[4], q[5], q[6])
        return jnp.stack([dsl, rs])

    top = SOIL_TOP
    for liq, ice in ((8.5, 0.0), (4.0, 0.0), (0.4, 0.0), (2.0, 3.0)):
        x = jnp.asarray([liq, ice, 285.0, top["dz"], top["watsat"], top["sucsat"], top["bsw"]])
        _matches_finite_differences(resistance, x, f"soil resistance {liq}, {ice}")
    _finite_gradient(resistance, [0.0, 0.0, 285.0, 0.02, 0.45, 100.0, 5.0])


def test_surface_matric_potential_derivatives():
    """Moist, saturated (the limit of 1) and very dry (the limit of 0.01) top levels, with
    and without ice."""

    def smp(q):
        return soil.surface_matric_potential(q[0], q[1], q[2], q[3], q[4], q[5])[None]

    top = SOIL_TOP
    for liq, ice in ((4.0, 0.0), (2.0, 1.5), (10.0, 0.0), (0.05, 0.0)):
        x = jnp.asarray([liq, ice, top["dz"], top["watsat"], top["sucsat"], top["bsw"]])
        _matches_finite_differences(smp, x, f"matric potential {liq}, {ice}")


def test_soil_hydraulic_property_derivatives():
    """Five levels (moist, saturated, very dry, and two below the bedrock) against the
    water of each level and the scales of the four soil properties."""
    dz = jnp.asarray([0.02, 0.04, 0.06, 0.1, 0.2])
    liq = jnp.asarray([4.0, 18.0, 0.02, 20.0, 40.0])
    base = dict(watsat=0.45, hksat=0.005, sucsat=100.0, bsw=5.0)

    def properties(q):
        hk, smp = soil.soil_hydraulic_properties(
            liq * q[:5], dz, base["watsat"] * q[5] * jnp.ones(5), base["hksat"] * q[6] * jnp.ones(5),
            base["sucsat"] * q[7] * jnp.ones(5), base["bsw"] * q[8] * jnp.ones(5), 3,
            jnp.full(5, 1e-3), jnp.full(5, -1e3),
        )  # fmt: skip
        return jnp.concatenate([hk, smp])

    _matches_finite_differences(properties, jnp.ones(9), "hydraulic properties")


# ---------------------------------------------------------------------------
# Bare ground: humidity of the surface
# ---------------------------------------------------------------------------


def test_ground_humidity_derivatives():
    """Moist soil under drier air, dry soil whose humidity the air's lies between (set to
    the air's, no derivative with respect to the temperature), and snow."""

    def humidity(on_snow):
        def f(q):
            qg, dqgdt = bare_ground.ground_humidity(q[0], q[1], q[2], on_snow, q[3], q[4])
            return jnp.stack([qg, dqgdt])

        return f

    for smp, q_air in ((-1.0e3, 2.0e-3), (-1.0e6, 3.0e-3)):
        x = jnp.asarray([290.0, smp, 270.0, q_air, 1.0e5])
        _matches_finite_differences(humidity(False), x, f"ground humidity {smp}, {q_air}")
    _matches_finite_differences(
        humidity(True), jnp.asarray([272.0, -1.0e3, 268.0, 2.0e-3, 1.0e5]), "ground humidity snow"
    )


# ---------------------------------------------------------------------------
# Ponded water and infiltration
# ---------------------------------------------------------------------------


def test_infiltration_capacity_derivatives():
    """The smallest conductivity of the top three levels, reduced by their ice, against the
    ice, the conductivities and the ice impedance parameter."""

    def capacity(q):
        return surface_runoff.infiltration_capacity(q[0:3], q[3:6], q[6])[None]

    x = jnp.asarray([0.0, 0.2, 0.05, 0.01, 0.006, 0.004, 6.0])
    _matches_finite_differences(capacity, x, "infiltration capacity")


def test_pond_runoff_derivatives():
    """Ponded water above its threshold with its fraction connected, not connected, and
    below the threshold; at the connection threshold the derivative is finite (it grows
    without bound as the fraction approaches ``pc``, since ``mu`` < 1)."""

    def runoff(q):
        return surface_runoff.pond_runoff(q[0], q[1], q[2], q[3], DTIME, q[4], q[5])[None]

    for h2osfc, frac in ((30.0, 0.6), (30.0, 0.3), (5.0, 0.6)):
        x = jnp.asarray([h2osfc, 10.0, frac, 5.0, 0.4, 0.13889])
        _matches_finite_differences(runoff, x, f"pond runoff {h2osfc}, {frac}")
    _finite_gradient(runoff, [30.0, 10.0, 0.4, 5.0, 0.4, 0.13889])
    near = jax.grad(lambda f: runoff(jnp.asarray([30.0, 10.0, f, 5.0, 0.4, 0.13889]))[0])
    assert np.isfinite(float(near(0.4 + 1e-9))) and float(near(0.4 + 1e-9)) > 0.0


def test_pond_drainage_derivatives():
    """A negative pond refilled from the soil, drainage limited by the infiltration
    capacity, drainage limited by the pond."""

    def drainage(q):
        return surface_runoff.pond_drainage(q[0], q[1], q[2], DTIME)[None]

    for h2osfc, qinmax in ((-0.5, 0.01), (30.0, 0.001), (0.5, 0.01)):
        _matches_finite_differences(drainage, jnp.asarray([h2osfc, 0.5, qinmax]), f"pond {h2osfc}")
