"""clm_ml.processes.flux_profile and clm_ml.processes.water_vapor.

The physics is checked with Fortran's own checks of the implicit solution (``ErrorCheck01``:
the leaf and soil fluxes equal those of the implicit solution; ``ErrorCheck02``: energy and
water vapor are conserved in every layer, the canopy and at the ground), and padding slots
must not change the solution.
"""

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from clm_ml.processes import flux_profile as fp  # noqa: E402
from clm_ml.processes import water_vapor as wv  # noqa: E402
from clm_ml.state import PatchLayers  # noqa: E402

# 7 slots: layer 0 without plant area, 1-3 leafy, 4-5 above the canopy, 6 padding
N_SLOTS, NCAN, NTOP, NBOT = 7, 6, 4, 2  # Fortran-style counts (1-based layer numbers)
DPAI = np.array([0.0, 0.6, 0.9, 0.5, 0.0, 0.0, 0.0])
DTIME = 300.0
# tolerances of Fortran's checks (W/m2 for fluxes, K and Pa for temperatures and pressure)
TOLERANCE = dict(leaf_temperature=1e-6, soil_temperature=1e-6, soil_vapor_pressure=1e-6)


def _layers(n_layers=NCAN):
    zw = np.concatenate([[0.0], np.cumsum(np.full(N_SLOTS, 2.0))])
    dz = np.diff(zw)
    return PatchLayers(
        n_layers=jnp.asarray(n_layers), n_within=jnp.asarray(NTOP),
        first_leafy=jnp.asarray(NBOT - 1), dz=jnp.asarray(dz),
        zs=jnp.asarray(zw[:-1] + 0.5 * dz), zw=jnp.asarray(zw),
    )  # fmt: skip


def _inputs(rng):
    n = N_SLOTS
    leaf = lambda lo, hi: jnp.asarray(rng.uniform(lo, hi, (n, 2)))  # noqa: E731
    layer = lambda lo, hi: jnp.asarray(rng.uniform(lo, hi, n))  # noqa: E731
    canopy = fp.Canopy(
        dpai=jnp.asarray(DPAI), fwet=layer(0.0, 0.3), fdry=layer(0.5, 0.7),
        fracsun=layer(0.2, 0.8), cpleaf=layer(500.0, 900.0), gac=layer(1.0, 5.0),
        tair_bef=layer(290.0, 295.0), eair_bef=layer(1200.0, 1600.0), gbh=leaf(0.5, 2.0),
        gbv=leaf(0.5, 2.0), gs=leaf(0.05, 0.4), rnleaf=leaf(50.0, 400.0),
        tleaf_bef=leaf(290.0, 298.0),
    )  # fmt: skip
    ground = fp.Ground(*(jnp.asarray(v) for v in (293.0, 0.95, 120.0, 300.0, 291.0, 0.05,
                                                  1.2, 0.8)))  # fmt: skip
    ref = fp.Reference(*(jnp.asarray(v) for v in (101325.0, 41.6, 29.2, 292.0, 293.5,
                                                  1400.0)))  # fmt: skip
    return canopy, ground, ref


def test_implicit_solution_passes_fortran_checks():
    canopy, ground, ref = _inputs(np.random.default_rng(0))
    layers = _layers()
    f = fp.implicit(canopy, ground, ref, layers, DTIME)
    errors = fp.implicit_errors(f, canopy, ground, layers)
    for name, value in errors._asdict().items():
        assert float(value) < TOLERANCE.get(name, 1e-3) * 1e-3, (name, float(value))
    assert float(jnp.max(jnp.abs(f.leaf.error))) < 1e-9
    assert abs(float(f.soil.error)) < 1e-9
    # leafless layers: no leaf fluxes, leaf temperature = air temperature
    leafless = DPAI[:NCAN] == 0
    np.testing.assert_array_equal(np.asarray(f.leaf.shleaf)[:NCAN][leafless], 0.0)
    np.testing.assert_array_equal(
        np.asarray(f.leaf.tleaf)[:NCAN][leafless, 0], np.asarray(f.tair)[:NCAN][leafless]
    )


def test_padding_does_not_change_the_solution():
    canopy, ground, ref = _inputs(np.random.default_rng(1))
    a = fp.implicit(canopy, ground, ref, _layers(), DTIME)
    # different values in the padding slot
    junk = canopy._replace(gac=canopy.gac.at[NCAN:].set(1e3), dpai=canopy.dpai.at[NCAN:].set(9.0))
    b = fp.implicit(junk, ground, ref, _layers(), DTIME)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        x, y = np.asarray(x), np.asarray(y)
        if x.ndim:
            x, y = x[:NCAN], y[:NCAN]
        np.testing.assert_array_equal(x, y)
    for x in jax.tree.leaves(b):
        assert np.all(np.isfinite(np.asarray(x)))


def test_leaf_and_soil_fluxes_close_their_energy_balance():
    canopy, ground, ref = _inputs(np.random.default_rng(2))
    lf = fp.leaf_fluxes(
        canopy.tair_bef[:, None], canopy.eair_bef[:, None], canopy.cpleaf[:, None],
        canopy.fwet[:, None], canopy.fdry[:, None], canopy.gbh, canopy.gbv, canopy.gs,
        canopy.rnleaf, canopy.tleaf_bef, canopy.dpai[:, None], ref.pref, ref.cpair, ref.tref,
        DTIME,
    )  # fmt: skip
    leafy = DPAI > 0
    lh = np.asarray(lf.lhleaf)[leafy]
    balance = np.asarray(canopy.rnleaf)[leafy] - np.asarray(lf.shleaf)[leafy] - lh
    np.testing.assert_allclose(balance, np.asarray(lf.stleaf)[leafy], atol=1e-9)
    s = fp.soil_fluxes(292.0, 1400.0, ground, ref)
    np.testing.assert_allclose(s.shsoi + s.lhsoi + s.gsoi, ground.rnsoi, atol=1e-9)
    np.testing.assert_allclose(s.lhsoi, s.etsoi * wv.lat_vap(ref.tref), rtol=1e-14)


def test_a_surface_on_the_top_snow_layer():
    """The surface at the top snow layer's temperature (CLM's surface over snow): Fortran's
    checks pass, the heat into the layer is the balance's residual, it is the limit of a
    vanishing distance to the layer's node, the derivatives are CLM's cgrnds and cgrndl, and
    ``on_layer`` False gives the solution without it, bit for bit."""
    canopy, ground, ref = _inputs(np.random.default_rng(3))
    layers = _layers()
    on = ground._replace(on_layer=jnp.asarray(True))
    f = fp.implicit(canopy, on, ref, layers, DTIME)
    errors = fp.implicit_errors(f, canopy, on, layers)
    for name, value in errors._asdict().items():
        assert float(value) < TOLERANCE.get(name, 1e-3) * 1e-3, (name, float(value))
    assert float(f.soil.tg) == float(ground.soil_t)
    np.testing.assert_allclose(
        f.soil.gsoi, ground.rnsoi - f.soil.shsoi - f.soil.lhsoi, rtol=0, atol=1e-12
    )
    # the limit: a node 1 nm below the surface
    near = fp.implicit(canopy, ground._replace(soil_dz=jnp.asarray(1e-9)), ref, layers, DTIME)
    assert abs(float(near.soil.tg - f.soil.tg)) < 1e-6
    for name in ("shsoi", "lhsoi", "gsoi"):
        np.testing.assert_allclose(getattr(near.soil, name), getattr(f.soil, name), atol=1e-4)
    np.testing.assert_allclose(near.tair, f.tair, atol=1e-6)
    # derivatives at fixed air: the fluxes are linear in the surface temperature
    dt = 0.1
    g1 = fp.soil_fluxes(f.tair[0], f.eair[0], on._replace(soil_t=on.soil_t + dt), ref)
    g0 = fp.soil_fluxes(f.tair[0], f.eair[0], on, ref)
    np.testing.assert_allclose((g1.shsoi - g0.shsoi) / dt, g0.cgrnds, rtol=1e-9)
    np.testing.assert_allclose((g1.etsoi - g0.etsoi) / dt, g0.cgrndl, rtol=1e-9)
    # off: the solution without the option
    a = fp.implicit(canopy, ground, ref, layers, DTIME)
    b = fp.implicit(canopy, ground._replace(on_layer=jnp.asarray(False)), ref, layers, DTIME)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_well_mixed_is_refused():
    with pytest.raises(NotImplementedError):
        fp.FLUX_PROFILE["well_mixed"]()
    assert fp.FLUX_PROFILE["implicit"] is fp.implicit


def test_water_vapor():
    t = jnp.array([250.0, 273.15, 300.0])
    es, desdt = wv.sat_vap(t)
    np.testing.assert_allclose(es[1], 611.213476, rtol=1e-12)  # a0 at 0 C, over water
    h = 1e-4  # derivative polynomial matches the vapor pressure polynomial
    fd = (wv.sat_vap(t + h)[0] - wv.sat_vap(t - h)[0]) / (2 * h)
    np.testing.assert_allclose(desdt[jnp.array([0, 2])], fd[jnp.array([0, 2])], rtol=1e-4)
    lam = wv.lat_vap(t)
    assert float(lam[0]) == float(lam[1]) > float(lam[2])  # sublimation at or below freezing


def test_a_soil_resistance_of_zero_leaves_the_aerodynamic_conductance():
    """``soilres = 0`` (frost or dew on snow) is the aerodynamic conductance alone: the
    limit of a vanishing resistance, with finite derivatives."""
    _, ground, ref = _inputs(np.random.default_rng(3))
    zero = fp.soil_fluxes(292.0, 1500.0, ground._replace(soilres=jnp.asarray(0.0)), ref)
    tiny = fp.soil_fluxes(292.0, 1500.0, ground._replace(soilres=jnp.asarray(1e-9)), ref)
    np.testing.assert_allclose(float(zero.lhsoi), float(tiny.lhsoi), rtol=1e-6)
    np.testing.assert_allclose(zero.shsoi + zero.lhsoi + zero.gsoi, ground.rnsoi, atol=1e-9)

    def lh(res):
        return fp.soil_fluxes(292.0, 1500.0, ground._replace(soilres=res), ref).lhsoi

    assert np.isfinite(float(jax.grad(lh)(jnp.asarray(0.0))))
