"""Snow albedo (SNICAR-AD) and grain growth: what needs no reference (energy is conserved,
fresh snow is bright and darkens as its grains grow), finite derivatives for packs of every
size, and the table derivative rule (the comparison with CLM's Fortran is in
``tests/fortran_validation/test_golden_snow_albedo.py``).
"""

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from clm_ml.io.snicar import default_snicar_tables  # noqa: E402
from clm_ml.processes import snow, snow_albedo  # noqa: E402
from clm_ml.processes.constants import tfrz  # noqa: E402

TABLES = snow_albedo.SnicarTables(*(jnp.asarray(x) for x in default_snicar_tables()))
SLOT = np.arange(snow.NLEVSNO)
ALBSOI = jnp.asarray([0.1, 0.2])
GROWTH = dict(
    snw_rds_min=54.526, snw_rds_refrz=1500.0, fresh_snw_rds_max=400.0, xdrdt=5.0,
    c2_liq_brun89=4.22e-13,
)  # fmt: skip


def _slots(values, n):
    return jnp.asarray(list(values) + [0.0] * (snow.NLEVSNO - n), dtype=jnp.float64)


def _albedo(ice, liq, rds, coszen=0.6, direct=True, derivative="interpolated"):
    n = len(ice)
    total = float(np.sum(ice) + np.sum(liq)) if n else 5.0
    return snow_albedo.snicar(
        coszen, direct, _slots(ice, n), _slots(liq, n), jnp.int32(n), total,
        _slots(rds, n), ALBSOI, TABLES, 54.526, derivative=derivative,
    )  # fmt: skip


def test_snicar_conserves_energy_and_fresh_snow_is_bright():
    """Albedo plus the absorbed shares (layers and ground) is 1 in each band, direct and
    diffuse, high and low sun; fresh fine snow is bright (visible above 0.95) and coarse
    grains are darker."""
    rng = np.random.default_rng(1)
    for n in (0, 1, 3, 12):
        ice = list(rng.uniform(2.0, 40.0, n))
        rds = list(rng.uniform(60.0, 1200.0, n))
        for coszen in (0.15, 0.7):
            for direct in (True, False):
                out = _albedo(ice, [0.0] * n, rds, coszen, direct)
                total = np.asarray(out.albedo) + np.asarray(jnp.sum(out.flx_abs, axis=1))
                np.testing.assert_allclose(total, 1.0, atol=1e-6)
    fresh = _albedo([30.0], [0.0], [60.0])
    old = _albedo([30.0], [0.0], [1000.0])
    assert float(fresh.albedo[0]) > 0.95 and float(old.albedo[1]) < float(fresh.albedo[1])


def test_albedo_derivative_with_respect_to_grain_radius():
    """With the interpolated rule the albedo falls with grain size, as the table's slope
    over neighbouring radii (a secant over 20 um); with the exact rule the derivative is 0."""

    def nir(r, rule):
        return _albedo([30.0, 20.0], [0.0, 0.0], [r, r], derivative=rule).albedo[1]

    g = float(jax.grad(nir)(300.0, "interpolated"))
    secant = (float(nir(310.0, "interpolated")) - float(nir(290.0, "interpolated"))) / 20.0
    assert g < 0.0
    np.testing.assert_allclose(g, secant, rtol=0.05)
    assert float(jax.grad(nir)(300.0, "exact")) == 0.0


def test_albedo_derivatives_are_finite_and_match_finite_differences():
    """Finite for packs of 0, 1, 2 and 12 layers (direct and diffuse, low sun), and equal to
    finite differences with respect to the snow's water and the sun between events."""
    rng = np.random.default_rng(2)

    def scalar(q, n, rds):
        ice = _slots(list(10.0 * q[0] * np.ones(n)), n)
        out = snow_albedo.ground_albedo(
            q[1], ice, ice * 0.01, jnp.int32(n), 5.0 * q[0] * q[0], _slots(rds, n), q[2],
            ALBSOI, ALBSOI, TABLES, 54.526,
        )  # fmt: skip
        return jnp.sum(out.albgrd + out.albgri) + jnp.sum(out.flx_absd + out.flx_absi)

    for n in (0, 1, 2, 12):
        rds = list(rng.uniform(60.0, 900.0, n))
        for coszen in (0.1, 0.8):
            g = jax.grad(scalar)(jnp.asarray([1.0, coszen, 0.8]), n, rds)
            assert np.all(np.isfinite(np.asarray(g))), (n, coszen)
    # no snow at all (the albedo is the soil's)
    g = jax.grad(scalar)(jnp.asarray([0.0, 0.5, 0.0]), 0, [])
    assert np.all(np.isfinite(np.asarray(g)))

    def albedos(q):
        out = snow_albedo.ground_albedo(
            q[1], _slots([12.0 * q[0], 8.0], 2), _slots([0.0, 0.5], 2), jnp.int32(2),
            20.5, _slots([200.0, 500.0], 2), q[2], ALBSOI, ALBSOI, TABLES, 54.526,
        )  # fmt: skip
        return jnp.concatenate([out.albgrd, out.albgri, out.flx_absd[:, :2].ravel()])

    from tests.clm_ml.test_processes_frozen_soil import _matches_finite_differences

    _matches_finite_differences(albedos, jnp.asarray([1.0, 0.6, 0.7]), "snow albedo")


def test_grain_growth_derivatives():
    """Grains grow (dry and wet), new snow brings fresh grains; the derivatives with respect
    to the layers' temperature (through the table, interpolated rule) are finite and not
    all zero, and zero with the exact rule."""
    layers = snow.SnowLayers(
        jnp.int32(3), _slots([0.05, 0.08, 0.03], 3), _slots([12.0, 20.0, 5.0], 3),
        _slots([0.0, 1.0, 0.0], 3), _slots([265.0, tfrz, 258.0], 3),
        _slots([150.0, 300.0, 80.0], 3),
    )  # fmt: skip

    def grow(t_offset, rule):
        lay = layers._replace(temperature=layers.temperature + t_offset * (SLOT < 3))
        return snow_albedo.snow_grain_growth(
            lay, 271.0, 0.02, 1.0, 1e-4, jnp.zeros(snow.NLEVSNO), 268.0, 0.0, 1800.0, TABLES,
            derivative=rule, **GROWTH,
        )  # fmt: skip

    rds = np.asarray(grow(0.0, "interpolated"))
    assert np.all(rds[:3] > np.asarray(layers.grain_radius)[:3] - 1.0)
    jac = np.asarray(jax.jacfwd(lambda x: grow(x, "interpolated"))(0.0))
    assert np.all(np.isfinite(jac)) and np.any(jac[:3] != 0.0)
    assert np.all(np.asarray(jax.jacfwd(lambda x: grow(x, "exact"))(0.0)) == 0.0)
    empty = layers._replace(n=jnp.int32(0))
    g = jax.grad(
        lambda q: jnp.sum(
            snow_albedo.snow_grain_growth(
                empty._replace(temperature=empty.temperature * q), 271.0, 0.02, 1.0, 1e-4,
                jnp.zeros(snow.NLEVSNO), 268.0, 2.0, 1800.0, TABLES, **GROWTH,
            )
        )
    )(1.0)  # fmt: skip
    assert np.isfinite(float(g))


def test_grain_growth_derivatives_match_finite_differences():
    """With the exact table rule (the dry growth's table read at fixed entries), the new
    radii's derivatives with respect to the layers' liquid water, ice, thickness and
    temperature, the snowfall, the refreezing and the five growth parameters equal central
    finite differences: a dry cold pack, a wet pack with refreezing, fresh snow on top."""
    from .test_processes_frozen_soil import _matches_finite_differences

    names = tuple(GROWTH)
    packs = {
        "dry": ([0.05, 0.08, 0.03], [12.0, 20.0, 5.0], [0.0, 0.0, 0.0], [265.0, 262.0, 258.0],
                0.0, 0.0),
        "wet, refreezing": ([0.05, 0.08, 0.03], [12.0, 20.0, 5.0], [0.5, 1.0, 0.2],
                            [tfrz, tfrz, tfrz], 0.0, 1e-4),
        "fresh snow": ([0.05, 0.08, 0.03], [12.0, 20.0, 5.0], [0.0, 1.0, 0.0],
                       [265.0, tfrz, 258.0], 1e-3, 0.0),
    }  # fmt: skip
    for what, (dz, ice, liq, t, snowfall, refreeze) in packs.items():

        def radii(q, dz=dz, ice=ice, liq=liq, t=t, snowfall=snowfall, refreeze=refreeze):
            lay = snow.SnowLayers(
                jnp.int32(3), _slots(dz, 3) * q[2], _slots(ice, 3) * q[1],
                _slots(liq, 3) * q[0], _slots(t, 3) - 1.0 + q[3],
                _slots([150.0, 300.0, 80.0], 3),
            )  # fmt: skip
            frz = jnp.where(SLOT < 3, refreeze * q[5], 0.0)
            growth = {n: GROWTH[n] * q[6 + k] for k, n in enumerate(names)}
            out = snow_albedo.snow_grain_growth(
                lay, 271.0, 0.02, 1.0, snowfall * q[4], frz, 268.0, 0.0, 1800.0, TABLES,
                derivative="exact", **growth,
            )  # fmt: skip
            return out[:3]

        x = jnp.ones(6 + len(names))
        _matches_finite_differences(radii, x, f"grain growth: {what}")


def test_snow_without_layers_follows_the_grain_radius_rule():
    """Snow too thin for a layer takes ``snw_rds_min`` (rounded, as CLM) for its radius: with
    the interpolated rule its albedo responds to that parameter like the layers' to theirs."""

    def albedo(rds_min, derivative):
        out = snow_albedo.snicar(
            0.6, True, _slots([], 0), _slots([], 0), jnp.int32(0), 5.0, _slots([], 0),
            ALBSOI, TABLES, rds_min, derivative=derivative,
        )  # fmt: skip
        return jnp.sum(out.albedo)

    d = float(jax.grad(albedo)(54.526, "interpolated"))
    secant = (float(albedo(64.0, "exact")) - float(albedo(44.0, "exact"))) / 20.0
    assert d < 0.0 and secant < 0.0
    assert 0.5 < d / secant < 2.0
    assert float(jax.grad(albedo)(54.526, "exact")) == 0.0
