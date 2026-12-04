"""Excess ice: a thawing column with ice lenses conserves water and energy, its ground
subsides by the ice melted, derivatives match finite differences; CLM's cold start and the
initial dataset's interpolation (the comparison with CLM's Fortran is in
``tests/fortran_validation/test_golden_frozen_soil.py``)."""

import jax
import netCDF4 as nc
import numpy as np

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from clm_ml.io.excess_ice import cold_start_excess_ice, excess_ice_concentration  # noqa: E402
from clm_ml.processes import soil  # noqa: E402
from clm_ml.processes.constants import denice, tfrz  # noqa: E402
from clm_ml.setup.soil import soil_layers  # noqa: E402

from .test_processes_frozen_soil import (  # noqa: E402
    CSOL,
    DZ,
    LOAM,
    NLEVSOI,
    PORES,
    _fact,
    _levels,
    _matches_finite_differences,
)

_z, _dz, _zi = soil_layers()
N = 25


def _thicken(excess):
    """The levels thickened by excess ice, as the model step (and CLM) thickens them."""
    dz = jnp.asarray(_dz) + excess / denice
    zi = jnp.asarray(_zi[1:]) + jnp.cumsum(excess) / denice
    z = 0.5 * (jnp.concatenate([jnp.zeros(1), zi[:-1]]) + zi)
    return dz, z, zi


def _column(gsoi, days, scale=(1.0, 1.0), dtime=1800.0):
    """A frozen, wet loam with excess ice from 0.4 m down, given the ground heat flux
    ``gsoi`` (W m-2) as the model gives it; ``scale``: factors of the excess ice and of the
    porosity. Returns the start and end states (temperature, liquid water, ice, excess ice)
    and per step the heat balance error (W m-2), the column's water and excess ice
    (kg m-2) and the subsidence of the step (m)."""
    watsat = LOAM["watsat"] * scale[1]
    wat = jnp.where(jnp.arange(N) < NLEVSOI, watsat, 0.0)
    level_top = jnp.asarray(_zi[:-1])
    lens = jnp.where((level_top >= 0.4) & (jnp.arange(N) < NLEVSOI - 1), 0.4, 0.0)
    excess0 = lens * jnp.asarray(_dz) * denice * scale[0]
    ice0 = wat * jnp.asarray(_dz) * denice * 0.9
    liq0 = wat * jnp.asarray(_dz) * 1000.0 * 0.05
    props = (jnp.full(N, watsat), jnp.full(N, 2.0), jnp.full(N, 0.25), jnp.full(N, CSOL))

    def step(state, _):
        t, liq, ice, excess = state
        dz, z, zi = _thicken(excess)
        thermal = soil.soil_thermal_properties(
            t, liq, ice, 0.0, 0.0, dz, z, zi, *props, NLEVSOI, excess_ice=excess
        )
        t_solved, _ = soil.soil_temperature(t, thermal.tk, thermal.cv, z, gsoi, dtime)
        out = soil.phase_change(
            t_solved[:NLEVSOI], liq[:NLEVSOI], ice[:NLEVSOI], 0.0, 0.0,
            dtime / thermal.cv[:NLEVSOI], 0.0, 0.0, _levels(watsat), _levels(LOAM["sucsat"]),
            _levels(LOAM["bsw"]), dz[:NLEVSOI], dtime, excess_ice=excess[:NLEVSOI],
        )  # fmt: skip
        pad = jnp.zeros(N - NLEVSOI)
        new = (
            jnp.concatenate([out.t_soisno, t_solved[NLEVSOI:]]),
            jnp.concatenate([out.h2osoi_liq, pad]),
            jnp.concatenate([out.h2osoi_ice, pad]),
            jnp.concatenate([out.excess_ice, pad]),
        )
        energy = gsoi - (jnp.sum(thermal.cv * (new[0] - t)) / dtime + out.xmf)
        water = jnp.sum(new[1] + new[2] + new[3])
        return new, (energy, water, jnp.sum(new[3]), jnp.sum(out.exice_subs))

    start = (jnp.full(N, tfrz - 2.0), liq0, ice0, excess0)
    end, out = jax.lax.scan(step, start, None, length=int(days * 86400 / dtime))
    return start, end, out


def test_a_thawing_column_with_excess_ice_conserves_water_and_energy():
    """A summer thaw (60 W m-2 into the ground for 60 days) reaches the ice lenses: the
    excess ice only melts, the water of the column (liquid, ice and excess ice) and the
    energy are conserved every step, and the ground subsides by the thickness of the ice
    melted."""
    start, _, (energy, water, excess, subsidence) = jax.jit(lambda: _column(60.0, 60))()
    excess0 = float(jnp.sum(start[3]))
    assert float(jnp.max(jnp.abs(energy))) < 1e-6
    np.testing.assert_allclose(np.asarray(water), float(sum(jnp.sum(x) for x in start[1:])),
                               rtol=1e-13)  # fmt: skip
    excess = np.asarray(excess)
    assert excess[-1] < excess0 - 100.0 and np.all(np.diff(excess) <= 1e-12)  # kg m-2
    melted = excess0 - excess[-1]
    np.testing.assert_allclose(float(jnp.sum(subsidence)), melted / denice, rtol=1e-10)


def test_a_cold_column_keeps_its_excess_ice():
    start, _, (energy, _, excess, subsidence) = jax.jit(lambda: _column(-40.0, 10))()
    assert float(jnp.max(jnp.abs(energy))) < 1e-6
    np.testing.assert_array_equal(np.asarray(excess), float(jnp.sum(start[3])))
    assert float(jnp.max(subsidence)) == 0.0


def test_derivatives_through_a_thaw_match_finite_differences():
    """Twenty days of a thaw that melts excess ice (150 W m-2): derivatives of the end state
    (temperature, liquid water and excess ice of each level) with respect to the excess ice
    at the start, the porosity and the heat flux, against finite differences."""

    def outputs(q):
        _, end, _ = _column(150.0 * q[2], 20, scale=(q[0], q[1]))
        return jnp.concatenate([end[0][:NLEVSOI], end[1][:NLEVSOI], end[3][:NLEVSOI]])

    start, end, _ = _column(150.0, 20)
    melted = float(jnp.sum(start[3]) - jnp.sum(end[3]))
    assert melted > 10.0  # the window melts excess ice
    _matches_finite_differences(outputs, jnp.ones(3), "a thaw with excess ice", share=0.8)


def test_phase_change_with_excess_ice_derivatives_match_finite_differences():
    """Excess ice melting in part, the level's own ice and its excess ice in one step,
    freezing beside excess ice, and levels left alone."""
    liq, ice = 0.5 * PORES * 1000.0, 0.3 * PORES * denice
    lens = jnp.where(jnp.arange(NLEVSOI) >= 6, 0.5 * DZ * denice, 0.0)

    def outputs(q, t, liq, ice, excess):
        excess = excess * q[3]
        out = soil.phase_change(
            t + q[0] - 1.0, liq * q[1], ice * q[2], 0.0, 0.0,
            _fact(liq, ice, 1800.0) * q[4], 0.0, 0.0, _levels(LOAM["watsat"]),
            _levels(LOAM["sucsat"]), _levels(LOAM["bsw"]) * q[5], DZ + excess / denice,
            1800.0, excess_ice=excess,
        )  # fmt: skip
        return jnp.concatenate(
            [out.t_soisno, out.h2osoi_liq, out.h2osoi_ice, out.excess_ice, out.xmf[None]]
        )

    cases = {
        "excess ice melting in part": (_levels(tfrz + 0.05), liq, 0.0 * ice, lens),
        "own and excess ice in one step": (_levels(tfrz + 3.0), liq, 0.01 * ice, lens),
        "freezing beside excess ice": (_levels(tfrz - 0.5), liq, 0.0 * ice, lens),
        "cold, left alone": (_levels(tfrz - 20.0), 0.01 * liq, ice, lens),
    }
    for name, case in cases.items():
        _matches_finite_differences(
            lambda q: outputs(q, *(jnp.asarray(c, dtype=jnp.float64) for c in case)),
            jnp.ones(6), name, share=0.8,
        )  # fmt: skip


def test_cold_start_puts_excess_ice_in_frozen_levels_below_half_a_metre():
    _, dz, zi = (np.asarray(x) for x in soil_layers())
    t = np.full((3, N), tfrz - 1.0)
    t[1, 8] = tfrz + 1.0  # a thawed level keeps none
    excess = cold_start_excess_ice(
        np.array([0.3, 0.3, 0.0]), t, dz, zi[1:], np.array([20, 20, 20]), NLEVSOI
    )
    nexice = int(np.flatnonzero(zi[1:] >= 0.5)[0])  # 0-based level holding 0.5 m
    assert np.all(excess[:, :nexice] == 0.0) and np.all(excess[:, NLEVSOI - 1] == 0.0)
    np.testing.assert_allclose(excess[0, nexice:19], 0.3 * dz[nexice:19] * denice)
    assert excess[1, 8] == 0.0 and np.all(excess[2] == 0.0)
    # shallow bedrock above 0.5 m: none
    assert np.all(cold_start_excess_ice(np.array([0.3]), t[:1], dz, zi[1:], np.array([3]),
                                        NLEVSOI) == 0.0)  # fmt: skip


def test_initial_dataset_is_interpolated_bilinearly_and_periodically(tmp_path):
    lat = np.array([-0.5, 0.5])
    lon = np.array([0.5, 1.5, 359.5])
    with nc.Dataset(tmp_path / "exice.nc", "w") as ds:
        ds.createDimension("time", 1)
        ds.createDimension("lat", 2)
        ds.createDimension("lon", 3)
        ds.createVariable("lat", "f8", ("lat",))[:] = lat
        ds.createVariable("lon", "f8", ("lon",))[:] = lon
        ds.createVariable("EXICE", "f8", ("time", "lat", "lon"))[:] = [
            [[0.0, 0.2, 0.4], [0.2, 0.4, 0.6]]
        ]
    got = excess_ice_concentration(tmp_path / "exice.nc", [0.0, 0.5, 0.0], [1.0, 0.5, 0.0])
    np.testing.assert_allclose(got, [0.2, 0.2, 0.3])
    # the same field stored from north to south (as CLM's dataset)
    with nc.Dataset(tmp_path / "exice.nc", "a") as ds:
        ds["lat"][:] = lat[::-1]
        ds["EXICE"][:] = [[[0.2, 0.4, 0.6], [0.0, 0.2, 0.4]]]
    got = excess_ice_concentration(tmp_path / "exice.nc", [0.0, 0.5, 0.0], [1.0, 0.5, 0.0])
    np.testing.assert_allclose(got, [0.2, 0.2, 0.3])
