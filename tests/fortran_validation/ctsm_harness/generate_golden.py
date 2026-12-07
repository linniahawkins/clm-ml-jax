"""Make the golden data of CLM's soil water routines: write the cases, run CLM's Fortran on
them in the test harness (``build.py``), and write ``golden_IO/*.json``.

    python tests/fortran_validation/ctsm_harness/generate_golden.py [routine ...]
        [--work-dir DIR] [--ctsm DIR]

Without routine names, every routine of ``ROUTINES`` is regenerated. The cases are idealized
sweeps: random draws with a fixed seed over the ranges a routine can meet, plus hand-picked
edge values. Regenerating gives the same cases and, from the same CTSM tag and compiler, the
same values.
"""

from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np
from build import CTSM_TAG, DEFAULT_CTSM, DEFAULT_WORK, build

GOLDEN_DIR = Path(__file__).resolve().parent.parent / "golden_IO"
SEED = 20261124
N_RANDOM = 300


def _log_uniform(rng, low: float, high: float, n: int) -> np.ndarray:
    return np.exp(rng.uniform(np.log(low), np.log(high), n))


def _saturation(rng, n: int) -> np.ndarray:
    """Relative saturation over CLM's bounds [0.01, 1]: half of the draws uniform, half
    uniform in the logarithm (the dry end, where the curve is steep)."""
    s = np.where(rng.random(n) < 0.5, rng.uniform(0.01, 1.0, n), _log_uniform(rng, 0.01, 1.0, n))
    return np.clip(s, 0.01, 1.0)


def soil_hk_cases() -> list[dict]:
    """Hydraulic conductivity: saturation from the dry bound to saturated; ice impedance 1
    (unfrozen) or ``10**(-e_ice*icefrac)`` with ``e_ice = 6``; saturated conductivity from
    clay to sand (mm/s); Clapp-Hornberger ``b`` from organic soil to heavy clay."""
    rng = np.random.default_rng(SEED)
    n = N_RANDOM
    s = _saturation(rng, n)
    imped = np.where(rng.random(n) < 0.5, 1.0, 10.0 ** (-6.0 * rng.uniform(0.0, 1.0, n)))
    hksat = _log_uniform(rng, 1.0e-5, 1.0e-1, n)
    bsw = rng.uniform(2.5, 25.0, n)
    cases = [
        {"s": float(a), "imped": float(b), "hksat": float(c), "bsw": float(d)}
        for a, b, c, d in zip(s, imped, hksat, bsw)
    ]
    for s_edge in (0.01, 1.0):
        for bsw_edge in (2.5, 6.9, 25.0):
            for imped_edge in (1.0, 1.0e-6):
                cases.append({"s": s_edge, "imped": imped_edge, "hksat": 0.0035, "bsw": bsw_edge})
    return cases


def soil_suction_cases() -> list[dict]:
    """Matric potential: saturation from the dry bound to saturated; saturated suction (mm)
    and Clapp-Hornberger ``b`` over CLM's soils."""
    rng = np.random.default_rng(SEED + 1)
    n = N_RANDOM
    s = _saturation(rng, n)
    sucsat = _log_uniform(rng, 10.0, 1000.0, n)
    bsw = rng.uniform(2.5, 25.0, n)
    cases = [
        {"s": float(a), "sucsat": float(b), "bsw": float(c)} for a, b, c in zip(s, sucsat, bsw)
    ]
    for s_edge in (0.01, 1.0):
        for bsw_edge in (2.5, 6.9, 25.0):
            for sucsat_edge in (10.0, 230.0, 1000.0):
                cases.append({"s": s_edge, "sucsat": sucsat_edge, "bsw": bsw_edge})
    return cases


NLEVSOI = 20
STEPS = (1800, 3600)  # model steps of the sweeps (s)


def _soil_levels() -> tuple[np.ndarray, np.ndarray]:
    """Thickness and node depth (m) of CLM's 20 soil levels (as HarnessColumnMod)."""
    dz = np.zeros(NLEVSOI)
    for j in range(1, 5):
        dz[j - 1] = j * 0.02
    for j in range(5, 14):
        dz[j - 1] = dz[3] + (j - 4) * 0.04
    for j in range(14, NLEVSOI + 1):
        dz[j - 1] = dz[12] + (j - 13) * 0.10
    zi = np.concatenate([[0.0], np.cumsum(dz)])
    return dz, 0.5 * (zi[:-1] + zi[1:])


DZ, Z = _soil_levels()


def _soil_properties(sand, clay, organic) -> dict[str, np.ndarray]:
    """Porosity, saturated conductivity (mm/s), Clapp-Hornberger ``b`` and saturated suction
    (mm) of each level from sand and clay (%) by CLM's texture formulas, mixed linearly (the
    conductivity in its logarithm) with those of organic soil by the organic fraction. The
    purpose is combinations that span CLM's soils, not CLM's exact mixing."""
    watsat = 0.489 - 0.00126 * sand
    bsw = 2.91 + 0.159 * clay
    sucsat = 10.0 * 10.0 ** (1.88 - 0.0131 * sand)
    hksat = 0.0070556 * 10.0 ** (-0.884 + 0.0153 * sand)
    return {
        "watsat": (1.0 - organic) * watsat + organic * 0.9,
        "hksat": np.exp((1.0 - organic) * np.log(hksat) + organic * np.log(0.1)),
        "bsw": (1.0 - organic) * bsw + organic * 4.0,
        "sucsat": (1.0 - organic) * sucsat + organic * 10.2,
    }


def _texture(rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sand, clay (%) and organic fraction of each level: one soil, two horizons, or a
    different soil at every level."""

    def draw(n):
        sand = rng.uniform(2.0, 95.0, n)
        clay = rng.uniform(1.0, 60.0, n) * (100.0 - sand) / 100.0
        organic = np.where(rng.random(n) < 0.25, rng.uniform(0.0, 1.0, n), 0.0)
        return sand, clay, organic

    kind = rng.integers(3)
    if kind == 0:
        return tuple(np.full(NLEVSOI, v[0]) for v in draw(1))
    if kind == 1:
        upper, lower = zip(*draw(2))
        below = np.arange(NLEVSOI) >= rng.integers(1, NLEVSOI)
        return tuple(np.where(below, lo, up) for up, lo in zip(upper, lower))
    return draw(NLEVSOI)


def _water_profile(rng) -> np.ndarray:
    """Relative saturation of each level: uniform, different at every level, wet over dry
    (a wetting front), or dry over saturated (a water table); in one profile out of six
    some levels are filled above saturation."""
    kind = rng.integers(4)
    if kind == 0:
        s = np.full(NLEVSOI, _saturation(rng, 1)[0])
    elif kind == 1:
        s = _saturation(rng, NLEVSOI)
    else:
        upper = np.arange(NLEVSOI) < rng.integers(1, NLEVSOI)
        wet, dry = rng.uniform(0.8, 1.0, NLEVSOI), _log_uniform(rng, 0.01, 0.4, NLEVSOI)
        s = np.where(upper, wet, dry) if kind == 2 else np.where(upper, dry, 1.0)
    if rng.random() < 1.0 / 6.0:
        s = np.where(rng.random(NLEVSOI) < 0.3, rng.uniform(1.0, 1.08, NLEVSOI), s)
    return s


def _root_fraction(rng) -> np.ndarray:
    """Share of the root uptake of each level: decreasing with depth, summing to one."""
    f = np.exp(-Z / rng.uniform(0.1, 2.0))
    return f / f.sum()


def _soil_water_case(dtime: int, nbedrock: int, qflx_infl: float, props, s, icefrac, sink):
    floats = {
        **props,
        "h2osoi_liq": np.asarray(s) * props["watsat"] * DZ * 1000.0,
        "icefrac": icefrac,
        "qflx_rootsoi": sink,
    }
    return {
        "dtime": dtime,
        "nbedrock": int(nbedrock),
        "qflx_infl": float(qflx_infl),
        **{k: [float(x) for x in np.broadcast_to(v, NLEVSOI)] for k, v in floats.items()},
    }


def soil_water_cases() -> list[dict]:
    """A whole call of the Richards solver, at both model steps.

    Random draws: soils from sand to clay and organic, uniform and layered; water from the
    dry bound to saturation and above, uniform, layered, wetting fronts and water tables;
    bedrock from the second level to below the column; infiltration none, light, negative
    (evaporation exceeding the input) and heavy enough to force halved sub-steps; root
    uptake none, ordinary and larger than the water of dry levels; one case in seven with
    ice in some levels. Then hand-picked edge cases."""
    rng = np.random.default_rng(SEED + 2)
    cases = []
    for dtime in STEPS:
        for _ in range(150):
            props = _soil_properties(*_texture(rng))
            nbedrock = NLEVSOI if rng.random() < 0.4 else rng.integers(2, NLEVSOI + 1)
            u = rng.random()
            if u < 0.25:
                infl = 0.0
            elif u < 0.55:
                infl = _log_uniform(rng, 1.0e-6, 1.0e-3, 1)[0]
            elif u < 0.70:
                infl = -_log_uniform(rng, 1.0e-6, 2.0e-4, 1)[0]
            else:
                infl = _log_uniform(rng, 1.0e-3, 3.0e-2, 1)[0]
            u = rng.random()
            if u < 0.3:
                sink = np.zeros(NLEVSOI)
            elif u < 0.8:
                sink = _log_uniform(rng, 1.0e-6, 3.0e-4, 1)[0] * _root_fraction(rng)
            else:
                # strong uptake from a few levels, wherever they are
                sink = np.where(rng.random(NLEVSOI) < 0.25, 1.0, 0.0)
                sink = _log_uniform(rng, 1.0e-4, 3.0e-3, 1)[0] * sink / max(sink.sum(), 1.0)
            if rng.random() < 1.0 / 7.0:
                frozen = np.arange(NLEVSOI) < rng.integers(1, NLEVSOI + 1)
                icefrac = np.where(frozen, rng.uniform(0.0, 1.0, NLEVSOI), 0.0)
            else:
                icefrac = np.zeros(NLEVSOI)
            cases.append(
                _soil_water_case(dtime, nbedrock, infl, props, _water_profile(rng), icefrac, sink)
            )

        # Edge cases
        loam = _soil_properties(40.0, 20.0, 0.0)
        sand = _soil_properties(92.0, 3.0, 0.0)
        clay = _soil_properties(10.0, 55.0, 0.0)
        none = np.zeros(NLEVSOI)
        roots = 2.0e-4 * np.exp(-Z / 0.5) / np.exp(-Z / 0.5).sum()
        top4 = np.arange(NLEVSOI) < 4
        edge = [
            # exactly saturated: at rest, with heavy rain, with roots
            (NLEVSOI, 0.0, loam, 1.0, none, none),
            (NLEVSOI, 2.0e-2, loam, 1.0, none, none),
            (NLEVSOI, 0.0, clay, 1.0, none, roots),
            # exactly at the dry bound: at rest, heavy rain, roots (water turns negative)
            (NLEVSOI, 0.0, loam, 0.01, none, none),
            (NLEVSOI, 2.0e-2, loam, 0.01, none, none),
            (NLEVSOI, 2.0e-2, sand, 0.01, none, none),
            (NLEVSOI, 2.0e-2, clay, 0.01, none, none),
            (NLEVSOI, 0.0, loam, 0.01, none, roots),
            # no water at all, and less than the solver's floor of 1e-6 kg/m2
            (NLEVSOI, 0.0, loam, 0.0, none, none),
            (NLEVSOI, 1.0e-4, loam, 0.0, none, roots),
            (NLEVSOI, 0.0, loam, 1.0e-7 / (loam["watsat"] * DZ * 1000.0), none, none),
            # the shallowest column the solver takes (two levels), dry and wet
            (2, 5.0e-3, loam, 0.3, none, roots),
            (2, 5.0e-3, loam, 0.99, none, none),
            (2, -1.0e-4, sand, 0.05, none, roots),
            # heavy rain onto wet levels over dry soil (many sub-steps)
            (NLEVSOI, 2.0e-2, loam, np.where(top4, 0.44 / 0.45, 0.06 / 0.45), none, roots),
            (12, 3.0e-2, sand, np.where(top4, 0.95, 0.03), none, none),
            (12, 3.0e-2, clay, np.where(top4, 0.95, 0.03), none, none),
            # hydrostatic equilibrium above a water table at 3 m: no flow
            (NLEVSOI, 0.0, loam, None, none, none),
            # frozen: every level full of ice, and ice in the top levels only, with rain
            (NLEVSOI, 1.0e-3, loam, 0.2, np.ones(NLEVSOI), none),
            (NLEVSOI, 5.0e-3, loam, 0.5, np.where(top4, 0.8, 0.0), roots),
            (8, 5.0e-3, clay, 0.9, np.where(top4, 0.0, 0.6), none),
        ]
        for nbedrock, infl, props, s, icefrac, sink in edge:
            if s is None:
                head = props["sucsat"] + np.maximum(3.0 - Z, 0.0) * 1000.0
                s = (head / props["sucsat"]) ** (-1.0 / props["bsw"])
            cases.append(_soil_water_case(dtime, nbedrock, infl, props, s, icefrac, sink))
    return cases


def soil_water_sequence_cases() -> list[dict]:
    """Sequences of calls of the Richards solver, the water carried from step to step, at
    both model steps (120 steps each): a rain pulse on dry soil; a long dry-down with strong
    root uptake and evaporation; steady rain filling a clay column over shallow bedrock to
    saturation and above; a water table in the column, then storms; sand over very shallow
    bedrock with storms; rain on a soil with ice in its top levels."""
    rng = np.random.default_rng(SEED + 3)
    nsteps = 120
    k = np.arange(nsteps)
    none = np.zeros(NLEVSOI)
    loam = _soil_properties(40.0, 20.0, 0.0)
    sand = _soil_properties(92.0, 3.0, 0.0)
    clay = _soil_properties(10.0, 55.0, 0.0)
    layered = _soil_properties(
        np.where(Z < 0.5, 60.0, 15.0), np.where(Z < 0.5, 10.0, 45.0), np.where(Z < 0.1, 0.6, 0.0)
    )
    cases = []
    for dtime in STEPS:
        day = 0.5 * (1.0 - np.cos(2.0 * np.pi * k * dtime / 86400.0))  # 0 at night, 1 at noon
        storms = np.where(rng.random(nsteps) < 0.12, _log_uniform(rng, 5.0e-4, 2.0e-2, nsteps), 0.0)
        scenarios = [
            # (bedrock level, soil, saturation, ice fraction, infiltration, uptake, roots)
            (NLEVSOI, loam, 0.15, none, np.where((k >= 10) & (k < 20), 5.0e-3, 0.0),
             2.0e-5 * day, 0.5),
            (NLEVSOI, layered, 0.7, none, -3.0e-5 * day, 2.5e-4 * day, 0.3),
            (10, clay, 0.5, none, np.full(nsteps, 2.0e-3), 1.0e-5 * day, 0.5),
            (NLEVSOI, loam, np.where(Z > 1.5, 1.0, 0.2), none,
             np.where(k >= 40, storms, 0.0), 5.0e-5 * day, 1.0),
            (4, sand, 0.1, none, storms, 1.0e-4 * day, 0.1),
            (NLEVSOI, loam, 0.4, np.where(Z < 0.3, 0.6, 0.0), storms, np.zeros(nsteps), 0.5),
        ]  # fmt: skip
        for nbedrock, props, s, icefrac, infl, uptake, root_depth in scenarios:
            case = _soil_water_case(dtime, nbedrock, 0.0, props, s, icefrac, none)
            del case["qflx_infl"], case["qflx_rootsoi"]
            fraction = np.exp(-Z / root_depth)
            cases.append(
                {
                    **case,
                    "nsteps": nsteps,
                    "root_fraction": [float(x) for x in fraction / fraction.sum()],
                    "qflx_infl": [float(x) for x in infl],
                    "uptake": [float(x) for x in uptake],
                }
            )
    return cases


ZI = np.concatenate([[0.0], np.cumsum(DZ)])  # depth of the level interfaces (m)
SLOPEBETA, SLOPEMAX = -3.0, 0.4  # microtopography parameters (ctsm60_params.c251211.nc)
DENICE = 917.0


def _micro_sigma(slope):
    """Microtopography (m) of a slope (degrees), as CLM's initVertical."""
    return (slope + SLOPEMAX ** (1.0 / SLOPEBETA)) ** SLOPEBETA


def _levels(x) -> list[float]:
    return [float(v) for v in np.broadcast_to(x, NLEVSOI)]


def _ice(rng, watsat) -> np.ndarray:
    """Ice (kg/m2) of each level: none in three profiles out of four, otherwise ice in the
    levels above a random depth, from a trace to more than the pores hold."""
    if rng.random() < 0.75:
        return np.zeros(NLEVSOI)
    frozen = np.arange(NLEVSOI) < rng.integers(1, NLEVSOI + 1)
    return np.where(frozen, rng.uniform(0.0, 1.2, NLEVSOI), 0.0) * watsat * DZ * DENICE


def _pick(rng, *choices):
    """One of ``(probability, draw)`` choices."""
    u = rng.random()
    for probability, draw in choices:
        if u < probability:
            return float(draw())
        u -= probability
    return float(choices[-1][1]())


def surface_fluxes_cases() -> list[dict]:
    """From the water reaching the ground to surface runoff, pond and infiltration.

    Random draws at both model steps: water table from the surface to below the column;
    maximum saturated fraction from 0 to 0.9; rain from none to cloudbursts; evaporation
    from the soil and from the pond (the latter also negative: dew); a pond from none
    (and slightly negative) to deep, covering any fraction of the ground, with a runoff
    threshold from 0 to above the pond; slopes from 0.2 to 30 degrees; soils from sand to
    clay; ice in one profile out of four. Then edge values: at the thresholds of the pond's
    runoff, of its connected fraction (0.4) and of the smallest runoff kept (1e-8)."""
    rng = np.random.default_rng(SEED + 4)
    cases = []
    for i in range(300):
        props = _soil_properties(*_texture(rng))
        h2osfc = _pick(
            rng,
            (0.35, lambda: 0.0),
            (0.05, lambda: -_log_uniform(rng, 1e-6, 1e-2, 1)[0]),
            (0.60, lambda: _log_uniform(rng, 1e-6, 100.0, 1)[0]),
        )
        slope = _log_uniform(rng, 0.2, 30.0, 1)[0]
        cases.append(
            {
                "dtime": STEPS[i % 2],
                "zwt": _pick(
                    rng,
                    (0.1, lambda: 0.0),
                    (0.75, lambda: rng.uniform(0.0, ZI[-1])),
                    (0.15, lambda: rng.uniform(ZI[-1], 80.0)),
                ),
                "wtfact": _pick(rng, (0.1, lambda: 0.0), (0.9, lambda: rng.uniform(0.0, 0.9))),
                "qflx_rain_plus_snomelt": _pick(
                    rng, (0.3, lambda: 0.0), (0.7, lambda: _log_uniform(rng, 1e-6, 3e-2, 1)[0])
                ),
                "qflx_liqevap_from_top_layer": _pick(
                    rng, (0.4, lambda: 0.0), (0.6, lambda: _log_uniform(rng, 1e-7, 2e-4, 1)[0])
                ),
                "qflx_ev_h2osfc": _pick(
                    rng,
                    (0.4, lambda: 0.0),
                    (0.45, lambda: _log_uniform(rng, 1e-7, 2e-4, 1)[0]),
                    (0.15, lambda: -_log_uniform(rng, 1e-7, 5e-5, 1)[0]),
                ),
                "h2osfc": h2osfc,
                "frac_h2osfc": 0.0 if h2osfc <= 1e-8 else float(rng.uniform(0.0, 1.0)),
                "h2osfc_thresh": _pick(
                    rng,
                    (0.2, lambda: 0.0),
                    (0.4, lambda: rng.uniform(0.0, max(h2osfc, 1e-3))),
                    (0.4, lambda: _log_uniform(rng, 1e-2, 300.0, 1)[0]),
                ),
                "topo_slope": float(slope),
                "h2osoi_ice": _levels(_ice(rng, props["watsat"])),
                "watsat": _levels(props["watsat"]),
                "hksat": _levels(props["hksat"]),
            }
        )

    loam = _soil_properties(40.0, 20.0, 0.0)
    base = {
        "dtime": 1800,
        "zwt": 2.0,
        "wtfact": 0.4,
        "qflx_rain_plus_snomelt": 1.0e-3,
        "qflx_liqevap_from_top_layer": 2.0e-5,
        "qflx_ev_h2osfc": 2.0e-5,
        "h2osfc": 20.0,
        "frac_h2osfc": 0.6,
        "h2osfc_thresh": 5.0,
        "topo_slope": 2.0,
        "h2osoi_ice": _levels(0.0),
        "watsat": _levels(loam["watsat"]),
        "hksat": _levels(loam["hksat"]),
    }
    edges = [
        {},
        {"qflx_rain_plus_snomelt": 0.0, "h2osfc": 0.0, "frac_h2osfc": 0.0},
        {"zwt": 0.0, "wtfact": 0.9},  # the largest saturated fraction
        {"wtfact": 0.0},
        {"h2osfc": 5.0},  # exactly at the runoff threshold
        {"frac_h2osfc": 0.4},  # exactly at the connectivity threshold
        {"frac_h2osfc": 0.4000001},
        {"frac_h2osfc": 1.0, "h2osfc": 200.0},
        {"h2osfc": 5.0001, "frac_h2osfc": 0.41},  # a runoff below the smallest kept
        {"h2osfc": 5.01, "frac_h2osfc": 0.9, "topo_slope": 30.0},  # runoff limited by storage
        {"h2osfc": -1.0e-3, "frac_h2osfc": 0.0},  # a negative pond is refilled
        {"qflx_rain_plus_snomelt": 3.0e-2, "frac_h2osfc": 0.0, "h2osfc": 0.0},  # excess
        {"qflx_rain_plus_snomelt": 3.0e-2, "h2osoi_ice": _levels(0.9 * 0.44 * DZ * DENICE)},
        {"qflx_rain_plus_snomelt": 0.0, "qflx_liqevap_from_top_layer": 2.0e-4, "h2osfc": 0.0,
         "frac_h2osfc": 0.0},  # evaporation alone: a negative input to the soil
        {"h2osfc": 1.0e-3, "frac_h2osfc": 0.05, "qflx_ev_h2osfc": 2.0e-4,
         "qflx_rain_plus_snomelt": 0.0},  # evaporation empties the pond
    ]  # fmt: skip
    for dtime in STEPS:
        cases += [{**base, **edge, "dtime": dtime} for edge in edges]
    return cases


def frac_h2osfc_cases() -> list[dict]:
    """Fraction of the ground under ponded water: ponds from none, through the smallest
    kept (1e-8 mm), to deep; microtopography of slopes from 0.2 to 45 degrees."""
    rng = np.random.default_rng(SEED + 5)
    cases = []
    for i in range(200):
        cases.append(
            {
                "dtime": STEPS[i % 2],
                "h2osfc": _pick(
                    rng,
                    (0.1, lambda: 0.0),
                    (0.1, lambda: _log_uniform(rng, 1e-12, 1e-8, 1)[0]),
                    (0.8, lambda: _log_uniform(rng, 1e-8, 300.0, 1)[0]),
                ),
                "micro_sigma": float(_micro_sigma(_log_uniform(rng, 0.2, 45.0, 1)[0])),
                "h2osoi_liq_top": float(rng.uniform(0.0, 9.0)),
            }
        )
    for h2osfc in (1.0e-8, 1.0000001e-8, 1.0, 1000.0):
        for slope in (0.2, 2.0, 45.0):
            cases.append(
                {
                    "dtime": 1800,
                    "h2osfc": h2osfc,
                    "micro_sigma": float(_micro_sigma(slope)),
                    "h2osoi_liq_top": 3.0,
                }
            )
    return cases


def pond_constants_cases() -> list[dict]:
    """Microtopography and pond threshold from the slope (degrees): CLM's smallest slope
    (0.2) to cliffs; beyond 100 degrees the microtopography falls below the 1e-6 m under
    which CLM sets the threshold to zero."""
    rng = np.random.default_rng(SEED + 6)
    slopes = list(_log_uniform(rng, 0.2, 60.0, 60)) + [0.2, 1.0, 10.0, 90.0, 100.0, 120.0]
    return [{"topo_slope": float(x)} for x in slopes]


def _column_water(rng, watsat, nbedrock: int) -> np.ndarray:
    """Liquid water (kg/m2) of every level: a profile of ``_water_profile`` above the
    bedrock; below it CLM's minimum (0.01), nothing, or a profile as above."""
    liq = _water_profile(rng) * watsat * DZ * 1000.0
    below = np.arange(NLEVSOI) >= nbedrock
    u = rng.random()
    return np.where(below & (u < 0.9), 0.01 if u < 0.6 else 0.0, liq)


def water_table_cases() -> list[dict]:
    """Water table depth from the soil water: profiles of every kind (uniform, layered,
    wetting fronts, saturated below a random level, levels above saturation), ice in one
    profile out of four, bedrock from the second level to below the column; then levels
    exactly at the 90 % saturation that defines the water table."""
    rng = np.random.default_rng(SEED + 7)
    cases = []
    for _ in range(200):
        props = _soil_properties(*_texture(rng))
        nbedrock = NLEVSOI if rng.random() < 0.4 else int(rng.integers(2, NLEVSOI + 1))
        cases.append(
            {
                "nbedrock": nbedrock,
                "h2osoi_liq": _levels(_column_water(rng, props["watsat"], nbedrock)),
                "h2osoi_ice": _levels(_ice(rng, props["watsat"])),
                "watsat": _levels(props["watsat"]),
            }
        )
    # a water table inside the column: saturated below a level, any wetness above it,
    # in half of the cases with ice making up part of the saturation
    for _ in range(100):
        props = _soil_properties(*_texture(rng))
        nbedrock = NLEVSOI if rng.random() < 0.5 else int(rng.integers(3, NLEVSOI + 1))
        above = np.arange(NLEVSOI) < rng.integers(1, nbedrock)
        s = np.where(above, rng.uniform(0.05, 0.9, NLEVSOI), rng.uniform(0.9, 1.05, NLEVSOI))
        ice_share = rng.uniform(0.0, 0.6, NLEVSOI) * (rng.random() < 0.5)
        pores = props["watsat"] * DZ
        cases.append(
            {
                "nbedrock": nbedrock,
                "h2osoi_liq": _levels(s * (1.0 - ice_share) * pores * 1000.0),
                "h2osoi_ice": _levels(s * ice_share * pores * DENICE),
                "watsat": _levels(props["watsat"]),
            }
        )

    watsat = 0.45
    for nbedrock in (NLEVSOI, 9):
        for s in (
            np.full(NLEVSOI, 1.0),  # saturated throughout
            np.full(NLEVSOI, 0.3),  # dry throughout
            np.full(NLEVSOI, 0.9),  # exactly at the threshold
            np.where(np.arange(NLEVSOI) < 5, 0.5, 0.95),
            np.where(np.arange(NLEVSOI) < 5, 0.9, 0.9000001),
            np.where(np.arange(NLEVSOI) < 1, 0.2, 1.0),  # only the top level unsaturated
            np.where(np.arange(NLEVSOI) < nbedrock - 1, 1.0, 0.5),  # dry at the bedrock
            np.where(np.arange(NLEVSOI) < 5, 1.0, 0.5),  # wet over dry
        ):
            cases.append(
                {
                    "nbedrock": nbedrock,
                    "h2osoi_liq": _levels(s * watsat * DZ * 1000.0),
                    "h2osoi_ice": _levels(0.0),
                    "watsat": _levels(watsat),
                }
            )
    return cases


def renew_condensation_cases() -> list[dict]:
    """Dew and frost added to the top level, sublimation removed from it (never more than
    its ice: CLM stops there)."""
    rng = np.random.default_rng(SEED + 8)
    cases = []
    for i in range(60):
        dtime = STEPS[i % 2]
        ice = _pick(rng, (0.5, lambda: 0.0), (0.5, lambda: rng.uniform(0.0, 8.0)))
        frac = _pick(rng, (0.5, lambda: 0.0), (0.5, lambda: rng.uniform(0.0, 1.0)))
        frost = _pick(rng, (0.6, lambda: 0.0), (0.4, lambda: _log_uniform(rng, 1e-7, 5e-5, 1)[0]))
        available = (ice + (1.0 - frac) * frost * dtime) / dtime
        cases.append(
            {
                "dtime": dtime,
                "h2osoi_liq_top": float(rng.uniform(0.0, 9.0)),
                "h2osoi_ice_top": ice,
                "frac_h2osfc": frac,
                "qflx_liqdew_to_top_layer": _pick(
                    rng, (0.3, lambda: 0.0), (0.7, lambda: _log_uniform(rng, 1e-7, 5e-5, 1)[0])
                ),
                "qflx_soliddew_to_top_layer": frost,
                "qflx_solidevap_from_top_layer": _pick(
                    rng, (0.5, lambda: 0.0), (0.5, lambda: rng.uniform(0.0, 0.9) * available)
                ),
            }
        )
    return cases


def lateral_flow_cases() -> list[dict]:
    """Drainage out of the saturated zone and the corrections after it.

    Random draws at both model steps: water tables from the surface to below the bedrock
    (no drainage) and CLM's deepest (80 m); bedrock from the third level down; slopes from
    0.2 to 30 degrees; soils from sand to clay; water profiles of every kind, with levels
    above saturation (passed upward, to the pond from the top level) and levels below the
    smallest water CLM keeps (refilled from below, the lowest level from above); ice in one
    profile out of four, also more than the top level's pores hold; with and without a
    pond. Then edge cases."""
    rng = np.random.default_rng(SEED + 9)
    cases = []
    for i in range(240):
        props = _soil_properties(*_texture(rng))
        nbedrock = NLEVSOI if rng.random() < 0.4 else int(rng.integers(3, NLEVSOI + 1))
        liq = _column_water(rng, props["watsat"], nbedrock)
        if rng.random() < 0.3:  # some levels with (almost) no water, or less than none
            dry = rng.random(NLEVSOI) < 0.25
            liq = np.where(dry, rng.choice([0.0, 0.004, 0.01, -0.5, 0.02], NLEVSOI), liq)
        cases.append(
            {
                "dtime": STEPS[i % 2],
                "nbedrock": nbedrock,
                "zwt": _pick(
                    rng,
                    (0.05, lambda: 0.0),
                    (0.65, lambda: rng.uniform(0.0, ZI[nbedrock])),
                    (0.2, lambda: rng.uniform(ZI[nbedrock], 12.0)),
                    (0.1, lambda: 80.0),
                ),
                "h2osfc": _pick(rng, (0.6, lambda: 0.0), (0.4, lambda: rng.uniform(0.0, 30.0))),
                "topo_slope": float(_log_uniform(rng, 0.2, 30.0, 1)[0]),
                "h2osoi_liq": _levels(liq),
                "h2osoi_ice": _levels(_ice(rng, props["watsat"])),
                "watsat": _levels(props["watsat"]),
                "bsw": _levels(props["bsw"]),
                "sucsat": _levels(props["sucsat"]),
            }
        )

    # a shallow water table under a steep slope: the drainage of a step empties several
    # thin levels. Every fifth slope is a cliff (82 to 89 degrees) over shallow bedrock:
    # only there does the drainage of a step exceed what the levels above the bedrock give.
    for i in range(60):
        props = _soil_properties(*_texture(rng))
        nbedrock = NLEVSOI if i % 3 and i % 5 else int(rng.integers(3, 8))
        zwt = float(rng.uniform(0.0, min(0.5, ZI[nbedrock])))
        cases.append(
            {
                "dtime": STEPS[i % 2],
                "nbedrock": nbedrock,
                "zwt": zwt,
                "h2osfc": 0.0,
                "topo_slope": float(
                    rng.uniform(82.0, 89.0) if i % 5 == 0 else rng.uniform(15.0, 45.0)
                ),
                "h2osoi_liq": _levels(
                    np.where(Z > zwt, 1.0, rng.uniform(0.3, 0.9)) * props["watsat"] * DZ * 1000.0
                ),
                "h2osoi_ice": _levels(0.0),
                "watsat": _levels(props["watsat"]),
                "bsw": _levels(props["bsw"]),
                "sucsat": _levels(props["sucsat"]),
            }
        )

    loam = _soil_properties(40.0, 20.0, 0.0)
    full = loam["watsat"] * DZ * 1000.0
    level = np.arange(NLEVSOI)
    edges = [
        # (bedrock level, water table, slope, liquid water, ice)
        (NLEVSOI, 3.0, 2.0, np.where(Z > 3.0, 1.0, 0.4) * full, 0.0),
        (NLEVSOI, float(ZI[NLEVSOI]), 2.0, 0.4 * full, 0.0),  # exactly at the bedrock
        (12, float(ZI[12]) + 1e-9, 2.0, 0.4 * full, 0.0),  # just below it: no drainage
        (NLEVSOI, float(ZI[5]), 2.0, np.where(level >= 5, 1.0, 0.4) * full, 0.0),  # interface
        (NLEVSOI, 0.0, 30.0, 1.0 * full, 0.0),  # saturated to the surface, steep
        (NLEVSOI, 8.0, 30.0, np.where(level >= 19, 0.02, 0.3) * full, 0.0),  # runs dry
        (6, 0.3, 30.0, np.where(level >= 6, 0.0, 0.95) * full, 0.0),
        (4, 0.0, 89.0, 1.0 * full, 0.0),  # a cliff over shallow bedrock: the column
        (6, 0.03, 89.0, np.where(Z > 0.03, 1.0, 0.5) * full, 0.0),  # cannot give it all
        (NLEVSOI, 2.0, 2.0, 1.1 * full, 0.0),  # every level above saturation
        (NLEVSOI, 2.0, 2.0, np.where(level == 0, 0.0, 0.5) * full, 0.0),  # dry top level
        (NLEVSOI, 2.0, 2.0, np.where(level == 19, 0.0, 0.5) * full, 0.0),  # dry lowest level
        (NLEVSOI, 2.0, 2.0, np.where(level >= 17, 0.0, 0.011 / (DZ * 1000.0)), 0.0),
        (NLEVSOI, 2.0, 2.0, np.zeros(NLEVSOI), 0.0),  # no water anywhere
        (NLEVSOI, 2.0, 2.0, 0.6 * full, 0.6 * loam["watsat"] * DZ * DENICE),  # ice too much
        (NLEVSOI, 2.0, 2.0, 0.2 * full, np.where(level < 6, 0.5, 0.0) * full),
    ]
    for dtime in STEPS:
        for nbedrock, zwt, slope, liq, ice in edges:
            cases.append(
                {
                    "dtime": dtime,
                    "nbedrock": nbedrock,
                    "zwt": zwt,
                    "h2osfc": 0.0,
                    "topo_slope": slope,
                    "h2osoi_liq": _levels(liq),
                    "h2osoi_ice": _levels(ice),
                    "watsat": _levels(loam["watsat"]),
                    "bsw": _levels(loam["bsw"]),
                    "sucsat": _levels(loam["sucsat"]),
                }
            )
    return cases


def _pond_threshold(micro_sigma: float, pc: float = 0.4) -> float:
    """Pond threshold (mm) of a microtopography (m), as CLM's SoilHydrologyInitTimeConst."""
    import math

    d = 0.0
    for _ in range(4):
        fd = 0.5 * (1.0 + math.erf(d / (micro_sigma * math.sqrt(2.0)))) - pc
        dfdd = math.exp(-(d**2) / (2.0 * micro_sigma**2)) / (micro_sigma * math.sqrt(2.0 * math.pi))
        d = d - fd / dfdd
    thresh = 0.5 * d * (1.0 + math.erf(d / (micro_sigma * math.sqrt(2.0)))) + micro_sigma / (
        math.sqrt(2.0 * math.pi)
    ) * math.exp(-(d**2) / (2.0 * micro_sigma**2))
    return 1.0e3 * thresh


def hydrology_sequence_cases() -> list[dict]:
    """Sequences of the whole hydrology, the state carried from step to step, at both model
    steps (160 steps each): a rain pulse on dry soil; a long dry-down with strong root
    uptake, evaporation and dew at night; steady heavy rain on flat clay over shallow
    bedrock until it is saturated, ponds and runs off, then drying; a water table that
    rises into the column under steady rain and falls out of it by drainage on a slope;
    sand over very shallow bedrock under storms; clay starting with a pond, under storms;
    storms on a soil with ice in its top levels."""
    rng = np.random.default_rng(SEED + 10)
    nsteps = 160
    k = np.arange(nsteps)
    zero = np.zeros(nsteps)
    loam = _soil_properties(40.0, 20.0, 0.0)
    sand = _soil_properties(92.0, 3.0, 0.0)
    clay = _soil_properties(10.0, 55.0, 0.0)
    layered = _soil_properties(
        np.where(Z < 0.5, 60.0, 15.0), np.where(Z < 0.5, 10.0, 45.0), np.where(Z < 0.1, 0.6, 0.0)
    )
    cases = []
    for dtime in STEPS:
        day = 0.5 * (1.0 - np.cos(2.0 * np.pi * k * dtime / 86400.0))  # 0 at night, 1 at noon
        night_dew = np.where(day < 0.05, 5.0e-6, 0.0)
        storms = np.where(rng.random(nsteps) < 0.12, _log_uniform(rng, 5.0e-4, 2.0e-2, nsteps), 0.0)
        scenarios = [
            # bedrock level, soil, saturation, ice share of the pores, pond (mm), slope
            # (degrees), largest saturated fraction, rain, evaporation, dew, uptake, root depth
            (NLEVSOI, loam, 0.15, 0.0, 0.0, 2.0, 0.4,
             np.where((k >= 10) & (k < 20), 5.0e-3, 0.0), 2.0e-5 * day, zero, 2.0e-5 * day, 0.5),
            (NLEVSOI, layered, 0.7, 0.0, 0.0, 1.0, 0.3,
             zero, 4.0e-5 * day, night_dew, 2.5e-4 * day, 0.3),
            (10, clay, 0.5, 0.0, 0.0, 0.3, 0.5,
             np.where(k < 70, 4.0e-3, 0.0), 3.0e-5 * day, zero, 1.0e-5 * day, 0.5),
            (NLEVSOI, loam, np.where(Z > 4.0, 1.0, 0.6), 0.0, 0.0, 10.0, 0.4,
             np.where(k < 80, 3.0e-3, 0.0), 1.0e-5 * day, zero, 5.0e-5 * day, 1.0),
            (6, sand, 0.1, 0.0, 0.0, 15.0, 0.2,
             storms, 2.0e-5 * day, night_dew, 1.0e-4 * day, 0.1),
            (NLEVSOI, clay, 0.8, 0.0, 30.0, 0.5, 0.6,
             storms, 3.0e-5 * day, night_dew, 2.0e-5 * day, 0.5),
            (NLEVSOI, loam, 0.4, np.where(Z < 0.3, 0.6, 0.0), 0.0, 2.0, 0.4,
             storms, 1.0e-5 * day, zero, zero, 0.5),
        ]  # fmt: skip
        for (nbedrock, props, s, ice, pond, slope, wtfact,
             rain, evap, dew, uptake, root_depth) in scenarios:  # fmt: skip
            pores = props["watsat"] * DZ
            liquid = np.broadcast_to(s, NLEVSOI) * (1.0 - ice) * pores * 1000.0
            fraction = np.exp(-Z / root_depth)
            micro_sigma = float(_micro_sigma(slope))
            cases.append(
                {
                    "dtime": dtime,
                    "nbedrock": nbedrock,
                    "nsteps": nsteps,
                    "wtfact": wtfact,
                    "topo_slope": slope,
                    "micro_sigma": micro_sigma,
                    "h2osfc_thresh": _pond_threshold(micro_sigma),
                    "h2osfc": pond,
                    **{name: _levels(props[name]) for name in ("watsat", "hksat", "bsw", "sucsat")},
                    "h2osoi_liq": _levels(np.where(np.arange(NLEVSOI) < nbedrock, liquid, 0.01)),
                    "h2osoi_ice": _levels(ice * pores * DENICE),
                    "root_fraction": _levels(fraction / fraction.sum()),
                    "qflx_rain_plus_snomelt": [float(x) for x in rain],
                    # the pond evaporates at the soil's rate, and takes the dew too
                    "qflx_liqevap_from_top_layer": [float(x) for x in evap],
                    "qflx_ev_h2osfc": [float(x) for x in evap - dew],
                    "qflx_liqdew_to_top_layer": [float(x) for x in dew],
                    "uptake": [float(x) for x in uptake],
                }
            )
    return cases


TFRZ = 273.15


def _temperature_profile(rng) -> np.ndarray:
    """Soil temperature (K) of each level: warm throughout, cold throughout, within a degree
    of freezing, frozen above a level and thawed below it, thawed above and frozen below,
    or frozen in one band; in one profile out of five some levels are exactly at freezing."""
    kind = rng.integers(6)
    level = np.arange(NLEVSOI)
    warm = rng.uniform(TFRZ + 0.01, TFRZ + 25.0, NLEVSOI)
    cold = rng.uniform(TFRZ - 30.0, TFRZ - 0.01, NLEVSOI)
    if kind == 0:
        t = warm
    elif kind == 1:
        t = cold
    elif kind == 2:
        t = rng.uniform(TFRZ - 1.0, TFRZ + 1.0, NLEVSOI)
    elif kind == 3:
        t = np.where(level < rng.integers(1, NLEVSOI), cold, warm)
    elif kind == 4:
        t = np.where(level < rng.integers(1, NLEVSOI), warm, cold)
    else:
        lo = rng.integers(1, NLEVSOI - 1)
        t = np.where((level >= lo) & (level < rng.integers(lo + 1, NLEVSOI + 1)), cold, warm)
    if rng.random() < 0.2:
        t = np.where(rng.random(NLEVSOI) < 0.3, TFRZ, t)
    return t


def _frozen_water(rng, watsat, t) -> tuple[np.ndarray, np.ndarray]:
    """Liquid water and ice (kg/m2) of each level: total water of ``_water_profile``; the
    ice share none, all, any, or following the temperature (ice below freezing)."""
    s = _water_profile(rng)
    kind = rng.integers(4)
    if kind == 0:
        share = np.zeros(NLEVSOI)
    elif kind == 1:
        share = np.ones(NLEVSOI)
    elif kind == 2:
        share = rng.uniform(0.0, 1.0, NLEVSOI)
    else:
        share = np.where(t < TFRZ, rng.uniform(0.3, 1.0, NLEVSOI), 0.0)
    pores = watsat * DZ
    return s * (1.0 - share) * pores * 1000.0, s * share * pores * DENICE


NLEVGRND = 25


def _ground_levels() -> np.ndarray:
    """Thickness (m) of CLM's 25 ground levels (as HarnessColumnMod)."""
    below = DZ[-1] + ((np.arange(1, NLEVGRND - NLEVSOI + 1) * 25.0) ** 1.5) / 100.0
    return np.concatenate([DZ, below])


def soil_therm_prop_cases() -> list[dict]:
    """Thermal conductivity and heat capacity of the ground levels: temperatures on both
    sides of freezing and exactly at it; water from none to above saturation, liquid, ice
    and mixed; mineral conductivity, dry conductivity and heat capacity of the solids over
    CLM's soils; bedrock from the second level to below the soil; with and without ponded
    water and snow lying without layers."""
    rng = np.random.default_rng(SEED + 16)
    dz = _ground_levels()
    cases = []
    for i in range(240):
        watsat = np.where(
            rng.random() < 0.5, rng.uniform(0.3, 0.9), rng.uniform(0.3, 0.9, NLEVGRND)
        )
        kind = rng.integers(4)
        s = [
            rng.uniform(0.0, 1.1, NLEVGRND),
            _log_uniform(rng, 1e-9, 1.0, NLEVGRND),
            np.zeros(NLEVGRND),
            np.full(NLEVGRND, rng.uniform(0.0, 1.0)),
        ][kind]
        share = [np.zeros(NLEVGRND), np.ones(NLEVGRND), rng.uniform(0.0, 1.0, NLEVGRND)][
            rng.integers(3)
        ]
        t = rng.uniform(TFRZ - 30.0, TFRZ + 30.0, NLEVGRND)
        t = np.where(rng.random(NLEVGRND) < 0.1, TFRZ, t)
        pores = watsat * dz
        cases.append(
            {
                "nbedrock": NLEVSOI if i % 3 == 0 else int(rng.integers(2, NLEVSOI + 1)),
                "h2osfc": _pick(rng, (0.6, lambda: 0.0), (0.4, lambda: rng.uniform(0.0, 50.0))),
                "h2osno_no_layers": _pick(
                    rng, (0.6, lambda: 0.0), (0.4, lambda: rng.uniform(0.0, 10.0))
                ),
                "t_soisno": [float(x) for x in t],
                "h2osoi_liq": [float(x) for x in s * (1.0 - share) * pores * 1000.0],
                "h2osoi_ice": [float(x) for x in s * share * pores * DENICE],
                "watsat": [float(x) for x in np.broadcast_to(watsat, NLEVGRND)],
                "tkmg": [float(x) for x in rng.uniform(1.0, 8.0, NLEVGRND)],
                "tkdry": [float(x) for x in rng.uniform(0.05, 0.5, NLEVGRND)],
                "csol": [float(x) for x in rng.uniform(1.9e6, 2.5e6, NLEVGRND)],
            }
        )
    return cases


def phase_change_cases() -> list[dict]:
    """Freezing and thawing of soil water after the temperature solution.

    Random draws at both model steps: temperatures from -30 to +25 C in profiles of every
    kind, some levels exactly at freezing; soils from sand to clay and organic; water from
    dry to above saturation, all liquid, all ice and mixed, consistent with the
    temperature or not; the factor of the temperature solution from the heat capacity of
    the level (times 0.5 to 1.5: CLM's top level has a geometric factor); the derivative of
    the surface heat flux zero (a heat flux given to the soil) or down to -30 W m-2 K-1;
    ponded fraction none or any; snow without layers on the ground none, or from a trace
    to more than the top level's energy can melt. Then edge cases."""
    rng = np.random.default_rng(SEED + 11)
    cases = []

    def case(dtime, t, liq, ice, props, fact, dhsdt, frac_h2osfc, h2osno):
        return {
            "dtime": dtime,
            "dhsdT": float(dhsdt),
            "frac_h2osfc": float(frac_h2osfc),
            "h2osno_no_layers": float(h2osno),
            "snow_depth": float(h2osno / 250.0),
            "t_soisno": _levels(t),
            "h2osoi_liq": _levels(liq),
            "h2osoi_ice": _levels(ice),
            "watsat": _levels(props["watsat"]),
            "sucsat": _levels(props["sucsat"]),
            "bsw": _levels(props["bsw"]),
            "fact": _levels(fact),
        }

    def heat_factor(dtime, props, liq, ice, scale):
        cv = 2.2e6 * (1.0 - props["watsat"]) * DZ + ice * 2117.27 + liq * 4188.0
        return scale * dtime / cv

    for i in range(400):
        dtime = STEPS[i % 2]
        props = _soil_properties(*_texture(rng))
        t = _temperature_profile(rng)
        liq, ice = _frozen_water(rng, props["watsat"], t)
        fact = heat_factor(dtime, props, liq, ice, rng.uniform(0.5, 1.5, NLEVSOI))
        cases.append(
            case(
                dtime, t, liq, ice, props, fact,
                _pick(rng, (0.5, lambda: 0.0), (0.5, lambda: -rng.uniform(0.0, 30.0))),
                _pick(rng, (0.7, lambda: 0.0), (0.3, lambda: rng.uniform(0.0, 1.0))),
                _pick(rng, (0.7, lambda: 0.0), (0.3, lambda: _log_uniform(rng, 1e-3, 30.0, 1)[0])),
            )
        )  # fmt: skip

    loam = _soil_properties(40.0, 20.0, 0.0)
    pores = loam["watsat"] * DZ
    full_liq, full_ice = pores * 1000.0, pores * DENICE
    none = np.zeros(NLEVSOI)
    for dtime in STEPS:
        fact = heat_factor(dtime, loam, 0.5 * full_liq, none, 1.0)
        edges = [
            # (temperature, liquid, ice, dhsdT, ponded fraction, snow)
            (TFRZ, 0.5 * full_liq, 0.3 * full_ice, 0.0, 0.0, 0.0),  # at freezing: no change
            (TFRZ + 1e-9, 0.5 * full_liq, 0.3 * full_ice, 0.0, 0.0, 0.0),  # a trace of melt
            (TFRZ - 1e-9, 0.5 * full_liq, 0.3 * full_ice, 0.0, 0.0, 0.0),  # of freezing
            (TFRZ + 0.05, 0.5 * full_liq, 0.3 * full_ice, 0.0, 0.0, 0.0),  # part of the ice
            (TFRZ + 20.0, 0.5 * full_liq, 1e-3 * full_ice, 0.0, 0.0, 0.0),  # all of it
            (TFRZ + 5.0, 0.5 * full_liq, none, 0.0, 0.0, 0.0),  # warm, no ice
            (TFRZ - 5.0, none, 0.5 * full_ice, 0.0, 0.0, 0.0),  # cold, no liquid
            (TFRZ - 0.05, 0.8 * full_liq, none, 0.0, 0.0, 0.0),  # part of the liquid
            (TFRZ - 25.0, 0.8 * full_liq, none, 0.0, 0.0, 0.0),  # down to the supercooled
            (TFRZ - 2.0, 0.02 * full_liq, none, 0.0, 0.0, 0.0),  # all of it supercooled
            (TFRZ - 2.0, 0.02 * full_liq, 0.5 * full_ice, 0.0, 0.0, 0.0),
            (TFRZ - 2.0, none, none, 0.0, 0.0, 0.0),  # no water
            (TFRZ + 2.0, none, none, 0.0, 0.0, 0.0),
            (TFRZ + 3.0, 0.5 * full_liq, 0.3 * full_ice, -15.0, 0.0, 0.0),  # a surface
            (TFRZ - 3.0, 0.5 * full_liq, 0.3 * full_ice, -15.0, 0.0, 0.0),  # feedback
            (TFRZ + 3.0, 0.5 * full_liq, 0.3 * full_ice, -15.0, 0.6, 0.0),  # under a pond
            (TFRZ - 3.0, 0.5 * full_liq, 0.3 * full_ice, -15.0, 0.6, 0.0),
            (TFRZ + 3.0, 0.5 * full_liq, 0.3 * full_ice, -15.0, 1.0, 0.0),
            (TFRZ + 0.5, 0.5 * full_liq, none, 0.0, 0.0, 0.05),  # snow melts in part
            (TFRZ + 8.0, 0.5 * full_liq, none, 0.0, 0.0, 0.05),  # all of it, soil warms
            (TFRZ + 8.0, 0.5 * full_liq, 0.3 * full_ice, 0.0, 0.0, 0.05),  # then the ice
            (TFRZ + 8.0, 0.5 * full_liq, 0.3 * full_ice, -15.0, 0.3, 5.0),
            (TFRZ - 3.0, 0.5 * full_liq, none, 0.0, 0.0, 5.0),  # snow on freezing soil
            (TFRZ, 0.5 * full_liq, none, 0.0, 0.0, 5.0),
        ]
        for t, liq, ice, dhsdt, frac_h2osfc, h2osno in edges:
            cases.append(case(dtime, t, liq, ice, loam, fact, dhsdt, frac_h2osfc, h2osno))
    return cases


def _excess_ice(rng, dz, levels: int) -> np.ndarray:
    """Excess ice (kg/m2) of each level: none, in a band of levels from a random depth down
    (as CLM's cold start puts it, below 0.5 m), or in random levels; up to twice the level's
    own thickness of ice, and traces."""
    kind = rng.integers(4)
    if kind == 0:
        return np.zeros(levels)
    if kind == 1:
        top = int(rng.integers(1, levels))
        bulk = np.where(np.arange(levels) >= top, rng.uniform(0.05, 0.9), 0.0)
    elif kind == 2:
        bulk = np.where(rng.random(levels) < 0.4, rng.uniform(0.0, 2.0, levels), 0.0)
    else:
        bulk = np.where(rng.random(levels) < 0.4, _log_uniform(rng, 1e-9, 1e-3, levels), 0.0)
    return bulk * dz[:levels] * DENICE


def soil_therm_prop_excess_ice_cases() -> list[dict]:
    """Thermal properties with excess ice (the levels thickened by it): the sweep of
    ``soil_therm_prop_cases`` with excess ice added in the soil levels."""
    rng = np.random.default_rng(SEED + 31)
    dz = _ground_levels()
    cases = []
    for case in soil_therm_prop_cases():
        excess = np.concatenate([_excess_ice(rng, dz, NLEVSOI), np.zeros(NLEVGRND - NLEVSOI)])
        cases.append({**case, "excess_ice": [float(x) for x in excess]})
    return cases[:160]


def phase_change_excess_ice_cases() -> list[dict]:
    """Freezing and thawing with excess ice: random draws as ``phase_change_cases`` (the
    factor of the temperature solution from the heat capacity of the thickened level with
    its excess ice), and edge cases: excess ice melting once the level's own ice is gone,
    in part or wholly, not in the top level; the level's ice melting in part (the excess ice
    stays); freezing beside excess ice, down to the supercooled water, which excess ice
    does not count; levels above and below freezing with excess ice and no other water."""
    rng = np.random.default_rng(SEED + 32)
    cases = []

    def case(dtime, t, liq, ice, excess, props, scale, dhsdt, frac_h2osfc, h2osno):
        dz_ext = DZ + excess / DENICE
        cv = 2.2e6 * (1.0 - props["watsat"]) * dz_ext + (ice + excess) * 2117.27 + liq * 4188.0
        return {
            "dtime": dtime,
            "dhsdT": float(dhsdt),
            "frac_h2osfc": float(frac_h2osfc),
            "h2osno_no_layers": float(h2osno),
            "snow_depth": float(h2osno / 250.0),
            "t_soisno": _levels(t),
            "h2osoi_liq": _levels(liq),
            "h2osoi_ice": _levels(ice),
            "excess_ice": _levels(excess),
            "watsat": _levels(props["watsat"]),
            "sucsat": _levels(props["sucsat"]),
            "bsw": _levels(props["bsw"]),
            "fact": _levels(scale * dtime / cv),
        }

    for i in range(300):
        dtime = STEPS[i % 2]
        props = _soil_properties(*_texture(rng))
        t = _temperature_profile(rng)
        liq, ice = _frozen_water(rng, props["watsat"], t)
        excess = _excess_ice(rng, DZ, NLEVSOI)
        cases.append(
            case(
                dtime, t, liq, ice, excess, props, rng.uniform(0.5, 1.5, NLEVSOI),
                _pick(rng, (0.5, lambda: 0.0), (0.5, lambda: -rng.uniform(0.0, 30.0))),
                _pick(rng, (0.7, lambda: 0.0), (0.3, lambda: rng.uniform(0.0, 1.0))),
                _pick(rng, (0.7, lambda: 0.0), (0.3, lambda: _log_uniform(rng, 1e-3, 30.0, 1)[0])),
            )
        )  # fmt: skip

    loam = _soil_properties(40.0, 20.0, 0.0)
    pores = loam["watsat"] * DZ
    full_liq, full_ice = pores * 1000.0, pores * DENICE
    none = np.zeros(NLEVSOI)
    lens = DZ * DENICE * 0.5  # half the level's thickness of excess ice
    ones = np.ones(NLEVSOI)
    for dtime in STEPS:
        edges = [
            # (temperature, liquid, ice, excess ice)
            (TFRZ + 0.05, 0.5 * full_liq, none, lens),  # excess ice melts in part
            (TFRZ + 30.0, 0.5 * full_liq, none, 1e-3 * lens),  # wholly, the level warms
            (TFRZ + 0.05, 0.5 * full_liq, 0.3 * full_ice, lens),  # its own ice melts in part
            (TFRZ + 2.0, 0.5 * full_liq, 1e-3 * full_ice, lens),  # its ice gone, then excess
            (TFRZ + 2.0, none, none, lens),  # excess ice alone
            (TFRZ - 2.0, none, none, lens),
            (TFRZ - 0.05, 0.8 * full_liq, none, lens),  # freezing beside excess ice
            (TFRZ - 25.0, 0.8 * full_liq, 0.1 * full_ice, lens),  # down to the supercooled
            (TFRZ - 2.0, 0.02 * full_liq, none, lens),  # all of it supercooled
            (TFRZ, 0.5 * full_liq, 0.3 * full_ice, lens),  # at freezing
        ]
        for t, liq, ice, excess in edges:
            cases.append(case(dtime, t * ones, liq, ice, excess, loam, 1.0, 0.0, 0.0, 0.0))
    return cases


def soil_water_fractions_excess_ice_cases() -> list[dict]:
    """Ice fraction and effective porosity with excess ice: water from dry to above
    saturation, liquid, ice and mixed; excess ice none to twice the level's thickness."""
    rng = np.random.default_rng(SEED + 33)
    cases = []
    for _ in range(200):
        props = _soil_properties(*_texture(rng))
        t = _temperature_profile(rng)
        liq, ice = _frozen_water(rng, props["watsat"], t)
        cases.append(
            {
                "h2osoi_liq": _levels(liq),
                "h2osoi_ice": _levels(ice),
                "excess_ice": _levels(_excess_ice(rng, DZ, NLEVSOI)),
                "watsat": _levels(props["watsat"]),
            }
        )
    return cases


def perched_water_table_cases() -> list[dict]:
    """Frost table and perched water table: temperature profiles of every kind (unfrozen,
    frozen from the top, thawed over frozen, frozen at the lowest level only, a frozen
    band, levels exactly at freezing); saturation above the frost table from dry to full,
    with ice making up any share; the water table above and below the frost table. CLM
    divides by the difference of the saturation of two levels: profiles in which two
    adjacent levels are equally saturated are not drawn."""
    rng = np.random.default_rng(SEED + 12)
    cases = []

    def case(zwt, t, s, share, watsat):
        pores = watsat * DZ
        return {
            "zwt": float(zwt),
            "t_soisno": _levels(t),
            "h2osoi_liq": _levels(s * (1.0 - share) * pores * 1000.0),
            "h2osoi_ice": _levels(s * share * pores * DENICE),
            "watsat": _levels(watsat),
        }

    for i in range(360):
        props = _soil_properties(*_texture(rng))
        t = _temperature_profile(rng)
        if i % 3 == 0:  # thawed over frozen: where a perched water table can form
            t = np.where(
                np.arange(NLEVSOI) < rng.integers(1, NLEVSOI),
                rng.uniform(TFRZ + 0.01, TFRZ + 15.0, NLEVSOI),
                rng.uniform(TFRZ - 20.0, TFRZ, NLEVSOI),
            )
        kind = rng.integers(3)
        if kind == 0:  # any profile
            s = rng.uniform(0.05, 1.05, NLEVSOI)
        elif kind == 1:  # dry over wet, the wet part reaching the frozen levels
            s = np.where(
                np.arange(NLEVSOI) < rng.integers(0, NLEVSOI),
                rng.uniform(0.05, 0.9, NLEVSOI),
                rng.uniform(0.9, 1.05, NLEVSOI),
            )
        else:  # wet throughout
            s = rng.uniform(0.9, 1.05, NLEVSOI)
        share = np.where(t <= TFRZ, rng.uniform(0.0, 1.0, NLEVSOI), 0.0)
        zwt = _pick(
            rng,
            (0.1, lambda: 0.0),
            (0.6, lambda: rng.uniform(0.0, ZI[-1])),
            (0.3, lambda: rng.uniform(ZI[-1], 80.0)),
        )
        cases.append(case(zwt, t, s, share, props["watsat"]))

    level = np.arange(NLEVSOI)
    warm, cold = TFRZ + 5.0, TFRZ - 5.0
    ramp = np.linspace(0.3, 1.0, NLEVSOI)  # wetter with depth, no two levels equal
    for t, s, zwt in [
        (np.full(NLEVSOI, warm), ramp, 3.0),  # unfrozen
        (np.full(NLEVSOI, cold), ramp, 3.0),  # frozen throughout
        (np.full(NLEVSOI, TFRZ), ramp, 3.0),  # exactly at freezing counts as frozen
        (np.where(level < 8, warm, cold), ramp, 6.0),  # dry above the frost table
        (np.where(level < 8, warm, cold), np.where(level < 4, 0.5, 0.95 + 0.002 * level), 6.0),
        (np.where(level < 8, warm, cold), np.where(level < 4, 0.5, 0.95 + 0.002 * level), 0.2),
        (np.where(level < 8, warm, cold), 0.95 + 0.002 * level, 6.0),  # wet to the surface
        (np.where(level < 8, warm, cold), 1.0 - 0.002 * level, 6.0),  # drier with depth
        (np.where(level < 8, warm, cold), np.where(level < 7, 0.5, 0.95 + 0.002 * level), 6.0),
        (np.where(level < 8, warm, cold), np.where(level < 8, 0.5 + 0.01 * level, 0.95), 6.0),
        (np.where(level < 8, warm, cold), np.where(level == 7, 0.9, 0.95 + 0.002 * level), 6.0),
        (np.where(level < 1, warm, cold), ramp, 6.0),  # only the top level thawed
        (np.where(level < 19, warm, cold), 0.95 + 0.002 * level, 20.0),  # lowest level frozen
        (np.where(level < 19, warm, TFRZ), 0.95 + 0.002 * level, 20.0),
        (np.where((level >= 3) & (level < 6), cold, warm), 0.95 + 0.002 * level, 20.0),
        (np.where(level < 3, cold, warm), ramp, 6.0),  # frozen from the top
    ]:
        for share in (0.0, 0.5):
            cases.append(case(zwt, t, s, np.where(t <= TFRZ, share, 0.0), 0.45))
    return cases


def saturated_fraction_cases() -> list[dict]:
    """Saturated fraction of the surface with a frost table: the frost table above,
    between and below the perched and the main water table, and equal to either."""
    rng = np.random.default_rng(SEED + 13)
    cases = []
    for _ in range(120):
        depths = np.sort(rng.uniform(0.0, 9.0, 3))
        order = rng.permutation(3)
        frost_table, zwt_perched, zwt = (float(depths[j]) for j in order)
        if rng.random() < 0.2:
            zwt = float(rng.uniform(9.0, 80.0))
        cases.append(
            {
                "zwt": zwt,
                "wtfact": _pick(rng, (0.1, lambda: 0.0), (0.9, lambda: rng.uniform(0.0, 0.9))),
                "frost_table": frost_table,
                "zwt_perched": zwt_perched,
                "qflx_rain_plus_snomelt": _pick(
                    rng, (0.3, lambda: 0.0), (0.7, lambda: _log_uniform(rng, 1e-6, 3e-2, 1)[0])
                ),
            }
        )
    for frost_table, zwt_perched, zwt in [
        (1.0, 0.4, 3.0),  # perched table used
        (1.0, 0.4, 1.0),  # frost table at the water table: used
        (1.0, 1.0, 3.0),  # no perched zone
        (1.0, 0.4, 0.5),  # water table above the frost table
        (0.0, 0.0, 3.0),  # frozen from the surface
        (float(ZI[NLEVSOI - 1]), float(ZI[NLEVSOI - 1]), 3.0),  # unfrozen
        (1.0, 0.0, 3.0),  # perched to the surface
    ]:
        cases.append(
            {
                "zwt": zwt,
                "wtfact": 0.4,
                "frost_table": frost_table,
                "zwt_perched": zwt_perched,
                "qflx_rain_plus_snomelt": 1.0e-3,
            }
        )
    return cases


def perched_lateral_flow_cases() -> list[dict]:
    """Drainage of the perched saturated zone, at both model steps: frost tables at level
    interfaces and within levels, from the surface to below the bedrock; perched water
    tables above, at and below them, in the same level and several levels higher; slopes
    from 0.2 to 45 degrees; bedrock from the third level down; soils from sand to clay;
    liquid water of every kind.
    The drainage of a step is small beside what one level can give, so several levels give
    only where the perched water table lies a sliver above a level's bottom."""
    rng = np.random.default_rng(SEED + 14)
    cases = []

    def case(dtime, nbedrock, zwt, frost_table, zwt_perched, slope, liq, ice, props):
        return {
            "dtime": dtime,
            "nbedrock": int(nbedrock),
            "zwt": float(zwt),
            "frost_table": float(frost_table),
            "zwt_perched": float(zwt_perched),
            "topo_slope": float(slope),
            "h2osoi_liq": _levels(liq),
            "h2osoi_ice": _levels(ice),
            **{name: _levels(props[name]) for name in ("watsat", "hksat", "bsw", "sucsat")},
        }

    for i in range(300):
        props = _soil_properties(*_texture(rng))
        nbedrock = NLEVSOI if rng.random() < 0.4 else int(rng.integers(3, NLEVSOI + 1))
        k_frost = int(rng.integers(0, NLEVSOI))  # the frozen level (0-based)
        frost_table = _pick(
            rng,
            (0.7, lambda: ZI[k_frost]),
            (0.3, lambda: rng.uniform(0.0, ZI[-1])),
        )
        zwt_perched = _pick(
            rng,
            (0.15, lambda: frost_table),
            (0.55, lambda: rng.uniform(0.0, max(frost_table, 1e-6))),
            (0.1, lambda: ZI[int(rng.integers(0, k_frost + 1))]),
            # a sliver above an interface: the level holding it gives next to nothing
            (
                0.1,
                lambda: max(
                    ZI[int(rng.integers(1, k_frost + 2))] - 10.0 ** rng.uniform(-9, -6), 0.0
                ),
            ),
            (0.1, lambda: rng.uniform(frost_table, ZI[-1])),
        )
        cases.append(
            case(
                STEPS[i % 2], nbedrock, rng.uniform(0.0, 12.0), frost_table, zwt_perched,
                _log_uniform(rng, 0.2, 45.0, 1)[0],
                _column_water(rng, props["watsat"], nbedrock),
                _ice(rng, props["watsat"]), props,
            )
        )  # fmt: skip

    loam = _soil_properties(40.0, 20.0, 0.0)
    sand = _soil_properties(92.0, 3.0, 0.0)
    full = loam["watsat"] * DZ * 1000.0
    for dtime in STEPS:
        for nbedrock, frost_table, zwt_perched, slope, liq, props in [
            (NLEVSOI, ZI[8], 0.3, 2.0, 0.95 * full, loam),
            (NLEVSOI, ZI[8], ZI[8], 2.0, 0.95 * full, loam),  # no perched zone
            (NLEVSOI, ZI[8], ZI[7], 2.0, 0.95 * full, loam),  # one whole level
            (NLEVSOI, ZI[8], ZI[7] + 1e-9, 2.0, 0.95 * full, loam),  # all but nothing of it
            (NLEVSOI, ZI[8], 0.0, 2.0, 0.95 * full, loam),  # perched to the surface
            (NLEVSOI, 0.0, 0.0, 2.0, 0.95 * full, loam),  # frozen from the surface
            (NLEVSOI, ZI[19], ZI[19], 2.0, 0.95 * full, loam),  # unfrozen
            (6, ZI[8], 0.3, 2.0, 0.95 * full, loam),  # the frost table below the bedrock
            (6, ZI[4], 0.05, 2.0, 0.95 * full, loam),
            (NLEVSOI, ZI[12], 0.02, 45.0, 0.95 * full, sand),  # more than the zone holds
            (NLEVSOI, ZI[12], 0.02, 45.0, 0.02 * full, sand),  # from levels with little water
            (NLEVSOI, ZI[8], 0.3, 0.2, 0.95 * full, loam),  # nearly flat
            (NLEVSOI, ZI[8], ZI[6] - 1e-7, 30.0, 0.95 * full, sand),  # a sliver, then two levels
            (NLEVSOI, ZI[8], ZI[8] - 1e-9, 30.0, 0.95 * full, sand),  # a sliver only
            (NLEVSOI, ZI[8] + 0.02, ZI[8] + 0.01, 30.0, 0.95 * full, sand),  # within one level
        ]:
            cases.append(
                case(dtime, nbedrock, 6.0, frost_table, zwt_perched, slope, liq, 0.0, props)
            )
    return cases


def evaporation_split_cases() -> list[dict]:
    """The ground's water vapour flux divided into evaporation of liquid, sublimation, dew
    and frost: fluxes of both signs and none; a top level with liquid only, ice only, both
    and no water; sublimation larger than the ice of the level; the ground above, below and
    exactly at freezing; with and without a pond."""
    rng = np.random.default_rng(SEED + 15)
    cases = []
    for i in range(200):
        cases.append(
            {
                "dtime": STEPS[i % 2],
                "qflx_ev_snow": _pick(
                    rng,
                    (0.1, lambda: 0.0),
                    (0.55, lambda: _log_uniform(rng, 1e-8, 3e-4, 1)[0]),
                    (0.35, lambda: -_log_uniform(rng, 1e-8, 5e-5, 1)[0]),
                ),
                "h2osoi_liq_top": _pick(
                    rng, (0.3, lambda: 0.0), (0.7, lambda: rng.uniform(0, 9.0))
                ),
                "h2osoi_ice_top": _pick(
                    rng,
                    (0.3, lambda: 0.0),
                    (0.3, lambda: _log_uniform(rng, 1e-6, 1e-1, 1)[0]),
                    (0.4, lambda: rng.uniform(0.0, 8.0)),
                ),
                "t_grnd": _pick(
                    rng, (0.1, lambda: TFRZ), (0.9, lambda: rng.uniform(TFRZ - 20.0, TFRZ + 20.0))
                ),
                "frac_h2osfc": _pick(
                    rng,
                    (0.6, lambda: 0.0),
                    (0.3, lambda: rng.uniform(0.0, 1.0)),
                    (0.1, lambda: 1.0),
                ),
            }
        )
    return cases


def frozen_sequence_cases() -> list[dict]:
    """Sequences of a soil that freezes and thaws, the state carried from step to step, at
    both model steps (240 steps each). The temperature solution is stood for by a
    relaxation of every level toward a temperature given for each step,
    ``heat_rate exp(-z / heat_depth) (t_target(k) - t)``, applied before the phase change.
    The scenarios:

    1. a wet loam freezing from the top, then thawing from the top under rain: a perched
       water table forms on the frozen levels, drains and disappears;
    2. rain on frozen clay: little infiltration, a pond, runoff, then thaw;
    3. frozen below 0.5 m throughout, the levels above thawing and refreezing in cycles,
       with rain: the saturated fraction switches between the perched and the main water
       table;
    4. a nearly dry sand cooled far below freezing (the water stays supercooled) and
       warmed again;
    5. a saturated organic-rich soil freezing (ice to the pore space, ice runoff at the
       top level), with frost;
    6. frost and sublimation at the surface of a frozen soil for days, then dew;
    7. daily cycles across the freezing point in the top levels, with snowfall at night
       that melts by day, root uptake and evaporation;
    8. shallow bedrock with frozen levels above it, snow lying at the start, a thaw with
       rain on snow.
    """
    nsteps = 240
    k = np.arange(nsteps)
    zero = np.zeros(nsteps)
    loam = _soil_properties(40.0, 20.0, 0.0)
    sand = _soil_properties(92.0, 3.0, 0.0)
    clay = _soil_properties(10.0, 55.0, 0.0)
    peaty = _soil_properties(
        np.full(NLEVSOI, 30.0), np.full(NLEVSOI, 25.0), np.where(Z < 0.3, 0.7, 0.1)
    )
    cases = []
    for dtime in STEPS:
        hours = k * dtime / 3600.0
        day = 0.5 * (1.0 - np.cos(2.0 * np.pi * hours / 24.0))  # 0 at midnight, 1 at noon
        half = nsteps // 2
        scenarios = [
            # bedrock level, soil, (tkmg, tkdry), temperature (K), saturation, ice share of
            # the water, snow (kg/m2), slope, largest saturated fraction, heat depth (m),
            # relaxation per half hour at the surface, target temperature (K), rain, snow,
            # vapour flux, uptake, root depth (m)
            (NLEVSOI, loam, (3.0, 0.25), TFRZ + 1.0, 0.85, 0.0, 0.0, 8.0, 0.4, 0.5, 0.5,
             np.where(k < half, TFRZ - 12.0, TFRZ + 8.0),
             np.where(k >= half + 10, 3.0e-4, 0.0), zero, 1.0e-5 * day, zero, 0.5),
            (NLEVSOI, clay, (2.5, 0.2), np.where(Z < 0.6, TFRZ - 3.0, TFRZ + 1.0),
             np.where(Z < 0.6, 0.97, 0.7), np.where(Z < 0.6, 0.7, 0.0), 0.0, 0.5, 0.5, 0.4,
             0.3, np.where(k < half, TFRZ - 3.0, TFRZ + 10.0),
             np.where((k > 10) & (k < 60), 1.5e-3, 0.0) + np.where(k > half + 20, 2.0e-4, 0.0),
             zero, 5.0e-6 * day, zero, 0.5),
            (NLEVSOI, loam, (3.0, 0.25), np.where(Z < 0.5, TFRZ + 2.0, TFRZ - 2.0),
             np.where(Z < 0.5, 0.75, 0.95), np.where(Z < 0.5, 0.0, 0.8), 0.0, 15.0, 0.6,
             0.1, 0.6, TFRZ + 1.0 + 9.0 * np.sin(2.0 * np.pi * hours / 48.0),
             np.where(k % 40 < 8, 1.5e-3, 0.0), zero, 1.0e-5 * day, 1.0e-5 * day, 0.3),
            (NLEVSOI, sand, (4.0, 0.3), TFRZ + 0.5, 0.03, 0.0, 0.0, 5.0, 0.3, 0.5, 0.3,
             np.where(k < half, TFRZ - 25.0, TFRZ + 5.0), zero, zero, zero, zero, 0.5),
            (NLEVSOI, peaty, (1.5, 0.1), TFRZ + 0.5, 1.0, 0.0, 0.0, 1.0, 0.5, 0.3, 0.6,
             np.full(nsteps, TFRZ - 20.0), zero, zero, np.where(k > 30, -2.0e-5, 0.0), zero,
             0.5),
            (NLEVSOI, loam, (3.0, 0.25), TFRZ - 4.0, 0.6, 0.9, 0.0, 2.0, 0.4, 0.3, 0.2,
             TFRZ - 4.0 + 3.0 * np.sin(2.0 * np.pi * hours / 24.0), zero, zero,
             np.where(k < 150, 2.0e-5 * day + 2.0e-6, -3.0e-6), zero, 0.5),
            (NLEVSOI, loam, (3.0, 0.25), TFRZ + 0.3, 0.6, 0.0, 0.0, 3.0, 0.4, 0.08, 0.6,
             TFRZ + 12.0 * np.sin(2.0 * np.pi * (hours - 9.0) / 24.0), zero,
             np.where(day < 0.1, 4.0e-5, 0.0), 2.0e-5 * day - 2.0e-6, 3.0e-5 * day, 0.3),
            (7, loam, (3.0, 0.25), np.where(Z < 0.3, TFRZ - 2.0, TFRZ - 0.5), 0.96, 0.6, 6.0,
             10.0, 0.4, 0.3, 0.4, np.where(k < 30, TFRZ - 2.0, TFRZ + 9.0),
             np.where((k > 40) & (k < 90), 6.0e-4, 0.0), np.where(k < 20, 5.0e-5, 0.0),
             1.0e-5 * day, zero, 0.2),
        ]  # fmt: skip
        for (nbedrock, props, (tkmg, tkdry), t, s, share, snow0, slope, wtfact, heat_depth,
             heat_rate, t_target, rain, snow, vapour, uptake, root_depth) in scenarios:  # fmt: skip
            pores = props["watsat"] * DZ
            water = np.broadcast_to(s, NLEVSOI) * pores
            above = np.arange(NLEVSOI) < nbedrock
            fraction = np.exp(-Z / root_depth)
            micro_sigma = float(_micro_sigma(slope))
            cases.append(
                {
                    "dtime": dtime,
                    "nbedrock": nbedrock,
                    "nsteps": nsteps,
                    "wtfact": wtfact,
                    "topo_slope": slope,
                    "micro_sigma": micro_sigma,
                    "h2osfc_thresh": _pond_threshold(micro_sigma),
                    "h2osfc": 0.0,
                    "h2osno_no_layers": snow0,
                    "heat_depth": heat_depth,
                    # the same relaxation per unit time at both model steps
                    "heat_rate": float(1.0 - (1.0 - heat_rate) ** (dtime / 1800.0)),
                    **{name: _levels(props[name]) for name in ("watsat", "hksat", "bsw", "sucsat")},
                    "tkmg": _levels(tkmg),
                    "tkdry": _levels(tkdry),
                    "csol": _levels(2.2e6),
                    "t_soisno": _levels(t),
                    "h2osoi_liq": _levels(np.where(above, water * (1.0 - share) * 1000.0, 0.01)),
                    "h2osoi_ice": _levels(np.where(above, water * share * DENICE, 0.0)),
                    "root_fraction": _levels(fraction / fraction.sum()),
                    "qflx_liq_grnd": [float(x) for x in rain],
                    "qflx_snow_grnd": [float(x) for x in snow],
                    "qflx_ev": [float(x) for x in vapour],
                    "uptake": [float(x) for x in uptake],
                    "t_target": [float(x) for x in t_target],
                }
            )
    return cases


# ---------------------------------------------------------------------------
# Snow layers
# ---------------------------------------------------------------------------

NLEVSNO = 12
TFRZ = 273.15
SNW_RDS_MIN = 54.526


def _snow_limits() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CLM's default thickness limits of the 12 snow layers, from the top layer down (the
    bottom layer's largest thicknesses, unlimited in CLM, are left finite: they only guide
    the draws)."""
    dzmin, dzmax_l, dzmax_u = [0.010, 0.015], [0.03, 0.07], [0.02, 0.05]
    for j in range(2, NLEVSNO):
        dzmin.append(dzmax_u[j - 1] * 0.5)
        dzmax_u.append(2.0 * dzmax_u[j - 1] + 0.01)
        dzmax_l.append(dzmax_u[j] + dzmax_l[j - 1])
    return np.array(dzmin), np.array(dzmax_l), np.array(dzmax_u)


SNOW_DZMIN, SNOW_DZMAX_L, SNOW_DZMAX_U = _snow_limits()


def _snow_levels(top_down, n: int) -> list[float]:
    """CLM's 12 snow levels (j = -11 .. 0) from ``n`` layers listed from the top down: the
    top layer is level -n+1, the bottom layer level 0; zeros above the top layer."""
    out = np.zeros(NLEVSNO)
    if n:
        out[NLEVSNO - n :] = top_down
    return [float(v) for v in out]


def _snow_layers(rng, n: int, mode: str):
    """``n`` layers from the top down: thickness (m), ice and liquid water (kg/m2),
    temperature (K), grain radius (um). ``combine``: thicknesses about the smallest of
    each place; ``divide``: about the largest; ``mixed``: anything from 3 mm to 0.8 m.
    Bulk densities from 30 kg/m3 (lighter than CLM's 50) to 550; a third of the layers
    wet (at freezing); one layer in twelve with no more than 0.01 kg/m2 of ice."""
    k = np.arange(n)
    if mode == "combine":
        dz = SNOW_DZMIN[k] * _log_uniform(rng, 0.3, 3.0, n)
    elif mode == "divide":
        limit = np.where(k == n - 1, SNOW_DZMAX_L[k], SNOW_DZMAX_U[k])
        dz = np.minimum(limit * _log_uniform(rng, 0.5, 2.5, n), 3.0)
    else:
        dz = _log_uniform(rng, 0.003, 0.8, n)
    rho = _log_uniform(rng, 30.0, 550.0, n)
    wet = rng.random(n) < 0.3
    liq_frac = np.where(wet, rng.uniform(0.0, 0.15, n), 0.0)
    ice = rho * dz * (1.0 - liq_frac)
    liq = rho * dz * liq_frac
    tiny = rng.random(n) < 1.0 / 12.0
    ice = np.where(tiny, rng.uniform(0.0, 0.01, n), ice)
    t = np.where(wet, TFRZ, rng.uniform(235.0, TFRZ, n))
    rds = rng.uniform(SNW_RDS_MIN, 1500.0, n)
    return dz, ice, liq, t, rds


def _snow_case(rng, layers, frac_sno_eff: float, dtime: int) -> dict:
    """A case of the snow drivers: the pack (from the top down) and the column's snow
    diagnostics and top soil level."""
    dz, ice, liq, t, rds = layers
    n = len(dz)
    return {
        "snl": -n,
        "dtime": dtime,
        "h2osno_no_layers": 0.0 if n else float(rng.uniform(0.0, 5.0)),
        "snow_depth": float(np.sum(dz)) if n else float(rng.uniform(0.0, 0.009)),
        "frac_sno": float(min(1.0, frac_sno_eff + rng.uniform(0.0, 0.2))),
        "frac_sno_eff": frac_sno_eff,
        "int_snow": float(rng.uniform(0.0, 500.0)),
        "soil_liq": float(rng.uniform(0.0, 30.0)),
        "soil_ice": float(rng.choice([0.0, rng.uniform(0.0, 20.0)])),
        "dz": _snow_levels(dz, n),
        "h2osoi_ice": _snow_levels(ice, n),
        "h2osoi_liq": _snow_levels(liq, n),
        "t_soisno": _snow_levels(t, n),
        "snw_rds": _snow_levels(rds, n),
    }


def _frac_sno_eff(rng) -> float:
    """1 (the covered fraction of CLM's use_subgrid_fluxes = .false., the model's choice) for
    half of the draws, otherwise from 0.2 to 1."""
    return 1.0 if rng.random() < 0.5 else float(rng.uniform(0.2, 1.0))


def _edge_packs() -> list[tuple]:
    """Hand-picked packs (from the top down) at the edges of combining and dividing."""
    cold, wet = 260.0, TFRZ
    packs = [
        # one layer with almost no ice: its water goes to the soil
        ([0.02], [0.008], [0.5], [wet], [100.0]),
        # the bottom layer almost without ice, the others ordinary
        (
            [0.03, 0.04, 0.02],
            [6.0, 8.0, 0.009],
            [0.0, 0.2, 0.3],
            [cold, 265.0, wet],
            [80.0, 150.0, 300.0],
        ),
        # every layer almost without ice: the pack is gone, nothing left
        ([0.01, 0.01], [0.005, 0.004], [0.0, 0.0], [cold, cold], [60.0, 60.0]),
        # the whole pack under 1 cm
        ([0.004, 0.005], [1.0, 1.2], [0.0, 0.0], [cold, cold], [60.0, 70.0]),
        # the whole pack lighter than 50 kg/m3
        ([0.03, 0.05], [1.0, 1.5], [0.0, 0.0], [cold, cold], [60.0, 70.0]),
        # two layers, the top one thin: combined, one layer left
        ([0.004, 0.05], [1.0, 12.0], [0.0, 0.0], [250.0, 268.0], [60.0, 400.0]),
        # three layers, the middle one thin: the thinner neighbour wins
        (
            [0.03, 0.005, 0.06],
            [6.0, 1.5, 14.0],
            [0.0, 0.0, 0.5],
            [255.0, 262.0, wet],
            [60.0, 120.0, 500.0],
        ),
        (
            [0.06, 0.005, 0.03],
            [14.0, 1.5, 6.0],
            [0.0, 0.0, 0.0],
            [255.0, 262.0, 266.0],
            [60.0, 120.0, 500.0],
        ),
        # twelve thin layers
        (
            list(SNOW_DZMIN * 0.6),
            list(SNOW_DZMIN * 0.6 * 200.0),
            [0.0] * 12,
            [cold] * 12,
            [100.0] * 12,
        ),
        # one deep layer: split down to several layers
        ([0.5], [100.0], [0.0], [265.0], [200.0]),
        ([1.2], [300.0], [10.0], [wet], [600.0]),
        ([3.0], [900.0], [0.0], [250.0], [300.0]),
        # a cold top over a warm bottom: the split extrapolates the temperature gradient
        ([0.02, 0.2], [4.0, 50.0], [0.0, 0.0], [240.0, 272.9], [60.0, 300.0]),
        ([0.02, 0.2], [4.0, 50.0], [0.0, 0.0], [240.0, 260.0], [60.0, 300.0]),
        # twelve layers, all too thick: no more splits possible
        (
            list(SNOW_DZMAX_U * 1.5),
            list(SNOW_DZMAX_U * 1.5 * 300.0),
            [0.0] * 12,
            [cold] * 12,
            [100.0] * 12,
        ),
    ]
    return [tuple(np.array(x, dtype=float) for x in p) for p in packs]


def _snow_restructure_cases(mode: str, seed: int, n_cases: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    cases = []
    for i in range(n_cases):
        n = int(rng.choice(np.arange(NLEVSNO + 1), p=np.r_[0.04, np.full(NLEVSNO, 0.96 / NLEVSNO)]))
        dtime = STEPS[i % 2]
        cases.append(_snow_case(rng, _snow_layers(rng, n, mode), _frac_sno_eff(rng), dtime))
    for pack in _edge_packs():
        for fse in (1.0, 0.6):
            cases.append(_snow_case(rng, pack, fse, STEPS[0]))
    return cases


def snow_combine_cases() -> list[dict]:
    """Combining snow layers: packs of 0 to 12 layers with thicknesses about the smallest
    of each place, light layers, layers almost without ice (also at the bottom and at the
    top), packs too thin or too light as a whole; covered fractions of 1 and below; both
    model steps; the hand-picked packs of ``_edge_packs``."""
    return _snow_restructure_cases("combine", SEED + 300, 400)


def snow_divide_cases() -> list[dict]:
    """Dividing snow layers: packs of 1 to 12 layers with thicknesses about the largest of
    each place (bottom and upper), deep single layers, twelve thick layers; covered
    fractions of 1 and below."""
    return _snow_restructure_cases("divide", SEED + 301, 400)


def snow_restructure_cases() -> list[dict]:
    """Combining, dividing and zeroing in CLM's order on packs of every kind (3 mm to
    0.8 m layers)."""
    return _snow_restructure_cases("mixed", SEED + 302, 400)


def snow_capping_cases() -> list[dict]:
    """Capping: packs whose snow water is about 10 000 mm (from 9 000 to 12 000), most of
    it in the bottom layer; a bottom layer of mostly liquid water (ice density under 1
    kg/m3, its thickness kept); the bottom layer smaller than the excess (0.1 % of it
    kept); no layers (not capped)."""
    rng = np.random.default_rng(SEED + 303)
    cases = []
    for i in range(200):
        n = int(rng.integers(1, NLEVSNO + 1))
        dz, ice, liq, t, rds = _snow_layers(rng, n, "mixed")
        ice[-1] = rng.uniform(8000.0, 12500.0)
        liq[-1] = rng.choice([0.0, rng.uniform(0.0, 500.0)])
        dz[-1] = ice[-1] / rng.uniform(250.0, 550.0)
        cases.append(_snow_case(rng, (dz, ice, liq, t, rds), 1.0, STEPS[i % 2]))
    edges = [
        ([30.0], [0.5], [10500.0], [TFRZ], [300.0]),  # mostly liquid
        (
            [0.1, 0.2],
            [9995.0, 50.0],
            [0.0, 0.0],
            [260.0, 262.0],
            [300.0, 300.0],
        ),  # the bottom layer too small
        ([20.0], [10000.0], [0.0], [260.0], [300.0]),  # exactly at the cap
    ]
    for pack in edges:
        cases.append(_snow_case(rng, tuple(np.array(x) for x in pack), 1.0, STEPS[0]))
    cases.append(_snow_case(rng, (np.zeros(0),) * 5, 1.0, STEPS[0]) | {"h2osno_no_layers": 12000.0})
    return [
        {
            k: c[k]
            for k in (
                "snl",
                "dtime",
                "h2osno_no_layers",
                "dz",
                "h2osoi_ice",
                "h2osoi_liq",
                "t_soisno",
                "snw_rds",
            )
        }
        for c in cases
    ]


def snow_initialize_cases() -> list[dict]:
    """The first snow layer: snow without layers whose covered depth is about 1 cm (both
    sides), the air above and below freezing; columns that already have layers (no
    change)."""
    rng = np.random.default_rng(SEED + 304)
    cases = []
    for i in range(300):
        has_layers = rng.random() < 0.15
        if has_layers:
            n = int(rng.integers(1, NLEVSNO + 1))
            dz, ice, liq, t, rds = _snow_layers(rng, n, "mixed")
            h2osno = 0.0
            depth = float(np.sum(dz))
        else:
            n = 0
            dz = ice = liq = t = rds = np.zeros(0)
            h2osno = float(rng.uniform(0.0, 30.0))
            depth = float(0.01 * _log_uniform(rng, 0.3, 5.0, 1)[0])
        cases.append(
            {
                "snl": -n,
                "h2osno_no_layers": h2osno,
                "snow_depth": depth,
                "frac_sno_eff": _frac_sno_eff(rng),
                "forc_t": float(rng.uniform(250.0, 285.0)),
                "snomelt_accum": float(rng.uniform(0.0, 0.5)),
                "dz": _snow_levels(dz, n),
                "h2osoi_ice": _snow_levels(ice, n),
                "h2osoi_liq": _snow_levels(liq, n),
                "t_soisno": _snow_levels(t, n),
                "snw_rds": _snow_levels(rds, n),
            }
        )
    zeros = _snow_levels([], 0)
    for depth, fse in ((0.01, 1.0), (0.0099999, 1.0), (0.02, 0.5), (0.0199, 0.5)):
        cases.append(
            {
                "snl": 0,
                "h2osno_no_layers": 3.0,
                "snow_depth": depth,
                "frac_sno_eff": fse,
                "forc_t": TFRZ,
                "snomelt_accum": 0.1,
                "dz": zeros,
                "h2osoi_ice": zeros,
                "h2osoi_liq": zeros,
                "t_soisno": zeros,
                "snw_rds": zeros,
            }
        )
    return cases


def snow_new_density_cases() -> list[dict]:
    """Density of new snow: air from -73 C to +22 C, calm (the wind term only above
    0.1 m/s) to stormy; the thresholds of the formula (+2 C, -15 C, -57.55 C) and of the
    wind exactly."""
    rng = np.random.default_rng(SEED + 305)
    n = N_RANDOM
    forc_t = rng.uniform(200.0, 295.0, n)
    wind = np.where(rng.random(n) < 0.3, 0.0, rng.uniform(0.0, 25.0, n))
    cases = [{"forc_t": float(a), "forc_wind": float(b)} for a, b in zip(forc_t, wind)]
    for t in (TFRZ + 2.0, TFRZ - 15.0, TFRZ - 57.55, 200.0):
        for w in (0.0, 0.1, 0.1000001, 5.0):
            cases.append({"forc_t": t, "forc_wind": w})
    return cases


def _pack_levels(layers, n: int) -> dict:
    dz, ice, liq, t, rds = layers
    return {
        "dz": _snow_levels(dz, n),
        "h2osoi_ice": _snow_levels(ice, n),
        "h2osoi_liq": _snow_levels(liq, n),
        "t_soisno": _snow_levels(t, n),
        "snw_rds": _snow_levels(rds, n),
    }


def _layer_count(rng) -> int:
    return int(rng.choice(np.arange(NLEVSNO + 1), p=np.r_[0.25, np.full(NLEVSNO, 0.75 / NLEVSNO)]))


def snow_new_snow_cases() -> list[dict]:
    """New snow: bare ground with and without snowfall, snow without layers, packs of 1 to
    12 layers; melt in the step before (the depletion curve) or none; light to heavy
    snowfall (to 20 mm in a step), cold to warm air, calm to windy; integrated snowfall
    below and above the snow there (it is raised to it) and above ``int_snow_max``; the
    shape ``n_melt`` of smooth (10 m) to rough (300 m) terrain; covered fractions near 1."""
    rng = np.random.default_rng(SEED + 306)
    cases = []
    for i in range(500):
        n = _layer_count(rng)
        layers = _snow_layers(rng, n, "mixed")
        if n:
            h2osno, depth = 0.0, float(np.sum(layers[0]))
        else:
            h2osno = float(rng.choice([0.0, rng.uniform(0.0, 30.0)]))
            depth = h2osno / rng.uniform(60.0, 200.0)
        total = h2osno + float(np.sum(layers[1]) + np.sum(layers[2]))
        frac = 0.0 if total == 0.0 else float(rng.choice([rng.uniform(0.05, 1.0), 1.0 - 1e-9]))
        dtime = STEPS[i % 2]
        cases.append(
            {
                "snl": -n,
                "dtime": dtime,
                "h2osno_no_layers": h2osno,
                "snow_depth": depth,
                "frac_sno": frac,
                "int_snow": float(total * rng.uniform(0.5, 3.0) + rng.choice([0.0, 2500.0])),
                "snomelt_accum": float(rng.uniform(0.0, 0.5)),
                "qflx_snow_grnd": float(
                    0.0 if rng.random() < 0.3 else _log_uniform(rng, 1e-7, 20.0 / dtime, 1)[0]
                ),
                "qflx_snow_drain": float(0.0 if rng.random() < 0.5 else rng.uniform(0.0, 1e-3)),
                "forc_t": float(rng.uniform(240.0, 280.0)),
                "forc_wind": float(rng.choice([0.0, rng.uniform(0.0, 15.0)])),
                "n_melt": float(200.0 / max(10.0, rng.uniform(0.0, 300.0))),
                **_pack_levels(layers, n),
            }
        )
    return cases


def snow_water_cases() -> list[dict]:
    """Water through the snow: packs of 0 to 12 layers, dry and wet, some layers dense
    enough (to 900 kg/m3) to block percolation; frost, sublimation, rain, dew and
    evaporation at the top (sublimation and evaporation at most nine tenths of what the top
    layer holds, and exactly all of it in some cases, which CLM truncates to zero); covered
    fractions of 1 and below; columns without layers with and without snow left."""
    rng = np.random.default_rng(SEED + 307)
    cases = []
    for i in range(500):
        n = _layer_count(rng)
        dz, ice, liq, t, rds = _snow_layers(rng, n, "mixed")
        if n:
            dense = rng.random(n) < 0.15
            ice = np.where(dense, dz * rng.uniform(860.0, 900.0, n), ice)
            soak = rng.random(n) < 0.4
            liq = np.where(soak, dz * rng.uniform(0.0, 120.0, n), liq)
            t = np.where(liq > 0.0, TFRZ, t)
        dtime = STEPS[i % 2]
        fse = _frac_sno_eff(rng)
        ice_top = ice[0] if n else 0.0
        liq_top = liq[0] if n else 0.0
        rain = float(0.0 if rng.random() < 0.4 else rng.uniform(0.0, 3e-3))
        liqdew = float(0.0 if rng.random() < 0.6 else rng.uniform(0.0, 5e-5))
        soliddew = float(0.0 if rng.random() < 0.6 else rng.uniform(0.0, 5e-5))
        exact = rng.random() < 0.1
        if exact and n and ice_top > 0.0 and liq_top > 0.0:
            # all of the top layer's ice and liquid leaves: CLM truncates the round-off
            soliddew, rain, liqdew = 0.0, 0.0, 0.0
            solidevap = ice_top / (fse * dtime)
            liqevap = liq_top / (fse * dtime)
        else:
            solidevap = float(rng.uniform(0.0, 0.9)) * (ice_top / (fse * dtime) + soliddew)
            liqevap = float(rng.uniform(0.0, 0.9)) * (liq_top / (fse * dtime) + rain + liqdew)
            if rng.random() < 0.5:
                solidevap = 0.0
            if rng.random() < 0.5:
                liqevap = 0.0
        h2osno = 0.0 if n else float(rng.choice([0.0, rng.uniform(0.0, 10.0)]))
        cases.append(
            {
                "snl": -n,
                "dtime": dtime,
                "h2osno_no_layers": h2osno,
                "snow_depth": float(np.sum(dz)) if n else h2osno / 100.0,
                "frac_sno": float(min(1.0, fse + rng.uniform(0.0, 0.2))),
                "frac_sno_eff": fse,
                "int_snow": float(rng.uniform(0.0, 500.0)),
                "qflx_soliddew_to_top_layer": soliddew,
                "qflx_solidevap_from_top_layer": float(solidevap),
                "qflx_liq_grnd": rain,
                "qflx_liqdew_to_top_layer": liqdew,
                "qflx_liqevap_from_top_layer": float(liqevap),
                "qflx_snow_drain": float(
                    0.0 if n == 0 or rng.random() < 0.5 else rng.uniform(0, 1e-4)
                ),
                "qflx_snomelt": float(0.0 if n or rng.random() < 0.5 else rng.uniform(0, 1e-3)),
                **_pack_levels((dz, ice, liq, t, rds), n),
            }
        )
    return cases


def snow_compaction_cases() -> list[dict]:
    """Compaction: packs of 1 to 12 layers (and none); light to dense layers, cold to
    melting; saturated layers and layers with no more than 0.1 kg/m2 of ice (not
    compacted, and stopping the wind drift below); melting layers whose ice fraction fell
    since the start of the step; calm to stormy wind (drift only where the snow is light
    enough); covered fractions of 1 and below."""
    rng = np.random.default_rng(SEED + 308)
    cases = []
    for i in range(500):
        n = int(rng.integers(0, NLEVSNO + 1)) if i % 10 else 0
        dz, ice, liq, t, rds = _snow_layers(rng, n, "mixed")
        if n:
            saturated = rng.random(n) < 0.08
            mass = dz * rng.uniform(0.9995, 1.0, n)
            ice = np.where(saturated, mass * 917.0 * 0.95, ice)
            liq = np.where(saturated, (mass - ice / 917.0) * 1000.0, liq)
            poor = rng.random(n) < 0.08
            ice = np.where(poor, rng.uniform(0.0, 0.1, n), ice)
        water = ice + liq
        fi = np.where(water > 0.0, ice / np.where(water > 0.0, water, 1.0), 0.0)
        melting = (rng.random(n) < 0.3) & (t >= TFRZ - 1e-9) if n else np.zeros(0, bool)
        frac_iceold = np.where(melting, np.minimum(1.0, fi + rng.uniform(0.0, 0.2, n)), fi)
        imelt = np.where(melting, 1, np.where(rng.random(n) < 0.1, 2, 0)) if n else np.zeros(0)
        cases.append(
            {
                "snl": -n,
                "dtime": STEPS[i % 2],
                "frac_sno_eff": _frac_sno_eff(rng),
                "forc_wind": float(rng.choice([0.0, rng.uniform(0.0, 25.0)])),
                **_pack_levels((dz, ice, liq, t, rds), n),
                "frac_iceold": _snow_levels(frac_iceold, n),
                "imelt": [int(v) for v in _snow_levels(imelt, n)],
            }
        )
    return cases


HARNESS_WATSAT = 0.45  # HarnessColumnMod's soil


def _snow_heat_pack(rng, n: int):
    """``n`` layers from the top down for the heat drivers: dry and cold, wet at freezing,
    or warmed or cooled past freezing by the temperature solution (to melt or refreeze)."""
    dz, ice, liq, t, rds = _snow_layers(rng, n, "mixed")
    kind = rng.integers(4, size=n)
    t = np.where(kind == 0, t, np.where(kind == 1, TFRZ, t))
    t = np.where(kind == 2, TFRZ + rng.uniform(0.0, 3.0, n), t)  # warmed: melts if ice
    t = np.where(kind == 3, TFRZ - rng.uniform(0.0, 3.0, n), t)  # cooled: refreezes liquid
    liq = np.where((kind == 3) & (rng.random(n) < 0.7), dz * rng.uniform(1.0, 60.0, n), liq)
    ice = np.where(rng.random(n) < 0.05, 0.0, ice)  # a layer without ice
    return dz, ice, liq, t


def _soil_heat_levels(rng):
    t = _temperature_profile(rng)
    liq, ice = _frozen_water(rng, np.full(NLEVSOI, HARNESS_WATSAT), t)
    return t, liq, ice


def snow_therm_prop_cases() -> list[dict]:
    """Thermal properties with snow layers: packs of 0 to 12 layers, densities from 30 to
    550 kg/m3 (both sides of Sturm's 156 kg/m3), covered fractions of 1 and below; soil
    levels frozen, thawed and mixed."""
    rng = np.random.default_rng(SEED + 309)
    cases = []
    for i in range(400):
        n = int(rng.integers(0, NLEVSNO + 1))
        dz, ice, liq, t = _snow_heat_pack(rng, n)
        ts, ls, is_ = _soil_heat_levels(rng)
        cases.append(
            {
                "snl": -n,
                "frac_sno_eff": _frac_sno_eff(rng),
                "h2osfc": float(rng.choice([0.0, rng.uniform(0.0, 50.0)])),
                "dz": _snow_levels(dz, n),
                "t_soisno": _snow_levels(t, n) + [float(v) for v in ts],
                "h2osoi_liq": _snow_levels(liq, n) + [float(v) for v in ls],
                "h2osoi_ice": _snow_levels(ice, n) + [float(v) for v in is_],
            }
        )
    return cases


def snow_phase_change_cases() -> list[dict]:
    """The phase change with snow layers: layers that melt in part or wholly, refreeze in
    part or wholly, or are left; the top layer with and without a surface feedback
    (``dhsdT``); covered fractions of 1 and below and a pond beside the snow; the soil
    levels under the snow freezing and thawing; the factor ``fact`` from the layers' heat
    capacity times 0.2 to 5 (small and large heat left over)."""
    rng = np.random.default_rng(SEED + 310)
    cases = []
    for i in range(500):
        n = int(rng.integers(0, NLEVSNO + 1)) if i % 8 else int(rng.integers(1, 3))
        dz, ice, liq, t = _snow_heat_pack(rng, n)
        ts, ls, is_ = _soil_heat_levels(rng)
        dtime = STEPS[i % 2]
        fse = _frac_sno_eff(rng)
        cv_snow = np.maximum(1e-6, (4188.0 * liq + 2117.27 * ice) / fse)
        fact_snow = dtime / cv_snow * _log_uniform(rng, 0.2, 5.0, n)
        cv_soil = 2.2e6 * (1.0 - HARNESS_WATSAT) * DZ + 2117.27 * is_ + 4188.0 * ls
        fact_soil = dtime / cv_soil * _log_uniform(rng, 0.5, 2.0, NLEVSOI)
        cases.append(
            {
                "snl": -n,
                "dtime": dtime,
                "dhsdT": float(rng.choice([0.0, rng.uniform(-40.0, 0.0)])),
                "frac_sno_eff": fse,
                "frac_h2osfc": float(
                    rng.choice([0.0, 0.0, rng.uniform(0.0, min(0.3, 1.0 - fse + 0.3))])
                ),
                "snomelt_accum": float(rng.uniform(0.0, 0.3)),
                "dz": _snow_levels(dz, n),
                "t_soisno": _snow_levels(t, n) + [float(v) for v in ts],
                "h2osoi_liq": _snow_levels(liq, n) + [float(v) for v in ls],
                "h2osoi_ice": _snow_levels(ice, n) + [float(v) for v in is_],
                "fact": _snow_levels(fact_snow, n) + [float(v) for v in fact_soil],
            }
        )
    return cases


def snow_evaporation_split_cases() -> list[dict]:
    """The vapour flux of a column with snow layers: evaporation, sublimation, dew and
    frost; demand below and above the top layer's water (CTSM 5.4's limit), a top layer
    without liquid or without ice; covered fractions of 1 and below."""
    rng = np.random.default_rng(SEED + 311)
    cases = []
    for i in range(N_RANDOM):
        dtime = STEPS[i % 2]
        liq = float(rng.choice([0.0, rng.uniform(0.0, 5.0)]))
        ice = float(rng.choice([0.0, rng.uniform(0.0, 20.0)]))
        fse = _frac_sno_eff(rng)
        limit = (ice + liq) / (fse * dtime)
        ev = float(rng.choice([-1.0, 1.0]) * max(limit, 1e-6) * rng.uniform(0.0, 2.0))
        cases.append(
            {
                "dtime": dtime,
                "qflx_ev_snow": ev,
                "qflx_evap_soi": ev * fse,
                "h2osoi_liq_top": liq,
                "h2osoi_ice_top": ice,
                "t_grnd": float(rng.uniform(TFRZ - 10.0, TFRZ + 3.0)),
                "frac_sno_eff": fse,
                "htvp": float(rng.choice([2.501e6, 2.8347e6])),
            }
        )
    return cases


SEQUENCE_STEPS = 240  # the sequence driver's longest run (max_steps)


def snow_sequence_cases() -> list[dict]:
    """Snow over days, CLM's routines in CLM's order: accumulation on bare ground in the
    cold, a pack growing to many layers, rain on snow, a pack cooled and warmed by the day
    (melt by day, refreezing at night), spring melt down to bare ground, sublimation and
    frost; light to heavy snowfall, calm to windy. The temperature solution is stood for by
    a relaxation of each level toward a given temperature (``kappa`` of the step)."""
    rng = np.random.default_rng(SEED + 312)
    cases = []
    kinds = ("accumulate", "deep", "rain", "diurnal", "spring", "dry")
    for i in range(24):
        kind = kinds[i % len(kinds)]
        dtime = STEPS[i % 2]
        nsteps = (
            int(rng.integers(120, SEQUENCE_STEPS + 1))
            if dtime == 1800
            else int(rng.integers(60, 121))
        )
        hours = np.arange(SEQUENCE_STEPS) * dtime / 3600.0
        day = np.sin(2.0 * np.pi * (hours - 9.0) / 24.0)
        if kind in ("accumulate", "deep", "dry"):
            n = 0 if kind == "accumulate" else int(rng.integers(3, NLEVSNO + 1))
            target = TFRZ - rng.uniform(3.0, 15.0) + rng.uniform(1.0, 5.0) * day
        elif kind == "rain":
            n = int(rng.integers(2, 8))
            target = TFRZ + rng.uniform(-1.0, 1.5) + 1.0 * day
        elif kind == "diurnal":
            n = int(rng.integers(2, 10))
            target = TFRZ - 1.0 + rng.uniform(3.0, 8.0) * day
        else:  # spring
            n = int(rng.integers(2, 6))
            target = TFRZ + rng.uniform(1.0, 4.0) + 3.0 * day + hours * 0.02
        snowing = rng.random(SEQUENCE_STEPS) < (0.5 if kind in ("accumulate", "deep") else 0.1)
        snowfall = np.where(snowing, _log_uniform(rng, 1e-5, 2e-3, SEQUENCE_STEPS), 0.0)
        if kind in ("spring", "rain"):
            snowfall = snowfall * 0.2
        raining = rng.random(SEQUENCE_STEPS) < (0.4 if kind == "rain" else 0.05)
        rain = np.where(
            raining & (target > TFRZ - 1.0), rng.uniform(0.0, 2e-3, SEQUENCE_STEPS), 0.0
        )
        evap = np.where(day > 0.0, 1.0, -0.3) * rng.uniform(0.0, 3e-5, SEQUENCE_STEPS)
        if kind == "dry":
            evap = np.abs(evap) * 3.0
        if n:
            dz, ice, liq, t, rds = _snow_layers(rng, n, "mixed")
            dz = np.maximum(dz, SNOW_DZMIN[:n] * 1.2)
            rho = rng.uniform(80.0, 400.0, n)
            ice, liq = rho * dz, np.zeros(n)
            t = np.minimum(t, TFRZ - 0.5)
            pack = {
                "h2osno_no_layers": 0.0,
                "snow_depth": float(np.sum(dz)),
                "frac_sno": 1.0,
                "int_snow": float(np.sum(ice) * rng.uniform(1.0, 2.0)),
            }
        else:
            dz = ice = liq = t = rds = np.zeros(0)
            pack = {"h2osno_no_layers": 0.0, "snow_depth": 0.0, "frac_sno": 0.0, "int_snow": 0.0}
        ts = np.minimum(_temperature_profile(rng), TFRZ + 3.0)
        ls, is_ = _frozen_water(rng, np.full(NLEVSOI, HARNESS_WATSAT), ts)
        z = Z
        kappa = np.concatenate([np.full(NLEVSNO, 0.25), 0.15 * np.exp(-z / 0.3)])
        cases.append(
            {
                "snl": -n,
                "dtime": dtime,
                "nsteps": nsteps,
                **pack,
                "snomelt_accum": 0.0,
                "n_melt": float(200.0 / max(10.0, rng.uniform(0.0, 100.0))),
                **_pack_levels((dz, ice, liq, t, rds), n),
                "t_soil": [float(v) for v in ts],
                "liq_soil": [float(v) for v in ls],
                "ice_soil": [float(v) for v in is_],
                "kappa": [float(v) for v in kappa],
                "qflx_snow_grnd": [float(v) for v in snowfall],
                "qflx_liq_grnd": [float(v) for v in rain],
                "forc_t": [float(v) for v in target + rng.uniform(-1.0, 1.0, SEQUENCE_STEPS)],
                "forc_wind": [float(v) for v in rng.uniform(0.0, 12.0, SEQUENCE_STEPS)],
                "qflx_evap": [float(v) for v in evap],
                "t_target": [float(v) for v in target],
            }
        )
    return cases


def write_snicar_tables(path: Path) -> None:
    """SNICAR's tables for the harness's albedo drivers, from the model's copy of CLM's
    files (``clm_ml/data/snicar.nc``), in the order and layout the drivers read them."""
    import netCDF4

    data = Path(__file__).resolve().parents[3] / "src" / "clm_ml" / "data" / "snicar.nc"
    names = (
        "flx_wgt_dir5_mlw", "flx_wgt_dif5_mlw", "ss_alb_ice_pic16_dir_mlw",
        "ss_alb_ice_pic16_dif_mlw", "ext_cff_mss_ice_pic16_dir_mlw",
        "ext_cff_mss_ice_pic16_dif_mlw", "tau", "kappa", "drdsdt0",
    )  # fmt: skip
    with netCDF4.Dataset(data) as ds, open(path, "w") as f:
        for name in names:
            values = np.asarray(ds[name][:], dtype=np.float64).ravel()  # Fortran's layout
            f.write(f"{name} {values.size}\n")
            f.write("\n".join(repr(float(v)) for v in values) + "\n")


def _snicar_pack(rng, n: int):
    """``n`` layers from the top down for SNICAR: water, liquid and integer grain radii."""
    ice = _log_uniform(rng, 0.5, 80.0, n)
    liq = np.where(rng.random(n) < 0.3, rng.uniform(0.0, 5.0, n), 0.0)
    rds = rng.integers(30, 1501, n)
    rds = np.where(rng.random(n) < 0.3, rng.integers(54, 200, n), rds)
    return ice, liq, rds


def snow_snicar_cases() -> list[dict]:
    """SNICAR-AD: packs of 1 to 12 layers (light to heavy, wet and dry, fine to coarse
    grains: 30 to 1500 um), snow without layers (one layer of the smallest grains), sun from
    near the horizon (below 15 degrees, the near-infrared correction) to overhead, direct
    and diffuse light, dark to bright ground below; too little snow (the ground's albedo)."""
    rng = np.random.default_rng(SEED + 313)
    cases = []
    for i in range(400):
        n = int(rng.integers(0, NLEVSNO + 1))
        ice, liq, rds = _snicar_pack(rng, n)
        total = float(np.sum(ice) + np.sum(liq)) if n else float(rng.uniform(0.01, 10.0))
        if i % 50 == 7:
            n, ice, liq, rds, total = 0, np.zeros(0), np.zeros(0), np.zeros(0, int), 1e-31
        cases.append(
            {
                "snl": -n,
                "flg_slr": 1 + i % 2,
                "coszen": float(rng.choice([rng.uniform(0.02, 0.2588), rng.uniform(0.2588, 1.0)])),
                "h2osno_total": total,
                "albsfc": [float(v) for v in rng.uniform(0.05, 0.4, 2)],
                "h2osoi_liq": _snow_levels(liq, n),
                "h2osoi_ice": _snow_levels(ice, n),
                "snw_rds": [int(v) for v in _snow_levels(rds, n)],
            }
        )
    return cases


def snow_ground_albedo_cases() -> list[dict]:
    """The ground's albedo with snow and the sunlight absorbed in each layer: covered
    fractions from small to 1, packs of 0 to 12 layers shallower and deeper than 10 cm (CLM's
    rule for shallow snow), direct and diffuse light reaching the ground."""
    rng = np.random.default_rng(SEED + 314)
    cases = []
    for i in range(300):
        n = int(rng.integers(0, NLEVSNO + 1))
        ice, liq, rds = _snicar_pack(rng, n)
        total = float(np.sum(ice) + np.sum(liq)) if n else float(rng.uniform(0.01, 10.0))
        soil = rng.uniform(0.05, 0.35, 2)
        cases.append(
            {
                "snl": -n,
                "coszen": float(rng.uniform(0.05, 1.0)),
                "h2osno_total": total,
                "frac_sno": float(rng.choice([1.0, rng.uniform(0.05, 1.0)])),
                "snow_depth": float(rng.choice([rng.uniform(0.01, 0.1), rng.uniform(0.1, 2.0)])),
                "albsod": [float(v) for v in soil],
                "albsoi": [float(v) for v in soil * rng.uniform(0.9, 1.1, 2)],
                "h2osoi_liq": _snow_levels(liq, n),
                "h2osoi_ice": _snow_levels(ice, n),
                "snw_rds": [int(v) for v in _snow_levels(rds, n)],
                "trd": [float(v) for v in rng.uniform(0.0, 400.0, 2)],
                "tri": [float(v) for v in rng.uniform(0.0, 150.0, 2)],
            }
        )
    return cases


def snow_grain_growth_cases() -> list[dict]:
    """Grain growth: packs of 1 to 12 layers (and none: snow without layers), cold to
    melting, steep and gentle temperature gradients, light to dense snow (both ends of the
    table), wet layers, new snow on the top layer and refreezing (also more than the layer
    holds: CLM's renormalization), warm and cold air for the fresh radius."""
    rng = np.random.default_rng(SEED + 315)
    cases = []
    for i in range(400):
        n = int(rng.integers(0, NLEVSNO + 1)) if i % 10 else 0
        dz, ice, liq, t, rds = _snow_layers(rng, n, "mixed")
        if n:
            t = np.where(rng.random(n) < 0.2, rng.uniform(200.0, 230.0, n), t)
            ice = np.maximum(ice, 0.05)
        water = ice + liq
        frz = np.where(rng.random(n) < 0.3, water / STEPS[i % 2] * rng.uniform(0.0, 1.2, n), 0.0)
        cases.append(
            {
                "snl": -n,
                "dtime": STEPS[i % 2],
                "frac_sno_eff": _frac_sno_eff(rng),
                "qflx_snow_grnd": float(rng.choice([0.0, rng.uniform(0.0, 2e-3)])),
                "forc_t": float(rng.uniform(TFRZ - 40.0, TFRZ + 5.0)),
                "h2osno_no_layers": (
                    float(rng.choice([0.0, rng.uniform(0.0, 5.0)])) if n == 0 else 0.0
                ),
                "t_soil_top": float(rng.uniform(TFRZ - 10.0, TFRZ + 5.0)),
                "dz": _snow_levels(dz, n),
                "h2osoi_ice": _snow_levels(ice, n),
                "h2osoi_liq": _snow_levels(liq, n),
                "t_soisno": _snow_levels(t, n),
                "snw_rds": _snow_levels(rds, n),
                "qflx_snofrz_lyr": _snow_levels(frz, n),
            }
        )
    return cases


def monin_obukhov_ini_cases() -> list[dict]:
    """First guess of the Obukhov length: wind from calm to strong, virtual temperature
    differences from very unstable to very stable (with 0, neutral), reference heights and
    roughness lengths of bare soil to forests, CLM5's and CTSM 6.0's ``zetamaxstable``."""
    rng = np.random.default_rng(SEED + 316)
    n = N_RANDOM
    zldis = _log_uniform(rng, 1.0, 100.0, n)
    z0m = np.minimum(_log_uniform(rng, 1.0e-5, 2.0, n), 0.2 * zldis)
    cases = [
        {
            "ur": float(rng.choice([rng.uniform(0.0, 0.2), rng.uniform(0.0, 30.0)])),
            "thv": float(rng.uniform(230.0, 330.0)),
            "dthv": float(rng.choice([rng.uniform(-25.0, 25.0), rng.uniform(-1.0, 1.0)])),
            "zldis": float(zldis[i]),
            "z0m": float(z0m[i]),
            "zetamaxstable": float(rng.choice([0.5, 2.0])),
        }
        for i in range(n)
    ]
    for dthv in (-10.0, -1.0e-3, 0.0, 1.0e-3, 10.0):
        for ur in (0.0, 0.05, 3.0):
            cases.append(
                {"ur": ur, "thv": 290.0, "dthv": dthv, "zldis": 30.0, "z0m": 0.00085,
                 "zetamaxstable": 2.0}
            )  # fmt: skip
    return cases


def friction_velocity_cases() -> list[dict]:
    """Friction velocity and profile functions: the stability parameter at the wind's height
    drawn in each of the four forms (very unstable, unstable, stable, very stable); wind,
    temperature and humidity heights equal or not, roughness lengths for heat and vapour
    equal or not (and above the momentum one, as Meier's can be), with and without a
    displacement height. The other heights' stability parameters fall where they fall."""
    rng = np.random.default_rng(SEED + 317)
    n = N_RANDOM
    cases = []
    for i in range(n):
        hgt = float(_log_uniform(rng, 2.0, 60.0, 1)[0])
        displa = float(rng.choice([0.0, rng.uniform(0.0, 0.7) * hgt]))
        z0m = float(min(_log_uniform(rng, 1.0e-5, 1.0, 1)[0], 0.1 * (hgt - displa)))
        z0h = float(z0m * _log_uniform(rng, 1.0e-3, 20.0, 1)[0])
        z0h = min(z0h, 0.1 * (hgt - displa))
        z0q = z0h if rng.random() < 0.7 else float(z0h * rng.uniform(0.5, 2.0))
        hgt_u = hgt + z0m + displa
        hgt_t = hgt_u if rng.random() < 0.4 else hgt + z0h + displa
        hgt_q = hgt_t if rng.random() < 0.7 else hgt + z0q + displa
        form = i % 4
        if form == 0:
            zeta = -float(_log_uniform(rng, 1.574, 100.0, 1)[0])
        elif form == 1:
            zeta = -float(_log_uniform(rng, 0.01, 1.574, 1)[0])
        elif form == 2:
            zeta = float(_log_uniform(rng, 0.01, 1.0, 1)[0])
        else:
            zeta = float(_log_uniform(rng, 1.0, 10.0, 1)[0])
        ur = float(rng.uniform(0.1, 20.0))
        cases.append(
            {
                "forc_hgt_u": hgt_u, "forc_hgt_t": hgt_t, "forc_hgt_q": hgt_q,
                "displa": displa, "z0m": z0m, "z0h": z0h, "z0q": z0q,
                "obu": (hgt_u - displa) / zeta, "ur": ur,
                "um": float(ur * rng.choice([1.0, rng.uniform(1.0, 2.0)])), "iter": 1,
            }
        )  # fmt: skip
    # the wind's stability parameter exactly 1 (the stable form), bare soil at 30 m
    cases.append(
        {"forc_hgt_u": 10.0, "forc_hgt_t": 10.0, "forc_hgt_q": 10.0, "displa": 0.0,
         "z0m": 0.00085, "z0h": 0.00085, "z0q": 0.00085, "obu": 10.0, "ur": 3.0, "um": 3.0,
         "iter": 1}
    )  # fmt: skip
    for obu in (-1000.0, -30.0, -3.0, 3.0, 30.0, 1000.0):
        cases.append(
            {"forc_hgt_u": 30.00085, "forc_hgt_t": 30.0004, "forc_hgt_q": 30.0004,
             "displa": 0.0, "z0m": 0.00085, "z0h": 0.0004, "z0q": 0.0004, "obu": obu,
             "ur": 3.0, "um": 3.0, "iter": 2}
        )  # fmt: skip
    return cases


def bare_ground_fluxes_cases() -> list[dict]:
    """Fluxes of a bare patch: air from polar to desert, the ground from 25 K colder to 25 K
    warmer (and equal), evaporation and dew, calm (below the minimum wind) to strong wind,
    soil resistance from wet to air-dry soil, the roughness of soil and of snow, Meier's
    thermal roughness (CTSM 6.0, ``zetamaxstable`` 2) and Zeng and Wang's (CLM5, 0.5). The
    potential and virtual temperatures and the air density follow the forcing as CLM's
    ``BiogeophysPreFluxCalcs`` and ``atm2lnd`` make them."""
    rng = np.random.default_rng(SEED + 318)
    rair, cpair = 287.04213844, 1004.64

    def case(forc_t, dt, u, v, pbot, q, dq, z0mg, hgt, meier, soilresis, rng):
        qg = max(q - dq, 1.0e-6)
        th = forc_t * (100000.0 / pbot) ** (rair / cpair)
        same = rng.random() < 0.8
        return {
            "forc_u": u, "forc_v": v, "forc_t": forc_t, "forc_th": th, "forc_q": q,
            "forc_pbot": pbot, "forc_rho": pbot / (rair * forc_t), "forc_hgt_u": hgt,
            "forc_hgt_t": hgt, "forc_hgt_q": hgt,
            "thm": forc_t + 0.0098 * (hgt + z0mg), "thv": th * (1.0 + 0.61 * q),
            "t_grnd": forc_t + dt, "qg": qg,
            "qg_snow": qg if same else float(qg * rng.uniform(0.8, 1.2)),
            "qg_soil": qg if same else float(qg * rng.uniform(0.5, 1.0)),
            "qg_h2osfc": qg, "dqgdt": float(_log_uniform(rng, 1.0e-5, 1.5e-3, 1)[0]),
            "htvp": float(rng.choice([2.501e6, 2.8355e6])), "soilresis": soilresis,
            "z0mg": z0mg, "zetamaxstable": 2.0 if meier else 0.5, "a_coef": 0.13,
            "a_exp": 0.45, "wind_min": 1.0, "meier": meier,
        }  # fmt: skip

    cases = []
    for _ in range(N_RANDOM):
        forc_t = float(rng.uniform(230.0, 320.0))
        u = float(rng.choice([rng.uniform(0.0, 1.5), rng.uniform(0.0, 20.0)]))
        v = float(rng.choice([0.0, rng.uniform(-10.0, 10.0)]))
        q = float(_log_uniform(rng, 1.0e-4, 2.0e-2, 1)[0])
        cases.append(
            case(
                forc_t, float(rng.choice([rng.uniform(-25.0, 25.0), rng.uniform(-1.0, 1.0)])),
                u, v, float(rng.uniform(60000.0, 103000.0)), q,
                float(q * rng.uniform(-1.5, 0.9)),
                float(rng.choice([0.00085, 0.000775, 0.01, 0.0024, _log_uniform(rng, 1e-4, 3e-3, 1)[0]])),
                float(rng.choice([30.0, 30.0, 10.0, rng.uniform(2.0, 60.0)])),
                int(rng.random() < 0.8), float(_log_uniform(rng, 20.0, 1.0e6, 1)[0]), rng,
            )
        )  # fmt: skip
    # neutral: the ground at the air's potential temperature and humidity (T* = 0)
    for meier in (1, 0):
        c = case(290.0, 0.0, 3.0, 0.0, 100000.0, 0.008, 0.0, 0.00085, 30.0, meier, 100.0, rng)
        c["t_grnd"] = c["thm"]
        c["qg_snow"] = c["qg_soil"] = c["qg"] = c["forc_q"]
        cases.append(c)
    return cases


class Routine(NamedTuple):
    fortran: str  # Module.F90::Subroutine
    cases: Callable[[], list[dict]]
    file: str | None = None  # the golden file's name, if not test_<Module>_<Subroutine>.json


# The harness's name of each routine (its case file, output file and driver).
ROUTINES = {
    "soil_hk": Routine("SoilWaterRetentionCurveClappHornberg1978Mod.F90::soil_hk", soil_hk_cases),
    "soil_suction": Routine(
        "SoilWaterRetentionCurveClappHornberg1978Mod.F90::soil_suction", soil_suction_cases
    ),
    "soil_water": Routine("SoilWaterMovementMod.F90::SoilWater", soil_water_cases),
    "soil_water_sequence": Routine(
        "SoilWaterMovementMod.F90::SoilWater",
        soil_water_sequence_cases,
        "test_SoilWaterMovementMod_SoilWater_sequence.json",
    ),
    "surface_fluxes": Routine(
        "HydrologyNoDrainageMod.F90::HydrologyNoDrainage (SetSoilWaterFractions to "
        "TotalSurfaceRunoff)",
        surface_fluxes_cases,
        "test_HydrologyNoDrainageMod_surface_fluxes.json",
    ),
    "frac_h2osfc": Routine("SurfaceWaterMod.F90::UpdateFracH2oSfc", frac_h2osfc_cases),
    "pond_constants": Routine(
        "initVerticalMod.F90::initVertical, "
        "SoilHydrologyInitTimeConstMod.F90::SoilHydrologyInitTimeConst (statements copied)",
        pond_constants_cases,
        "test_SoilHydrologyInitTimeConstMod_pond_constants.json",
    ),
    "water_table": Routine("SoilHydrologyMod.F90::ThetaBasedWaterTable", water_table_cases),
    "renew_condensation": Routine(
        "SoilHydrologyMod.F90::RenewCondensation", renew_condensation_cases
    ),
    "lateral_flow": Routine("SoilHydrologyMod.F90::SubsurfaceLateralFlow", lateral_flow_cases),
    "soil_therm_prop": Routine("SoilTemperatureMod.F90::SoilThermProp", soil_therm_prop_cases),
    "phase_change": Routine("SoilTemperatureMod.F90::Phasechange_beta", phase_change_cases),
    "soil_therm_prop_excess_ice": Routine(
        "SoilTemperatureMod.F90::SoilThermProp (excess ice; levels thickened as SoilTemperature)",
        soil_therm_prop_excess_ice_cases,
        "test_SoilTemperatureMod_SoilThermProp_excess_ice.json",
    ),
    "phase_change_excess_ice": Routine(
        "SoilTemperatureMod.F90::Phasechange_beta (excess ice; levels thickened as SoilTemperature)",
        phase_change_excess_ice_cases,
        "test_SoilTemperatureMod_Phasechange_beta_excess_ice.json",
    ),
    "soil_water_fractions_excess_ice": Routine(
        "SoilHydrologyMod.F90::SetSoilWaterFractions (excess ice)",
        soil_water_fractions_excess_ice_cases,
        "test_SoilHydrologyMod_SetSoilWaterFractions_excess_ice.json",
    ),
    "perched_water_table": Routine(
        "SoilHydrologyMod.F90::PerchedWaterTable", perched_water_table_cases
    ),
    "saturated_fraction": Routine(
        "SaturatedExcessRunoffMod.F90::SaturatedExcessRunoff", saturated_fraction_cases
    ),
    "perched_lateral_flow": Routine(
        "SoilHydrologyMod.F90::PerchedLateralFlow", perched_lateral_flow_cases
    ),
    "evaporation_split": Routine(
        "SoilFluxesMod.F90::SoilFluxes (statements copied)",
        evaporation_split_cases,
        "test_SoilFluxesMod_evaporation_split.json",
    ),
    "frozen_sequence": Routine(
        "clm_driver.F90: SoilTemperatureMod.F90::SoilThermProp and Phasechange_beta, "
        "SoilFluxesMod.F90::SoilFluxes (statements copied), HydrologyNoDrainage and "
        "HydrologyDrainage (the soil routines of a column that freezes, in order)",
        frozen_sequence_cases,
        "test_FrozenSoil_sequence.json",
    ),
    "snow_new_density": Routine("SnowHydrologyMod.F90::NewSnowBulkDensity", snow_new_density_cases),
    "snow_initialize": Routine(
        "SnowHydrologyMod.F90::InitializeExplicitSnowPack", snow_initialize_cases
    ),
    "snow_capping": Routine("SnowHydrologyMod.F90::SnowCapping", snow_capping_cases),
    "snow_combine": Routine("SnowHydrologyMod.F90::CombineSnowLayers", snow_combine_cases),
    "snow_divide": Routine("SnowHydrologyMod.F90::DivideSnowLayers", snow_divide_cases),
    "snow_restructure": Routine(
        "SnowHydrologyMod.F90::CombineSnowLayers, DivideSnowLayers and ZeroEmptySnowLayers "
        "(in the order of HydrologyNoDrainage)",
        snow_restructure_cases,
        "test_SnowHydrologyMod_restructure.json",
    ),
    "snow_new_snow": Routine(
        "SnowHydrologyMod.F90::UpdateQuantitiesForNewSnow", snow_new_snow_cases
    ),
    "snow_water": Routine("SnowHydrologyMod.F90::SnowWater", snow_water_cases),
    "snow_compaction": Routine("SnowHydrologyMod.F90::SnowCompaction", snow_compaction_cases),
    "snow_therm_prop": Routine(
        "SoilTemperatureMod.F90::SoilThermProp (snow layers)",
        snow_therm_prop_cases,
        "test_SoilTemperatureMod_SoilThermProp_snow.json",
    ),
    "snow_phase_change": Routine(
        "SoilTemperatureMod.F90::Phasechange_beta (snow layers)",
        snow_phase_change_cases,
        "test_SoilTemperatureMod_Phasechange_beta_snow.json",
    ),
    "snow_evaporation_split": Routine(
        "SoilFluxesMod.F90::SoilFluxes (statements copied; snow layers)",
        snow_evaporation_split_cases,
        "test_SoilFluxesMod_evaporation_split_snow.json",
    ),
    "snow_sequence": Routine(
        "clm_driver.F90: SnowHydrologyMod.F90 (new snow to ZeroEmptySnowLayers), "
        "SoilTemperatureMod.F90::SoilThermProp and Phasechange_beta, SoilFluxesMod.F90 "
        "(statements copied) (a column with snow over many steps, in CLM's order)",
        snow_sequence_cases,
        "test_SnowHydrology_sequence.json",
    ),
    "snow_snicar": Routine("SnowSnicarMod.F90::SNICAR_RT", snow_snicar_cases),
    "snow_ground_albedo": Routine(
        "SnowSnicarMod.F90::SNICAR_RT, SurfaceAlbedoMod.F90::SurfaceAlbedo and "
        "SurfaceRadiationMod.F90::SurfaceRadiation (the ground with snow; statements copied)",
        snow_ground_albedo_cases,
        "test_SurfaceAlbedo_snow.json",
    ),
    "snow_grain_growth": Routine("SnowSnicarMod.F90::SnowAge_grain", snow_grain_growth_cases),
    "hydrology_sequence": Routine(
        "clm_driver.F90, HydrologyNoDrainageMod.F90::HydrologyNoDrainage, "
        "HydrologyDrainageMod.F90::HydrologyDrainage (the soil hydrology routines, in order)",
        hydrology_sequence_cases,
        "test_Hydrology_sequence.json",
    ),
    "monin_obukhov_ini": Routine("FrictionVelocityMod.F90::MoninObukIni", monin_obukhov_ini_cases),
    "friction_velocity": Routine(
        "FrictionVelocityMod.F90::FrictionVelocity", friction_velocity_cases
    ),
    "bare_ground_fluxes": Routine(
        "BareGroundFluxesMod.F90::BareGroundFluxes", bare_ground_fluxes_cases
    ),
}


def golden_file(name: str) -> Path:
    if ROUTINES[name].file:
        return GOLDEN_DIR / ROUTINES[name].file
    module, routine = ROUTINES[name].fortran.split(".F90::")
    return GOLDEN_DIR / f"test_{module}_{routine}.json"


def _namelist_value(value) -> str:
    if isinstance(value, (list, tuple)):
        # four values per line: a namelist value may continue over lines
        items = [_namelist_value(v) for v in value]
        return ",\n   ".join(", ".join(items[i : i + 4]) for i in range(0, len(items), 4))
    # repr of a float has the 17 digits that identify the number; Fortran wants a "d" exponent
    return repr(value).replace("e", "d") if isinstance(value, float) else repr(value)


def write_cases(path: Path, cases: list[dict]) -> None:
    """One namelist group ``&case ... /`` per case."""
    with open(path, "w") as f:
        for case in cases:
            f.write("&case\n")
            for key, value in case.items():
                f.write(f" {key} = {_namelist_value(value)}\n")
            f.write("/\n")


def read_outputs(path: Path) -> list[dict]:
    """The outputs of every case: ``name=value`` scalars, and ``name(j)=value`` lines
    gathered into lists in the order of ``j`` (CLM's 1-based level index). In a sequence,
    the outputs after a line ``step=k`` belong to that model step: the case's outputs are
    then ``{"steps": [{...}, ...]}``."""
    cases: list[dict] = []
    target: dict = {}
    for line in path.read_text().splitlines():
        key, text = (part.strip() for part in line.split("="))
        if key == "case":
            assert int(text) == len(cases) + 1, f"{path}: case {text} out of order"
            cases.append({})
            target = cases[-1]
            continue
        if key == "step":
            steps = cases[-1].setdefault("steps", [])
            assert int(text) == len(steps) + 1, f"{path}: step {text} out of order"
            steps.append({})
            target = steps[-1]
            continue
        value = float(text) if any(ch in text for ch in ".EeNn") else int(text)
        if key.endswith(")"):
            name, index = key[:-1].split("(")
            array = target.setdefault(name, [])
            assert int(index) == len(array) + 1, f"{path}: {key} out of order"
            array.append(value)
        else:
            target[key] = value
    return cases


def write_golden(path: Path, data: dict) -> None:
    """The golden file. Cases of scalars are written one value per line; cases with arrays
    (a column's levels, a sequence's steps) one case per line, to keep the file small."""
    cases = data.pop("cases")
    with_arrays = any(isinstance(v, list) for v in cases[0]["inputs"].values())
    with open(path, "w") as f:
        if not with_arrays:
            json.dump({**data, "cases": cases}, f, indent=1)
        else:
            head = json.dumps(data, indent=1)
            f.write(head[: head.rindex("}")].rstrip() + ',\n "cases": [\n')
            f.write(",\n".join(json.dumps(case, separators=(",", ":")) for case in cases))
            f.write("\n ]\n}")
        f.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("routines", nargs="*", default=list(ROUTINES), help="default: all")
    parser.add_argument("--ctsm", type=Path, default=DEFAULT_CTSM, help="the CTSM checkout")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK, help="scratch directory")
    args = parser.parse_args()
    work = args.work_dir.resolve()

    # Every routine's cases are written (a driver without a case file is skipped), so that a
    # run always exercises all the drivers; only the named routines' JSON files are rewritten.
    (work / "cases").mkdir(parents=True, exist_ok=True)
    (work / "out").mkdir(exist_ok=True)
    cases = {name: routine.cases() for name, routine in ROUTINES.items()}
    for name in ROUTINES:
        write_cases(work / "cases" / f"{name}.nml", cases[name])
        (work / "out" / f"{name}.out").unlink(missing_ok=True)

    write_snicar_tables(work / "cases" / "snicar_tables.txt")
    build(args.ctsm.resolve(), work, only_harness=True)

    for name in args.routines:
        outputs = read_outputs(work / "out" / f"{name}.out")
        if len(outputs) != len(cases[name]):
            raise SystemExit(f"{name}: {len(cases[name])} cases, {len(outputs)} outputs")
        data = {
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "executable": f"ctsm_harness:{name}",
            "routine": ROUTINES[name].fortran,
            "ctsm_tag": CTSM_TAG,
            "cases": [{"inputs": i, "outputs": o} for i, o in zip(cases[name], outputs)],
        }
        write_golden(golden_file(name), data)
        print(f"{golden_file(name).name}: {len(outputs)} cases")


if __name__ == "__main__":
    main()
