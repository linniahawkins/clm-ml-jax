"""A column with snow, over days, against CLM's Fortran (CTSM ``ctsm5.4.004``): sequences of
up to 240 model steps in which CLM's snow routines are called in CLM's order (the ice
fraction at the start of the step, new snow and the first layer, the thermal properties,
the phase change of snow and soil, the vapour flux over the top snow layer, the water in the
snow, capping, compaction, combining, dividing and zeroing), the state carried from step to
step. The temperature solution, which is the multilayer canopy's own, is stood for by a
relaxation of every level's temperature toward a given one.

Golden data from the harness in ``ctsm_harness/`` (``test_snow_layers.pf``, driver
``snow_sequence``; the scenarios are described in
``generate_golden.py::snow_sequence_cases``). Two comparisons with the same chain of
``snow``, ``snow_cover`` and ``soil`` functions:

- *one step ahead*: every step starts from the Fortran's state of the step before; every
  output must equal the Fortran's to ``REL_TOL`` and every step must have the same layers;
- *free running*: the state is carried here too; the number of layers must stay CLM's and
  the outputs within ``FREE_TOL``.
"""

from __future__ import annotations

import json
from pathlib import Path

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from clm_ml.processes import snow, soil  # noqa: E402
from clm_ml.setup.soil import soil_layers  # noqa: E402

pytestmark = pytest.mark.fortran_validation

GOLDEN = Path(__file__).resolve().parent / "golden_IO" / "test_SnowHydrology_sequence.json"
REL_TOL = 1e-9
FREE_TOL = 1e-7
ABS_TOL = 1e-12
NSNO, NSOI = snow.NLEVSNO, 20
WATSAT, SUCSAT, BSW, TKMG, TKDRY, CSOL = 0.45, 230.0, 6.9, 3.0, 0.25, 2.2e6
LIMITS = snow.thickness_limits()
SNW_RDS_MIN = 54.526
COVER = {"accum_factor": 0.1, "int_snow_max": 2000.0}
WATER = {"wimp": 0.05, "ssi": 0.033}
COMPACTION = {
    "upplim_destruct_metamorph": 250.0,
    "eta0_vionnet": 7622370.0,
    "ceta": 358.0,
    "drift_gs": 0.00035,
    "rho_max": 350.0,
    "tau_ref": 172800.0,
}
FORCING = ("qflx_snow_grnd", "qflx_liq_grnd", "forc_t", "forc_wind", "qflx_evap", "t_target")
LEVELS = ("dz", "h2osoi_ice", "h2osoi_liq", "t_soisno", "snw_rds")
SCALARS = ("h2osno_no_layers", "snow_depth", "frac_sno", "int_snow", "snomelt_accum")
FLUXES = ("xmf", "qflx_snomelt", "qflx_snow_drain", "qflx_rain_plus_snomelt", "qflx_snwcp_ice")

_z, _dz, _zi = (jnp.asarray(x) for x in soil_layers())
NGRND = _z.shape[0]

CASES = json.loads(GOLDEN.read_text())["cases"] if GOLDEN.exists() else []


def make_step(inputs: dict):
    """One step of a sequence's column: (state, forcing) -> (state, results), in the
    harness driver's order (CLM's)."""
    dtime = float(inputs["dtime"])
    n_melt = float(inputs["n_melt"])
    kappa = jnp.asarray(inputs["kappa"])
    kappa_snow, kappa_soil = kappa[:NSNO][::-1], kappa[NSNO:]
    full = lambda v: jnp.full(NGRND, v)  # noqa: E731

    def step(state, f):
        layers, t_soil, liq_soil, ice_soil, (h2osno, depth, frac, int_snow, accum), drain = state
        frac_iceold = snow.ice_fraction(layers)
        new = snow.add_new_snow(
            layers, h2osno, depth, frac, int_snow, accum, f["qflx_snow_grnd"], drain,
            f["forc_t"], f["forc_wind"], dtime, wind_snowcompact_fact=5.0, n_melt=n_melt,
            **COVER,
        )  # fmt: skip
        start = snow.initialize_snow_pack(
            new.layers, new.h2osno_no_layers, new.snow_depth, new.frac_sno_eff, f["forc_t"],
            new.snomelt_accum, LIMITS.dzmin[0], SNW_RDS_MIN,
        )  # fmt: skip
        started = (layers.n == 0) & (start.layers.n > 0)
        frac_iceold = jnp.where(started & (snow.SLOTS == 0), 1.0, frac_iceold)
        fse = new.frac_sno_eff
        layers = start.layers
        in_use = snow.SLOTS < layers.n

        # the relaxation that stands for the temperature solution
        t_snow = jnp.where(
            in_use, layers.temperature + kappa_snow * (f["t_target"] - layers.temperature),
            layers.temperature,
        )  # fmt: skip
        layers = layers._replace(temperature=t_snow)
        t_soil = t_soil + kappa_soil * (f["t_target"] - t_soil)

        # thermal properties, then the phase change of the snow layers and the soil
        ground = lambda x, v: jnp.concatenate([x, jnp.full(NGRND - NSOI, v)])  # noqa: E731
        props = soil.soil_thermal_properties(
            ground(t_soil, 285.0), ground(liq_soil, 0.0), ground(ice_soil, 0.0), 0.0,
            start.h2osno_no_layers, _dz, _z, _zi[1:], full(WATSAT), full(TKMG), full(TKDRY),
            full(CSOL), NSOI,
        )  # fmt: skip
        _, cv_snow = snow.snow_thermal_properties(layers, fse)
        melt = snow.snow_phase_change(layers, dtime / cv_snow, fse, 0.0, start.snomelt_accum, dtime)
        change = soil.phase_change(
            t_soil, liq_soil, ice_soil, start.h2osno_no_layers, new.snow_depth,
            dtime / props.cv[:NSOI], 0.0, 0.0, jnp.full(NSOI, WATSAT), jnp.full(NSOI, SUCSAT),
            jnp.full(NSOI, BSW), _dz[:NSOI], dtime, snow_above=layers.n > 0,
            frac_sno_eff=fse, xmf_above=melt.xmf,
        )  # fmt: skip
        layers = melt.layers
        qflx_snomelt = melt.qflx_snomelt + change.qflx_snomelt

        # the vapour flux over the top snow layer
        top = layers.n - 1
        vapor = snow.snow_vapor_fluxes(
            f["qflx_evap"], snow._at(layers.liquid, top), snow._at(layers.ice, top),
            snow._at(layers.temperature, top), fse, dtime,
        )  # fmt: skip
        has = layers.n > 0
        flux = {k: jnp.where(has, getattr(vapor, k), 0.0) for k in vapor._fields}

        water = snow.snow_water(
            layers, change.h2osno, new.int_snow, new.frac_sno, change.snow_depth, fse,
            flux["qflx_soliddew_to_top_layer"], flux["qflx_solidevap_from_top_layer"],
            f["qflx_liq_grnd"], flux["qflx_liqdew_to_top_layer"],
            flux["qflx_liqevap_from_top_layer"], change.qflx_snomelt, qflx_snomelt, dtime,
            **WATER,
        )  # fmt: skip
        capped = snow.snow_capping(water.layers, change.h2osno, dtime)
        dz = snow.snow_compaction(
            capped.layers, fse, frac_iceold, melt.imelt, f["forc_wind"], dtime, **COMPACTION
        )
        combined = snow.combine_snow_layers(
            capped.layers._replace(dz=dz), change.h2osno, water.snow_depth, water.frac_sno, fse,
            water.int_snow, change.h2osoi_liq[0], change.h2osoi_ice[0], LIMITS.dzmin, dtime,
        )  # fmt: skip
        divided = snow.divide_snow_layers(
            combined.layers, combined.frac_sno_eff, LIMITS.dzmax_l, LIMITS.dzmax_u, SNW_RDS_MIN
        )
        layers = snow.zero_empty_snow_layers(divided)
        liq_soil = change.h2osoi_liq.at[0].set(combined.soil_liquid_top)
        ice_soil = change.h2osoi_ice.at[0].set(combined.soil_ice_top)
        scalars = (
            combined.h2osno_no_layers, combined.snow_depth, combined.frac_sno,
            combined.int_snow, melt.snomelt_accum,
        )  # fmt: skip
        new_state = (layers, change.t_soisno, liq_soil, ice_soil, scalars, water.qflx_snow_drain)
        out = {
            "snl": -layers.n,
            **{
                lv: getattr(layers, f_)[::-1] for lv, f_ in zip(LEVELS, snow.SnowLayers._fields[1:])
            },
            "t_soil": change.t_soisno,
            "liq_soil": liq_soil,
            "ice_soil": ice_soil,
            **dict(zip(SCALARS, scalars)),
            "xmf": change.xmf,
            "qflx_snomelt": qflx_snomelt,
            "qflx_snow_drain": water.qflx_snow_drain,
            "qflx_rain_plus_snomelt": water.qflx_rain_plus_snomelt,
            "qflx_snwcp_ice": capped.qflx_snwcp_ice,
        }
        return new_state, out

    return step


def initial_state(i: dict):
    n = -int(i["snl"])
    rev = lambda k: jnp.asarray(i[k], dtype=jnp.float64)[::-1]  # noqa: E731
    layers = snow.SnowLayers(jnp.int32(n), *(rev(k) for k in LEVELS))
    scalars = tuple(jnp.asarray(float(i[k])) for k in SCALARS)
    soil_state = (jnp.asarray(i["t_soil"]), jnp.asarray(i["liq_soil"]), jnp.asarray(i["ice_soil"]))
    return (layers, *soil_state, scalars, jnp.zeros(()))


def state_from(o: dict):
    """The state after a step, from that step's outputs."""
    rev = lambda k: jnp.asarray(o[k], dtype=jnp.float64)[::-1]  # noqa: E731
    layers = snow.SnowLayers(jnp.int32(-int(o["snl"])), *(rev(k) for k in LEVELS))
    scalars = tuple(jnp.asarray(float(o[k])) for k in SCALARS)
    return (
        layers, jnp.asarray(o["t_soil"]), jnp.asarray(o["liq_soil"]), jnp.asarray(o["ice_soil"]),
        scalars, jnp.asarray(float(o["qflx_snow_drain"])),
    )  # fmt: skip


def forcing(i: dict, k: int) -> dict:
    return {name: jnp.asarray(i[name][k]) for name in FORCING}


def _check(out: dict, golden: dict, tol: float, what: str) -> None:
    n = -int(golden["snl"])
    assert -int(out["snl"]) == n, f"{what}: {-int(out['snl'])} layers, Fortran {n}"
    for key, expected in golden.items():
        if key in ("snl",):
            continue
        value, expected = np.asarray(out[key], float), np.asarray(expected, float)
        if key in LEVELS:
            use = np.arange(NSNO) >= NSNO - n
            if key == "snw_rds":
                value, expected = np.where(use, value, 0.0), np.where(use, expected, 0.0)
        excess = np.abs(value - expected) - (tol * np.abs(expected) + ABS_TOL)
        assert np.all(excess <= 0.0), (what, key, value, expected)


@pytest.mark.skipif(not CASES, reason="golden data not generated")
@pytest.mark.parametrize("number", range(len(CASES)))
def test_one_step_ahead_equals_the_fortran(number):
    case = CASES[number]
    i, steps = case["inputs"], case["outputs"]["steps"]
    step = jax.jit(make_step(i))
    state = initial_state(i)
    for k in range(int(i["nsteps"])):
        _, out = step(state, forcing(i, k))
        _check(out, steps[k], REL_TOL, f"case {number} step {k + 1}")
        state = state_from(steps[k])


@pytest.mark.skipif(not CASES, reason="golden data not generated")
@pytest.mark.parametrize("number", range(len(CASES)))
def test_free_running_stays_with_the_fortran(number):
    case = CASES[number]
    i, steps = case["inputs"], case["outputs"]["steps"]
    step = jax.jit(make_step(i))
    state = initial_state(i)
    for k in range(int(i["nsteps"])):
        state, out = step(state, forcing(i, k))
        _check(out, steps[k], FREE_TOL, f"case {number} step {k + 1}")


@pytest.mark.skipif(not CASES, reason="golden data not generated")
def test_the_sequences_reach_every_part_of_the_snowpack():
    """Layers appear, multiply to many, merge, vanish; snow melts and refreezes; water
    drains from the pack; a pack melts down to bare ground."""
    layers, melt, drain, gone, frz = set(), 0, 0, 0, 0
    for case in CASES:
        steps = case["outputs"]["steps"]
        n = [-s["snl"] for s in steps]
        layers |= set(n)
        melt += sum(s["qflx_snomelt"] > 0 for s in steps)
        drain += sum(s["qflx_snow_drain"] > 0 for s in steps)
        gone += sum(a > 0 and b == 0 for a, b in zip(n[:-1], n[1:]))
        frz += sum(s["xmf"] < 0 for s in steps)
    assert {0, 1, 2, 5}.issubset(layers) and max(layers) >= 8
    assert melt > 100 and drain > 100 and gone >= 2 and frz > 50
