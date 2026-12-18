"""CLM-ml v2's canopy routines against CLM-ml v2's Fortran, routine by routine.

Golden data from the harness in ``clmml_harness/`` (decision 232): CLM-ml v2's Fortran run
over CHATS April and May 2007 records, on chosen steps, the canopy state of the patch just
before and just after each routine call. Each test gives the JAX routine the state before
the call and requires the state after it, for every output the routine writes.

The records keep the Fortran layout: layer dimensions from 1 (``1:ncan``), levels from 0
(ground, then the layers' tops), then leaf (sunlit, shaded) and band (visible,
near-infrared). With the patch dimension removed and Fortran (column-major) order, these
are the JAX arrays' layout, 0-based: layer ``ic`` of Fortran is JAX index ``ic - 1``,
level ``ic`` is JAX index ``ic``.

A routine called once per leaf in Fortran (``il`` = 1 sunlit, 2 shaded) is compared on that
leaf: the JAX function computes both leaves at once.
"""

from __future__ import annotations

import functools
import gzip
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from clm_ml.processes import (  # noqa: E402
    atm_forcing,
    canopy_water,
    flux_profile,
    integrators,
    leaf_boundary_layer,
    leaf_heat_capacity,
    longwave,
    nitrogen_profile,
    photosynthesis,
    plant_hydraulics,
    soil,
    solar_radiation,
    turbulence,
)
from clm_ml.state import PatchLayers  # noqa: E402

pytestmark = pytest.mark.fortran_validation

GOLDEN_DIR = Path(__file__).resolve().parent / "golden_IO" / "clmml"
REL_TOL = 1e-9
ABS_TOL = 1e-15
SPVAL = 1.0e36
DTIME_ML = 300.0  # the sub-step of CLM-ml v2's CHATS runs (MLclm_varctl dtime_ml), s

# Where Fortran's iterative solvers stop: its answer is within these of the root, ours closer
# (Obukhov length: hybrid secant/Brent, MLCanopyTurbulenceMod.F90; unstressed stomatal
# conductance: bisection, MLLeafPhotosynthesisMod.F90::StomataOptimization)
OBU_TOL = 0.1  # m
GS_TOL = 0.001  # mol H2O/m2/s


# ---------------------------------------------------------------------------------------------
# Reading the golden files
# ---------------------------------------------------------------------------------------------


@functools.cache
def _load(routine: str) -> dict:
    path = GOLDEN_DIR / f"{routine}.json.gz"
    if not path.exists():
        pytest.skip(f"no golden data for {routine}")
    with gzip.open(path, "rt") as f:
        return json.load(f)


def _array(value: dict, soil: bool = False):
    """A recorded variable as a number or a numpy array (Fortran order). With ``soil`` (the
    soil column's fields) the levels start at Fortran's level 1: CLM's snow levels
    (``-nlevsno+1:0``) and the surface interface (``zi(0)``) are cut, as CLM-ml v2 has no
    snow layers."""
    data = np.asarray(value["data"])
    if not value["shape"]:
        return data[0]
    array = data.reshape(value["shape"], order="F")
    if soil and value["lower"][0] < 1:
        array = array[1 - value["lower"][0] :]
    return array


class Case:
    """One recorded call: ``before[name]``, ``after[name]``, ``shared[name]`` (parameters,
    constants and settings, e.g. ``MLpftcon%capac_SPA``), ``leaf`` (0, 1 or None)."""

    def __init__(self, case: dict, shared: dict):
        self.before = {k: _array(v, "%" in k) for k, v in case["before"].items()}
        self.after = {k: _array(v, "%" in k) for k, v in case["after"].items()}
        self.shared = {k: _array(v) for k, v in shared.items()}
        self.leaf = case["leaf"]
        self.calday = case["calday"]
        self.nstep_ml = case["nstep_ml"]
        self.irk = case["irk"]
        self.label = (
            f"{case['month']} step {case['nstep']} sub-step {case['nstep_ml']} stage {case['irk']}"
        )

    def layers(self) -> PatchLayers:
        """The patch's layer grid (CLM-ml v2's ncan, ntop, nbot and heights)."""
        b = self.before
        return PatchLayers(
            n_layers=jnp.asarray(b["ncan_canopy"]),
            n_within=jnp.asarray(b["ntop_canopy"]),
            first_leafy=jnp.asarray(b["nbot_canopy"] - 1),
            dz=jnp.asarray(b["dz_profile"]),
            zs=jnp.asarray(b["zs_profile"]),
            zw=jnp.asarray(b["zw_profile"]),
        )


def _cases(routine: str) -> list[Case]:
    doc = _load(routine)
    return [Case(c, doc["shared"][c["month"]]) for c in doc["cases"]]


def _compare(
    routine: str,
    case: Case,
    got: dict,
    leaf_fields: tuple[str, ...] = (),
    scales: dict | None = None,
) -> int:
    """Require each output of ``got`` to equal the Fortran's value after the call; for
    the fields in ``leaf_fields``, on the leaf of the call only. Values the Fortran left at
    ``spval`` are not compared. A field of ``scales`` (``{name: array}``) is compared with
    ``REL_TOL`` of that scale instead of its own value. Returns the number of values
    compared."""
    n = 0
    scales = scales or {}
    for name, value in got.items():
        expected = np.asarray(case.after[name], dtype=float)
        value = np.asarray(value, dtype=float)
        assert (
            value.shape == expected.shape
        ), f"{routine} {name}: shape {value.shape}, Fortran {expected.shape}"
        scale = np.abs(np.broadcast_to(scales.get(name, expected), expected.shape))
        if name in leaf_fields and case.leaf is not None:
            expected, value = expected[:, case.leaf, ...], value[:, case.leaf, ...]
            scale = scale[:, case.leaf, ...]
        used = np.abs(expected) < 0.1 * SPVAL
        excess = np.where(used, np.abs(value - expected) - (REL_TOL * scale + ABS_TOL), 0.0)
        worst = np.unravel_index(np.argmax(excess), excess.shape) if excess.ndim else ()
        assert excess[worst] <= 0.0, (
            f"{routine} ({case.label}): {name}{list(worst)}: got {value[worst]!r}, Fortran "
            f"{expected[worst]!r} ({int((excess > 0).sum())} of {int(used.sum())} values differ)"
        )
        n += int(used.sum())
    return n


def _run(routine: str, adapter, leaf_fields: tuple[str, ...] = (), scales=None) -> None:
    """Every case of ``routine``: ``adapter(case)`` against the Fortran (``scales(case)``:
    the scales of :func:`_compare`, or None)."""
    cases = _cases(routine)
    compared = sum(
        _compare(routine, c, adapter(c), leaf_fields, scales(c) if scales else None) for c in cases
    )
    assert compared > 0


def _within(routine: str, case: Case, name: str, value, tol: float, leaf=None) -> None:
    """A solver's answer within ``tol`` of the Fortran's (where the Fortran's solver stops)."""
    expected = np.asarray(case.after[name], dtype=float)
    value = np.asarray(value, dtype=float)
    if leaf is not None:
        expected, value = expected[:, leaf], value[:, leaf]
    used = np.abs(expected) < 0.1 * SPVAL
    worst = float(np.max(np.where(used, np.abs(value - expected), 0.0)))
    assert (
        worst <= tol
    ), f"{routine} ({case.label}): {name} differs by {worst} (Fortran's solver: {tol})"


# ---------------------------------------------------------------------------------------------
# Plant hydraulics, heat capacity, canopy water
# ---------------------------------------------------------------------------------------------


def test_soil_resistance_equals_the_fortran():
    def adapter(c: Case):
        s = plant_hydraulics.soil_resistance(
            c.before["soilstate_inst%hk_l_col"], c.before["soilstate_inst%smp_l_col"],
            c.before["col%dz"], c.before["soilstate_inst%rootfr_patch"],
            c.before["waterstatebulk_inst%h2osoi_ice_col"], c.before["col%nbedrock"],
            c.before["lai_canopy"], c.before["root_biomass_canopy"],
            c.shared["MLpftcon%root_radius_SPA"], c.shared["MLpftcon%root_density_SPA"],
            c.shared["MLpftcon%root_resist_SPA"],
        )  # fmt: skip
        return {"psis_soil": s.psis, "rsoil_soil": s.rsoil, "soil_et_loss_soil": s.soil_et_loss}

    _run("SoilResistance", adapter)


def test_plant_resistance_equals_the_fortran():
    def adapter(c: Case):
        lsc = plant_hydraulics.plant_resistance(
            c.before["dpai_profile"], c.before["rsoil_soil"], c.shared["MLpftcon%gplant_SPA"]
        )
        return {"lsc_profile": lsc}

    _run("PlantResistance", adapter)


def test_leaf_heat_capacity_equals_the_fortran():
    def adapter(c: Case):
        cp = leaf_heat_capacity.leaf_heat_capacity(
            c.before["dpai_profile"], c.shared["pftcon%slatop"]
        )
        return {"cpleaf_profile": cp}

    _run("LeafHeatCapacity", adapter)


def test_leaf_water_potential_equals_the_fortran():
    def adapter(c: Case):
        lwp = plant_hydraulics.leaf_water_potential(
            c.before["dpai_profile"], c.before["zs_profile"], c.before["lsc_profile"],
            c.before["trleaf_leaf"], c.before["lwp_bef_leaf"], c.before["psis_soil"],
            c.shared["MLpftcon%capac_SPA"], DTIME_ML,
        )  # fmt: skip
        return {"lwp_leaf": lwp}

    _run("LeafWaterPotential", adapter, leaf_fields=("lwp_leaf",))


def test_wetted_fraction_equals_the_fortran():
    def adapter(c: Case):
        fwet, fdry = canopy_water.wetted_fraction(
            c.before["h2ocan_profile"], c.before["dpai_profile"], c.before["dlai_profile"]
        )
        return {"fwet_profile": fwet, "fdry_profile": fdry}

    _run("CanopyWettedFraction", adapter)


def test_interception_equals_the_fortran():
    def adapter(c: Case):
        layers = c.layers()
        i = canopy_water.interception(
            c.before["qflx_rain_forcing"], c.before["qflx_snow_forcing"], c.before["lai_canopy"],
            c.before["sai_canopy"], c.before["dpai_profile"], c.before["h2ocan_bef_profile"],
            DTIME_ML, layers.in_use,
        )  # fmt: skip
        return {
            "h2ocan_profile": i.h2ocan,
            "qflx_intr_canopy": i.qflx_intr,
            "qflx_tflrain_canopy": i.qflx_tflrain,
            "qflx_tflsnow_canopy": i.qflx_tflsnow,
        }

    _run("CanopyInterception", adapter)


def test_canopy_evaporation_equals_the_fortran():
    def adapter(c: Case):
        h2ocan = canopy_water.evaporation(
            c.before["h2ocan_profile"], c.before["dpai_profile"], c.before["fracsun_profile"],
            c.before["evleaf_leaf"], c.before["trleaf_leaf"], DTIME_ML, c.layers().in_use,
        )  # fmt: skip
        return {"h2ocan_profile": h2ocan}

    _run("CanopyEvaporation", adapter)


# ---------------------------------------------------------------------------------------------
# Leaf boundary layer, longwave radiation
# ---------------------------------------------------------------------------------------------


def test_leaf_boundary_layer_equals_the_fortran():
    def adapter(c: Case):
        gbh, gbv, gbc = leaf_boundary_layer.leaf_boundary_layer(
            c.before["dpai_profile"], c.before["wind_profile"], c.before["tair_profile"],
            c.before["tleaf_leaf"], c.before["pref_forcing"], c.before["tref_forcing"],
            c.before["rhomol_forcing"], c.shared["pftcon%dleaf"],
        )  # fmt: skip
        return {"gbh_leaf": gbh, "gbv_leaf": gbv, "gbc_leaf": gbc}

    _run("LeafBoundaryLayer", adapter, leaf_fields=("gbh_leaf", "gbv_leaf", "gbc_leaf"))


def test_longwave_radiation_equals_the_fortran():
    def adapter(c: Case):
        lw = longwave.norman(
            c.before["tleaf_leaf"], c.before["fracsun_profile"], c.before["td_profile"],
            c.before["dpai_profile"], c.before["lwsky_forcing"], c.before["tg_soil"],
            c.layers(), c.shared["MLpftcon%emleaf"],
        )  # fmt: skip
        return {
            "lwup_canopy": lw.lwup,
            "lwveg_canopy": lw.lwveg,
            "lwsoi_soil": lw.lwsoi,
            "lwleaf_leaf": lw.lwleaf,
            "lwupw_profile": lw.lwupw,
            "lwdwn_profile": lw.lwdwn,
        }

    _run("LongwaveRadiation", adapter)


# ---------------------------------------------------------------------------------------------
# Forcing, solar radiation, the nitrogen profile
# ---------------------------------------------------------------------------------------------


def _forcing_record(c: Case, when: str) -> atm_forcing.ForcingRecord:
    """The CLM step's forcing ``when`` (bef, cur or next) from the canopy fields."""
    b = c.before
    return atm_forcing.ForcingRecord(
        *(b[f"{name}_{when}_forcing"] for name in atm_forcing.ForcingRecord._fields)
    )


def test_atmospheric_forcing_equals_the_fortran():
    """The forcing interpolated to the sub-step (CHATS: three-point, ``met_type = 3``). The
    calendar days are Fortran's: the middle of the CLM steps and of the sub-step."""

    def adapter(c: Case):
        assert c.shared["MLclm_varctl%met_type"] == 3
        step = 1800.0 / 86400.0
        end = c.calday  # the CLM step's end
        beg = end - step
        cur = 0.5 * (end + beg)
        t_ml = beg + (c.nstep_ml - 0.5) * (DTIME_ML / 86400.0)
        f = atm_forcing.atm_forcing(
            _forcing_record(c, "bef"), _forcing_record(c, "cur"), _forcing_record(c, "next"),
            c.before["zref_forcing"], cur - step, cur, cur + step, t_ml,
            interpolation="three_point",
        )  # fmt: skip
        return {f"{name}_forcing": v for name, v in f._asdict().items()}

    _run("GetAtmForcing", adapter)


def test_solar_radiation_equals_the_fortran():
    """Optical properties and the two-stream approximation (``light_type = 2``), and the
    absorbed PAR."""

    def adapter(c: Case):
        assert c.shared["MLclm_varctl%light_type"] == 2
        assert c.shared["MLclm_varctl%leaf_optics_type"] == 0
        b, s = c.before, c.shared
        layers = c.layers()
        optics = solar_radiation.canopy_optics(
            b["solar_zen_forcing"], b["dlai_profile"], b["dsai_profile"], b["dpai_profile"],
            layers, s["pftcon%rhol"], s["pftcon%taul"], s["pftcon%rhos"], s["pftcon%taus"],
            s["pftcon%xl"], s["MLpftcon%clump_fac"],
        )  # fmt: skip
        f = solar_radiation.two_stream(
            optics, b["dpai_profile"], b["swskyb_forcing"], b["swskyd_forcing"],
            b["albsoib_soil"], b["albsoid_soil"], layers,
        )  # fmt: skip
        return {
            "kb_profile": optics.kb,
            "tb_profile": optics.tb,
            "td_profile": optics.td,
            "tbi_profile": jnp.concatenate([optics.tbi_ground[None], optics.tbi]),
            "fracsun_profile": optics.fracsun,
            "swbeam_profile": f.swbeam,
            "swdwn_profile": f.swdwn,
            "swupw_profile": f.swupw,
            "swleaf_leaf": f.swleaf,
            "swsoi_soil": f.swsoi,
            "swveg_canopy": f.swveg,
            "swvegsun_canopy": f.swvegsun,
            "swvegsha_canopy": f.swvegsha,
            "albcan_canopy": f.albcan,
            "apar_leaf": solar_radiation.absorbed_par(f.swleaf),
        }

    _run("SolarRadiation", adapter)


def test_canopy_nitrogen_profile_equals_the_fortran():
    def adapter(c: Case):
        b, s = c.before, c.shared
        assert s["MLclm_varctl%leaf_optics_type"] == 0
        n = nitrogen_profile.canopy_nitrogen_profile(
            c.layers(), b["dpai_profile"], b["kb_profile"], b["tbi_profile"][1:],
            b["fracsun_profile"], b["lai_canopy"], b["sai_canopy"], b["tacclim_forcing"],
            s["MLpftcon%vcmaxpft"], s["MLpftcon%clump_fac"],
            c3=bool(s["pftcon%c3psn"] == 1.0), acclimation=s["MLclm_varctl%acclim_type"] == 1,
            kn_val=float(s["MLclm_varctl%kn_val"]), vary_with_height=False,
        )  # fmt: skip
        return {k: v for k, v in n._asdict().items() if k != "integration_error"}

    _run("CanopyNitrogenProfile", adapter)


# ---------------------------------------------------------------------------------------------
# Turbulence, photosynthesis, the flux-profile solution
# ---------------------------------------------------------------------------------------------


@functools.cache
def _rsl_tables():
    from clm_ml.io.rsl_tables import default_rsl_tables

    return default_rsl_tables()


def test_canopy_turbulence_equals_the_fortran():
    """Harman and Finnigan's roughness sublayer (``turb_type = 1``) with the sparse-canopy
    form and the log profile at the ground (``HF_extension_type = 2``). The Obukhov length is
    solved more closely than Fortran's solver, which stops within ``OBU_TOL``: it is required
    within that of the Fortran's, and the other outputs, computed from the Fortran's Obukhov
    length, equal the Fortran's."""

    def turbulence_of(c: Case, obu=None):
        b, s = c.before, c.shared
        assert s["MLclm_varctl%turb_type"] == 1
        sparse = {0: False, 1: True}[s["MLclm_varctl%sparse_canopy_type"]]
        ground = {1: "extend_hf", 2: "log_profile"}[s["MLclm_varctl%HF_extension_type"]]
        return turbulence.harman_finnigan(
            c.layers(), b["tair_profile"], b["eair_profile"], b["pref_forcing"],
            b["ztop_canopy"], b["lai_canopy"], b["sai_canopy"], b["zref_forcing"],
            b["uref_forcing"], b["thref_forcing"], b["thvref_forcing"], b["qref_forcing"],
            b["rhomol_forcing"], _rsl_tables(), sparse_canopy=sparse, ground_conductance=ground,
            obu=obu,
        )  # fmt: skip

    def adapter(c: Case):
        _within("CanopyTurbulence", c, "obu_canopy", turbulence_of(c).obu, OBU_TOL)
        t = turbulence_of(c, obu=c.after["obu_canopy"])
        names = (
            "Lc",
            "taf",
            "qaf",
            "obu",
            "beta",
            "zdisp",
            "PrSc",
            "ustar",
            "gac_to_hc",
            "z0m",
            "uaf",
        )
        out = {f"{name}_canopy": getattr(t, name) for name in names}
        out.update(
            wind_profile=t.wind,
            mflx_profile=t.mflx,
            gac_profile=t.gac,
            kc_eddy_profile=t.kc_eddy,
            gac0_soil=t.gac0,
        )
        return out

    _run("CanopyTurbulence", adapter)


def test_leaf_photosynthesis_equals_the_fortran():
    """Photosynthesis with the water-use-efficiency optimization (``gs_type = 2``, bisection),
    co-limitation, acclimation and the leaf water potential's stress. The unstressed
    conductance is solved more closely than Fortran's bisection, which stops within
    ``GS_TOL``: it is required within that of the Fortran's, and the other outputs, computed
    from the Fortran's unstressed conductance, equal the Fortran's."""

    def photosynthesis_of(c: Case, gspot=None):
        b, s = c.before, c.shared
        assert s["MLclm_varctl%gs_type"] == 2 and s["MLclm_varctl%gs_solver"] == 2
        return photosynthesis.leaf_photosynthesis(
            c.layers(), b["dpai_profile"], b["eair_profile"], b["cair_profile"], b["tleaf_leaf"],
            b["vcmax25_leaf"], b["jmax25_leaf"], b["rd25_leaf"], b["kp25_leaf"], b["apar_leaf"],
            b["gbc_leaf"], b["gbv_leaf"], b["lwp_leaf"], b["o2ref_forcing"], b["pref_forcing"],
            b["tacclim_forcing"],
            iota=s["MLpftcon%iota_SPA"], gs_min=s["MLpftcon%gsmin_SPA"],
            psi50_gs=s["MLpftcon%psi50_gs"], shape_gs=s["MLpftcon%shape_gs"],
            c3=bool(s["pftcon%c3psn"] == 1.0), stomatal_conductance="wue",
            water_stress=s["MLclm_varctl%gspot_type"] == 1,
            colimitation=s["MLclm_varctl%colim_type"] == 1,
            acclimation=s["MLclm_varctl%acclim_type"] == 1, wue_solver="bisection", gspot=gspot,
        )  # fmt: skip

    def adapter(c: Case):
        leafy = (c.before["dpai_profile"] > 0.0)[:, None]
        gspot = np.where(leafy, c.after["gspot_leaf"], 0.0)
        ours = np.where(leafy, photosynthesis_of(c).gspot, 0.0)
        _within("LeafPhotosynthesis", c, "gspot_leaf", ours, GS_TOL, leaf=c.leaf)
        ps = photosynthesis_of(c, gspot=jnp.asarray(gspot))
        return {f"{name}_leaf": v for name, v in ps._asdict().items()}

    fields = tuple(f"{name}_leaf" for name in photosynthesis.Photosynthesis._fields)
    _run("LeafPhotosynthesis", adapter, leaf_fields=fields)


def test_flux_profile_solution_equals_the_fortran():
    """The implicit flux-profile solution (``flux_profile_type = 1``) with the leaf and soil
    fluxes."""

    def adapter(c: Case):
        b = c.before
        assert c.shared["MLclm_varctl%flux_profile_type"] == 1
        f = flux_profile.implicit(
            flux_profile.Canopy(
                b["dpai_profile"], b["fwet_profile"], b["fdry_profile"], b["fracsun_profile"],
                b["cpleaf_profile"], b["gac_profile"], b["tair_bef_profile"],
                b["eair_bef_profile"], b["gbh_leaf"], b["gbv_leaf"], b["gs_leaf"],
                b["rnleaf_leaf"], b["tleaf_bef_leaf"],
            ),
            flux_profile.Ground(
                b["tg_bef_soil"], b["rhg_soil"], b["rnsoi_soil"], b["soilres_soil"],
                b["soil_t_soil"], b["soil_dz_soil"], b["soil_tk_soil"], b["gac0_soil"],
            ),
            flux_profile.Reference(
                b["pref_forcing"], b["rhomol_forcing"], b["cpair_forcing"], b["tref_forcing"],
                b["thref_forcing"], b["eref_forcing"],
            ),
            c.layers(),
            DTIME_ML,
        )  # fmt: skip
        out = {
            "tair_profile": f.tair,
            "eair_profile": f.eair,
            "shair_profile": f.shair,
            "etair_profile": f.etair,
            "stair_profile": f.stair,
            "tg_soil": f.soil.tg,
            "eg_soil": f.soil.eg,
            "shsoi_soil": f.soil.shsoi,
            "lhsoi_soil": f.soil.lhsoi,
            "gsoi_soil": f.soil.gsoi,
            "etsoi_soil": f.soil.etsoi,
        }
        for name in ("tleaf", "stleaf", "shleaf", "lhleaf", "evleaf", "trleaf"):
            out[f"{name}_leaf"] = getattr(f.leaf, name)
        return out

    def scales(c: Case):
        """Fluxes that are differences of nearly equal terms, compared against the size of
        those terms: between layers ``gac (e1 - e2) / pref`` and ``cpair gac (t1 - t2)``, air
        storage ``rhomol cpair (t - t_bef) dz / dt``, leaf storage ``cpleaf (t - t_bef) / dt``."""
        b = c.before
        return {
            "etair_profile": b["gac_profile"] * b["eair_profile"] / b["pref_forcing"],
            "shair_profile": b["cpair_forcing"] * b["gac_profile"] * b["tair_profile"],
            "stair_profile": b["rhomol_forcing"]
            * b["cpair_forcing"]
            * b["tair_profile"]
            * b["dz_profile"]
            / DTIME_ML,
            "stleaf_leaf": b["cpleaf_profile"][:, None] * b["tleaf_leaf"] / DTIME_ML,
        }

    _run("FluxProfileSolution", adapter, scales=scales)


# ---------------------------------------------------------------------------------------------
# The Runge-Kutta update, the canopy totals
# ---------------------------------------------------------------------------------------------


def test_runge_kutta_update_equals_the_fortran():
    """The classical fourth-order method (``runge_kutta_type = 41``)."""
    fields = {"tair": "_profile", "eair": "_profile", "h2ocan": "_profile",
              "tleaf": "_leaf", "lwp": "_leaf", "tg": "_soil"}  # fmt: skip

    def adapter(c: Case):
        b = c.before
        assert (
            b["dtair_profile"].shape[-1] == 4
        )  # four stages (runge_kutta_type is a parameter, not recorded)

        def gather(fmt):
            return integrators.Integrated(**{n: b[fmt.format(n=n, s=s)] for n, s in fields.items()})

        new, increment, k = integrators.runge_kutta_update(
            c.irk, integrators.TABLEAUS["rk4"], c.layers(),
            gather("{n}_bef{s}"), gather("{n}{s}"), gather("d{n}{s}"),
        )  # fmt: skip
        out = {}
        for n, s in fields.items():
            out[n + s] = getattr(new, n)
            out["d" + n + s] = jnp.asarray(b["d" + n + s]).at[..., k].set(getattr(increment, n))
        return out

    _run("RungeKuttaUpdate", adapter)


def test_canopy_totals_equal_the_fortran():
    """The canopy totals of a step from the step's averaged fluxes, which the Fortran holds
    in the canopy fields at this point. The JAX code computes only the totals that outputs
    and checks read (``canopy.CanopyTotals``); Fortran's source profiles and layer means
    (``*src_profile``, ``*_mean_profile`` other than the leaf water potential's) are not
    translated. The latent heat at the canopy top is given as Fortran computes it
    (``etair(ncan) * LatVap(tref)``)."""
    from clm_ml.processes import canopy
    from clm_ml.processes.water_vapor import lat_vap

    def adapter(c: Case):
        b = c.before
        assert c.shared["MLclm_varctl%flux_profile_type"] == 1
        layers = c.layers()
        names = {"lwup": "lwup_canopy", "swsoi": "swsoi_soil", "lwsoi": "lwsoi_soil",
                 "shsoi": "shsoi_soil", "lhsoi": "lhsoi_soil", "etsoi": "etsoi_soil",
                 "gsoi": "gsoi_soil", "swskyb": "swskyb_forcing", "swskyd": "swskyd_forcing",
                 "lwsky": "lwsky_forcing"}  # fmt: skip
        values = {}
        for name in canopy.SubstepFluxes._fields:
            field = names.get(name) or next(
                (f for f in (name + "_profile", name + "_leaf") if f in b), None
            )
            values[name] = b[field] if field in b else jnp.nan
        values["lhtop"] = b["etair_profile"][b["ncan_canopy"] - 1] * lat_vap(b["tref_forcing"])
        values["lhtop_ground"] = 0.0
        leaves = canopy.CanopyLeaves(
            b["dpai_profile"], b["fracsun_profile"], b["fwet_profile"], b["fdry_profile"],
            b["wind_profile"], b["tair_profile"], b["vcmax25_profile"], b["tleaf_leaf"],
            b["lwp_leaf"], b["vcmax25_leaf"],
        )  # fmt: skip
        t = canopy.canopy_totals(
            layers,
            canopy.SubstepFluxes(**values),
            leaves,
            b["lai_canopy"],
            b["sai_canopy"],
            flux_profile_type=1,
        )
        out = {
            f"{name}_canopy": v
            for name, v in t._asdict().items()
            if name not in ("lwp_mean", "errors")
        }
        out["lwp_mean_profile"] = t.lwp_mean
        return out

    _run("CanopyFluxesDiagnostics", adapter)


# ---------------------------------------------------------------------------------------------
# The soil column (the offline driver's routines around the canopy)
# ---------------------------------------------------------------------------------------------

CHATS_SOIL_COLOR = 15  # CHATS7's soil colour class (the Fortran's isoicol, not recorded)
DTIME_CLM = 1800.0  # the CLM step of the CHATS runs, s


def test_soil_albedo_equals_the_fortran():
    from clm_ml.setup.tables import ALBDRY, ALBSAT

    def adapter(c: Case):
        k = CHATS_SOIL_COLOR - 1
        albsat = jnp.asarray([ALBSAT[0][k], ALBSAT[1][k]])
        albdry = jnp.asarray([ALBDRY[0][k], ALBDRY[1][k]])
        vol = c.before["waterstatebulk_inst%h2osoi_vol_col"][0]
        albgrd, albgri = soil.soil_albedo(vol, albsat, albdry)
        return {"surfalb_inst%albgrd_col": albgrd, "surfalb_inst%albgri_col": albgri}

    _run("SoilAlbedo", adapter)


def test_soil_evaporative_resistance_equals_the_fortran():
    def adapter(c: Case):
        b = c.before
        dsl, soilresis = soil.soil_evaporative_resistance(
            b["waterstatebulk_inst%h2osoi_liq_col"][0], b["waterstatebulk_inst%h2osoi_ice_col"][0],
            b["temperature_inst%t_soisno_col"][0], b["col%dz"][0],
            b["soilstate_inst%watsat_col"][0], b["soilstate_inst%sucsat_col"][0],
            b["soilstate_inst%bsw_col"][0],
        )  # fmt: skip
        return {"soilstate_inst%dsl_col": dsl, "soilstate_inst%soilresis_col": soilresis}

    def scales(c: Case):
        """Differs from CLM-ml v2 (decision 239): Fortran writes 0.8, 2.12e-5 and 273.15
        without ``_r8`` and so uses their single-precision values, ours the decimals: the two
        values differ by up to 1.8e-8 relative, compared at 20 times ``REL_TOL``."""
        return {
            k: 20.0 * np.abs(c.after[k])
            for k in ("soilstate_inst%dsl_col", "soilstate_inst%soilresis_col")
        }

    _run("calc_soilevap_resis", adapter, scales=scales)


def test_soil_hydraulic_properties_equal_the_fortran():
    def adapter(c: Case):
        b = c.before
        hk, smp = soil.soil_hydraulic_properties(
            b["waterstatebulk_inst%h2osoi_liq_col"], b["col%dz"], b["soilstate_inst%watsat_col"],
            b["soilstate_inst%hksat_col"], b["soilstate_inst%sucsat_col"],
            b["soilstate_inst%bsw_col"], b["col%nbedrock"], b["soilstate_inst%hk_l_col"],
            b["soilstate_inst%smp_l_col"],
        )  # fmt: skip
        return {"soilstate_inst%hk_l_col": hk, "soilstate_inst%smp_l_col": smp}

    _run("SoilWater", adapter)


def _thermal_properties(c: Case) -> soil.ThermalProperties:
    b = c.before
    return soil.soil_thermal_properties(
        b["temperature_inst%t_soisno_col"], b["waterstatebulk_inst%h2osoi_liq_col"],
        b["waterstatebulk_inst%h2osoi_ice_col"], b["waterstatebulk_inst%h2osfc_col"],
        b["water_inst%h2osno_col"], b["col%dz"], b["col%z"], b["col%zi"],
        b["soilstate_inst%watsat_col"], b["soilstate_inst%tkmg_col"],
        b["soilstate_inst%tkdry_col"], b["soilstate_inst%csol_col"], b["col%nbedrock"],
    )  # fmt: skip


def test_soil_thermal_properties_equal_the_fortran():
    """The conductivity of each level (``thk``); the interface conductivity and the heat
    capacity are work arrays of the driver, compared through the soil temperature."""
    _run("SoilThermProp", lambda c: {"soilstate_inst%thk_col": _thermal_properties(c).thk})


def test_soil_temperature_equals_the_fortran():
    """CLM-ml v2's heat diffusion through the soil levels with the canopy's ground heat flux
    (the step's average) at the top, over one CLM step."""

    def adapter(c: Case):
        b = c.before
        props = _thermal_properties(c)
        t, _ = soil.soil_temperature(
            b["temperature_inst%t_soisno_col"],
            props.tk,
            props.cv,
            b["col%z"],
            b["gsoi_soil"],
            DTIME_CLM,
        )
        return {"temperature_inst%t_soisno_col": t}

    _run("SoilTemperature", adapter)


# ---------------------------------------------------------------------------------------------
# The layer grid, the averaging over the sub-steps
# ---------------------------------------------------------------------------------------------


def test_vertical_structure_equals_the_fortran():
    """The layer grid of the first step. The reference height is the tower's forcing height,
    which the routine copies (taken from the Fortran's value after the call)."""
    from clm_ml.setup import canopy as setup_canopy

    def adapter(c: Case):
        b, a, s = c.before, c.after, c.shared
        n = len(b["dz_profile"])
        g = setup_canopy.vertical_structure(
            [a["zref_forcing"]], [b["canopystate_inst%htop_patch"]],
            [b["pbeta_lai_canopy"]], [b["pbeta_sai_canopy"]],
            [s["MLclm_varctl%nlayer_within"]], [s["MLclm_varctl%nlayer_above"]], n,
            s["MLclm_varctl%dz_tall"], s["MLclm_varctl%dz_short"], s["MLclm_varctl%dz_param"],
            s["MLclm_varctl%dpai_min"],
        )  # fmt: skip
        ncan = int(g["n_layers"][0])
        return {
            "ztop_canopy": b["canopystate_inst%htop_patch"],
            "zbot_canopy": g["zbot"][0],
            "ncan_canopy": ncan,
            "ntop_canopy": int(g["n_within"][0]),
            "nbot_canopy": int(g["first_leafy"][0]) + 1,
            "zw_profile": g["zw"][0][: ncan + 1],
            "dz_profile": g["dz"][0][:ncan],
            "zs_profile": g["zs"][0][:ncan],
            "dlai_frac_profile": g["dlai_frac"][0][:ncan],
            "dsai_frac_profile": g["dsai_frac"][0][:ncan],
        }

    _run("initVerticalStructure", adapter)


def test_substep_averages_equal_the_fortran():
    """The averages over the six sub-steps of a CLM step: the sums of the sub-steps' values
    (each recorded before the integration of its sub-step), times 1/6, against the values
    the Fortran holds after the integration of the last sub-step."""
    from clm_ml.processes import canopy

    names = {"ustar": "ustar_canopy", "beta": "beta_canopy", "obu": "obu_canopy",
             "z0m": "z0m_canopy", "zdisp": "zdisp_canopy", "lwup": "lwup_canopy",
             "swsoi": "swsoi_soil", "lwsoi": "lwsoi_soil", "rnsoi": "rnsoi_soil",
             "shsoi": "shsoi_soil", "lhsoi": "lhsoi_soil", "etsoi": "etsoi_soil",
             "gsoi": "gsoi_soil", "gac0": "gac0_soil", "qflx_intr": "qflx_intr_canopy",
             "qflx_tflrain": "qflx_tflrain_canopy", "qflx_tflsnow": "qflx_tflsnow_canopy",
             "swskyb": "swskyb_forcing", "swskyd": "swskyd_forcing",
             "lwsky": "lwsky_forcing"}  # fmt: skip
    by_step: dict = {}
    for c in _cases("MLTimeStepFluxIntegration"):
        by_step.setdefault(c.label.rsplit(" sub-step", 1)[0], {})[c.nstep_ml] = c
    complete = {k: v for k, v in by_step.items() if sorted(v) == list(range(1, 7))}
    assert len(complete) >= 2
    compared = 0
    for steps in complete.values():
        fields = {}
        for field in canopy.SubstepFluxes._fields:
            name = names.get(field) or next(
                (f for f in (field + "_profile", field + "_leaf") if f in steps[1].before), None
            )
            if name is not None and name in steps[1].before:
                fields[field] = name
        values = [
            {f: jnp.asarray(steps[s].before[n]) for f, n in fields.items()} for s in range(1, 7)
        ]
        sums = canopy.zero_sums(values[0])
        for v in values:
            sums = canopy.accumulate(sums, v)
        means = canopy.average(sums, 6)
        got = {n: means[f] for f, n in fields.items()}
        compared += _compare("MLTimeStepFluxIntegration", steps[6], got)
    assert compared > 0
