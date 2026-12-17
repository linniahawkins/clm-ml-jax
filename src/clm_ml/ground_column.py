"""The ground column of one patch: the soil levels and the snow on them, before and after
the fluxes of the step.

``column_start`` prepares what the fluxes at the surface read: the soil water of the step
(the state's, or the CLM history record's), the levels' thermal and hydraulic properties,
the ground albedo, the soil's evaporative resistance and surface humidity, and, with the
snowpack, the snow at the start of the step and the ground surface on top of it.
``column_end`` takes the step means of the fluxes at the surface (:class:`GroundFluxes`) and
moves the column on: the temperature of the snow layers and soil levels, freezing and
thawing, the snow's water, the soil hydrology, and the snowpack's end of step. The surface
above the column (the multilayer canopy, ``clm_ml.step``) computes the fluxes in between.

Fortran reference: clm_driver.F90::clm_drv (the soil and snow routines around the canopy).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from clm_ml.checks import SNOW_WATER, SOIL_TEMPERATURE, SOIL_WATER
from clm_ml.processes import canopy, snow, snowpack, soil
from clm_ml.processes.constants import denh2o, denice
from clm_ml.processes.hydrology import soil_hydrology
from clm_ml.processes.surface_runoff import (
    ground_vapor_fluxes,
    microtopography,
    pond_fraction,
    pond_threshold,
)
from clm_ml.state import Diagnostics, SnowState, SoilState


def _fill(like: Array) -> Array:
    """``spval`` shaped as ``like``: the value of slots the step does not compute (above the
    top layer in use, soil levels below bedrock), as CLM-ml v2 fills them."""
    return jnp.full(jnp.shape(like), canopy.SPVAL, dtype=jnp.float64)


def _record(errors: Array, check: int, err) -> Array:
    """``errors`` with ``|err|`` (largest element) recorded for ``check``."""
    return errors.at[check].max(jax.lax.stop_gradient(jnp.max(jnp.abs(jnp.asarray(err)))))


class ColumnStart(NamedTuple):
    """The ground column at the start of the step, as the fluxes at the surface read it."""

    water: soil.SoilWater  # the step's soil water (every level)
    liq: Array  # (level,) liquid water, kg/m2
    ice: Array  # (level,) ice, kg/m2
    pond: Any  # the ponded fraction (freeze and thaw), or None
    excess: Any  # (level,) excess ice, kg/m2, or None
    dz_x: Array  # (level,) thicknesses with the excess ice
    z_x: Array  # (level,) depths with the excess ice
    zi_x: Array  # (level,) interface depths with the excess ice
    thermal: soil.ThermalProperties
    hk_l: Array  # (n_soil,) hydraulic conductivity, mm/s
    smp_l: Array  # (n_soil,) matric potential, mm
    snow_before: Array  # () snow lying on the ground (no layers), kg/m2
    albgrd: Array  # (band,) direct-beam ground albedo
    albgri: Array  # (band,) diffuse ground albedo
    soilresis: Array  # () soil evaporative resistance, s/m
    elai: Array  # () leaf area index above the snow
    esai: Array  # () stem area index above the snow
    rhg: Array  # () relative humidity of the ground's surface
    lam_ground: Any  # () latent heat of the ground's vapour flux, J/mol, or None
    surface_t: Array  # () temperature of the ground's surface layer, K
    surface_dz: Array  # () depth of that layer's middle, m
    surface_tk: Array  # () its thermal conductivity, W/m/K
    emg: Any  # () ground emissivity with the snowpack, or None
    z0mg: Any  # () ground roughness with the snowpack, m, or None
    on_snow: Any  # () whether the ground's surface is snow, or None
    snow_start: Any  # snowpack.SnowStart with the snowpack, or None
    #: snowpack.SnowFall: the step's snowfall formed before the fluxes (``snowfall_first``),
    #: or None
    fall: Any = None
    #: () the snow-covered fraction the surface's roughness and emissivity use: after the
    #: snowfall with ``snowfall_first``, else at the start of the step (0 without the
    #: snowpack)
    frac_sno: Any = None


class GroundFluxes(NamedTuple):
    """The step means of the fluxes at the top of the ground column."""

    gsoi: Array  # () ground heat flux into the top layer, W/m2
    qflx_tflrain: Array  # () rain reaching the ground, kg/m2/s
    qflx_tflsnow: Array  # () snow reaching the ground, kg/m2/s
    swsoi: Array  # (band,) sunlight absorbed by the ground, W/m2
    swbeam: Array  # (band,) direct sunlight onto the ground, W/m2
    swdwn: Array  # (band,) diffuse sunlight onto the ground, W/m2
    ground_evaporation: Array  # () the ground's water vapour flux, mm/s (positive: up)
    transpiration: Array  # () water taken by the roots, mm/s
    root_uptake: Any  # (n_soil,) each level's water to the roots, mm/s (predicted water)
    #: () ground temperature that decides between frost and dew, K, or None: the surface's
    #: at the end of the heat solve (CLM's; every patch)
    t_grnd: Any
    #: () derivative of ``gsoi`` with respect to the surface temperature, W/m2/K: CLM's
    #: surface energy balance in the heat solve (bare ground); None: ``gsoi`` is given
    dhsdt: Any = None
    #: () derivative of ``ground_evaporation`` with respect to the surface temperature,
    #: mm/s/K: the evaporation is corrected by the step's change of the surface temperature
    #: (bare ground; CLM's SoilFluxes); None: no correction
    cgrndl: Any = None
    #: () the ground's sunlight its surface energy balance left out, W/m2: absorbed below the
    #: top snow layer (the canopy's surface takes only the top layer's share); None: ``gsoi``
    #: holds all of it
    sw_below: Any = None


class ColumnEnd(NamedTuple):
    """The ground column after the step."""

    soil: SoilState
    snow: SnowState
    errors: Array  # the conservation checks, with the column's recorded
    diagnostics: dict  # the column's Diagnostics fields
    t_surface: Array  # () temperature of the surface layer at the end of the heat solve, K
    ground_evaporation: Array  # () the ground's vapour flux, corrected (``cgrndl``), mm/s
    evaporation_unmet: Array  # () vapour flux the top snow layer could not give, mm/s
    #: () heat flux the column took in at its top, W/m2: ``gsoi``, with ``dhsdt`` times the
    #: change of the top row's temperature (its temperature before the solve to the surface
    #: temperature at the end)
    heat_into_top: Array


def column_start(
    state, inputs, k, params, snicar_tables, solar_zen, options, snowfall_first=False
) -> ColumnStart:
    """The ground column at the start of the step: the step's soil water (with predicted
    soil water: the state's; otherwise the CLM history record's); the levels thickened by
    excess ice; soil albedo, evaporative resistance, thermal and hydraulic properties; with
    the snowpack, the snow at the start of the step, its albedo and the leaf and stem area
    above it; the surface humidity and latent heat of the ground's vapour flux; and the
    ground surface (the top soil level, or the top snow layer where there are layers).

    ``inputs``: the step's ``StepInputs``; ``k``: the patch's ``PatchConstants``;
    ``snicar_tables``: the snow's optical tables (``snow.pack: layers``), or None.
    ``snowfall_first`` (static; bare ground): with the snowpack, the step's snowfall
    (``inputs.snow``, all of it reaching the ground) and the first layer are formed here,
    before the fluxes, as CLM forms them, and the ground surface is that of the pack after
    the snowfall. Under a canopy the snow reaching the ground is known only after the
    canopy's sub-steps, so it is formed in :func:`column_end`.

    Fortran reference: clmDataMod.F90::clmData; SurfaceAlbedoMod.F90::SoilAlbedo;
    SurfaceResistanceMod.F90::calc_soil_resistance_sl14; MLSoilTemperatureMod.F90::SoilThermProp.
    """
    t_soil = state.soil.temperature
    n_soil = options.n_soil
    zero = jnp.zeros((), t_soil.dtype)

    predicted = options.soil_water == "predicted"
    freezes = predicted and options.freeze_thaw
    below = jnp.zeros(k.dz.shape[0] - n_soil, t_soil.dtype)
    pond = None
    if freezes:
        # the state's liquid water and ice. The fraction of the ground under ponded water
        # is found first, as in CLM: a pond too small to keep joins the top level's water.
        # Not in CLM-ml v2.
        pond = pond_fraction(
            state.soil.surface_water, state.soil.liquid_water[0],
            microtopography(
                k.topo_slope, params.hydrology.slopebeta, params.hydrology.slopemax
            ),
            float(options.step_seconds),
        )  # fmt: skip
        liq = jnp.concatenate([pond.h2osoi_liq_top[None], state.soil.liquid_water[1:], below])
        ice_state = jnp.concatenate([state.soil.ice, below])
        water = soil.SoilWater(liq / (k.dz * denh2o) + ice_state / (k.dz * denice), liq, ice_state)
    elif predicted:
        # the state's soil water (all liquid; no water in the levels below the
        # hydrologically active ones)
        liq = jnp.concatenate([state.soil.liquid_water, below])
        water = soil.SoilWater(liq / (k.dz * denh2o), liq, jnp.zeros_like(liq))
    else:
        # CLM history record: LAI, SAI (patch) and soil water (column) — clmDataMod::clmData
        water = soil.soil_water_from_history(
            inputs.h2osoi, inputs.h2osoi_factor, k.dz, k.watsat, k.nbedrock,
            n_soil=n_soil, n_adjust=options.n_soil_adjust,
        )  # fmt: skip
    liq, ice = water.h2osoi_liq, water.h2osoi_ice

    # Excess ice (CLM's use_excess_ice): the levels thickened by the ice beyond their pores
    # for the thermal properties, the temperature solution and the phase change, as CLM's
    # SoilTemperature thickens them. Not in CLM-ml v2.
    if options.excess_ice:
        excess = jnp.concatenate([state.soil.excess_ice, below])
        dz_x = k.dz + excess / denice
        zi_x = k.zi + jnp.cumsum(excess) / denice
        z_x = 0.5 * (jnp.concatenate([zero[None], zi_x[:-1]]) + zi_x)
    else:
        excess, dz_x, z_x, zi_x = None, k.dz, k.z, k.zi

    # Soil albedo, evaporative resistance, thermal and hydraulic properties (no snow, no
    # surface water: clm_drv sets them to 0)
    albgrd, albgri = soil.soil_albedo(water.h2osoi_vol[0], k.albsat, k.albdry)
    _, soilresis = soil.soil_evaporative_resistance(
        liq[0], ice[0], t_soil[0], k.dz[0], k.watsat[0], k.sucsat[0], k.bsw[0]
    )
    # the snow lying on the ground adds its heat capacity to the top level's (freeze and
    # thaw; no snow otherwise)
    snow_before = state.soil.snow if freezes else zero
    thermal = soil.soil_thermal_properties(
        t_soil, liq, ice, zero, snow_before, dz_x, z_x, zi_x, k.watsat, k.tkmg, k.tkdry,
        k.csol, k.nbedrock, excess_ice=excess,
    )  # fmt: skip
    hk_l, smp_l = soil.soil_hydraulic_properties(
        liq[:n_soil], k.dz[:n_soil], k.watsat[:n_soil], k.hksat[:n_soil], k.sucsat[:n_soil],
        k.bsw[:n_soil], k.nbedrock, _fill(k.dz[:n_soil]), _fill(k.dz[:n_soil]),
    )  # fmt: skip

    # The snowpack (snow.pack: layers; not in CLM-ml v2): the snow at the start of the step,
    # its albedo (SNICAR, with the soil's below it), and the canopy buried by its depth
    layers_mode = freezes and options.snow_pack == "layers"
    elai, esai = inputs.elai, inputs.esai
    snow_start = None
    if layers_mode:
        sp = params.snow
        snow_start = snowpack.start_of_step(
            state.snow, state.soil.snow, jnp.cos(solar_zen), albgrd, albgri, inputs.elai,
            inputs.esai, k.ztop, k.short_vegetation, snicar_tables, sp,
            options.snow_table_derivative,
        )  # fmt: skip
        ga = snow_start.albedo
        albgrd, albgri, elai, esai = ga.albgrd, ga.albgri, snow_start.elai, snow_start.esai

    if freezes:
        # CLM's surface humidity and latent heat (not in CLM-ml v2): the pore water is the
        # liquid water and the ice, and the ground's vapour flux takes the heat of
        # sublimation when the top level holds ice and no liquid water
        smp_top = soil.surface_matric_potential(
            liq[0], ice[0], k.dz[0], k.watsat[0], k.sucsat[0], k.bsw[0]
        )
        rhg = canopy.soil_surface_humidity(smp_top, t_soil[0])
        lam_ground = snowpack.vapour_latent_heat(liq[0], ice[0])
    else:
        rhg = canopy.soil_surface_humidity(smp_l[0], t_soil[0])
        lam_ground = None
    # The step's snowfall before the fluxes (bare ground; CLM's HandleNewSnow): the
    # surface is then the pack after it
    fall = None
    frac_sno = state.snow.covered_fraction if layers_mode else zero
    surface_start, surface_snow = snow_start, state.snow
    if layers_mode and snowfall_first:
        dtime = float(options.step_seconds)
        fall = snowpack.snowfall(
            snow_start, state.snow, inputs.snow, inputs.tref, inputs.uref, dtime, k, sp
        )
        frac_sno = fall.new_snow.frac_sno
        surface_start = snow_start._replace(pack=fall.layers)
        surface_snow = state.snow._replace(
            covered_fraction=frac_sno, melt_since_snowfall=fall.started.snomelt_accum
        )
    # The ground surface of the fluxes: the soil's, or with the snowpack its top layer where
    # there are layers
    soil_t_g, soil_dz_g, soil_tk_g = t_soil[0], k.soil_dz, thermal.thk[0]
    emg_ground = z0mg_ground = snow_ground = None
    if layers_mode:
        gs = snowpack.ground_surface(
            surface_start, surface_snow, soil_t_g, soil_dz_g, soil_tk_g, rhg, lam_ground, sp
        )
        soil_t_g, soil_dz_g, soil_tk_g, rhg, lam_ground = gs.t, gs.dz, gs.tk, gs.rhg, gs.lam
        emg_ground, z0mg_ground, snow_ground = gs.emg, gs.z0mg, gs.on_snow

    return ColumnStart(
        water=water, liq=liq, ice=ice, pond=pond, excess=excess, dz_x=dz_x, z_x=z_x,
        zi_x=zi_x, thermal=thermal, hk_l=hk_l, smp_l=smp_l, snow_before=snow_before,
        albgrd=albgrd, albgri=albgri, soilresis=soilresis, elai=elai, esai=esai, rhg=rhg,
        lam_ground=lam_ground, surface_t=soil_t_g, surface_dz=soil_dz_g, surface_tk=soil_tk_g,
        emg=emg_ground, z0mg=z0mg_ground, on_snow=snow_ground, snow_start=snow_start,
        fall=fall, frac_sno=frac_sno,
    )  # fmt: skip


def column_end(
    state, start: ColumnStart, fluxes: GroundFluxes, inputs, k, params, snicar_tables, errors,
    options,
) -> ColumnEnd:  # fmt: skip
    """The ground column after the step, from the step means of the fluxes at its top: the
    temperature of the soil levels (and the snow layers above them) with the ground heat flux
    at the top; freezing and thawing; with predicted soil water, the soil hydrology driven by
    the water reaching the ground, the ground's vapour flux and the roots' uptake, and with
    the snowpack the water in the snow and the snowpack's end of step. The conservation
    checks of the column are recorded in ``errors``.

    With ``fluxes.dhsdt`` (bare ground) the heat flux into the top is CLM's linearized
    surface energy balance, solved with the levels and fed back through the phase change;
    the ponded water has no temperature of its own (one ground surface), so the feedback is
    the whole top layer's. With ``fluxes.cgrndl`` the ground's vapour flux is corrected by
    the surface temperature's change before the hydrology (CTSM SoilFluxes.F90::SoilFluxes).

    Fortran reference: MLSoilTemperatureMod.F90::SoilTemperature;
    SoilTemperatureMod.F90::Phasechange_beta; clm_driver.F90::clm_drv (the hydrology).
    """
    c = start
    f = fluxes
    t_soil = state.soil.temperature
    n_soil = options.n_soil
    zero = jnp.zeros((), t_soil.dtype)
    predicted = options.soil_water == "predicted"
    freezes = predicted and options.freeze_thaw
    layers_mode = freezes and options.snow_pack == "layers"
    below = jnp.zeros(k.dz.shape[0] - n_soil, t_soil.dtype)
    liq, ice, excess, pond, thermal = c.liq, c.ice, c.excess, c.pond, c.thermal
    dz_x, z_x, zi_x = c.dz_x, c.z_x, c.zi_x
    sp = params.snow if layers_mode else None
    snow_start = c.snow_start

    # Soil temperature — MLSoilTemperatureMod::SoilTemperature (thermal properties of
    # before the fluxes: unchanged in between)
    gsoi = f.gsoi
    dtime = float(options.step_seconds)
    if layers_mode:
        # The snowpack's step up to its water (CLM's order): new snow, the first layer, the
        # snow layers' and soil levels' heat, and their phase change
        sh = snowpack.heat(
            snow_start, state.snow, f.qflx_tflsnow, f.swsoi, f.swbeam, f.swdwn,
            gsoi, inputs.tref, inputs.uref, dtime, t_soil, liq, ice, dz_x, z_x, zi_x, k,
            excess, n_soil, pond.frac_h2osfc, sp, options.phase_change_derivative,
            dhsdt=f.dhsdt, fall=c.fall, sw_below=f.sw_below,
        )  # fmt: skip
        new_snow, fse1, snow_change, change = sh.new_snow, sh.fse, sh.snow_change, sh.change
        t_soil_new, soil_error, t_surface = sh.t_soil, sh.error, sh.t_surface
        t_top_start = sh.t_top_start
    else:
        if f.dhsdt is None:
            t_soil_new, soil_error = soil.soil_temperature(
                t_soil, thermal.tk, thermal.cv, z_x, gsoi, options.step_seconds
            )
        else:
            t_soil_new, soil_error = soil.soil_temperature(
                t_soil, thermal.tk, thermal.cv, z_x, gsoi, options.step_seconds, dhsdt=f.dhsdt
            )
        t_surface = t_soil_new[0]
        t_top_start = t_soil[0]
        if freezes:
            # Freeze and thaw, after the temperature solution (CLM's Phasechange_beta). The
            # snow that reached the ground in the step joins the snow lying there first. The
            # ground heat flux is given to the soil, so the routine has no surface feedback
            # (dhsdT = 0) and takes the heat capacity of the temperature solution: what the
            # levels lose in heat is the latent heat. Not in CLM-ml v2.
            snow_store = c.snow_before + f.qflx_tflsnow * dtime
            feedback = f.dhsdt is not None
            change = soil.phase_change(
                t_soil_new[:n_soil], liq[:n_soil], ice[:n_soil], snow_store, zero,
                dtime / thermal.cv[:n_soil], f.dhsdt if feedback else zero,
                0.0 if feedback else pond.frac_h2osfc, k.watsat[:n_soil],
                k.sucsat[:n_soil], k.bsw[:n_soil], dz_x[:n_soil], dtime,
                excess_ice=None if excess is None else excess[:n_soil],
                derivative=options.phase_change_derivative,
            )  # fmt: skip
            heat = jnp.sum(thermal.cv[:n_soil] * (change.t_soisno - t_soil_new[:n_soil])) / dtime
            soil_error = soil_error - (heat + change.xmf)
            if feedback:
                # the surface flux's change with the phase change's temperature change
                soil_error = soil_error + f.dhsdt * (change.t_soisno[0] - t_soil_new[0])
            t_surface = change.t_soisno[0]
            t_soil_new = jnp.concatenate([change.t_soisno, t_soil_new[n_soil:]])
    errors = _record(errors, SOIL_TEMPERATURE, soil_error)
    heat_into_top = gsoi
    if f.dhsdt is not None:
        heat_into_top = gsoi + f.dhsdt * (t_surface - t_top_start)

    # Soil hydrology (predicted soil water): the step means of the fluxes move the soil
    # water. The ground's water vapour flux is evaporation from the soil and from the
    # pond alike when positive, dew on both when negative; snow reaching the ground enters
    # as liquid water (with freeze and thaw: when the snow lying on the ground melts, and
    # the soil's part of the vapour flux is taken from and given to liquid water and ice
    # as CLM does). Each level gives the roots its share (``fluxes.root_uptake``). Not in
    # CLM-ml v2.
    unset = _fill(zero)
    frozen_names = (
        "h2osoi_ice_soil", "h2osno_soil", "qflx_snomelt_soil", "xmf_soil", "frost_table_soil",
        "zwt_perched_soil", "qflx_drain_perched_soil", "qflx_ice_runoff_soil",
        "qflx_sublimation_soil", "exice_melt_soil", "exice_subs_soil",
    )  # fmt: skip
    frozen_diagnostics = {name: unset for name in frozen_names}
    # the snowpack: unchanged, and its outputs unset, without snow.pack: layers
    snow_state = state.snow
    snow_diagnostics = {
        name: _fill(zero)
        for name in Diagnostics._fields
        if name.endswith("_snow") and not name.endswith("_snow_snow")
    }
    snow_diagnostics.update(
        albgrd_snow=_fill(c.albgrd), albgri_snow=_fill(c.albgrd), albsnd_snow=_fill(c.albgrd),
        albsni_snow=_fill(c.albgrd),
        **{
            name: _fill(jnp.zeros(snow.NLEVSNO))
            for name in Diagnostics._fields
            if name.endswith("_snow_snow")
        },
    )  # fmt: skip
    frozen_diagnostics["h2osoi_ice_soil"] = _fill(liq)
    frozen_diagnostics["excess_ice_soil"] = _fill(liq)
    # the ground's vapour flux after the surface temperature's change (bare ground), and
    # the temperature that decides between frost and dew
    ground_evaporation = f.ground_evaporation
    if f.cgrndl is not None:
        ground_evaporation = ground_evaporation + (t_surface - c.surface_t) * f.cgrndl
    t_grnd = t_surface if f.t_grnd is None else f.t_grnd
    evaporation_unmet = zero
    if predicted:
        hp = params.hydrology
        micro_sigma = microtopography(k.topo_slope, hp.slopebeta, hp.slopemax)
        soil_constants = (
            k.watsat[:n_soil], k.hksat[:n_soil], k.sucsat[:n_soil], k.bsw[:n_soil],
            k.dz[:n_soil], k.z[:n_soil], jnp.concatenate([zero[None], k.zi[:n_soil]]),
            k.nbedrock, k.wtfact, micro_sigma, pond_threshold(micro_sigma, hp.pc),
            k.topo_slope, dtime, hp,
        )  # fmt: skip
        if freezes:
            ground_input = f.qflx_tflrain + change.qflx_snomelt
            # frost or dew by the surface temperature after the heat solve (CLM's t_grnd)
            vapor = ground_vapor_fluxes(
                ground_evaporation, change.h2osoi_liq[0], change.h2osoi_ice[0],
                t_grnd, pond.frac_h2osfc, dtime,
            )  # fmt: skip
            pond_evaporation = ground_evaporation
            if layers_mode:
                # Water in the snow (CLM's SnowWater): with layers the ground's vapour flux
                # is the snow's (one surface) and the rain reaches the pack; what leaves its
                # bottom, and the melt of snow without layers, reaches the soil
                melted = snow_change.layers
                on_snow = melted.n > 0
                top1 = melted.n - 1
                sv = snow.snow_vapor_fluxes(
                    ground_evaporation, snow.at_slot(melted.liquid, top1), snow.at_slot(melted.ice, top1),
                    t_grnd, fse1, dtime,
                )  # fmt: skip
                sv = sv._replace(**{
                    name: jnp.where(on_snow, getattr(sv, name), 0.0) for name in sv._fields
                })  # fmt: skip
                water_in_snow = snow.snow_water(
                    melted, change.h2osno, new_snow.int_snow, new_snow.frac_sno,
                    change.snow_depth, fse1, sv.qflx_soliddew_to_top_layer,
                    sv.qflx_solidevap_from_top_layer, f.qflx_tflrain,
                    sv.qflx_liqdew_to_top_layer, sv.qflx_liqevap_from_top_layer,
                    change.qflx_snomelt, snow_change.qflx_snomelt + change.qflx_snomelt, dtime,
                    wimp=sp.wimp, ssi=sp.ssi,
                )  # fmt: skip
                ground_input = water_in_snow.qflx_rain_plus_snomelt
                vapor = vapor._replace(**{
                    name: jnp.where(on_snow, 0.0, getattr(vapor, name)) for name in vapor._fields
                })  # fmt: skip
                pond_evaporation = jnp.where(on_snow, 0.0, ground_evaporation)
                evaporation_unmet = sv.unmet
            hyd = soil_hydrology(
                change.h2osoi_liq, change.h2osoi_ice, pond.h2osfc,
                state.soil.water_table_depth, ground_input,
                vapor.qflx_liqevap_from_top_layer, pond_evaporation,
                vapor.qflx_liqdew_to_top_layer, f.root_uptake, *soil_constants,
                qflx_soliddew_to_top_layer=vapor.qflx_soliddew_to_top_layer,
                qflx_solidevap_from_top_layer=vapor.qflx_solidevap_from_top_layer,
                t_soisno=change.t_soisno, frost_table=state.soil.frost_table_depth,
                zwt_perched=state.soil.perched_water_table_depth, pond=pond,
                excess_ice=None if excess is None else change.excess_ice,
                fixed_trials=options.richards_trials,
                soil_overflow_derivative=options.soil_overflow_derivative,
            )  # fmt: skip
            soil_liq_new, soil_ice_new, store_new = hyd.h2osoi_liq, hyd.h2osoi_ice, change.h2osno
            if layers_mode:
                # The snowpack's end of step: capping, compaction, combining, dividing,
                # grain growth
                snow_end = snowpack.end_of_step(
                    water_in_snow.layers, change.h2osno, water_in_snow, sh,
                    hyd.h2osoi_liq[0], hyd.h2osoi_ice[0], change.t_soisno[0], k.dz[0],
                    f.qflx_tflsnow, inputs.tref, inputs.uref, dtime, snicar_tables, sp,
                    options.snow_table_derivative,
                )  # fmt: skip
                final, combined, capped = snow_end.layers, snow_end.combined, snow_end.capped
                soil_liq_new = hyd.h2osoi_liq.at[0].set(snow_end.soil_liquid_top)
                soil_ice_new = hyd.h2osoi_ice.at[0].set(snow_end.soil_ice_top)
                store_new, to_soil = snow_end.store, snow_end.to_soil
                # the snow's water balance: snowfall, and rain, dew and frost less
                # evaporation over the layers, less what left for the soil and capping
                snow_total1 = snow_end.total
                gained = f.qflx_tflsnow * dtime + jnp.where(
                    on_snow,
                    fse1 * (
                        f.qflx_tflrain + sv.qflx_liqdew_to_top_layer
                        + sv.qflx_soliddew_to_top_layer - sv.qflx_liqevap_from_top_layer
                        - sv.qflx_solidevap_from_top_layer
                    ) * dtime,
                    0.0,
                )  # fmt: skip
                lost = (
                    water_in_snow.qflx_snow_drain + capped.qflx_snwcp_ice + capped.qflx_snwcp_liq
                ) * dtime + to_soil
                errors = _record(
                    errors, SNOW_WATER, snow_total1 - snow_start.total - (gained - lost)
                )
                snow_state = SnowState(
                    n_layers=final.n.astype(t_soil.dtype), thickness=final.dz, ice=final.ice,
                    liquid_water=final.liquid, temperature=final.temperature,
                    grain_radius=final.grain_radius, depth=combined.snow_depth,
                    covered_fraction=combined.frac_sno, integrated_snowfall=combined.int_snow,
                    melt_since_snowfall=snow_change.snomelt_accum,
                    drainage=water_in_snow.qflx_snow_drain,
                )  # fmt: skip
                ga = snow_start.albedo
                snow_diagnostics = dict(
                    h2osno_total_snow=snow_total1,
                    snow_depth_snow=combined.snow_depth,
                    frac_sno_snow=combined.frac_sno,
                    snl_snow=final.n.astype(t_soil.dtype),
                    albgrd_snow=ga.albgrd,
                    albgri_snow=ga.albgri,
                    albsnd_snow=ga.albsnd,
                    albsni_snow=ga.albsni,
                    qflx_snomelt_snow=snow_change.qflx_snomelt + change.qflx_snomelt,
                    qflx_snofrz_snow=snow_change.qflx_snofrz,
                    qflx_snow_drain_snow=water_in_snow.qflx_snow_drain,
                    qflx_sub_snow=sv.qflx_solidevap_from_top_layer - sv.qflx_soliddew_to_top_layer,
                    qflx_evap_unmet_snow=sv.unmet,
                    qflx_snwcp_snow=capped.qflx_snwcp_ice + capped.qflx_snwcp_liq,
                    z0mg_snow=c.z0mg,
                    elai_snow=c.elai,
                    esai_snow=c.esai,
                    t_snow_snow=final.temperature,
                    dz_snow_snow=final.dz,
                    ice_snow_snow=final.ice,
                    liq_snow_snow=final.liquid,
                    rds_snow_snow=final.grain_radius,
                )
            soil_state = SoilState(
                temperature=t_soil_new,
                liquid_water=soil_liq_new,
                surface_water=hyd.h2osfc,
                water_table_depth=hyd.zwt,
                ice=soil_ice_new,
                snow=store_new,
                frost_table_depth=hyd.frost_table,
                perched_water_table_depth=hyd.zwt_perched,
                excess_ice=state.soil.excess_ice if excess is None else change.excess_ice,
            )
            frozen_diagnostics = dict(
                h2osoi_ice_soil=ice,
                h2osno_soil=store_new,
                qflx_snomelt_soil=change.qflx_snomelt,
                xmf_soil=change.xmf,
                frost_table_soil=hyd.frost_table,
                zwt_perched_soil=hyd.zwt_perched,
                qflx_drain_perched_soil=hyd.qflx_drain_perched,
                qflx_ice_runoff_soil=hyd.qflx_ice_runoff_xs,
                qflx_sublimation_soil=(1.0 - pond.frac_h2osfc)
                * vapor.qflx_solidevap_from_top_layer,
            )
            if excess is None:
                frozen_diagnostics.update(
                    excess_ice_soil=_fill(liq), exice_melt_soil=unset, exice_subs_soil=unset
                )
            else:
                frozen_diagnostics.update(
                    excess_ice_soil=jnp.concatenate([change.excess_ice, below]),
                    exice_melt_soil=jnp.sum(excess[:n_soil] - change.excess_ice) / dtime,
                    exice_subs_soil=jnp.sum(change.exice_subs) / dtime,
                )
        else:
            ground_input = f.qflx_tflrain + f.qflx_tflsnow
            hyd = soil_hydrology(
                liq[:n_soil], ice[:n_soil], state.soil.surface_water,
                state.soil.water_table_depth, ground_input,
                jnp.maximum(ground_evaporation, 0.0), ground_evaporation,
                jnp.maximum(-ground_evaporation, 0.0), f.root_uptake, *soil_constants,
                fixed_trials=options.richards_trials,
                soil_overflow_derivative=options.soil_overflow_derivative,
            )  # fmt: skip
            soil_state = state.soil._replace(
                temperature=t_soil_new,
                liquid_water=hyd.h2osoi_liq,
                surface_water=hyd.h2osfc,
                water_table_depth=hyd.zwt,
            )
        errors = _record(errors, SOIL_WATER, hyd.balance_error)
        hydrology_diagnostics = dict(
            qflx_rain_grnd_soil=ground_input,
            qflx_evap_grnd_soil=ground_evaporation,
            qflx_tran_soil=f.transpiration,
            qflx_infl_soil=hyd.qflx_infl,
            qflx_surf_soil=hyd.qflx_surf,
            qflx_drain_soil=hyd.qflx_drain,
            fsat_soil=hyd.fsat,
            frac_h2osfc_soil=hyd.frac_h2osfc,
            h2osfc_soil=hyd.h2osfc,
            zwt_soil=hyd.zwt,
            num_substeps_soil=hyd.num_substeps.astype(t_soil.dtype),
            errh2o_soil=hyd.balance_error,
        )
    else:
        soil_state = state.soil._replace(temperature=t_soil_new, liquid_water=liq[:n_soil])
        hydrology_diagnostics = {
            name: unset
            for name in (
                "qflx_rain_grnd_soil", "qflx_evap_grnd_soil", "qflx_tran_soil", "qflx_infl_soil",
                "qflx_surf_soil", "qflx_drain_soil", "fsat_soil", "frac_h2osfc_soil",
                "h2osfc_soil", "zwt_soil", "num_substeps_soil", "errh2o_soil",
            )
        }  # fmt: skip

    diagnostics = dict(
        h2osoi_liq_soil=liq,
        h2osoi_vol_soil=c.water.h2osoi_vol,
        **hydrology_diagnostics,
        **frozen_diagnostics,
        **snow_diagnostics,
    )
    return ColumnEnd(
        soil=soil_state, snow=snow_state, errors=errors, diagnostics=diagnostics,
        t_surface=t_surface, ground_evaporation=ground_evaporation,
        evaporation_unmet=evaporation_unmet, heat_into_top=heat_into_top,
    )  # fmt: skip
