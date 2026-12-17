"""CLM's snowpack in the step: the snow at the start of the step and the ground surface it
gives the canopy, its heat and phase change with the soil's, and its end of step. The
routines of the snow itself are in :mod:`clm_ml.processes.snow`,
:mod:`clm_ml.processes.snow_albedo` and :mod:`clm_ml.processes.snow_cover`; this module
calls them in CLM's order around CLM-ml's canopy.

Not in CLM-ml v2: CLM's snowpack (CTSM 5.4) with one ground surface (CLM's
``use_subgrid_fluxes = .false.``).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax.numpy as jnp
from jax import Array

from clm_ml.processes import snow, snow_albedo, snow_cover, soil
from clm_ml.processes.constants import hsub, hvap, mmh2o
from clm_ml.processes.constants import z0mg as Z0MG_SOIL


def vapour_latent_heat(liquid, ice) -> Array:
    """Latent heat of the ground's water vapour flux (J/mol): of sublimation where the
    surface level holds ice and no liquid water, of vaporization otherwise (CLM's rule).

    Fortran reference: CTSM BiogeophysPreFluxCalcsMod.F90::CalcInitialTemperatureAndEnergyVars
    (``htvp``).
    """
    return jnp.where((liquid <= 0.0) & (ice > 0.0), hsub, hvap) * mmh2o


class SnowStart(NamedTuple):
    pack: snow.SnowLayers  # the layers at the start of the step
    store: Array  # snow without layers at the start, kg m-2
    total: Array  # all the snow's water at the start, kg m-2
    albedo: Any  # snow_albedo.ground_albedo's result for the step's sun
    elai: Array  # leaf area above the snow
    esai: Array  # stem area above the snow


def start_of_step(
    snow_state, store, coszen, albgrd, albgri, elai, esai, ztop, short, tables, sp, derivative
) -> SnowStart:
    """The pack at the start of the step, the ground's albedo with it (SNICAR, the soil's
    albedo ``albgrd``/``albgri`` below) at the step's sun, and the leaf and stem area buried
    by its depth (the canopy's lowest leaves at the ground: CLM-ml's plant area starts
    there)."""
    pack = snow.SnowLayers(
        snow_state.n_layers.astype(jnp.int32), snow_state.thickness, snow_state.ice,
        snow_state.liquid_water, snow_state.temperature, snow_state.grain_radius,
    )  # fmt: skip
    total = snow.total_snow_water(pack, store)
    ga = snow_albedo.ground_albedo(
        coszen, pack.ice, pack.liquid, pack.n, total, pack.grain_radius,
        snow_state.covered_fraction, albgrd, albgri, tables, sp.snw_rds_min,
        derivative=derivative,
    )  # fmt: skip
    elai, esai = snow.buried_plant_area(
        elai, esai, snow_state.depth, snow_state.covered_fraction, ztop, 0.0, short
    )
    return SnowStart(pack, store, total, ga, elai, esai)


class GroundSurface(NamedTuple):
    t: Array  # temperature of the level under the surface, K
    dz: Array  # depth to that temperature, m
    tk: Array  # conductivity of that level, W m-1 K-1
    rhg: Array  # relative humidity of the air at the surface
    lam: Array  # latent heat of the ground's vapour flux, J/mol
    emg: Array  # emissivity of the ground
    z0mg: Array  # roughness length of the ground, m
    on_snow: Array  # the surface is a snow layer


def ground_surface(start: SnowStart, snow_state, t, dz, tk, rhg, lam, sp) -> GroundSurface:
    """The ground surface of the canopy's fluxes: the top snow layer where there are layers
    (CLM-ml v2's interface to CLM: its temperature, the depth of its middle, its
    conductivity), the air at it saturated, CLM's latent heat by its water; otherwise the
    soil's (``t``, ``dz``, ``tk``, ``rhg``, ``lam``); the ground's emissivity and Meier's
    roughness with the covered fraction.

    Fortran reference: MLCanopyFluxesMod.F90::MLCanopyFluxes (``soil_t``, ``soil_dz``,
    ``soil_tk`` of the first snow/soil layer); CTSM BiogeophysPreFluxCalcsMod.F90 (the
    emissivity), FrictionVelocityMod.F90 (the roughness over snow).
    """
    pack = start.pack
    thk, _ = snow.snow_thermal_properties(
        pack, snow_cover.effective_fraction(snow_state.covered_fraction)
    )
    top = pack.n - 1
    has = pack.n > 0
    z0mg = jnp.where(
        snow_state.covered_fraction > 0.0,
        snow.snow_roughness(
            snow_state.melt_since_snowfall, sp.b1_param, sp.b4_param, sp.meier_param1,
            sp.meier_param2,
        ),
        Z0MG_SOIL,
    )  # fmt: skip
    return GroundSurface(
        t=jnp.where(has, snow.at_slot(pack.temperature, top), t),
        dz=jnp.where(has, 0.5 * snow.at_slot(pack.dz, top), dz),
        tk=jnp.where(has, snow.at_slot(thk, top), tk),
        rhg=jnp.where(has, 1.0, rhg),
        lam=jnp.where(
            has,
            vapour_latent_heat(snow.at_slot(pack.liquid, top), snow.at_slot(pack.ice, top)),
            lam,
        ),
        emg=snow.ground_emissivity(snow_state.covered_fraction),
        z0mg=z0mg,
        on_snow=has,
    )


class SnowFall(NamedTuple):
    new_snow: Any  # snow.add_new_snow's result
    started: Any  # snow.initialize_snow_pack's result
    layers: snow.SnowLayers  # after the snowfall and the first layer
    store: Array  # snow without layers after the snowfall
    fse: Array  # effective covered fraction after the snowfall
    frac_iceold: Array  # (slot,) the layers' ice fraction at the start (1 for a new layer)
    limits: snow.ThicknessLimits


def snowfall(start: SnowStart, snow_state, qflx_snow, tref, uref, dtime, k, sp) -> SnowFall:
    """The step's snowfall on the ground: the new snow added to the top layer or the snow
    without layers, the covered fraction and depth updated, and the first layer formed where
    the snow is deep enough (at 1 cm).

    Fortran reference: CTSM SnowHydrologyMod.F90::HandleNewSnow, InitializeExplicitSnowPack.
    """
    pack, store0 = start.pack, start.store
    n_melt = snow_cover.melt_shape(sp.n_melt_coef, k.topo_std)
    limits = snow.thickness_limits(
        sp.snow_dzmin_1, sp.snow_dzmin_2, sp.snow_dzmax_l_1, sp.snow_dzmax_l_2,
        sp.snow_dzmax_u_1, sp.snow_dzmax_u_2,
    )  # fmt: skip
    frac_iceold = snow.ice_fraction(pack)
    new_snow = snow.add_new_snow(
        pack, store0, snow_state.depth, snow_state.covered_fraction,
        snow_state.integrated_snowfall, snow_state.melt_since_snowfall, qflx_snow,
        snow_state.drainage, tref, uref, dtime, wind_snowcompact_fact=sp.wind_snowcompact_fact,
        n_melt=n_melt, accum_factor=sp.accum_factor, int_snow_max=sp.int_snow_max,
    )  # fmt: skip
    started = snow.initialize_snow_pack(
        new_snow.layers, new_snow.h2osno_no_layers, new_snow.snow_depth,
        new_snow.frac_sno_eff, tref, new_snow.snomelt_accum, limits.dzmin[0], sp.snw_rds_min,
    )  # fmt: skip
    layers1, store1, fse1 = started.layers, started.h2osno_no_layers, new_snow.frac_sno_eff
    frac_iceold = jnp.where((pack.n == 0) & (layers1.n > 0) & (snow.SLOTS == 0), 1.0, frac_iceold)
    return SnowFall(new_snow, started, layers1, store1, fse1, frac_iceold, limits)


class SnowHeat(NamedTuple):
    new_snow: Any  # snow.add_new_snow's result
    started: Any  # snow.initialize_snow_pack's result
    layers: snow.SnowLayers  # after the snowfall and the first layer
    store: Array  # snow without layers after the snowfall
    fse: Array  # effective covered fraction after the snowfall
    frac_iceold: Array  # (slot,) the layers' ice fraction at the start (1 for a new layer)
    limits: snow.ThicknessLimits
    snow_change: Any  # snow.snow_phase_change's result
    change: Any  # soil.phase_change's result
    t_soil: Array  # (soil level,) temperature after the heat solve and the phase change
    error: Array  # energy balance error of the heat solve and the phase change, W m-2
    t_surface: Array  # temperature of the top snow layer, or the top soil level, at the end, K
    t_top_start: Array  # temperature of the heat solve's top row before the solve, K


def heat(
    start: SnowStart, snow_state, qflx_snow, swsoi, swbeam, swdwn, gsoi, tref, uref, dtime,
    t_soil, liq, ice, dz_x, z_x, zi_x, k, excess, n_soil, frac_h2osfc, sp,
    phase_change_derivative, dhsdt=None, fall=None, sw_below=None,
) -> SnowHeat:  # fmt: skip
    """The snowpack's step up to its water (CLM's order): the step's snowfall on the ground
    and the first layer at 1 cm; the snow layers' and soil levels' temperature in one solve,
    the ground heat flux ``gsoi`` into the top layer and the sunlight absorbed below it a
    source in each level; melting and refreezing of the snow layers, then of the soil (with
    the snow without layers).

    ``dhsdt`` (bare ground; a canopy's ground over snow layers): the derivative of ``gsoi``
    with respect to the temperature of the top layer, which the heat solve and both phase
    changes then treat as CLM's surface energy balance (the ponded water has no temperature
    of its own: the surface feedback is the whole top layer's); 0 or ``None``: ``gsoi`` is
    given. ``fall``: the step's snowfall
    (:func:`snowfall`) when it was formed before the fluxes (bare ground, CLM's order);
    ``None``: formed here, after the canopy's fluxes. ``sw_below`` (W m⁻²): the sunlight the
    surface energy balance left out (it took only the top layer's share, from the pack at
    the step's start), absorbed in the layers below the top one in the proportions of that
    pack's profile; ``None``: ``gsoi`` holds all of the ground's sunlight and the part
    absorbed below the top layer is taken from it.

    Fortran reference: CTSM SnowHydrologyMod.F90::HandleNewSnow, InitializeExplicitSnowPack;
    SoilTemperatureMod.F90::SoilTemperature, Phasechange_beta; SurfaceRadiationMod.F90
    (``sabg_lyr``).
    """
    zero = jnp.zeros((), t_soil.dtype)
    if fall is None:
        fall = snowfall(start, snow_state, qflx_snow, tref, uref, dtime, k, sp)
    new_snow, started, layers1, store1 = fall.new_snow, fall.started, fall.layers, fall.store
    fse1, frac_iceold, limits = fall.fse, fall.frac_iceold, fall.limits
    thermal = soil.soil_thermal_properties(
        t_soil, liq, ice, zero, store1, dz_x, z_x, zi_x, k.watsat, k.tkmg, k.tkdry, k.csol,
        k.nbedrock, excess_ice=excess,
    )  # fmt: skip
    column = snow.snow_column(layers1, fse1, t_soil, thermal.thk, thermal.cv, z_x, zi_x)
    sabg = swsoi[0] + swsoi[1]
    absorbed = snow_albedo.absorbed_by_layer(
        layers1.n, start.albedo.flx_absd, start.albedo.flx_absi, swbeam, swdwn, sabg,
        new_snow.snow_depth,
    )  # fmt: skip
    rows = jnp.arange(column.t.shape[0])
    sources = _as_rows(absorbed, rows.size)
    sources = jnp.where(rows > column.first, sources, 0.0)
    if sw_below is not None:
        # the start pack's profile below its top layer, scaled to the sunlight the surface
        # left out; the layers are those of the start unless the step's snowfall started
        # the pack (then nothing was left out)
        n0 = start.pack.n
        below = _as_rows(
            snow_albedo.absorbed_by_layer(
                n0, start.albedo.flx_absd, start.albedo.flx_absi, swbeam, swdwn, sabg,
                snow_state.depth,
            ),
            rows.size,
        )  # fmt: skip
        below = jnp.where(rows > column.first, below, 0.0)
        total = jnp.sum(below)
        scaled = jnp.where(
            total > 0.0, below * (sw_below / jnp.where(total > 0.0, total, 1.0)), 0.0
        )
        sources = jnp.where((n0 > 0) & (n0 == layers1.n), scaled, sources)
        gsoi = gsoi + sw_below
    t_top_start = jnp.sum(jnp.where(rows == column.first, column.t, 0.0))
    t_column, error = soil.soil_temperature(
        column.t, column.tk, column.cv, column.z, gsoi - jnp.sum(sources), dtime,
        first=column.first, sources=sources, dhsdt=dhsdt,
    )  # fmt: skip
    t_snow_solved = t_column[: snow.NLEVSNO][::-1]
    t_soil_new = t_column[snow.NLEVSNO :]
    in_pack = snow.SLOTS < layers1.n
    heated = layers1._replace(temperature=jnp.where(in_pack, t_snow_solved, layers1.temperature))
    cv_snow = column.cv[: snow.NLEVSNO][::-1]
    feedback = 0.0 if dhsdt is None else dhsdt
    snow_change = snow.snow_phase_change(
        heated, dtime / cv_snow, fse1, feedback, started.snomelt_accum, dtime
    )
    change = soil.phase_change(
        t_soil_new[:n_soil], liq[:n_soil], ice[:n_soil], store1, new_snow.snow_depth,
        dtime / thermal.cv[:n_soil], zero if dhsdt is None else dhsdt,
        frac_h2osfc if dhsdt is None else jnp.where(dhsdt != 0.0, 0.0, frac_h2osfc),
        k.watsat[:n_soil], k.sucsat[:n_soil],
        k.bsw[:n_soil], dz_x[:n_soil], dtime,
        excess_ice=None if excess is None else excess[:n_soil],
        derivative=phase_change_derivative, snow_above=layers1.n > 0, frac_sno_eff=fse1,
        xmf_above=snow_change.xmf,
    )  # fmt: skip
    heat_out = (
        jnp.sum(thermal.cv[:n_soil] * (change.t_soisno - t_soil_new[:n_soil]))
        + jnp.sum(jnp.where(in_pack, cv_snow * (snow_change.layers.temperature - heated.temperature), 0.0))
    ) / dtime  # fmt: skip
    error = error - (heat_out + change.xmf)
    top = layers1.n - 1
    on_snow = layers1.n > 0
    t_surface = jnp.where(
        on_snow, snow.at_slot(snow_change.layers.temperature, top), change.t_soisno[0]
    )
    if dhsdt is not None:
        # the surface flux's change with the phase change's temperature change
        t_solved = jnp.where(on_snow, snow.at_slot(heated.temperature, top), t_soil_new[0])
        error = error + dhsdt * (t_surface - t_solved)
    t_soil_new = jnp.concatenate([change.t_soisno, t_soil_new[n_soil:]])
    return SnowHeat(
        new_snow, started, layers1, store1, fse1, frac_iceold, limits, snow_change, change,
        t_soil_new, error, t_surface, t_top_start,
    )  # fmt: skip


def _as_rows(absorbed: Array, n_rows: int) -> Array:
    """A profile by snow slot (bottom first) and soil as the heat solve's rows: the snow
    slots from the highest down, then the soil levels."""
    return jnp.concatenate(
        [absorbed[: snow.NLEVSNO][::-1], absorbed[snow.NLEVSNO :],
         jnp.zeros(n_rows - (snow.NLEVSNO + 1))]
    )  # fmt: skip


class SnowEnd(NamedTuple):
    layers: snow.SnowLayers  # the pack at the end of the step
    combined: Any  # snow.combine_snow_layers's result
    capped: Any  # snow.snow_capping's result
    soil_liquid_top: Array  # the top soil level's liquid water, kg m-2
    soil_ice_top: Array  # the top soil level's ice, kg m-2
    store: Array  # snow without layers at the end, kg m-2
    total: Array  # all the snow's water at the end, kg m-2
    to_soil: Array  # water given to the top soil level by combining, kg m-2


def end_of_step(
    water_layers, h2osno, water_in_snow, heat_: SnowHeat, soil_liq_top, soil_ice_top,
    t_soil_top, dz_soil_top, qflx_snow, tref, uref, dtime, tables, sp, derivative,
) -> SnowEnd:  # fmt: skip
    """The snowpack's end of step (CLM's HydrologyNoDrainage, SnowAge_grain): capping,
    compaction, combining (a vanished bottom layer's water and the liquid water of a pack
    too thin to keep go to the top soil level), dividing, the empty slots zeroed; grain
    growth.

    Fortran reference: CTSM HydrologyNoDrainageMod.F90::HydrologyNoDrainage;
    SnowSnicarMod.F90::SnowAge_grain.
    """
    capped = snow.snow_capping(water_layers, h2osno, dtime, sp.h2osno_max)
    compacted = capped.layers._replace(
        dz=snow.snow_compaction(
            capped.layers, heat_.fse, heat_.frac_iceold, heat_.snow_change.imelt, uref, dtime,
            upplim_destruct_metamorph=sp.upplim_destruct_metamorph,
            eta0_vionnet=sp.eta0_vionnet, ceta=sp.ceta, drift_gs=sp.drift_gs,
            rho_max=sp.rho_max, tau_ref=sp.tau_ref,
        )
    )  # fmt: skip
    combined = snow.combine_snow_layers(
        compacted, h2osno, water_in_snow.snow_depth, water_in_snow.frac_sno, heat_.fse,
        water_in_snow.int_snow, soil_liq_top, soil_ice_top, heat_.limits.dzmin, dtime,
    )  # fmt: skip
    final = snow.zero_empty_snow_layers(
        snow.divide_snow_layers(
            combined.layers, combined.frac_sno_eff, heat_.limits.dzmax_l, heat_.limits.dzmax_u,
            sp.snw_rds_min,
        )
    )  # fmt: skip
    final = final._replace(
        grain_radius=snow_albedo.snow_grain_growth(
            final, t_soil_top, dz_soil_top, combined.frac_sno_eff, qflx_snow,
            heat_.snow_change.qflx_snofrz_lyr, tref, combined.h2osno_no_layers, dtime, tables,
            snw_rds_min=sp.snw_rds_min, snw_rds_refrz=sp.snw_rds_refrz,
            fresh_snw_rds_max=sp.fresh_snw_rds_max, xdrdt=sp.xdrdt,
            c2_liq_brun89=sp.c2_liq_brun89, derivative=derivative,
        )
    )  # fmt: skip
    to_soil = (combined.soil_liquid_top - soil_liq_top) + (combined.soil_ice_top - soil_ice_top)
    store = combined.h2osno_no_layers
    return SnowEnd(
        final, combined, capped, combined.soil_liquid_top, combined.soil_ice_top, store,
        snow.total_snow_water(final, store), to_soil,
    )  # fmt: skip
