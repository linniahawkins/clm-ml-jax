"""One time step of one bare-ground patch (CLM's bare-soil patch, PFT 0).

``step(state, inputs, constants, params, tables, options) -> StepState``, the same
signature and result as :func:`clm_ml.step.step`: the ground column at the start of the step
(:func:`clm_ml.ground_column.column_start`); CLM's fluxes of bare ground
(:func:`clm_ml.processes.bare_ground.bare_ground_fluxes`) from the step's forcing and the
ground temperature of the start of the step; the ground column after the step
(:func:`clm_ml.ground_column.column_end`) with CLM's linearized surface energy balance at the
top of the heat solve; the fluxes corrected by the change of the ground temperature. One
solve per step, no sub-steps. The canopy part of the state is carried unchanged, and the
canopy's diagnostics are those of no vegetation (zero fluxes, ``spval`` elsewhere).

Not in CLM-ml v2.

Fortran reference: CTSM clm_driver.F90::clm_drv for a patch without exposed vegetation:
BiogeophysPreFluxCalcsMod.F90, SurfaceRadiationMod.F90::SurfaceRadiation,
BareGroundFluxesMod.F90::BareGroundFluxes, SoilTemperatureMod.F90::SoilTemperature,
SoilFluxesMod.F90::SoilFluxes.
"""

from __future__ import annotations

import jax.numpy as jnp

from clm_ml import ground_column
from clm_ml.checks import BALANCE_CHECKS, SOIL_ENERGY
from clm_ml.ground_column import _fill, _record
from clm_ml.processes import bare_ground, soil
from clm_ml.processes.constants import hvap, mmh2o, rgas, sb
from clm_ml.state import Diagnostics, State, StepState
from clm_ml.step import StepOptions, solar_zenith

#: Gas constant of dry air as CLM has it (``SHR_CONST_RDAIR``), J/kg/K
RAIR_CLM = 6.02214e26 * 1.38065e-23 / 28.966
#: Emissivity of bare soil (CLM's)
EMG_SOIL = 0.96


def step(state: State, inputs, constants, params, tables, *, options: StepOptions) -> StepState:
    """One time step of one bare-ground patch: the step's results and the state after it.

    In CLM's order for a patch without exposed vegetation: the ground column at the start
    of the step, with the step's snowfall and a new snowpack's first layer formed before the
    fluxes (``HandleNewSnow``); the forcing as CLM's surface layer takes it (potential and virtual
    temperature, air density, the forcing heights with the ground's roughness); the
    ground's roughness (bare soil's, or the snow's), emissivity, surface humidity and its
    derivative, latent heat; the sunlight absorbed by the ground; the fluxes of bare ground
    from the ground temperature of the start of the step; the ground column after the step,
    with the heat flux into its top linearized in the surface temperature; the sensible heat,
    evaporation and emitted longwave corrected by the change of the surface temperature
    (CLM's ``SoilFluxes``), the evaporation the snow could not give returned to the
    sensible heat. The ground heat flux is checked against the heat the column took in at
    its top (CLM's ``errsoi``; the soil energy balance check). ``params.bare_ground``: the bare-ground parameters; ``tables`` as
    :func:`clm_ml.step.step`.

    Fortran reference: CTSM clm_driver.F90::clm_drv; BareGroundFluxesMod.F90::BareGroundFluxes;
    SoilFluxesMod.F90::SoilFluxes.
    """
    # no vegetation: the land data's leaf and stem area are not used
    inputs = inputs._replace(elai=inputs.elai * 0.0, esai=inputs.esai * 0.0)
    k = constants
    lay = k.layers
    t_soil = state.soil.temperature
    n_soil = options.n_soil
    zero = jnp.zeros((), t_soil.dtype)
    predicted = options.soil_water == "predicted"
    freezes = predicted and options.freeze_thaw
    layers_mode = freezes and options.snow_pack == "layers"
    snicar_tables = tables[1] if layers_mode else None
    bp = params.bare_ground

    solar_zen = solar_zenith(inputs.calday_beg, k.latdeg, k.londeg, options)
    col = ground_column.column_start(
        state, inputs, k, params, snicar_tables, solar_zen, options, snowfall_first=True
    )

    # The forcing as CLM's surface layer takes it (BiogeophysPreFluxCalcs, atm2lnd): the
    # potential temperature at the forcing height is the air temperature (the pressure there
    # is the surface pressure), the forcing heights add the ground's roughness
    tref, qref, pref = inputs.tref, inputs.qref, inputs.pref
    forc_th = tref
    thv = forc_th * (1.0 + 0.61 * qref)
    vp = qref * pref / (0.622 + 0.378 * qref)
    forc_rho = (pref - 0.378 * vp) / (RAIR_CLM * tref)
    if layers_mode:
        # the surface after the step's snowfall (CLM's order)
        z0mg = jnp.where(col.frac_sno > 0.0, col.z0mg, bp.zlnd)
        emg, on_snow = col.emg, col.on_snow
    else:
        z0mg, emg, on_snow = bp.zlnd, EMG_SOIL, False
    thm = tref + 0.0098 * (k.zref + z0mg)

    # The ground's surface: temperature, humidity and its derivative, latent heat
    t_grnd = col.surface_t
    smp_top = soil.surface_matric_potential(
        col.liq[0], col.ice[0], k.dz[0], k.watsat[0], k.sucsat[0], k.bsw[0]
    )
    qg, dqgdt = bare_ground.ground_humidity(t_soil[0], smp_top, t_grnd, on_snow, qref, pref)
    htvp = hvap if col.lam_ground is None else col.lam_ground / mmh2o

    # Sunlight absorbed by the ground (SurfaceRadiation, no canopy)
    swsoi = inputs.solad * (1.0 - col.albgrd) + inputs.solai * (1.0 - col.albgri)
    sabg = swsoi[0] + swsoi[1]

    # Fluxes from the ground temperature of the start of the step
    f = bare_ground.bare_ground_fluxes(
        inputs.uref, 0.0, forc_th, qref, forc_rho, k.zref, k.zref, k.zref, thm, thv, t_grnd,
        qg, qg, qg, qg, dqgdt, htvp, col.soilresis, z0mg, bp,
    )  # fmt: skip
    # The heat flux into the ground and its derivative with the surface temperature
    # (SoilTemperatureMod::ComputeGroundHeatFluxAndDeriv)
    lw_emit = emg * sb * t_grnd**4
    dlw_emit = 4.0 * emg * sb * t_grnd**3
    hs = sabg + emg * inputs.lwsky - lw_emit - (f.eflx_sh_grnd + f.qflx_evap_soi * htvp)
    dhsdt = -f.cgrnd - dlw_emit

    # The ground column after the step
    fluxes = ground_column.GroundFluxes(
        gsoi=hs, qflx_tflrain=inputs.rain, qflx_tflsnow=inputs.snow, swsoi=swsoi,
        swbeam=inputs.solad, swdwn=inputs.solai, ground_evaporation=f.qflx_evap_soi,
        transpiration=zero, root_uptake=jnp.zeros(n_soil) if predicted else None,
        t_grnd=None, dhsdt=dhsdt, cgrndl=f.cgrndl,
    )  # fmt: skip
    errors = jnp.zeros(len(BALANCE_CHECKS), t_soil.dtype)
    after = ground_column.column_end(
        state, col, fluxes, inputs, k, params, snicar_tables, errors, options
    )

    # The fluxes after the surface temperature's change (SoilFluxes); evaporation the top
    # snow layer could not give is returned to the sensible heat
    tinc = after.t_surface - t_grnd
    unmet = after.evaporation_unmet
    shflx = f.eflx_sh_grnd + tinc * f.cgrnds + unmet * htvp
    evaporation = after.ground_evaporation - unmet
    lhflx = evaporation * htvp
    lwup = (1.0 - emg) * inputs.lwsky + emg * sb * t_grnd**4 + dlw_emit * tinc
    gsoi = sabg + emg * inputs.lwsky - lw_emit - dlw_emit * tinc - (shflx + lhflx)
    rnet = sabg + inputs.lwsky - lwup
    # the ground heat flux against the heat the column took in at its top (CLM's errsoi)
    errors = _record(after.errors, SOIL_ENERGY, gsoi - after.heat_into_top)

    # The patch's albedo is the ground's
    sw = inputs.solad + inputs.solai
    lit = sw > 0.0
    albedo = jnp.where(
        lit,
        (inputs.solad * col.albgrd + inputs.solai * col.albgri) / jnp.where(lit, sw, 1.0),
        col.albgri,
    )

    new_state = State(
        canopy=state.canopy._replace(ground_temperature=after.t_surface),
        soil=after.soil,
        snow=after.snow,
    )
    n_layer = lay.dz.shape[0]
    layer, level = jnp.zeros(n_layer), jnp.zeros(n_layer + 1)
    band, leaf = jnp.zeros(2), jnp.zeros((n_layer, 2))
    level_band = jnp.zeros((n_layer + 1, 2))
    unset = _fill(zero)
    diagnostics = {name: unset for name in Diagnostics._fields}
    diagnostics.update(
        {name: _fill(layer) for name in Diagnostics._fields if name.endswith("_profile")}
    )
    diagnostics.update(
        {name: _fill(leaf) for name in Diagnostics._fields if name.endswith("_leaf")}
    )
    diagnostics.update(
        lwdwn_profile=_fill(level), lwupw_profile=_fill(level), swbeam_profile=_fill(level_band),
        swdwn_profile=_fill(level_band), swupw_profile=_fill(level_band),
        tref_forcing=tref, pref_forcing=pref, rhomol_forcing=pref / (rgas * tref),
        swskyb_forcing=inputs.solad, swskyd_forcing=inputs.solai, solar_zen_forcing=solar_zen,
        lai_canopy=zero, sai_canopy=zero, sai_floor_canopy=zero, laisun_canopy=zero,
        laisha_canopy=zero, albcan_canopy=albedo, swveg_canopy=band, swvegsun_canopy=band,
        swvegsha_canopy=band, lwup_canopy=lwup, rnet_canopy=rnet, shflx_canopy=shflx,
        lhflx_canopy=lhflx, stflx_air_canopy=zero, stflx_veg_canopy=zero,
        ustar_canopy=f.ustar, shveg_canopy=zero, shvegsun_canopy=zero, shvegsha_canopy=zero,
        lhveg_canopy=zero, lhvegsun_canopy=zero, lhvegsha_canopy=zero, trveg_canopy=zero,
        evveg_canopy=zero, gppveg_canopy=zero, gppvegsun_canopy=zero, gppvegsha_canopy=zero,
        rnsoi_soil=rnet, shsoi_soil=shflx, lhsoi_soil=lhflx, gsoi_soil=gsoi, btran_soil=zero,
        t_ref2m_bare=f.t_ref2m, q_ref2m_bare=f.q_ref2m,
        **after.diagnostics,
        balance_error=errors,
    )  # fmt: skip
    diagnostics["qflx_evap_grnd_soil"] = evaporation if predicted else unset
    return StepState(state=new_state, diagnostics=Diagnostics(**diagnostics))
