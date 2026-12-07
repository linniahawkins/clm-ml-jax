"""Fluxes between bare ground and the atmosphere: CLM's bulk surface-layer solution for a
patch without vegetation (the bare-soil patch, PFT 0).

The sensible heat and water vapour fluxes come from the ground temperature and humidity of
the start of the step, with CLM's Monin-Obukhov theory
(:mod:`clm_ml.processes.friction_velocity`) iterated three times for the friction velocity
and the Obukhov length. Their derivatives with respect to the ground temperature
(``cgrnds``, ``cgrndl``, ``cgrnd``) let the heat solve treat the surface energy balance
implicitly. Not in CLM-ml v2.

Fortran reference: CTSM BareGroundFluxesMod.F90.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from clm_ml.processes import friction_velocity as fv
from clm_ml.processes.constants import vkc
from clm_ml.processes.soil import GRAV_CLM
from clm_ml.processes.water_vapor import sat_vap

#: Specific heat of dry air as CLM has it (``SHR_CONST_CPDAIR``), J/kg/K
CPAIR_CLM = 1.00464e3
#: Iterations of the surface layer's stability (CLM's ``niters``)
N_ITERATIONS = 3
#: ``|T*|`` (K) at and below which Meier's thermal roughness takes no derivative with
#: respect to T* (its slope is infinite at T* = 0)
TSTAR_DERIVATIVE_FLOOR = 1.0e-12


def qsat(t, p) -> tuple[Array, Array]:
    """Saturation specific humidity (kg/kg) at temperature ``t`` (K) and pressure ``p``
    (Pa), over water at and above freezing and over ice below, and its derivative with
    respect to the temperature (1/K). The saturation vapour pressure is CLM-ml's
    (:func:`clm_ml.processes.water_vapor.sat_vap`: the same polynomials and temperature
    limits as CLM's).

    Fortran reference: CTSM QSatMod.F90::QSat.
    """
    es, esdt = sat_vap(t)
    vp = 1.0 / (p - 0.378 * es)
    vp1 = 0.622 * vp
    vp2 = vp1 * vp
    return es * vp1, esdt * vp2 * p


#: CLM's gas constant of water vapour over gravity (``roverg``), mm/K
ROVERG_CLM = 6.02214e26 * 1.38065e-23 / 18.016 / GRAV_CLM * 1000.0


def ground_humidity(t_soil, smp, t_surface, on_snow, forc_q, forc_pbot) -> tuple[Array, Array]:
    """Specific humidity of the ground's surface (kg/kg) and its derivative with respect to
    the surface temperature (1/K): saturated at the top snow layer's temperature over snow;
    over soil, the saturation humidity at the top level's temperature reduced by the
    relative humidity of its pore air, ``exp(smp / roverg / T)``, and set to the air's
    humidity (with no derivative) when that lies between the two. One ground surface: no
    division into snow, soil and ponded water.

    Fortran reference: CTSM SurfaceHumidityMod.F90::CalculateSurfaceHumidity.

    Args:
        t_soil: Temperature of the top soil level (K).
        smp: Matric potential of its pore water (mm; ``soil.surface_matric_potential``).
        t_surface: Temperature of the top snow layer (K; used over snow).
        on_snow: Whether the surface is a snow layer.
        forc_q: Specific humidity of the air (kg/kg).
        forc_pbot: Air pressure (Pa).
    """
    hr = jnp.exp(smp / ROVERG_CLM / t_soil)
    qsatg, qsatgdt = qsat(t_soil, forc_pbot)
    between = (qsatg > forc_q) & (forc_q > hr * qsatg)
    qsatg = jnp.where(between, forc_q, qsatg)
    qsatgdt = jnp.where(between, 0.0, qsatgdt)
    qsnow, qsnowdt = qsat(t_surface, forc_pbot)
    return jnp.where(on_snow, qsnow, hr * qsatg), jnp.where(on_snow, qsnowdt, hr * qsatgdt)


class BareGroundParameters(NamedTuple):
    """The bare ground's parameters (``params.yaml`` ``bare_ground``; CTSM 6.0 values)."""

    zlnd: Array  # roughness length of bare soil for momentum, m
    zetamaxstable: Array  # largest stability parameter ζ when stable
    wind_min: Array  # minimum wind speed at the forcing height, m/s
    a_coef: Array  # Zeng and Wang (2007) thermal roughness: coefficient
    a_exp: Array  # Zeng and Wang (2007) thermal roughness: exponent
    meier_beta: Array  # Meier et al. (2022) thermal roughness: CLM's beta_param (7.2)
    nu: Array  # kinematic viscosity of air, m2/s (CLM's nu_param, 1.5e-5)
    meier_c: Array  # Meier et al. (2022) coefficient (CLM's meier_param3, 70)


class BareGroundFluxes(NamedTuple):
    """The bare ground's fluxes from the ground temperature of the start of the step."""

    ustar: Array  # friction velocity, m/s
    um: Array  # wind speed with the convective velocity, m/s
    obu: Array  # Obukhov length, m
    zeta: Array  # stability parameter (z - d)/L
    z0hg: Array  # roughness length for heat (and water vapour), m
    forc_hgt_t: Array  # height of the temperature (with the roughness for heat), m
    ram: Array  # aerodynamic resistance for momentum, s/m
    rah: Array  # aerodynamic resistance for heat, s/m
    raw: Array  # aerodynamic resistance for water vapour, s/m
    cgrnds: Array  # derivative of the sensible heat flux with the ground temperature, W/m2/K
    cgrndl: Array  # derivative of the vapour flux with the ground temperature, kg/m2/s/K
    cgrnd: Array  # derivative of the ground's energy flux with the ground temperature, W/m2/K
    taux: Array  # wind stress, east-west, kg/m/s2
    tauy: Array  # wind stress, north-south, kg/m/s2
    eflx_sh_grnd: Array  # sensible heat flux from the ground, W/m2 (+ to the atmosphere)
    qflx_evap_soi: Array  # water vapour flux from the ground, kg/m2/s (+ to the atmosphere)
    qflx_ev_snow: Array  # that flux at the snow's humidity, kg/m2/s
    qflx_ev_soil: Array  # that flux at the soil's humidity, kg/m2/s
    qflx_ev_h2osfc: Array  # that flux at the ponded water's humidity, kg/m2/s
    t_ref2m: Array  # 2-m air temperature, K
    q_ref2m: Array  # 2-m specific humidity, kg/kg


def _quarter_power(x) -> Array:
    """``x**0.25`` for ``x >= 0``; its derivative is that of the power above
    ``TSTAR_DERIVATIVE_FLOOR`` and zero at and below it (the power's slope is infinite at
    0). The value is the power's everywhere."""
    above = x > TSTAR_DERIVATIVE_FLOOR
    safe = jnp.where(above, x, 1.0)
    return jnp.where(above, safe**0.25, jax.lax.stop_gradient(x) ** 0.25)


def thermal_roughness(ustar, tstar, z0mg, p: BareGroundParameters, method: str) -> Array:
    """Roughness length for heat (and water vapour) of the ground.

    ``"Meier2022"`` (CTSM 6.0) or ``"ZengWang2007"`` (CLM5).

    Fortran reference: CTSM BareGroundFluxesMod.F90::BareGroundFluxes.
    """
    if method == "Meier2022":
        return (
            p.meier_c
            * p.nu
            / ustar
            * jnp.exp(-p.meier_beta * ustar**0.5 * _quarter_power(jnp.abs(tstar)))
        )
    if method == "ZengWang2007":
        return z0mg / jnp.exp(p.a_coef * (ustar * z0mg / p.nu) ** p.a_exp)
    raise ValueError(f"unknown thermal roughness method {method!r}")


def bare_ground_fluxes(
    forc_u, forc_v, forc_th, forc_q, forc_rho, forc_hgt_u, forc_hgt_t, forc_hgt_q, thm, thv,
    t_grnd, qg, qg_snow, qg_soil, qg_h2osfc, dqgdt, htvp, soilresis, z0mg,
    p: BareGroundParameters, *, method: str = "Meier2022", beta=1.0, zii=1000.0,
) -> BareGroundFluxes:  # fmt: skip
    """Sensible heat and water vapour fluxes, wind stress and 2-m air of a bare patch, from
    the ground temperature and humidity of the start of the step.

    The stability iteration: the first Obukhov length from the bulk Richardson number, then
    three times the friction velocity and the profile functions, the thermal roughness (which
    also moves the temperature and humidity heights), the stability parameter within CLM's
    limits and the wind with the convective velocity. The soil's evaporative resistance
    applies to evaporation, not to dew. No displacement height.

    Not translated: the canopy values CLM sets for a patch without vegetation (transpiration
    factor, stomatal resistance, root fractions), the methane module's conductance, the
    human-stress indices, the sensible heat of the snow, soil and ponded water apart (CLM's
    diagnostics with ``use_subgrid_fluxes``), and the 2-m relative humidity.

    Fortran reference: CTSM BareGroundFluxesMod.F90::BareGroundFluxes.

    Args:
        forc_u, forc_v: Wind components at the forcing height (m/s).
        forc_th: Potential temperature of the air (K).
        forc_q: Specific humidity of the air (kg/kg).
        forc_rho: Density of the air (kg/m3).
        forc_hgt_u, forc_hgt_t, forc_hgt_q: Forcing heights of wind, temperature and
            humidity (m), without the roughness lengths (CLM's gridcell values).
        thm: ``forc_t + 0.0098 * forc_hgt_t_patch`` (K).
        thv: Virtual potential temperature of the air (K).
        t_grnd: Ground temperature of the start of the step (K).
        qg: Specific humidity of the ground's surface (kg/kg); ``qg_snow``, ``qg_soil``,
            ``qg_h2osfc``: of the snow, soil and ponded water.
        dqgdt: Derivative of ``qg`` with the ground temperature (kg/kg/K).
        htvp: Latent heat of the vapour flux (J/kg).
        soilresis: Soil evaporative resistance (s/m).
        z0mg: Roughness length of the ground for momentum (m).
        p: :class:`BareGroundParameters`.
        method: The thermal roughness (static): ``"Meier2022"`` or ``"ZengWang2007"``.
        beta: Coefficient of the convective velocity.
        zii: Height of the convective boundary layer (m).
    """
    ur = jnp.maximum(p.wind_min, jnp.sqrt(forc_u * forc_u + forc_v * forc_v))
    dth = thm - t_grnd
    dqh = forc_q - qg
    dthv = dth * (1.0 + 0.61 * forc_q) + 0.61 * forc_th * dqh
    # the heights as CLM sets them before the fluxes: the roughness for heat and water
    # vapour starts at that for momentum
    hgt_u = forc_hgt_u + z0mg + 0.0
    zldis = hgt_u
    z0hg = z0qg = z0mg
    hgt_t = forc_hgt_t + z0hg + 0.0
    hgt_q = forc_hgt_q + z0qg + 0.0
    um, obu = fv.monin_obukhov_ini(ur, thv, dthv, zldis, z0mg, p.zetamaxstable)

    for _ in range(N_ITERATIONS):
        layer = fv.friction_velocity(hgt_u, hgt_t, hgt_q, 0.0, z0mg, z0hg, z0qg, obu, um)
        ustar = layer.ustar
        tstar = layer.temp1 * dth
        qstar = layer.temp2 * dqh
        z0hg = thermal_roughness(ustar, tstar, z0mg, p, method)
        z0qg = z0hg
        hgt_u = forc_hgt_u + z0mg + 0.0
        hgt_t = forc_hgt_t + z0hg + 0.0
        hgt_q = forc_hgt_q + z0qg + 0.0
        thvstar = tstar * (1.0 + 0.61 * forc_q) + 0.61 * forc_th * qstar
        zeta = zldis * vkc * GRAV_CLM * thvstar / (ustar**2 * thv)
        stable = zeta >= 0.0
        # convective velocity (unstable; its base is negative when stable, so a valid
        # value stands in there)
        base = jnp.where(stable, 1.0, -GRAV_CLM * ustar * thvstar * zii / thv)
        wc = beta * base**0.333
        um = jnp.where(stable, jnp.maximum(ur, 0.1), jnp.sqrt(ur * ur + wc * wc))
        zeta = jnp.where(
            stable,
            jnp.minimum(p.zetamaxstable, jnp.maximum(zeta, 0.01)),
            jnp.maximum(-100.0, jnp.minimum(zeta, -0.01)),
        )
        obu = zldis / zeta

    # Resistances (with the last iteration's profile functions)
    ram = 1.0 / (ustar * ustar / um)
    rah = 1.0 / (layer.temp1 * ustar)
    raw = 1.0 / (layer.temp2 * ustar)
    raih = forc_rho * CPAIR_CLM / rah
    # dew: no soil resistance
    raiw = jnp.where(dqh > 0.0, forc_rho / raw, forc_rho / (raw + soilresis))
    cgrnds = raih
    cgrndl = raiw * dqgdt
    return BareGroundFluxes(
        ustar=ustar,
        um=um,
        obu=obu,
        zeta=zeta,
        z0hg=z0hg,
        forc_hgt_t=hgt_t,
        ram=ram,
        rah=rah,
        raw=raw,
        cgrnds=cgrnds,
        cgrndl=cgrndl,
        cgrnd=cgrnds + htvp * cgrndl,
        taux=-forc_rho * forc_u / ram,
        tauy=-forc_rho * forc_v / ram,
        eflx_sh_grnd=-raih * dth,
        qflx_evap_soi=-raiw * dqh,
        qflx_ev_snow=-raiw * (forc_q - qg_snow),
        qflx_ev_soil=-raiw * (forc_q - qg_soil),
        qflx_ev_h2osfc=-raiw * (forc_q - qg_h2osfc),
        t_ref2m=thm + layer.temp1 * dth * (1.0 / layer.temp12m - 1.0 / layer.temp1),
        q_ref2m=forc_q + layer.temp2 * dqh * (1.0 / layer.temp22m - 1.0 / layer.temp2),
    )
