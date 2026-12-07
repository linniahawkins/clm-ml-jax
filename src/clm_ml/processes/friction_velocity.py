"""CLM's surface-layer (Monin-Obukhov) similarity theory between a surface and the reference
height: the first guess of the Obukhov length, the friction velocity and the profile
functions of heat and water vapour.

Used where there is no canopy (bare ground). The multilayer canopy uses CLM-ml's own
roughness-sublayer theory instead (:mod:`clm_ml.processes.turbulence`). Not in CLM-ml v2.

Each relation has four forms by the stability parameter ζ = (z − d)/L (very unstable,
unstable, stable, very stable), selected with ``jnp.where``. Every form is evaluated with
arguments that are valid for it (a negative Obukhov length for the unstable forms, a positive
one for the stable forms), so the forms not selected never produce NaN values or derivatives;
the selected form is CLM's expression on CLM's values.

Fortran reference: CTSM FrictionVelocityMod.F90.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from clm_ml.processes.constants import vkc
from clm_ml.processes.soil import GRAV_CLM

#: pi as CLM has it (``SHR_CONST_PI``)
PI_CLM = 3.14159265358979323846
#: transition point of the flux-gradient relation of the wind profile
ZETAM = 1.574
#: transition point of the flux-gradient relation of the temperature profile
ZETAT = 0.465


def stability_func1(zeta) -> Array:
    """Integrated stability function of momentum for unstable conditions (ζ < 0).

    Fortran reference: CTSM FrictionVelocityMod.F90::StabilityFunc1.
    """
    chik2 = jnp.sqrt(1.0 - 16.0 * zeta)
    chik = jnp.sqrt(chik2)
    return (
        2.0 * jnp.log((1.0 + chik) * 0.5)
        + jnp.log((1.0 + chik2) * 0.5)
        - 2.0 * jnp.arctan(chik)
        + PI_CLM * 0.5
    )


def stability_func2(zeta) -> Array:
    """Integrated stability function of heat and water vapour for unstable conditions (ζ < 0).

    Fortran reference: CTSM FrictionVelocityMod.F90::StabilityFunc2.
    """
    chik2 = jnp.sqrt(1.0 - 16.0 * zeta)
    return 2.0 * jnp.log((1.0 + chik2) * 0.5)


def monin_obukhov_ini(ur, thv, dthv, zldis, z0m, zetamaxstable) -> tuple[Array, Array]:
    """First guess of the Obukhov length from the bulk Richardson number (Zeng et al. 1998),
    and the wind speed with the convective velocity (0.5 m/s) when unstable.

    Fortran reference: CTSM FrictionVelocityMod.F90::MoninObukIni.

    Args:
        ur: Wind speed at the reference height (m/s).
        thv: Virtual potential temperature at the reference height (K).
        dthv: Its difference between the reference height and the surface (K).
        zldis: Reference height minus the displacement height (m).
        z0m: Roughness length for momentum (m).
        zetamaxstable: Largest ζ under stable conditions.

    Returns:
        ``(um, obu)``: the wind speed with the stability effect (m/s) and the Obukhov
        length (m).
    """
    wc = 0.5
    um = jnp.where(dthv >= 0.0, jnp.maximum(ur, 0.1), jnp.sqrt(ur * ur + wc * wc))
    rib = GRAV_CLM * zldis * dthv / (thv * um * um)
    # neutral or stable
    zeta_stable = rib * jnp.log(zldis / z0m) / (1.0 - 5.0 * jnp.minimum(rib, 0.19))
    zeta_stable = jnp.minimum(zetamaxstable, jnp.maximum(zeta_stable, 0.01))
    # unstable
    zeta_unstable = rib * jnp.log(zldis / z0m)
    zeta_unstable = jnp.maximum(-100.0, jnp.minimum(zeta_unstable, -0.01))
    zeta = jnp.where(rib >= 0.0, zeta_stable, zeta_unstable)
    return um, zldis / zeta


def _branch_lengths(obu) -> tuple[Array, Array]:
    """The Obukhov length for the unstable forms (negative) and for the stable forms
    (positive): itself where it has that sign, an arbitrary valid value elsewhere."""
    return jnp.where(obu < 0.0, obu, -1.0), jnp.where(obu < 0.0, 1.0, obu)


def _momentum_denominator(zldis, obu, z0) -> Array:
    """``vkc u_m / u*``: the integrated wind profile from ``z0`` to ``zldis``."""
    zeta = zldis / obu
    obu_n, obu_p = _branch_lengths(obu)
    zeta_n, zeta_p = zldis / obu_n, zldis / obu_p
    very_unstable = (
        jnp.log(-ZETAM * obu_n / z0)
        - stability_func1(-ZETAM)
        + stability_func1(z0 / obu_n)
        + 1.14 * ((-zeta_n) ** 0.333 - ZETAM**0.333)
    )
    unstable = jnp.log(zldis / z0) - stability_func1(zeta_n) + stability_func1(z0 / obu_n)
    stable = jnp.log(zldis / z0) + 5.0 * zeta_p - 5.0 * z0 / obu_p
    very_stable = (
        jnp.log(obu_p / z0) + 5.0 - 5.0 * z0 / obu_p + (5.0 * jnp.log(zeta_p) + zeta_p - 1.0)
    )
    return jnp.where(
        zeta < -ZETAM,
        very_unstable,
        jnp.where(zeta < 0.0, unstable, jnp.where(zeta <= 1.0, stable, very_stable)),
    )


def _scalar_profile(zldis, obu, z0) -> Array:
    """``vkc`` over the integrated temperature (or humidity) profile from ``z0`` to
    ``zldis``: CLM's ``temp1``, ``temp2``, ``temp12m``, ``temp22m``."""
    zeta = zldis / obu
    obu_n, obu_p = _branch_lengths(obu)
    zeta_n, zeta_p = zldis / obu_n, zldis / obu_p
    very_unstable = (
        jnp.log(-ZETAT * obu_n / z0)
        - stability_func2(-ZETAT)
        + stability_func2(z0 / obu_n)
        + 0.8 * (ZETAT ** (-0.333) - (-zeta_n) ** (-0.333))
    )
    unstable = jnp.log(zldis / z0) - stability_func2(zeta_n) + stability_func2(z0 / obu_n)
    stable = jnp.log(zldis / z0) + 5.0 * zeta_p - 5.0 * z0 / obu_p
    very_stable = (
        jnp.log(obu_p / z0) + 5.0 - 5.0 * z0 / obu_p + (5.0 * jnp.log(zeta_p) + zeta_p - 1.0)
    )
    return vkc / jnp.where(
        zeta < -ZETAT,
        very_unstable,
        jnp.where(zeta < 0.0, unstable, jnp.where(zeta <= 1.0, stable, very_stable)),
    )


class SurfaceLayer(NamedTuple):
    """Friction velocity and the profile functions of the surface layer."""

    ustar: Array  # friction velocity, m/s
    temp1: Array  # profile function of potential temperature (reference height)
    temp2: Array  # profile function of specific humidity (reference height)
    temp12m: Array  # profile function of potential temperature at 2 m
    temp22m: Array  # profile function of specific humidity at 2 m


def friction_velocity(
    forc_hgt_u, forc_hgt_t, forc_hgt_q, displa, z0m, z0h, z0q, obu, um
) -> SurfaceLayer:
    """Friction velocity, and the relations of the potential temperature and humidity
    profiles at the reference heights and at 2 m, for an Obukhov length.

    The 10-m wind and the dry deposition velocity (for the dust and aerosol models) are not
    translated.

    Fortran reference: CTSM FrictionVelocityMod.F90::FrictionVelocity (patch level).

    Args:
        forc_hgt_u, forc_hgt_t, forc_hgt_q: Heights of the wind, temperature and humidity
            (m), as CLM's ``forc_hgt_*_patch`` (with the roughness lengths added).
        displa: Displacement height (m).
        z0m, z0h, z0q: Roughness lengths for momentum, heat and water vapour (m).
        obu: Obukhov length (m).
        um: Wind speed with the stability effect (m/s).
    """
    ustar = vkc * um / _momentum_denominator(forc_hgt_u - displa, obu, z0m)
    temp1 = _scalar_profile(forc_hgt_t - displa, obu, z0h)
    temp2 = jnp.where(
        (forc_hgt_q == forc_hgt_t) & (z0q == z0h),
        temp1,
        _scalar_profile(forc_hgt_q - displa, obu, z0q),
    )
    temp12m = _scalar_profile(2.0 + z0h, obu, z0h)
    temp22m = jnp.where(z0q == z0h, temp12m, _scalar_profile(2.0 + z0q, obu, z0q))
    return SurfaceLayer(ustar, temp1, temp2, temp12m, temp22m)
