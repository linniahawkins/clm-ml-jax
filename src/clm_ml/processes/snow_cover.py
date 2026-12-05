"""The fraction of the ground covered by snow: Swenson and Lawrence (2012).

Each function computes one column. The covered fraction grows with each snowfall
(``tanh(accum_factor × new snow)`` of the part still bare) and, during melt, follows a
depletion curve of the snow left over the snow that fell (``int_snow``), whose shape
``n_melt`` depends on the spread of the column's elevation.

The covered fraction used for the fluxes (``frac_sno_eff``) is 1 wherever there is snow:
CLM's ``use_subgrid_fluxes = .false.``, which lets the canopy's single ground surface be the
snow when there is any.

Not in CLM-ml v2 (CLM-ml v2 sits on CLM's snowpack and has none of its own).

Fortran reference: CTSM ``SnowCoverFractionSwensonLawrence2012Mod.F90`` and
``SnowCoverFractionBaseMod.F90::CalcFracSnoEff`` (``ctsm5.4.004``), for a vegetated column
of the soil land unit.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import Array

#: π as CLM has it (``SHR_CONST_PI``); CLM-ml v2's ``rpi`` is rounded to ten digits.
PI_CLM = float(np.pi)
#: CLM's limit on the integrated snowfall that resets with each snowfall (mm).
INT_SNOW_RESET_MAX = 1.0e8


def melt_shape(n_melt_coef, topo_std) -> Array:
    """The shape of the depletion curve, ``n_melt``, from the standard deviation of the
    column's elevation (m): rougher terrain melts out more gradually.

    Fortran reference: SnowCoverFractionSwensonLawrence2012Mod.F90::SetDerivedParameters.
    """
    return n_melt_coef / jnp.maximum(10.0, topo_std)


def frac_snow_during_melt(h2osno_total, int_snow, n_melt, int_snow_max) -> Array:
    """The covered fraction during melt: ``1 - (acos(2 r - 1) / π)^n_melt`` of the snow left
    over the integrated snowfall (at most ``int_snow_max``), ``r`` at most 1.

    Where ``r`` is 1 (no melt yet) the fraction is 1 and where it is 0 (no snow) it is 0;
    there ``acos`` has an infinite slope and the power a zero base, so the formula is taken
    at a safe value and its result replaced (the same values as CLM's).

    Fortran reference: SnowCoverFractionSwensonLawrence2012Mod.F90::FracSnowDuringMelt.
    """
    limited = jnp.minimum(int_snow, int_snow_max)
    # CLM divides by the limited integrated snowfall; with none left any snow gives r = 1
    smr = jnp.where(
        limited > 0.0,
        jnp.minimum(1.0, h2osno_total / jnp.where(limited > 0.0, limited, 1.0)),
        jnp.where(h2osno_total > 0.0, 1.0, 0.0),
    )
    x = jnp.minimum(1.0, 2.0 * smr - 1.0)
    inside = (x < 1.0) & (x > -1.0)
    base = jnp.arccos(jnp.where(inside, x, 0.0)) / PI_CLM
    curve = 1.0 - base ** jnp.where(inside, n_melt, 1.0)
    return jnp.where(inside, curve, jnp.where(x >= 1.0, 1.0, 0.0))


def effective_fraction(frac_sno) -> Array:
    """The covered fraction for the fluxes: 1 where there is snow, 0 elsewhere (CLM's
    ``use_subgrid_fluxes = .false.``).

    Fortran reference: SnowCoverFractionBaseMod.F90::CalcFracSnoEff.
    """
    return jnp.where(frac_sno > 0.0, 1.0, 0.0)


class SnowDepthAndFraction(NamedTuple):
    snow_depth: Array  # () m
    frac_sno: Array  # ()
    frac_sno_eff: Array  # ()


def update_snow_depth_and_fraction(
    h2osno_total,
    snowmelt,
    int_snow,
    newsnow,
    bifall,
    snow_depth,
    frac_sno,
    n_melt,
    accum_factor,
    int_snow_max,
) -> SnowDepthAndFraction:
    """The covered fraction and snow depth after the step's snowfall.

    On bare ground new snow covers ``tanh(accum_factor × newsnow)``; on snow, melt in the
    step before sets the fraction from the depletion curve, then new snow covers that part
    of the bare rest. The depth grows by the new snow at the density of fresh snow, spread
    over the covered part.

    Fortran reference: SnowCoverFractionSwensonLawrence2012Mod.F90::UpdateSnowDepthAndFrac.

    Args:
        h2osno_total: snow water before the snowfall (mm); snowmelt: melt of the step
            before (mm); int_snow: integrated snowfall (mm); newsnow: this step's snowfall
            (mm); bifall: density of the new snow (kg m⁻³); snow_depth (m), frac_sno: before.
        n_melt, accum_factor, int_snow_max: the parameters of the scheme.
    """
    had_snow = h2osno_total != 0.0
    snows = newsnow > 0.0
    accumulated = jnp.tanh(accum_factor * newsnow)
    melted = jnp.where(
        snowmelt > 0.0,
        frac_snow_during_melt(h2osno_total, int_snow, n_melt, int_snow_max),
        frac_sno,
    )
    on_snow = jnp.where(snows, melted + accumulated * (1.0 - melted), melted)
    frac_sno = jnp.where(had_snow, on_snow, jnp.where(snows, accumulated, 0.0))
    frac_sno_eff = effective_fraction(frac_sno)

    fse_safe = jnp.where(frac_sno_eff > 0.0, frac_sno_eff, 1.0)
    on_snow_depth = jnp.where(frac_sno_eff > 0.0, snow_depth + newsnow / (bifall * fse_safe), 0.0)
    new_depth = jnp.where(snows, newsnow / bifall / fse_safe, 0.0)
    snow_depth = jnp.where(h2osno_total > 0.0, on_snow_depth, new_depth)
    return SnowDepthAndFraction(snow_depth, frac_sno, frac_sno_eff)


def add_newsnow_to_int_snow(newsnow, h2osno_total, frac_sno, int_snow, n_melt) -> Array:
    """The integrated snowfall after the step's snowfall: with new snow it restarts from the
    snow that the current covered fraction stands for on the depletion curve (at most
    ``1e8`` mm), then the new snow is added.

    Fortran reference: SnowCoverFractionSwensonLawrence2012Mod.F90::AddNewsnowToIntsnow.
    """
    base = 1.0 - jnp.maximum(frac_sno, 1.0e-6)
    # a zero base (covered fraction 1) gives a zero power; kept off zero for its derivative
    positive = base > 0.0
    power = jnp.where(positive, jnp.where(positive, base, 1.0) ** (1.0 / n_melt), 0.0)
    restart = (h2osno_total + newsnow) / (0.5 * (jnp.cos(PI_CLM * power) + 1.0))
    int_snow = jnp.where(newsnow > 0.0, jnp.minimum(INT_SNOW_RESET_MAX, restart), int_snow)
    return int_snow + newsnow
