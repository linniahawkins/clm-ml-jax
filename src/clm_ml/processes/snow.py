"""Snow on the ground: the layers of the snowpack.

Each function computes one column. The snowpack has up to ``NLEVSNO`` (12) layers, held in
fixed-size arrays of slots numbered from the ground up: slot 0 is the layer on the soil and
slots ``0 .. n-1`` are in use (CLM numbers its snow layers from the top down to 0 at the
ground: CLM's layer ``j`` is slot ``-j``). Slots above the top layer hold zeros once
:func:`zero_empty_snow_layers` has run, as in CLM. The number of layers is data, never a
shape: the routines that change it run one ``lax.scan`` over the 12 slots and select with
masks.

Snow that is too thin for a layer (under 1 cm) lies on the ground as a store of water
(``h2osno_no_layers``) until :func:`initialize_snow_pack` makes it the first layer.

Not in CLM-ml v2 (CLM-ml v2 sits on CLM's snowpack and has none of its own).

Fortran reference: CTSM ``SnowHydrologyMod.F90`` (``ctsm5.4.004``) for a vegetated column of
the soil land unit; aerosols in snow and water tracers are not translated.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from clm_ml.processes.constants import cpice, cpliq, tfrz
from clm_ml.processes.soil import HFUS

#: Maximum number of snow layers (CLM's ``nlevsno``).
NLEVSNO = 12
#: The slots, from the ground up.
SLOTS = np.arange(NLEVSNO)
#: Largest effective grain radius (µm), CLM's ``snw_rds_max`` (``SnowSnicarMod``).
SNW_RDS_MAX = 1500.0
#: Snow water above which the bottom layer is capped (mm), CLM's ``h2osno_max``.
H2OSNO_MAX = 10000.0
#: Fraction of the bottom layer that capping always keeps (CLM's ``min_snow_to_keep``).
MIN_SNOW_TO_KEEP = 1.0e-3
#: A layer with no more ice than this (kg m⁻²) gives its water to the layer below (CLM's
#: ``.01_r8``, against runaway ice build-up).
MIN_LAYER_ICE = 0.01
#: A layer, or the whole pack, lighter than this bulk density (kg m⁻³) is combined (CLM's
#: ``50._r8``).
MIN_SNOW_DENSITY = 50.0


class SnowLayers(NamedTuple):
    """The layers of a snowpack, slots from the ground up; slots ``>= n`` are not in use."""

    n: Array  # () int32: number of layers (CLM's -snl)
    dz: Array  # (slot,) thickness, m
    ice: Array  # (slot,) kg m-2
    liquid: Array  # (slot,) kg m-2
    temperature: Array  # (slot,) K
    grain_radius: Array  # (slot,) effective grain radius, µm


class ThicknessLimits(NamedTuple):
    """CLM's limits on the thickness of each snow layer, **counted from the top layer down**
    (index 0 is the top layer), as CLM indexes them."""

    dzmin: Array  # (12,) smallest thickness, m
    dzmax_l: Array  # (12,) largest thickness of the bottom layer, m
    dzmax_u: Array  # (12,) largest thickness of a layer with layers below it, m


def thickness_limits(
    dzmin_1=0.010,
    dzmin_2=0.015,
    dzmax_l_1=0.03,
    dzmax_l_2=0.07,
    dzmax_u_1=0.02,
    dzmax_u_2=0.05,
) -> ThicknessLimits:
    """CLM's thickness limits of the 12 snow layers from those of the top two (namelist
    ``snow_dzmin_1`` ... ``snow_dzmax_u_2``; the defaults are CLM's): below the second layer
    each smallest thickness is half the largest of the layer above, each largest thickness
    twice that of the layer above plus 1 cm, and the bottom layer has no upper limit.

    Fortran reference: CTSM SnowHydrologyMod.F90::InitSnowLayers.
    """
    dzmin, dzmax_l, dzmax_u = [dzmin_1, dzmin_2], [dzmax_l_1, dzmax_l_2], [dzmax_u_1, dzmax_u_2]
    for j in range(2, NLEVSNO):
        dzmin.append(dzmax_u[j - 1] * 0.5)
        dzmax_u.append(2.0 * dzmax_u[j - 1] + 0.01)
        dzmax_l.append(dzmax_u[j] + dzmax_l[j - 1])
    huge = float(np.finfo(np.float64).max)
    dzmax_u[-1] = huge
    dzmax_l[-1] = huge
    return ThicknessLimits(
        *(jnp.stack([jnp.asarray(x) for x in v]) for v in (dzmin, dzmax_l, dzmax_u))
    )


# ---------------------------------------------------------------------------
# Reading and writing one slot chosen by a traced index
# ---------------------------------------------------------------------------


def _at(x: Array, i) -> Array:
    """``x[i]`` for a traced slot index ``i``; 0 for an index outside the slots."""
    return jnp.sum(jnp.where(SLOTS == i, x, jnp.zeros_like(x)))


def _put(x: Array, i, value, when) -> Array:
    """``x`` with slot ``i`` set to ``value`` where ``when``."""
    return jnp.where((SLOTS == i) & when, value, x)


def _pack(in_use: Array, *fields: Array) -> tuple[Array, tuple[Array, ...]]:
    """The slots in use moved down onto the ground, keeping their order; the slots above get
    zeros. Returns the number of slots in use and the packed fields."""
    count = jnp.cumsum(in_use.astype(jnp.int32))
    # Slot of the (i+1)-th slot in use, counting from the ground
    source = jnp.minimum(jnp.sum(count[None, :] <= SLOTS[:, None], axis=1), NLEVSNO - 1)
    n = count[-1]
    used = SLOTS < n
    return n, tuple(jnp.where(used, f[source], jnp.zeros_like(f)) for f in fields)


def combo(dz, wliq, wice, t, dz2, wliq2, wice2, t2):
    """Two snow elements combined into one: thickness, liquid water and ice add up; the
    temperature is the one that keeps their enthalpy (sensible heat about the freezing point
    plus the latent heat of their liquid water).

    Fortran reference: CTSM SnowHydrologyMod.F90::Combo.

    Returns: (thickness, liquid water, ice, temperature) of the combined element.
    """
    dzc = dz + dz2
    wicec = wice + wice2
    wliqc = wliq + wliq2
    h = (cpice * wice + cpliq * wliq) * (t - tfrz) + HFUS * wliq
    h2 = (cpice * wice2 + cpliq * wliq2) * (t2 - tfrz) + HFUS * wliq2
    hc = h + h2
    capacity = cpice * wicec + cpliq * wliqc
    tc = tfrz + (hc - HFUS * wliqc) / jnp.where(capacity > 0.0, capacity, 1.0)
    return dzc, wliqc, wicec, tc


def mass_weighted_snow_radius(rds1, rds2, swtot, zwtot, snw_rds_min):
    """Grain radius of a layer (radius ``rds2``, water ``swtot``) after water ``zwtot`` of
    radius ``rds1`` joins it: the mass-weighted mean, kept within CLM's bounds.

    Fortran reference: CTSM SnowHydrologyMod.F90::MassWeightedSnowRadius.
    """
    total = swtot + zwtot
    radius = (rds2 * swtot + rds1 * zwtot) / jnp.where(total > 0.0, total, 1.0)
    return jnp.where(
        radius > SNW_RDS_MAX, SNW_RDS_MAX, jnp.where(radius < snw_rds_min, snw_rds_min, radius)
    )


def _sum_from_top(in_use: Array, *fields: Array) -> tuple[Array, ...]:
    """Sums of each field over the slots in use, added from the top layer down (CLM's
    order of summation)."""

    def add(totals, x):
        use, values = x[0], x[1:]
        return tuple(jnp.where(use, t + v, t) for t, v in zip(totals, values)), None

    zeros = tuple(jnp.zeros((), f.dtype) for f in fields)
    totals, _ = jax.lax.scan(add, zeros, (in_use[::-1],) + tuple(f[::-1] for f in fields))
    return totals


def total_snow_water(layers: SnowLayers, h2osno_no_layers) -> Array:
    """Water in the snow (mm): the store without layers plus each layer's ice and liquid,
    added from the top layer down.

    Fortran reference: CTSM WaterStateType.F90::CalculateTotalH2osno.
    """

    def add(total, x):
        use, ice, liq = x
        return jnp.where(use, total + ice + liq, total), None

    in_use = SLOTS < layers.n
    total, _ = jax.lax.scan(
        add,
        jnp.asarray(h2osno_no_layers, layers.ice.dtype),
        (in_use[::-1], layers.ice[::-1], layers.liquid[::-1]),
    )
    return total


# ---------------------------------------------------------------------------
# New snow and the first layer
# ---------------------------------------------------------------------------


def new_snow_density(forc_t, forc_wind, wind_snowcompact_fact) -> Array:
    """Bulk density of newly fallen snow (kg m⁻³), CLM's ``clm6_0`` choices: Anderson (1976)
    above -15 °C (constant above +2 °C), Slater's form below (denser as flakes get smaller in
    the cold, held constant below -57.55 °C), plus the densification by wind (Liston et al.
    2007, as modified by Slater).

    Fortran reference: CTSM SnowHydrologyMod.F90::NewSnowBulkDensity
    (``LoTmpDnsSlater2017``, ``wind_dependent_snow_density``).

    Args:
        forc_t: air temperature (K); forc_wind: wind speed (m s⁻¹).
        wind_snowcompact_fact: wind speed above which new snow gets much denser (m s⁻¹).
    """
    warm = forc_t > tfrz + 2.0
    mild = forc_t > tfrz - 15.0
    base = jnp.where(mild & ~warm, forc_t - tfrz + 15.0, 1.0)  # > 0 where it is used
    t_degc = jnp.where(forc_t > tfrz - 57.55, forc_t - tfrz, -57.55)
    bifall = jnp.where(
        warm,
        50.0 + 1.7 * 17.0**1.5,
        jnp.where(
            mild,
            50.0 + 1.7 * base**1.5,
            -(50.0 / 15.0 + 0.0333 * 15.0) * t_degc - 0.0333 * t_degc**2,
        ),
    )
    drift = 266.861 * ((1.0 + jnp.tanh(forc_wind / wind_snowcompact_fact)) / 2.0) ** 8.8
    return jnp.where(forc_wind > 0.1, bifall + drift, bifall)


class SnowPackStart(NamedTuple):
    layers: SnowLayers
    h2osno_no_layers: Array  # () kg m-2
    snomelt_accum: Array  # () m


def initialize_snow_pack(
    layers: SnowLayers,
    h2osno_no_layers,
    snow_depth,
    frac_sno_eff,
    forc_t,
    snomelt_accum,
    dzmin_top,
    snw_rds_min,
) -> SnowPackStart:
    """The first snow layer, once the snow lying on the ground without layers is deep enough
    (covered fraction × depth at least the top layer's smallest thickness, 1 cm): it takes
    all that snow as ice, the snow depth as its thickness, the air temperature (at most
    freezing) and the grain radius of fresh cold snow; the accumulated melt starts again.

    Fortran reference: CTSM SnowHydrologyMod.F90::InitializeExplicitSnowPack
    (``BuildFilter_SnowpackInitialized``, ``UpdateState_InitializeSnowPack``,
    ``Bulk_InitializeSnowPack``; the grain radius from
    ``WaterDiagnosticBulkType.F90::ResetBulk``).
    """
    start = (layers.n == 0) & (frac_sno_eff * snow_depth >= dzmin_top)
    bottom = start & (SLOTS == 0)
    new = SnowLayers(
        n=jnp.where(start, 1, layers.n).astype(layers.n.dtype),
        dz=jnp.where(bottom, snow_depth, layers.dz),
        ice=jnp.where(bottom, h2osno_no_layers, layers.ice),
        liquid=jnp.where(bottom, 0.0, layers.liquid),
        temperature=jnp.where(bottom, jnp.minimum(tfrz, forc_t), layers.temperature),
        grain_radius=jnp.where(bottom, snw_rds_min, layers.grain_radius),
    )
    return SnowPackStart(
        new,
        jnp.where(start, 0.0, h2osno_no_layers),
        jnp.where(start, 0.0, snomelt_accum),
    )


# ---------------------------------------------------------------------------
# Combining and dividing layers
# ---------------------------------------------------------------------------


class CombinedSnow(NamedTuple):
    layers: SnowLayers
    h2osno_no_layers: Array  # () kg m-2
    snow_depth: Array  # () m
    frac_sno: Array  # ()
    frac_sno_eff: Array  # ()
    int_snow: Array  # () integrated snowfall, mm
    soil_liquid_top: Array  # () liquid water of the top soil level, kg m-2
    soil_ice_top: Array  # () ice of the top soil level, kg m-2
    qflx_sl_top_soil: Array  # () water of a vanished bottom layer to the soil, mm s-1


def combine_snow_layers(
    layers: SnowLayers,
    h2osno_no_layers,
    snow_depth,
    frac_sno,
    frac_sno_eff,
    int_snow,
    soil_liquid_top,
    soil_ice_top,
    dzmin: Array,
    dtime,
) -> CombinedSnow:
    """Snow layers thinner or lighter than their minimum combined with a neighbour.

    Three passes, as CLM's:

    1. From the top layer down, a layer with no more than 0.01 kg m⁻² of ice gives its
       water, ice and thickness to the layer below (the bottom layer gives its water and
       ice to the top soil level, ``qflx_sl_top_soil``) and is removed.
    2. If the whole pack is under 1 cm (covered fraction × depth) or lighter than 50 kg m⁻³,
       it stops being layered: its ice becomes the snow without layers and its liquid water
       goes to the top soil level. Without any snow water left the depth and covered
       fractions are 0.
    3. With two or more layers, from the top down, a layer thinner than the minimum of its
       place (the minimum of the ``mssi``-th layer, ``mssi`` counting the layers kept so
       far plus one) or lighter than 50 kg m⁻³ is combined (:func:`combo`, the grain radius
       weighted by mass) with its neighbour: the layer below if it is the top layer, the
       layer above if it is the bottom layer, otherwise the one whose combined thickness
       with it is smaller. The pass stops when one layer is left.

    CLM shifts the layers above a removed one down at once. Here a removed layer's slot is
    emptied in place, the neighbour above being the nearest slot still in use, and the
    layers are packed onto the ground after each pass: the layers are visited in the same
    order and the same decisions are made on the same values, so the result is CLM's.

    For a column without layers nothing changes (CLM's snow filter); ``qflx_sl_top_soil``
    is then 0.

    Fortran reference: CTSM SnowHydrologyMod.F90::CombineSnowLayers (a vegetated column, not
    a lake).

    Args:
        layers: the pack; h2osno_no_layers: snow without layers (kg m⁻²).
        snow_depth (m), frac_sno, frac_sno_eff, int_snow (mm): the pack's diagnostics.
        soil_liquid_top, soil_ice_top: water of the top soil level (kg m⁻²).
        dzmin: (12,) smallest thicknesses, from the top layer down (:func:`thickness_limits`).
        dtime: model step (s).
    """
    has = layers.n > 0
    n0 = layers.n
    dtype = layers.dz.dtype
    top_down = SLOTS[::-1]

    # 1. Layers with too little ice give their water to the layer below
    def drop_icefree(carry, s):
        dz, ice, liq, in_use, sliq, sice, qsl = carry
        ice_s, liq_s, dz_s = _at(ice, s), _at(liq, s), _at(dz, s)
        drop = has & (s < n0) & (ice_s <= MIN_LAYER_ICE)
        to_layer = drop & (s > 0)
        dz = _put(dz, s - 1, _at(dz, s - 1) + dz_s, to_layer)
        liq = _put(liq, s - 1, _at(liq, s - 1) + liq_s, to_layer)
        ice = _put(ice, s - 1, _at(ice, s - 1) + ice_s, to_layer)
        to_soil = drop & (s == 0)
        sliq = jnp.where(to_soil, sliq + liq_s, sliq)
        sice = jnp.where(to_soil, sice + ice_s, sice)
        qsl = jnp.where(to_soil, (liq_s + ice_s) / dtime, qsl)
        in_use = _put(in_use, s, False, drop)
        return (dz, ice, liq, in_use, sliq, sice, qsl), None

    start = (
        layers.dz,
        layers.ice,
        layers.liquid,
        SLOTS < n0,
        jnp.asarray(soil_liquid_top, dtype),
        jnp.asarray(soil_ice_top, dtype),
        jnp.zeros((), dtype),
    )
    (dz, ice, liq, in_use, sliq, sice, qsl), _ = jax.lax.scan(drop_icefree, start, top_down)
    n, (dz, ice, liq, t, rds) = _pack(in_use, dz, ice, liq, layers.temperature, layers.grain_radius)

    # 2. A pack too thin or too light stops being layered
    in_use = SLOTS < n
    zwice, zwliq, depth = _sum_from_top(in_use, ice, liq, dz)

    def add_water(total, x):
        use, ice_j, liq_j = x
        return jnp.where(use, total + ice_j + liq_j, total), None

    total, _ = jax.lax.scan(add_water, jnp.zeros((), dtype), (in_use[::-1], ice[::-1], liq[::-1]))
    covered = frac_sno_eff * depth
    gone = (
        has
        & (depth > 0.0)
        & (
            (covered < dzmin[0])
            | (total / jnp.where(covered > 0.0, covered, 1.0) < MIN_SNOW_DENSITY)
        )
    )
    h2osno_no_layers = jnp.where(gone, zwice, h2osno_no_layers)
    sliq = jnp.where(gone, sliq + zwliq, sliq)
    n = jnp.where(gone, 0, n)
    total = jnp.where(gone, h2osno_no_layers, total)
    depth = jnp.where(gone & (h2osno_no_layers <= 0.0), 0.0, depth)
    empty = has & (total <= 0.0)
    depth = jnp.where(empty, 0.0, depth)
    frac_sno = jnp.where(empty, 0.0, frac_sno)
    frac_sno_eff = jnp.where(empty, 0.0, frac_sno_eff)
    int_snow = jnp.where(empty, 0.0, int_snow)
    snow_depth = jnp.where(has, depth, snow_depth)

    # 3. Thin or light layers combined with a neighbour, from the top down
    n3 = n
    several = has & (n3 >= 2)

    def combine(carry, s):
        dz, ice, liq, t, rds, in_use, n, mssi, active = carry
        visit = active & (s < n3)
        dz_s, ice_s, liq_s = _at(dz, s), _at(ice, s), _at(liq, s)
        thick = frac_sno_eff * dz_s
        thin = visit & (
            (thick < _at(dzmin, mssi - 1))
            | ((ice_s + liq_s) / jnp.where(thick > 0.0, thick, 1.0) < MIN_SNOW_DENSITY)
        )
        above = in_use & (SLOTS > s)
        is_top = ~jnp.any(above)
        upper = jnp.min(jnp.where(above, SLOTS, NLEVSNO - 1))  # nearest slot in use above
        use_upper = ~is_top & ((s == 0) | ((_at(dz, upper) + dz_s) < (_at(dz, s - 1) + dz_s)))
        kept = jnp.where(use_upper, s, s - 1)  # the slot that keeps the combined layer
        emptied = jnp.where(use_upper, upper, s)  # the slot emptied
        dz_k, liq_k, ice_k, t_k, rds_k = (_at(x, kept) for x in (dz, liq, ice, t, rds))
        dz_e, liq_e, ice_e, t_e, rds_e = (_at(x, emptied) for x in (dz, liq, ice, t, rds))
        mass = liq_k + ice_k + liq_e + ice_e
        rds_c = (rds_k * (liq_k + ice_k) + rds_e * (liq_e + ice_e)) / jnp.where(
            mass > 0.0, mass, 1.0
        )
        dz_c, liq_c, ice_c, t_c = combo(dz_k, liq_k, ice_k, t_k, dz_e, liq_e, ice_e, t_e)
        rds = _put(rds, kept, rds_c, thin)
        dz = _put(dz, kept, dz_c, thin)
        liq = _put(liq, kept, liq_c, thin)
        ice = _put(ice, kept, ice_c, thin)
        t = _put(t, kept, t_c, thin)
        in_use = _put(in_use, emptied, False, thin)
        n = n - thin.astype(n.dtype)
        active = active & ~(thin & (n <= 1))
        mssi = mssi + (visit & ~thin).astype(mssi.dtype)
        return (dz, ice, liq, t, rds, in_use, n, mssi, active), None

    start = (dz, ice, liq, t, rds, SLOTS < n3, n3, jnp.ones((), n3.dtype), several)
    (dz, ice, liq, t, rds, in_use, _, _, _), _ = jax.lax.scan(combine, start, top_down)
    n, (dz, ice, liq, t, rds) = _pack(in_use, dz, ice, liq, t, rds)

    new = SnowLayers(n.astype(layers.n.dtype), dz, ice, liq, t, rds)
    return CombinedSnow(
        layers=jax.tree.map(lambda x, y: jnp.where(has, x, y), new, layers),
        h2osno_no_layers=h2osno_no_layers,
        snow_depth=snow_depth,
        frac_sno=frac_sno,
        frac_sno_eff=frac_sno_eff,
        int_snow=int_snow,
        soil_liquid_top=sliq,
        soil_ice_top=sice,
        qflx_sl_top_soil=qsl,
    )


def divide_snow_layers(
    layers: SnowLayers,
    frac_sno_eff,
    dzmax_l: Array,
    dzmax_u: Array,
    snw_rds_min,
) -> SnowLayers:
    """Snow layers thicker than their maximum divided.

    From the top layer down, on the thicknesses scaled by the covered fraction: the bottom
    layer, if thicker than its ``dzmax_l``, is split into two equal halves (water, ice,
    grain radius; the temperature of the new lower half extrapolated from the gradient
    with the layer above, unless that reaches freezing); a layer with layers below it,
    if thicker than its ``dzmax_u``, keeps that thickness and gives the excess, with its
    share of water and ice, to the layer below (:func:`combo`; the grain radius weighted by
    mass). A pack has at most 12 layers. As in CLM, every layer's thickness is scaled by the
    covered fraction and back, also where nothing changes.

    Fortran reference: CTSM SnowHydrologyMod.F90::DivideSnowLayers (not a lake).

    Args:
        layers: the pack; frac_sno_eff: the covered fraction used to scale thicknesses.
        dzmax_l, dzmax_u: (12,) largest thicknesses, from the top layer down
            (:func:`thickness_limits`).
        snw_rds_min: smallest grain radius (µm).
    """
    n = layers.n
    has = n > 0
    k_all = SLOTS  # local index, from the top layer down
    have = k_all < n
    source = jnp.clip(n - 1 - k_all, 0, NLEVSNO - 1)

    def from_top(x):
        return jnp.where(have, x[source], jnp.zeros_like(x))

    dzsno = frac_sno_eff * from_top(layers.dz)
    swice, swliq = from_top(layers.ice), from_top(layers.liquid)
    tsno, rds = from_top(layers.temperature), from_top(layers.grain_radius)

    def divide(carry, k):
        dzsno, swice, swliq, tsno, rds, msno = carry
        visit = has & (k < msno) & (k < NLEVSNO - 1)

        # The bottom layer split in two
        dz_k = _at(dzsno, k)
        split = visit & (k == msno - 1) & (dz_k > _at(dzmax_l, k))
        msno = msno + split.astype(msno.dtype)
        half = dz_k / 2.0
        dzsno = _put(_put(dzsno, k, half, split), k + 1, half, split)
        ice_half, liq_half = _at(swice, k) / 2.0, _at(swliq, k) / 2.0
        swice = _put(_put(swice, k, ice_half, split), k + 1, ice_half, split)
        swliq = _put(_put(swliq, k, liq_half, split), k + 1, liq_half, split)
        t_k, t_up, dz_up = _at(tsno, k), _at(tsno, k - 1), _at(dzsno, k - 1)
        across = (dz_up + 2.0 * half) / 2.0
        dtdz = (t_up - t_k) / jnp.where(across > 0.0, across, 1.0)
        t_low = t_k - dtdz * half / 2.0
        keep_t = (k == 0) | (t_low >= tfrz)
        tsno = _put(tsno, k + 1, jnp.where(keep_t, t_k, t_low), split)
        tsno = _put(tsno, k, t_k + dtdz * half / 2.0, split & ~keep_t)
        rds = _put(rds, k + 1, _at(rds, k), split)

        # Excess thickness of a layer with layers below given to the layer below
        dz_k = _at(dzsno, k)
        dmax = _at(dzmax_u, k)
        spill = visit & (k < msno - 1) & (dz_k > dmax)
        dz_k_safe = jnp.where(dz_k > 0.0, dz_k, 1.0)
        drr = dz_k - dmax
        propor = drr / dz_k_safe
        ice_k, liq_k = _at(swice, k), _at(swliq, k)
        zwice, zwliq = propor * ice_k, propor * liq_k
        propor = dmax / dz_k_safe
        swice = _put(swice, k, propor * ice_k, spill)
        swliq = _put(swliq, k, propor * liq_k, spill)
        dzsno = _put(dzsno, k, dmax, spill)
        ice_b, liq_b = _at(swice, k + 1), _at(swliq, k + 1)
        rds = _put(
            rds,
            k + 1,
            mass_weighted_snow_radius(
                _at(rds, k), _at(rds, k + 1), liq_b + ice_b, zwliq + zwice, snw_rds_min
            ),
            spill,
        )
        dz_c, liq_c, ice_c, t_c = combo(
            _at(dzsno, k + 1), liq_b, ice_b, _at(tsno, k + 1), drr, zwliq, zwice, _at(tsno, k)
        )
        dzsno = _put(dzsno, k + 1, dz_c, spill)
        swliq = _put(swliq, k + 1, liq_c, spill)
        swice = _put(swice, k + 1, ice_c, spill)
        tsno = _put(tsno, k + 1, t_c, spill)
        return (dzsno, swice, swliq, tsno, rds, msno), None

    start = (dzsno, swice, swliq, tsno, rds, n)
    (dzsno, swice, swliq, tsno, rds, msno), _ = jax.lax.scan(divide, start, k_all)

    # Back to slots from the ground: slot s holds local layer msno - 1 - s
    used = SLOTS < msno
    back = jnp.clip(msno - 1 - SLOTS, 0, NLEVSNO - 1)

    def to_slots(x, old):
        return jnp.where(has & used, x[back], old)

    fse = jnp.where(frac_sno_eff > 0.0, frac_sno_eff, 1.0)
    return SnowLayers(
        n=jnp.where(has, msno, n).astype(n.dtype),
        dz=to_slots(dzsno / fse, layers.dz),
        ice=to_slots(swice, layers.ice),
        liquid=to_slots(swliq, layers.liquid),
        temperature=to_slots(tsno, layers.temperature),
        grain_radius=to_slots(rds, layers.grain_radius),
    )


def zero_empty_snow_layers(layers: SnowLayers) -> SnowLayers:
    """Thickness, ice, liquid water and temperature of the slots not in use set to zero
    (the grain radius is left, as CLM leaves it).

    Fortran reference: CTSM SnowHydrologyMod.F90::ZeroEmptySnowLayers.
    """
    empty = SLOTS >= layers.n
    return layers._replace(
        dz=jnp.where(empty, 0.0, layers.dz),
        ice=jnp.where(empty, 0.0, layers.ice),
        liquid=jnp.where(empty, 0.0, layers.liquid),
        temperature=jnp.where(empty, 0.0, layers.temperature),
    )


# ---------------------------------------------------------------------------
# Capping
# ---------------------------------------------------------------------------


class CappedSnow(NamedTuple):
    layers: SnowLayers
    qflx_snwcp_ice: Array  # () ice removed by capping, mm s-1
    qflx_snwcp_liq: Array  # () liquid water removed by capping, mm s-1


def snow_capping(layers: SnowLayers, h2osno_no_layers, dtime) -> CappedSnow:
    """Snow water above 10 000 mm removed from the bottom layer as runoff (ice and liquid in
    the layer's proportions, at most all but 0.1 % of the layer); the layer's thickness
    shrinks so that its ice density stays (unless that density is under 1 kg m⁻³).

    Fortran reference: CTSM SnowHydrologyMod.F90::SnowCapping (``BulkFlux_SnowCappingFluxes``,
    ``SnowCappingExcess`` without snow resetting, ``UpdateState_RemoveSnowCappingFluxes``,
    ``SnowCappingUpdateDzAndAerosols``).
    """
    total = total_snow_water(layers, h2osno_no_layers)
    excess = jnp.where(total > H2OSNO_MAX, total - H2OSNO_MAX, 0.0)
    cap = (layers.n > 0) & (excess > 0.0)
    ice0, liq0, dz0 = layers.ice[0], layers.liquid[0], layers.dz[0]
    rho_orig = ice0 / jnp.where(dz0 > 0.0, dz0, 1.0)
    mass = ice0 + liq0
    removed = jnp.minimum(excess, mass * (1.0 - MIN_SNOW_TO_KEEP))
    icefrac = ice0 / jnp.where(mass > 0.0, mass, 1.0)
    q_ice = jnp.where(cap, removed / dtime * icefrac, 0.0)
    q_liq = jnp.where(cap, removed / dtime * (1.0 - icefrac), 0.0)
    ice0_new = ice0 - q_ice * dtime
    liq0_new = liq0 - q_liq * dtime
    dz0_new = jnp.where(rho_orig > 1.0, ice0_new / jnp.where(rho_orig > 0.0, rho_orig, 1.0), dz0)
    bottom = cap & (SLOTS == 0)
    return CappedSnow(
        layers._replace(
            ice=jnp.where(bottom, ice0_new, layers.ice),
            liquid=jnp.where(bottom, liq0_new, layers.liquid),
            dz=jnp.where(bottom, dz0_new, layers.dz),
        ),
        q_ice,
        q_liq,
    )
