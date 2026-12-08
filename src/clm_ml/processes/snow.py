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

from clm_ml.processes.constants import HFUS, PI_CLM, cpice, cpliq, denh2o, denice, tfrz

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


#: ``x[i]`` for a traced slot index ``i`` (0 outside the slots), for callers of this module
at_slot = _at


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
        spill = visit & (k < msno - 1) & (dz_k > _at(dzmax_u, k))
        # where nothing spills the layer's own thickness, so that the top slot's unbounded
        # limit gives no infinities in a discarded branch (NaN derivatives)
        dmax = jnp.where(spill, _at(dzmax_u, k), dz_k)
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


def snow_capping(layers: SnowLayers, h2osno_no_layers, dtime, h2osno_max=H2OSNO_MAX) -> CappedSnow:
    """Snow water above ``h2osno_max`` (CLM: 10 000 mm) removed from the bottom layer as
    runoff (ice and liquid in
    the layer's proportions, at most all but 0.1 % of the layer); the layer's thickness
    shrinks so that its ice density stays (unless that density is under 1 kg m⁻³).

    Fortran reference: CTSM SnowHydrologyMod.F90::SnowCapping (``BulkFlux_SnowCappingFluxes``,
    ``SnowCappingExcess`` without snow resetting, ``UpdateState_RemoveSnowCappingFluxes``,
    ``SnowCappingUpdateDzAndAerosols``).
    """
    total = total_snow_water(layers, h2osno_no_layers)
    excess = jnp.where(total > h2osno_max, total - h2osno_max, 0.0)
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


# ---------------------------------------------------------------------------
# New snow
# ---------------------------------------------------------------------------


class NewSnow(NamedTuple):
    layers: SnowLayers
    h2osno_no_layers: Array  # () kg m-2
    snow_depth: Array  # () m
    frac_sno: Array  # ()
    frac_sno_eff: Array  # ()
    int_snow: Array  # () integrated snowfall, mm
    snomelt_accum: Array  # () melt accumulated since the snow fell, m
    swe_old: Array  # (slot,) water of each layer before the snowfall, kg m-2 (0 if not in use)


def add_new_snow(
    layers: SnowLayers,
    h2osno_no_layers,
    snow_depth,
    frac_sno,
    int_snow,
    snomelt_accum,
    qflx_snow_grnd,
    qflx_snow_drain,
    forc_t,
    forc_wind,
    dtime,
    *,
    wind_snowcompact_fact,
    n_melt,
    accum_factor,
    int_snow_max,
) -> NewSnow:
    """The step's snowfall on the ground: the density of the new snow, the covered fraction
    and depth (Swenson and Lawrence 2012), the integrated snowfall, the melt accumulated
    since the snow fell (reduced by the new snow), the top layer's thickness grown by the
    change in depth, and the new snow added as ice to the top layer (or to the snow without
    layers).

    Fortran reference: CTSM SnowHydrologyMod.F90::UpdateQuantitiesForNewSnow
    (``BulkDiag_NewSnowDiagnostics``, ``UpdateState_AddNewSnow``).

    Args:
        layers: the pack; h2osno_no_layers: snow without layers (kg m⁻²).
        snow_depth (m), frac_sno, int_snow (mm), snomelt_accum (m): before the snowfall.
        qflx_snow_grnd: snow reaching the ground (mm s⁻¹); qflx_snow_drain: water that left
            the bottom of the pack in the step before (mm s⁻¹).
        forc_t (K), forc_wind (m s⁻¹): the air; dtime: model step (s).
        wind_snowcompact_fact, n_melt, accum_factor, int_snow_max: parameters
            (:func:`new_snow_density`, ``snow_cover``).
    """
    from clm_ml.processes import snow_cover

    bifall = new_snow_density(forc_t, forc_wind, wind_snowcompact_fact)
    h2osno_total = total_snow_water(layers, h2osno_no_layers)
    in_use = SLOTS < layers.n
    swe_old = jnp.where(in_use, layers.liquid + layers.ice, 0.0)

    temp_snow_depth = snow_depth
    newsnow = qflx_snow_grnd * dtime
    snomelt_accum = jnp.maximum(0.0, snomelt_accum - newsnow * 1.0e-3)
    int_snow = jnp.maximum(int_snow, h2osno_total)
    snowmelt = qflx_snow_drain * dtime
    cover = snow_cover.update_snow_depth_and_fraction(
        h2osno_total, snowmelt, int_snow, newsnow, bifall, snow_depth, frac_sno,
        n_melt, accum_factor, int_snow_max,
    )  # fmt: skip
    int_snow = jnp.where((h2osno_total == 0.0) & (newsnow > 0.0), 0.0, int_snow)
    int_snow = snow_cover.add_newsnow_to_int_snow(
        newsnow, h2osno_total, cover.frac_sno, int_snow, n_melt
    )

    has = layers.n > 0
    top = has & (SLOTS == layers.n - 1)
    dz_snowf = (cover.snow_depth - temp_snow_depth) / dtime
    dz = jnp.where(top, layers.dz + dz_snowf * dtime, layers.dz)
    ice = jnp.where(top, layers.ice + qflx_snow_grnd * dtime, layers.ice)
    h2osno_no_layers = jnp.where(has, h2osno_no_layers, h2osno_no_layers + qflx_snow_grnd * dtime)
    return NewSnow(
        layers._replace(dz=dz, ice=ice),
        h2osno_no_layers,
        cover.snow_depth,
        cover.frac_sno,
        cover.frac_sno_eff,
        int_snow,
        snomelt_accum,
        swe_old,
    )


def ice_fraction(layers: SnowLayers) -> Array:
    """Each layer's ice over its water at the start of a step (CLM's ``frac_iceold``; 0
    above the top layer), against which melt compaction is measured.

    Fortran reference: CTSM clm_driver.F90::clm_drv_init.
    """
    in_use = SLOTS < layers.n
    water = layers.ice + layers.liquid
    return jnp.where(in_use & (water > 0.0), layers.ice / jnp.where(water > 0.0, water, 1.0), 0.0)


# ---------------------------------------------------------------------------
# Water in the snow
# ---------------------------------------------------------------------------

#: CLM's relative size under which a top layer's ice or liquid, after the surface fluxes,
#: is taken to be exactly zero.
TOP_LAYER_REL_EPSILON = 1.0e-12


class SnowWater(NamedTuple):
    layers: SnowLayers
    int_snow: Array  # () mm
    frac_sno: Array  # ()
    snow_depth: Array  # () m
    qflx_snow_percolation: Array  # (slot,) water out of the bottom of each layer, mm s-1
    qflx_snow_drain: Array  # () water out of the bottom of the pack (and melt of the snow
    #                          without layers), mm s-1
    qflx_rain_plus_snomelt: Array  # () water reaching the soil, mm s-1


def snow_water(
    layers: SnowLayers,
    h2osno_no_layers,
    int_snow,
    frac_sno,
    snow_depth,
    frac_sno_eff,
    qflx_soliddew_to_top_layer,
    qflx_solidevap_from_top_layer,
    qflx_liq_grnd,
    qflx_liqdew_to_top_layer,
    qflx_liqevap_from_top_layer,
    qflx_snow_drain,
    qflx_snomelt,
    dtime,
    *,
    wimp,
    ssi,
) -> SnowWater:
    """Water through the snow in a step.

    With layers: frost and sublimation change the top layer's ice; rain, dew and
    evaporation its liquid water (each times the covered fraction; a value that should be
    zero and is within 1e-12 of what was there is set to zero); then the liquid water above
    a layer's holding capacity (``ssi`` of its pore space) percolates into the layer below,
    unless either layer's pore space is under ``wimp`` (the water ponds), and at most what
    the layer below has room for; from the bottom layer it drains to the soil. Fluxes are
    found from the state before any moves. A layer is never thinner than its water and ice
    packed solid. Rain, dew and frost add to the integrated snowfall.

    Without layers: where no snow is left the integrated snowfall, covered fraction and
    depth are zero; the water reaching the soil is the rain and the melt.

    Fortran reference: CTSM SnowHydrologyMod.F90::SnowWater (``UpdateState_TopLayerFluxes``,
    ``BulkFlux_SnowPercolation``, ``UpdateState_SnowPercolation``,
    ``PostPercolation_AdjustLayerThicknesses``, ``BulkDiag_SnowWaterAccumulatedSnow``,
    ``SumFlux_AddSnowPercolation``; aerosols not translated).

    Args:
        layers: the pack; h2osno_no_layers: snow without layers (kg m⁻²).
        int_snow (mm), frac_sno, snow_depth (m), frac_sno_eff: the pack's diagnostics.
        qflx_*: the ground's fluxes (mm s⁻¹): frost and sublimation, rain reaching the
            ground, dew and evaporation of liquid water at the top layer.
        qflx_snow_drain, qflx_snomelt: melt of the snow without layers in this step's phase
            change (mm s⁻¹).
        dtime: model step (s); wimp, ssi: parameters.
    """
    has = layers.n > 0
    in_use = SLOTS < layers.n
    top = has & (SLOTS == layers.n - 1)

    # The top layer's fluxes
    ice0, liq0 = _at(layers.ice, layers.n - 1), _at(layers.liquid, layers.n - 1)
    ice_top = (
        ice0 + frac_sno_eff * (qflx_soliddew_to_top_layer - qflx_solidevap_from_top_layer) * dtime
    )
    liq_top = (
        liq0
        + frac_sno_eff
        * (qflx_liq_grnd + qflx_liqdew_to_top_layer - qflx_liqevap_from_top_layer)
        * dtime
    )
    ice_top = jnp.where(jnp.abs(ice_top) < TOP_LAYER_REL_EPSILON * jnp.abs(ice0), 0.0, ice_top)
    liq_top = jnp.where(jnp.abs(liq_top) < TOP_LAYER_REL_EPSILON * jnp.abs(liq0), 0.0, liq_top)
    ice = jnp.where(top, ice_top, layers.ice)
    liq = jnp.where(top, liq_top, layers.liquid)

    # Percolation from the state after the top layer's fluxes
    dz = layers.dz
    depth = jnp.where(in_use, dz * frac_sno_eff, 1.0)  # safe on slots not in use
    vol_ice = jnp.minimum(1.0, ice / (depth * denice))
    eff_porosity = 1.0 - vol_ice
    vol_liq = jnp.minimum(eff_porosity, liq / (depth * denh2o))
    excess = jnp.maximum(0.0, (vol_liq - ssi * eff_porosity) * dz * frac_sno_eff)
    below = lambda x: jnp.concatenate([x[:1], x[:-1]])  # noqa: E731  slot s - 1
    room = (1.0 - below(vol_ice) - below(vol_liq)) * below(dz) * frac_sno_eff
    blocked = (eff_porosity < wimp) | (below(eff_porosity) < wimp)
    upper = jnp.where(blocked, 0.0, jnp.minimum(excess, room))
    perc = jnp.where(SLOTS > 0, upper, excess)
    perc = jnp.where(has & in_use, (perc * 1000.0) / dtime, 0.0)

    above = jnp.concatenate([perc[1:], jnp.zeros(1, perc.dtype)])  # from slot s + 1
    gains = in_use & ~top
    liq = jnp.where(has & gains, liq + above * dtime, liq)
    liq = jnp.where(has & in_use, liq - perc * dtime, liq)
    dz = jnp.where(has & in_use, jnp.maximum(dz, liq / denh2o + ice / denice), dz)

    # Accumulated snow, and what leaves for the soil
    int_snow = jnp.where(
        has,
        int_snow
        + frac_sno_eff
        * (qflx_soliddew_to_top_layer + qflx_liqdew_to_top_layer + qflx_liq_grnd)
        * dtime,
        jnp.where(h2osno_no_layers <= 0.0, 0.0, int_snow),
    )
    gone = ~has & (h2osno_no_layers <= 0.0)
    frac_sno = jnp.where(gone, 0.0, frac_sno)
    snow_depth = jnp.where(gone, 0.0, snow_depth)
    bottom = perc[0]
    qflx_snow_drain = jnp.where(has, qflx_snow_drain + bottom, qflx_snomelt)
    qflx_rain_plus_snomelt = jnp.where(
        has, bottom + (1.0 - frac_sno_eff) * qflx_liq_grnd, qflx_liq_grnd + qflx_snomelt
    )
    return SnowWater(
        layers._replace(dz=dz, ice=ice, liquid=liq),
        int_snow,
        frac_sno,
        snow_depth,
        perc,
        qflx_snow_drain,
        qflx_rain_plus_snomelt,
    )


# ---------------------------------------------------------------------------
# Compaction
# ---------------------------------------------------------------------------


def snow_compaction(
    layers: SnowLayers,
    frac_sno_eff,
    frac_iceold: Array,
    imelt: Array,
    forc_wind,
    dtime,
    *,
    upplim_destruct_metamorph,
    eta0_vionnet,
    ceta,
    drift_gs,
    rho_max,
    tau_ref,
) -> Array:
    """The thickness of each snow layer after compaction in a step.

    From the top layer down, for a layer that is not saturated (void above 0.1 %) and holds
    more than 0.1 kg m⁻² of ice, the relative rate of change of thickness is the sum of:
    destructive metamorphism (faster near freezing, slower above a density of
    ``upplim_destruct_metamorph``, doubled when wet); overburden (Vionnet et al. 2012: the
    weight of the snow above and half its own, over a viscosity growing with density and
    cold and falling with liquid water); melt (the loss of ice fraction since the start of
    the step, where the layer melted; CLM's form without subgrid fluxes); and wind drift
    (Vionnet et al. 2012, as in Crocus: only down to the first layer that cannot drift, and
    weaker with depth below the surface). A layer is never compacted below its water and ice
    packed solid. A saturated or ice-poor layer stops the wind drift of the layers below.

    Fortran reference: CTSM SnowHydrologyMod.F90::SnowCompaction
    (``OverburdenCompactionVionnet2012``, ``WindDriftCompaction``; CLM's ``clm6_0``
    choices: Vionnet overburden, wind-dependent density, ``use_subgrid_fluxes = .false.``).

    Args:
        layers: the pack; frac_sno_eff: covered fraction.
        frac_iceold: (slot,) ice fraction at the start of the step (:func:`ice_fraction`).
        imelt: (slot,) 1 where the layer melted in the step.
        forc_wind: wind speed (m s⁻¹); dtime: model step (s).
        Others: parameters.
    Returns:
        (slot,) thickness (m).
    """
    c3, c4, c5 = 2.777e-6, 0.04, 2.0
    aeta, beta = 0.1, 0.023
    rho_min, drift_sph = 50.0, 1.0
    in_use = SLOTS < layers.n
    fs = frac_sno_eff

    def layer(carry, x):
        burden, zpseudo, mobile = carry
        use, dz, ice, liq, t, fio, melt = x
        wx = ice + liq
        depth = jnp.where(use & (fs * dz > 0.0), fs * dz, 1.0)
        void = 1.0 - (ice / denice + liq / denh2o) / depth
        compacts = use & (void > 0.001) & (ice > 0.1)

        bi = ice / depth
        wx_safe = jnp.where(wx > 0.0, wx, 1.0)
        fi = ice / wx_safe
        td = tfrz - t
        dexpf = jnp.exp(-c4 * td)

        # Destructive metamorphism
        ddz1 = -c3 * dexpf
        ddz1 = jnp.where(
            bi > upplim_destruct_metamorph,
            ddz1 * jnp.exp(-46.0e-3 * (bi - upplim_destruct_metamorph)),
            ddz1,
        )
        ddz1 = jnp.where(liq > 0.01 * dz * fs, ddz1 * c5, ddz1)

        # Overburden (Vionnet et al. 2012)
        dz_safe = jnp.where(dz > 0.0, dz, 1.0)
        f1 = 1.0 / (1.0 + 60.0 * liq / (denh2o * dz_safe))
        f2 = 4.0
        bi_safe = jnp.where(compacts, bi, 1.0)
        eta = f1 * f2 * (bi_safe / ceta) * jnp.exp(aeta * td + beta * bi_safe) * eta0_vionnet
        ddz2 = -(burden + wx / 2.0) / eta

        # Melt
        fio_safe = jnp.where(fio > 0.0, fio, 1.0)
        ddz3 = jnp.where(
            melt == 1,
            -1.0 / dtime * jnp.maximum(0.0, jnp.where(fio > 0.0, (fio - fi) / fio_safe, 0.0)),
            0.0,
        )

        # Wind drift
        frho = 1.25 - 0.0042 * (jnp.maximum(rho_min, bi) - rho_min)
        mo = 0.34 * (-0.583 * drift_gs - 0.833 * drift_sph + 0.833) + 0.66 * frho
        si = -2.868 * jnp.exp(-0.085 * forc_wind) + 1.0 + mo
        drifts = compacts & mobile & (si > 0.0)
        si = jnp.minimum(si, 3.25)
        zp_mid = zpseudo + 0.5 * dz * (3.25 - si)
        gamma_drift = si * jnp.exp(-zp_mid / 0.1)
        tau_inverse = gamma_drift / tau_ref
        ddz4 = jnp.where(drifts, -jnp.maximum(0.0, rho_max - bi) * tau_inverse, 0.0)
        zpseudo = jnp.where(drifts, zp_mid + 0.5 * dz * (3.25 - si), zpseudo)
        mobile = mobile & ~(use & ~compacts) & ~(compacts & mobile & ~(si > 0.0))

        pdzdtc = ddz1 + ddz2 + ddz3 + ddz4
        fs_safe = jnp.where(fs > 0.0, fs, 1.0)
        new_dz = jnp.maximum(dz * (1.0 + pdzdtc * dtime), (ice / denice + liq / denh2o) / fs_safe)
        dz = jnp.where(compacts, new_dz, dz)
        burden = jnp.where(use, burden + wx, burden)
        return (burden, zpseudo, mobile), dz

    zero = jnp.zeros((), layers.dz.dtype)
    xs = (in_use, layers.dz, layers.ice, layers.liquid, layers.temperature, frac_iceold, imelt)
    _, dz = jax.lax.scan(layer, (zero, zero, jnp.ones((), bool)), tuple(x[::-1] for x in xs))
    return dz[::-1]


# ---------------------------------------------------------------------------
# Heat: thermal properties, the column with snow, freezing and melting
# ---------------------------------------------------------------------------

#: Smallest heat capacity of a snow layer (J m⁻² K⁻¹), CLM's ``thin_sfclayer``.
THIN_SFCLAYER = 1.0e-6


def _single(x: float) -> float:
    """A constant that CLM writes without a kind: a single-precision number."""
    return float(np.float32(x))


def snow_thermal_properties(layers: SnowLayers, frac_sno_eff) -> tuple[Array, Array]:
    """Thermal conductivity (Sturm et al. 1997, W m⁻¹ K⁻¹) and heat capacity (J m⁻² K⁻¹, at
    least ``THIN_SFCLAYER``) of each snow slot, from the bulk density of its water over the
    covered fraction of its thickness. Slots not in use get finite values.

    Fortran reference: CTSM SoilTemperatureMod.F90::SoilThermProp (snow layers,
    ``snow_thermal_cond_method = 'Sturm1997'``; its constants are single precision).

    Returns:
        ``(thk, cv)``, each ``(slot,)``.
    """
    in_use = SLOTS < layers.n
    depth = frac_sno_eff * layers.dz
    bw = (layers.ice + layers.liquid) / jnp.where(in_use & (depth > 0.0), depth, 1.0)
    rho = bw / 1000.0
    thk = jnp.where(
        bw <= 156.0,
        _single(0.023) + _single(0.234) * rho,
        _single(0.138) - _single(1.01) * rho + (_single(3.233) * (rho * rho)),
    )
    fse = jnp.where(frac_sno_eff > 0.0, frac_sno_eff, 1.0)
    cv = jnp.where(
        frac_sno_eff > 0.0,
        jnp.maximum(THIN_SFCLAYER, (cpliq * layers.liquid + cpice * layers.ice) / fse),
        THIN_SFCLAYER,
    )
    return thk, jnp.where(in_use, cv, THIN_SFCLAYER)


def snow_node_depths(layers: SnowLayers) -> tuple[Array, Array]:
    """Depth of each snow slot's middle and of its top interface (m, negative: above the
    soil surface), from the thicknesses, as CLM builds them from the ground up.

    Fortran reference: CTSM SnowHydrologyMod.F90::CombineSnowLayers (the layer depths).
    Differs from CTSM: the step's heat solve takes them from the thicknesses after the
    step's snowfall; CLM adds new snow to the top layer's thickness but keeps the depths
    until the layers are next combined or divided.
    """

    def up(zi_bottom, dz):
        z = zi_bottom - 0.5 * dz
        return zi_bottom - dz, (z, zi_bottom - dz)

    _, (z, zi_top) = jax.lax.scan(up, jnp.zeros((), layers.dz.dtype), layers.dz)
    return z, zi_top


class SnowColumn(NamedTuple):
    """The snow slots above the soil levels in CLM's order: the 12 slots from the highest
    down (slot ``11 - i`` at row ``i``), then the soil levels."""

    first: Array  # () row of the top layer in use (12 - n)
    thk: Array  # (row,) thermal conductivity, W m-1 K-1
    tk: Array  # (row,) conductivity at the interface below each row; 0 at the bottom
    cv: Array  # (row,) heat capacity, J m-2 K-1
    z: Array  # (row,) depth of the middle, m
    t: Array  # (row,) temperature, K


def snow_column(
    layers: SnowLayers,
    frac_sno_eff,
    t_soil: Array,
    thk_soil: Array,
    cv_soil: Array,
    z_soil,
    zi_soil,
) -> SnowColumn:
    """The column of the heat solve with snow: snow slots above soil levels, with the
    conductivity at each interface between two rows (CLM's harmonic form between their
    middles; the interface below the bottom snow layer is the soil surface).

    Fortran reference: CTSM SoilTemperatureMod.F90::SoilThermProp (``tk`` of the snow and
    soil levels).

    Args:
        layers: the pack; frac_sno_eff: the covered fraction.
        t_soil, thk_soil, cv_soil: ``(n_levels,)`` the soil levels' temperature,
            conductivity and heat capacity (:func:`clm_ml.processes.soil.soil_thermal_properties`).
        z_soil, zi_soil: ``(n_levels,)`` depth of each soil level's middle and bottom (m).
    """
    thk_snow, cv_snow = snow_thermal_properties(layers, frac_sno_eff)
    z_snow, zi_snow_top = snow_node_depths(layers)
    in_use = SLOTS < layers.n
    first = (NLEVSNO - layers.n).astype(jnp.int32)
    # rows from the top: slot 11 .. 0, then the soil levels
    thk = jnp.concatenate([jnp.where(in_use, thk_snow, 1.0)[::-1], thk_soil])
    cv = jnp.concatenate([cv_snow[::-1], cv_soil])
    z = jnp.concatenate([z_snow[::-1], z_soil])
    # bottom interface of each row: of slot s, the top of slot s - 1 (0 for the bottom slot)
    zi_snow_bottom = jnp.concatenate([jnp.zeros(1, z_snow.dtype), zi_snow_top[:-1]])
    zi = jnp.concatenate([zi_snow_bottom[::-1], zi_soil])
    t = jnp.concatenate([jnp.where(in_use, layers.temperature, tfrz)[::-1], t_soil])
    rows = jnp.arange(thk.shape[0])
    thk_j, thk_jp1, z_j, z_jp1, zi_j = thk[:-1], thk[1:], z[:-1], z[1:], zi[:-1]
    used = rows[:-1] >= first
    denom = thk_j * (z_jp1 - zi_j) + thk_jp1 * (zi_j - z_j)
    denom = jnp.where(used & (denom != 0.0), denom, 1.0)
    tk = jnp.where(used, thk_j * thk_jp1 * (z_jp1 - z_j) / denom, 0.0)
    tk = jnp.concatenate([tk, jnp.zeros(1, tk.dtype)])
    return SnowColumn(first, thk, tk, cv, z, t)


class SnowPhaseChange(NamedTuple):
    layers: SnowLayers
    xmf: Array  # () latent heat taken up by melting less that freed by freezing, W m-2
    qflx_snomelt: Array  # () melt, mm s-1
    qflx_snofrz: Array  # () refreezing, mm s-1
    snomelt_accum: Array  # () melt accumulated since the snow fell, m
    imelt: Array  # (slot,) 1 where a layer melted, 2 where it froze, 0 elsewhere
    qflx_snofrz_lyr: Array  # (slot,) refreezing in each layer, mm s-1


def snow_phase_change(
    layers: SnowLayers, fact: Array, frac_sno_eff, dhsdT, snomelt_accum, dtime
) -> SnowPhaseChange:
    """Melting and refreezing in each snow layer after the temperature solution.

    A layer above freezing that holds ice, or below freezing that holds liquid water, is put
    at the freezing point; the heat this frees or lacks (per covered area, ``-(tfrz - T) /
    fact``; for the top layer with the surface feedback ``dhsdT``) melts ice or freezes
    liquid water, at most what there is. Heat left over moves the temperature again; a
    layer that still holds both ice and liquid water stays at the freezing point.

    Fortran reference: CTSM SoilTemperatureMod.F90::Phasechange_beta (the snow layers).

    Args:
        layers: the pack after the temperature solution.
        fact: (slot,) the step over the heat capacity (K m² W⁻¹).
        frac_sno_eff: covered fraction; dhsdT: the derivative of the surface heat flux with
            respect to the top layer's temperature (W m⁻² K⁻¹; 0 where the flux is given).
        snomelt_accum: melt accumulated since the snow fell (m); dtime: model step (s).
    """
    in_use = SLOTS < layers.n
    top = in_use & (SLOTS == layers.n - 1)
    t0, wice0, wliq0 = layers.temperature, layers.ice, layers.liquid
    wmass0 = wice0 + wliq0 + 0.0
    melting = in_use & (wice0 > 0.0) & (t0 > tfrz)
    t = jnp.where(melting, tfrz, t0)
    freezing = in_use & (wliq0 > 0.0) & (t < tfrz)
    flagged = melting | freezing
    tinc = jnp.where(freezing, tfrz - t0, jnp.where(melting, tfrz - t0, 0.0))
    t = jnp.where(flagged, tfrz, t)
    imelt = jnp.where(freezing, 2, jnp.where(melting, 1, 0))

    fact_safe = jnp.where(in_use, fact, 1.0)
    hm = jnp.where(
        top,
        frac_sno_eff * (dhsdT * tinc - tinc / fact_safe),
        -frac_sno_eff * (tinc / fact_safe),
    )
    hm = jnp.where(flagged, hm, 0.0)
    wrong = ((imelt == 1) & (hm < 0.0)) | ((imelt == 2) & (hm > 0.0))
    hm = jnp.where(wrong, 0.0, hm)
    imelt = jnp.where(wrong, 0, imelt)
    changing = (imelt > 0) & (jnp.abs(hm) > 0.0)
    xm = jnp.where(changing, hm * dtime / HFUS, 0.0)
    ice = jnp.where(
        changing & (xm > 0.0),
        jnp.maximum(0.0, wice0 - xm),
        jnp.where(changing & (xm < 0.0), jnp.minimum(wmass0, wice0 - xm), wice0),
    )
    heatr = jnp.where(changing, hm - HFUS * (wice0 - ice) / dtime, 0.0)
    liq = jnp.where(changing, jnp.maximum(0.0, wmass0 - ice - 0.0), wliq0)
    fse_safe = jnp.where(frac_sno_eff > 0.0, frac_sno_eff, 1.0)
    warm_top = t + (fact_safe / fse_safe) * heatr / (1.0 - fact_safe * dhsdT)
    warm = jnp.where(frac_sno_eff > 0.0, t + (fact_safe / fse_safe) * heatr, t)
    moved = changing & (jnp.abs(heatr) > 0.0)
    t = jnp.where(moved, jnp.where(top, warm_top, warm), t)
    t = jnp.where(moved & (liq * ice > 0.0), tfrz, t)

    latent = jnp.where(changing, HFUS * (wice0 - ice) / dtime, 0.0)
    melt = jnp.where(changing & (imelt == 1), jnp.maximum(0.0, wice0 - ice) / dtime, 0.0)
    frz = jnp.where(changing & (imelt == 2), jnp.maximum(0.0, ice - wice0) / dtime, 0.0)

    # Sums over the layers from the top down, as CLM's loop
    def add(carry, x):
        xmf, qm, qf, accum = carry
        use, lat, m, f = x
        return (
            jnp.where(use, xmf + lat, xmf),
            jnp.where(use, qm + m, qm),
            jnp.where(use, qf + f, qf),
            jnp.where(use, accum + m * dtime * 1.0e-3, accum),
        ), None

    zero = jnp.zeros((), t.dtype)
    flips = tuple(x[::-1] for x in (changing, latent, melt, frz))
    (xmf, qm, qf, accum), _ = jax.lax.scan(
        add, (zero, zero, zero, jnp.asarray(snomelt_accum, t.dtype)), flips
    )
    return SnowPhaseChange(
        layers._replace(temperature=t, ice=ice, liquid=liq), xmf, qm, qf, accum, imelt, frz
    )


class SnowVaporFluxes(NamedTuple):
    qflx_liqevap_from_top_layer: Array  # () mm s-1
    qflx_solidevap_from_top_layer: Array  # () mm s-1
    qflx_liqdew_to_top_layer: Array  # () mm s-1
    qflx_soliddew_to_top_layer: Array  # () mm s-1
    qflx_ev_snow: Array  # () vapour flux of the snow after the limit, mm s-1
    unmet: Array  # () vapour flux the snow could not give, mm s-1 (its latent heat
    #               becomes sensible heat in CLM)


def snow_vapor_fluxes(qflx_ev_snow, h2osoi_liq_top, h2osoi_ice_top, t_grnd, frac_sno_eff, dtime):
    """The water vapour flux of the snow (mm s⁻¹, positive to the air) divided between the
    top snow layer's liquid water and ice in their proportion, or as frost (ground below
    freezing) or dew; evaporation is at most the top layer's water in the step (CTSM 5.4:
    then all of that water leaves and the rest of the demand is not met).

    Fortran reference: CTSM SoilFluxesMod.F90::SoilFluxes (a column with snow layers).
    """
    upward = qflx_ev_snow >= 0.0
    water = h2osoi_liq_top + h2osoi_ice_top
    wet = water > 0.0
    liquid = jnp.where(
        wet, jnp.maximum(qflx_ev_snow * (h2osoi_liq_top / jnp.where(wet, water, 1.0)), 0.0), 0.0
    )
    liqevap = jnp.where(upward, liquid, 0.0)
    solidevap = jnp.where(upward, qflx_ev_snow - liquid, 0.0)
    cold = t_grnd < tfrz
    soliddew = jnp.where(~upward & cold, jnp.abs(qflx_ev_snow), 0.0)
    liqdew = jnp.where(~upward & ~cold, jnp.abs(qflx_ev_snow), 0.0)

    fse = jnp.where(frac_sno_eff > 0.0, frac_sno_eff, 1.0)
    limit = water / (fse * dtime)
    limited = qflx_ev_snow > limit
    unmet = jnp.where(limited, qflx_ev_snow - limit, 0.0)
    liqevap = jnp.where(limited, jnp.maximum(h2osoi_liq_top / (fse * dtime), 0.0), liqevap)
    solidevap = jnp.where(limited, jnp.maximum(h2osoi_ice_top / (fse * dtime), 0.0), solidevap)
    ev = jnp.where(limited, limit, qflx_ev_snow)
    return SnowVaporFluxes(liqevap, solidevap, liqdew, soliddew, ev, unmet)


# ---------------------------------------------------------------------------
# Parameters; the ground's roughness and emissivity with snow; burial of the canopy
# ---------------------------------------------------------------------------


class SnowParameters(NamedTuple):
    """CLM's snow parameters (``params.yaml`` ``snow`` section; the same for every PFT)."""

    wimp: Array  # pore space below which water does not percolate
    ssi: Array  # irreducible water saturation of snow
    drift_gs: Array  # wind drift compaction: grain size, m
    eta0_vionnet: Array  # overburden viscosity coefficient, kg s m-2
    ceta: Array  # overburden compaction density scale, kg m-3
    rho_max: Array  # wind drift compaction: largest density, kg m-3
    tau_ref: Array  # wind drift compaction: reference time, s
    wind_snowcompact_fact: Array  # wind speed above which new snow is much denser, m s-1
    upplim_destruct_metamorph: Array  # density above which destructive compaction slows
    snw_rds_min: Array  # smallest (fresh, cold) grain radius, um
    snw_rds_refrz: Array  # grain radius of refrozen water, um
    fresh_snw_rds_max: Array  # largest radius of fresh snow, um
    xdrdt: Array  # factor on the grain growth rate
    c2_liq_brun89: Array  # wet grain growth constant, m3 s-1
    accum_factor: Array  # covered fraction: accumulation constant, mm-1
    n_melt_coef: Array  # covered fraction: melt curve, m
    int_snow_max: Array  # covered fraction: largest integrated snowfall, mm
    h2osno_max: Array  # largest snow water (capping), mm
    snow_dzmin_1: Array  # smallest thickness of the top layer, m
    snow_dzmin_2: Array  # of the second layer, m
    snow_dzmax_l_1: Array  # largest thickness of the top layer as the bottom layer, m
    snow_dzmax_l_2: Array  # of the second layer as the bottom layer, m
    snow_dzmax_u_1: Array  # largest thickness of the top layer with layers below, m
    snow_dzmax_u_2: Array  # of the second layer with layers below, m
    b1_param: Array  # snow roughness (Meier et al. 2022)
    b4_param: Array
    meier_param1: Array
    meier_param2: Array


def snow_roughness(snomelt_accum, b1_param, b4_param, meier_param1, meier_param2) -> Array:
    """Momentum roughness length of snow (m), from the melt accumulated since the snow fell
    (m of water): smooth fresh snow, rougher as it melts (Meier et al. 2022).

    Fortran reference: CTSM FrictionVelocityMod.F90::SetRoughnessLengthsAndForcHeightsNonLake
    (``z0param_method = 'Meier2022'``, ``use_z0m_snowmelt``).
    """

    melted = snomelt_accum >= 1.0e-5
    safe = jnp.where(melted, snomelt_accum, 1.0)
    fresh = jnp.exp(-b1_param * PI_CLM * 0.5 + b4_param) * 1.0e-3
    aged = (
        jnp.exp(b1_param * (jnp.arctan((jnp.log10(safe) + meier_param1) / meier_param2)) + b4_param)
        * 1.0e-3
    )
    return jnp.where(melted, aged, fresh)


def ground_emissivity(frac_sno) -> Array:
    """Emissivity of the ground: soil's 0.96 and snow's 0.97 weighted by the covered
    fraction.

    Fortran reference: CTSM BiogeophysPreFluxCalcsMod.F90::BiogeophysPreFluxCalcs.
    """
    return (1.0 - frac_sno) * 0.96 + frac_sno * 0.97


def buried_plant_area(tlai, tsai, snow_depth, frac_sno, htop, hbot, short):
    """Leaf and stem area above the snow: each reduced, on the snow-covered part, by the
    fraction of the canopy between ``hbot`` and ``htop`` under the snow; for grasses and
    crops (``short``) by the snow depth over 80 % of their height (at least 5 cm, for their
    bending).

    Fortran reference: CTSM SatellitePhenologyMod.F90::SatellitePhenology. Differs from
    CTSM: areas under 0.05 m² m⁻² are kept (CLM sets them to 0 to protect its big-leaf
    canopy; here the minimum plant area of a leafy layer does, and the cutoff's jump would
    stop derivatives with respect to the leaf area).

    Returns:
        ``(elai, esai)``.
    """
    h = jnp.maximum(_single(0.05), htop * 0.8)
    fb_short = 1.0 - (jnp.maximum(jnp.minimum(snow_depth, h), 0.0) / h)
    ol = jnp.minimum(jnp.maximum(snow_depth - hbot, 0.0), htop - hbot)
    fb_tall = 1.0 - ol / jnp.maximum(1.0e-06, htop - hbot)
    fb = jnp.where(short, fb_short, fb_tall)
    elai = jnp.maximum(tlai * (1.0 - frac_sno) + tlai * fb * frac_sno, 0.0)
    esai = jnp.maximum(tsai * (1.0 - frac_sno) + tsai * fb * frac_sno, 0.0)
    return elai, esai
