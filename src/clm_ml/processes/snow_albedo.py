"""Snow albedo and the sunlight absorbed in each snow layer (SNICAR-AD), and the growth of
snow grains.

Each function computes one column. SNICAR-AD (Dang et al. 2019, as CTSM 5.4 has it): five
bands (one visible, four near-infrared, combined into the model's two with the solar
spectrum's weights), the grains' single-scattering albedo and extinction from a table by
effective radius, their asymmetry from the hexagonal-plate parameterization (He et al.
2017, Fu 2007), the delta-Eddington layers combined by adding-doubling, the diffuse layer
properties from an eight-point Gaussian integration over angle, and CLM's correction of the
near-infrared albedo of a low sun. Clean snow: no black carbon, organic carbon or dust.

The tables are read at a rounded effective radius (SNICAR) and at a rounded temperature,
temperature gradient and density (grain growth), so the exact derivative with respect to
those is zero. ``derivative="interpolated"`` keeps CLM's values and takes the derivative from
the table's slope between its neighbouring rows; ``"exact"`` gives zero.

Not in CLM-ml v2 (CLM-ml v2 takes the ground albedo from CLM).

Fortran reference: CTSM ``SnowSnicarMod.F90`` (``ctsm5.4.004``; ``clm6_0``: 5 bands,
hexagonal plates, mid-latitude winter spectrum) and ``SurfaceAlbedoMod.F90``,
``SurfaceRadiationMod.F90`` (the snow parts).
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from clm_ml.processes.constants import PI_CLM, tfrz
from clm_ml.processes.snow import NLEVSNO, SLOTS, SNW_RDS_MAX

#: Smallest and largest effective radius of the optical tables (µm).
RDS_TABLE_MIN, RDS_TABLE_MAX = 30, 1500
#: Smallest snow water for SNICAR (kg m⁻²).
MIN_SNW = 1.0e-30
#: Band centres (µm) of the five bands; the first is visible.
WVL_CT = np.array([0.5, 0.85, 1.1, 1.35, 3.25])
N_BANDS = 5

# The hexagonal plate's asymmetry (He et al. 2017; Fu 2007): seven bands
_G_WVL = np.array([0.25, 0.70, 1.41, 1.90, 2.50, 3.50, 4.00, 5.00])
_G_WVL_CT = _G_WVL[1:] * 0.5 + _G_WVL[:-1] * 0.5
_G_B0 = np.array([9.76029e-1, 9.67798e-1, 1.00111, 1.00224, 9.64295e-1, 9.97475e-1, 9.97475e-1])
_G_B1 = np.array(
    [5.21042e-1, 4.96181e-1, 1.83711e-1, 1.37082e-1, 5.50598e-2, 8.48743e-2, 8.48743e-2]
)
_G_B2 = np.array([-2.66792e-4, 1.14088e-3, 2.37011e-4, -2.35905e-4, 8.40449e-4, -4.71484e-4,
                  -4.71484e-4])  # fmt: skip
_G_P0 = np.array([5.292852e-1, 5.425909e-1, 5.601598e-1, 6.023407e-1, 6.473899e-1, 4.634944e-1,
                  4.634944e-1])  # fmt: skip
_G_P1 = np.array([1.140557e-1, 1.143152e-1, 1.143814e-1, 1.071238e-1, 1.353873e-1, 1.914431e-1,
                  1.914431e-1])  # fmt: skip
_G_P2 = np.array([3.165543e-3, 2.014810e-3, 1.780838e-3, 6.987734e-4, -1.882932e-2,
                  -2.277872e-2, -2.277872e-2])  # fmt: skip
_FS_HEX = 0.788  # shape factor of hexagonal plates (He et al. 2017)
_AR_HEX = 2.5  # aspect ratio of hexagonal plates

# Gaussian integration over angle for the diffuse layer properties
_GAUSS_MU = np.array([0.9894009, 0.9445750, 0.8656312, 0.7554044, 0.6178762, 0.4580168,
                      0.2816036, 0.0950125])  # fmt: skip
_GAUSS_WT = np.array([0.0271525, 0.0622535, 0.0951585, 0.1246290, 0.1495960, 0.1691565,
                      0.1826034, 0.1894506])  # fmt: skip
_TRMIN = 0.001
_ARGMAX = 10.0
_PUNY = 1.0e-11
_MU_75 = 0.2588  # cosine of 75 degrees
_SZA_A = (0.085730, -0.630883, 1.303723)
_SZA_B = (1.467291, -3.338043, 6.807489)


class SnicarTables(NamedTuple):
    """SNICAR's optical tables (``snicar_optics_5bnd_c013122.nc``, ice ``pic16``, mid-latitude
    winter) and the grain growth table (``snicar_drdt_bst_fit_60_c070416.nc``)."""

    ss_alb_dir: Array  # (band, radius 30..1500 µm) single-scattering albedo, direct
    ext_cff_dir: Array  # (band, radius) mass extinction, m2 kg-1, direct
    ss_alb_dif: Array  # (band, radius) diffuse
    ext_cff_dif: Array  # (band, radius) diffuse
    flx_wgt_dir: Array  # (band,) weight of each band in the direct beam
    flx_wgt_dif: Array  # (band,) weight of each band in diffuse light
    aging_tau: Array  # (T, dTdz, density) hours
    aging_kappa: Array  # (T, dTdz, density)
    aging_drdt0: Array  # (T, dTdz, density) µm h-1


# ---------------------------------------------------------------------------
# Rounding and table lookups (with the derivative rule)
# ---------------------------------------------------------------------------


def fortran_nint(x: Array) -> Array:
    """Fortran's ``nint``: the nearest integer, halves away from zero (as a float)."""
    return jnp.sign(x) * jnp.floor(jnp.abs(x) + 0.5)


def _rounded(x: Array, derivative: str) -> Array:
    """``nint(x)`` forward; with ``"interpolated"`` its derivative is that of ``x``."""
    r = fortran_nint(x)
    if derivative == "interpolated":
        return r + (x - jax.lax.stop_gradient(x))
    if derivative != "exact":
        raise ValueError(f"snow table derivative {derivative!r}: expected interpolated or exact")
    return jax.lax.stop_gradient(r)


def _lookup_radius(table: Array, rds: Array, derivative: str) -> Array:
    """``table[:, nint(rds) - 30]`` for each radius in ``rds`` (any shape): (band, *rds.shape).
    With ``"interpolated"`` the derivative is the slope between the neighbouring rows."""
    n = table.shape[-1]
    x = jnp.clip(rds - RDS_TABLE_MIN, 0.0, n - 1.0)
    i = jnp.clip(fortran_nint(jax.lax.stop_gradient(x)), 0, n - 1).astype(jnp.int32)
    value = table[:, i]
    if derivative == "exact":
        return value
    lo = jnp.clip(jnp.floor(jax.lax.stop_gradient(x)), 0, n - 2).astype(jnp.int32)
    f = x - lo
    slope = (1.0 - f) * table[:, lo] + f * table[:, lo + 1]
    return value + (slope - jax.lax.stop_gradient(slope))


def _lookup_aging(table: Array, coords: tuple, bounds: tuple, derivative: str) -> Array:
    """A grain growth table at the rounded (1-based, clamped) indices of ``coords``, which
    are the continuous 0-based positions; the derivative from trilinear interpolation."""
    idx = []
    for x, n in zip(coords, bounds):
        i = jnp.clip(fortran_nint(jax.lax.stop_gradient(x)) + 1, 1, n) - 1
        idx.append(i.astype(jnp.int32))
    value = table[idx[0], idx[1], idx[2]]
    if derivative == "exact":
        return value
    los, fs = [], []
    for x, n in zip(coords, bounds):
        xc = jnp.clip(x, 0.0, n - 1.0)
        lo = jnp.clip(jnp.floor(jax.lax.stop_gradient(xc)), 0, n - 2).astype(jnp.int32)
        los.append(lo)
        fs.append(xc - lo)
    interp = 0.0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                w = (
                    (fs[0] if a else 1.0 - fs[0])
                    * (fs[1] if b else 1.0 - fs[1])
                    * (fs[2] if c else 1.0 - fs[2])
                )
                interp = interp + w * table[los[0] + a, los[1] + b, los[2] + c]
    return value + (interp - jax.lax.stop_gradient(interp))


# ---------------------------------------------------------------------------
# SNICAR-AD
# ---------------------------------------------------------------------------


def _interp1d(xd: np.ndarray, yd: Array, xi: float) -> Array:
    """CLM's piecewise-linear interpolation (extrapolated beyond the ends) at a fixed
    point ``xi``; ``yd``: (..., n)."""
    nd = xd.shape[0]
    if xi < xd[0]:
        k = 1
    elif xi > xd[-1]:
        k = nd - 1
    else:
        k = next(k for k in range(1, nd) if xd[k - 1] <= xi <= xd[k])
    t = (xi - xd[k - 1]) / (xd[k] - xd[k - 1])
    return (1.0 - t) * yd[..., k - 1] + t * yd[..., k]


def _hexagonal_asymmetry(rds: Array, ss_alb: Array) -> Array:
    """Asymmetry parameter of hexagonal-plate grains (He et al. 2017, eqs. 6-7; Fu 2007,
    eqs. 2.2 and 3.3) for each band and radius, at most 0.99. ``rds``: radius (µm), any
    shape; ``ss_alb``: (band, *rds.shape)."""
    diam = 2.0 * rds
    log_ar = np.log(_AR_HEX)
    cg = jnp.stack(
        [_G_B0[k] * ((_FS_HEX / _FS_HEX) ** _G_B1[k]) * (diam ** _G_B2[k]) for k in range(7)],
        axis=-1,
    )
    gg = _G_P0 + _G_P1 * log_ar + _G_P2 * (log_ar * log_ar)
    out = []
    for b in range(N_BANDS):
        g_cg = _interp1d(_G_WVL_CT, cg, float(WVL_CT[b]))
        g_f07 = float(_interp1d(_G_WVL_CT, gg, float(WVL_CT[b])))
        g_ice = g_f07 + 0.5 * (1.0 - g_f07) / ss_alb[b]
        out.append(jnp.minimum(0.99, g_ice * g_cg))
    return jnp.stack(out)


class SnicarResult(NamedTuple):
    albedo: Array  # (2,) snow albedo (visible, near-infrared)
    flx_abs: Array  # (2, slot + 1) absorbed per unit incident flux: each snow slot (from
    #                 the ground up), then the soil under the snow (index 12)


def snicar(
    coszen,
    direct: bool,
    layers_ice: Array,
    layers_liq: Array,
    n,
    h2osno_total,
    grain_radius: Array,
    albsfc: Array,
    tables: SnicarTables,
    snw_rds_min,
    *,
    derivative: str = "interpolated",
) -> SnicarResult:
    """Albedo of the snowpack and the fraction of the incident light absorbed in each layer
    and by the ground under it, for direct-beam (``direct``, static) or diffuse light.

    Snow without layers is treated as one layer of all the snow water with the smallest
    grain radius. Without snow or sun the albedo is 0 (CLM's), with less than ``MIN_SNW``
    of snow the ground's.

    Fortran reference: CTSM SnowSnicarMod.F90::SNICAR_RT (no aerosols; ``clm6_0``).

    Args:
        coszen: cosine of the solar zenith angle.
        direct: direct beam (True) or diffuse (False); static.
        layers_ice, layers_liq: (slot,) ice and liquid water (kg m⁻²); n: layers in use.
        h2osno_total: the snow water (kg m⁻²), with the snow without layers.
        grain_radius: (slot,) effective grain radius (µm, rounded to the micrometre as CLM).
        albsfc: (2,) albedo of the ground under the snow (CLM passes the diffuse soil albedo).
        tables: :class:`SnicarTables`; snw_rds_min: smallest grain radius (µm).
        derivative: the table derivative rule (``"interpolated"`` or ``"exact"``).
    """
    dtype = layers_ice.dtype
    layered = n > 0
    m = jnp.where(layered, n, 1)  # layers SNICAR sees
    first = NLEVSNO - m  # row of the top layer, rows from the top (row i is slot 11 - i)
    rows = np.arange(NLEVSNO)
    active = rows >= first
    ice = jnp.where(layered, layers_ice, jnp.where(SLOTS == 0, h2osno_total, 0.0))[::-1]
    liq = jnp.where(layered, layers_liq, 0.0)[::-1]
    rds = jnp.where(
        layered,
        _rounded(grain_radius, derivative),
        jnp.where(SLOTS == 0, _rounded(jnp.asarray(snw_rds_min, dtype), derivative), 0.0),
    )[::-1]
    rds = jnp.where(active, rds, 100.0)  # a valid radius in the rows not in use

    mu_not = jnp.maximum(coszen, 0.01)
    exp_min = np.exp(-_ARGMAX)
    ss_tab = tables.ss_alb_dir if direct else tables.ss_alb_dif
    ext_tab = tables.ext_cff_dir if direct else tables.ext_cff_dif
    flx_wgt = tables.flx_wgt_dir if direct else tables.flx_wgt_dif
    ss_alb = _lookup_radius(ss_tab, rds, derivative)  # (band, row)
    ext_cff = _lookup_radius(ext_tab, rds, derivative)
    asm = _hexagonal_asymmetry(rds, ss_alb)

    # Optical depth, single-scattering albedo and asymmetry of each layer (clean snow:
    # the aerosols' sums are zero), delta-scaled
    # rows not in use, and the one row of a column without snow (whose result is not
    # used), get water so that their optics stay finite
    l_snw = jnp.where(active & (ice + liq > 0.0), ice + liq, 1.0)
    tau_snw = l_snw * ext_cff
    tau = 0.0 + tau_snw
    omega = (1.0 / tau) * (0.0 + (ss_alb * tau_snw))
    g = (1.0 / (tau * omega)) * (0.0 + (asm * ss_alb * tau_snw))
    g_star = g / (1.0 + g)
    omega_star = (1.0 - g * g) * omega / (1.0 - omega * (g * g))
    tau_star = (1.0 - omega * (g * g)) * tau

    # Layer reflectivities and transmissivities (delta-Eddington; diffuse by Gaussian
    # integration over angle)
    ts, ws, gs = tau_star, omega_star, g_star
    lm = jnp.sqrt(3.0 * (1.0 - ws) * (1.0 - ws * gs))
    ue = 1.5 * (1.0 - ws * gs) / lm
    extins = jnp.maximum(exp_min, jnp.exp(-lm * ts))
    ne = ((ue + 1.0) * (ue + 1.0) / extins) - ((ue - 1.0) * (ue - 1.0) * extins)
    rdif_a0 = (ue * ue - 1.0) * (1.0 / extins - extins) / ne
    tdif_a0 = 4.0 * ue / ne
    trnlay0 = jnp.maximum(exp_min, jnp.exp(-ts / mu_not))

    def alp_gam(mu):
        alp = 0.75 * ws * mu * ((1.0 + gs * (1.0 - ws)) / (1.0 - lm * lm * mu * mu))
        gam = 0.5 * ws * ((1.0 + 3.0 * gs * (1.0 - ws) * mu * mu) / (1.0 - lm * lm * mu * mu))
        return alp + gam, alp - gam

    apg, amg = alp_gam(mu_not)
    rdir0 = apg * rdif_a0 + amg * (tdif_a0 * trnlay0 - 1.0)
    tdir0 = apg * tdif_a0 + (amg * rdif_a0 - apg + 1.0) * trnlay0
    swt, smr, smt = 0.0, 0.0, 0.0
    for mu, gwt in zip(_GAUSS_MU, _GAUSS_WT):
        swt = swt + mu * gwt
        trn = jnp.maximum(exp_min, jnp.exp(-ts / mu))
        apg_g, amg_g = alp_gam(mu)
        rdr = apg_g * rdif_a0 + amg_g * tdif_a0 * trn - amg_g
        tdr = apg_g * tdif_a0 + amg_g * rdif_a0 * trn - apg_g * trn + trn
        smr = smr + mu * rdr * gwt
        smt = smt + mu * tdr * gwt
    rdif_g = smr / swt
    tdif_g = smt / swt

    # From the top down: transmission to and reflection from above each interface
    def down(carry, x):
        trndir, trntdr, trndif, rdndif = carry
        act, rd, rdf, td, tdf, tl = x
        lit = act & (trntdr > _TRMIN)
        rdir = jnp.where(lit, rd, 0.0)
        rdif = jnp.where(lit, rdf, 0.0)
        tdir = jnp.where(lit, td, 0.0)
        tdif = jnp.where(lit, tdf, 0.0)
        trnlay = jnp.where(lit, tl, 0.0)
        # rows above the top layer pass everything through
        rdir, rdif = jnp.where(act, rdir, 0.0), jnp.where(act, rdif, 0.0)
        tdir, tdif = jnp.where(act, tdir, 1.0), jnp.where(act, tdif, 1.0)
        trnlay = jnp.where(act, trnlay, 1.0)
        trndir_n = trndir * trnlay
        refkm1 = 1.0 / (1.0 - rdndif * rdif)
        tdrrdir = trndir * rdir
        tdndif = trntdr - trndir
        trntdr_n = trndir * tdir + (tdndif + tdrrdir * rdndif) * refkm1 * tdif
        rdndif_n = rdif + (tdif * rdndif * refkm1 * tdif)
        trndif_n = trndif * refkm1 * tdif
        out = (trndir_n, trntdr_n, trndif_n, rdndif_n)
        return out, (rdir, rdif, tdir, tdif, trnlay, trndir, trntdr, trndif, rdndif)

    ones = jnp.ones(N_BANDS, dtype)
    start = (ones, ones, ones, jnp.zeros(N_BANDS, dtype))
    xs = (
        jnp.broadcast_to(active[:, None], (NLEVSNO, N_BANDS)),
        rdir0.T, rdif_g.T, tdir0.T, tdif_g.T, trnlay0.T,
    )  # fmt: skip
    bottom, per_row = jax.lax.scan(down, start, xs)
    rdir, rdif, tdir, tdif, trnlay, trndir, trntdr, trndif, rdndif = per_row  # (row, band)
    trndir = jnp.concatenate([trndir, bottom[0][None]])
    trntdr = jnp.concatenate([trntdr, bottom[1][None]])
    trndif = jnp.concatenate([trndif, bottom[2][None]])
    rdndif = jnp.concatenate([rdndif, bottom[3][None]])

    # From the bottom up: reflection from below each interface
    ground = jnp.concatenate([albsfc[0:1], jnp.full(N_BANDS - 1, albsfc[1])])

    def up(carry, x):
        rupdir_b, rupdif_b = carry
        rd, rdf, td, tdf, tl = x
        refkp1 = 1.0 / (1.0 - rdf * rupdif_b)
        rupdir = rd + (tl * rupdir_b + (td - tl) * rupdif_b) * refkp1 * tdf
        rupdif = rdf + tdf * rupdif_b * refkp1 * tdf
        return (rupdir, rupdif), (rupdir, rupdif)

    _, (rupdir, rupdif) = jax.lax.scan(
        up, (ground, ground), (rdir, rdif, tdir, tdif, trnlay), reverse=True
    )
    rupdir = jnp.concatenate([rupdir, ground[None]])
    rupdif = jnp.concatenate([rupdif, ground[None]])

    # Net downward flux at each interface; the absorbed flux of each layer
    refk = 1.0 / (1.0 - rdndif * rupdif)
    if direct:
        df = (
            trndir
            + (trntdr - trndir) * (1.0 - rupdif) * refk
            - trndir * rupdir * (1.0 - rdndif) * refk
        )
        albedo_band = jnp.sum(jnp.where(rows[:, None] == first, rupdir[:-1], 0.0), axis=0)
    else:
        df = trndif * (1.0 - rupdif) * refk
        albedo_band = jnp.sum(jnp.where(rows[:, None] == first, rupdif[:-1], 0.0), axis=0)
    df = jnp.where(df < _PUNY, 0.0, df)
    absorbed = jnp.concatenate([df[:-1] - df[1:], df[-1:]])  # (row 0..11, soil; band)
    use = jnp.concatenate([active, np.array([True])])
    absorbed = jnp.where(use[:, None], jnp.maximum(0.0, absorbed), 0.0)

    # The two bands: visible, and the weighted near-infrared
    nir_wgt = jnp.sum(flx_wgt[1:])

    def nir(x):
        total = 0.0
        for b in range(1, N_BANDS):
            total = total + flx_wgt[b] * x[..., b]
        return total / nir_wgt

    alb_vis, alb_nir = albedo_band[0], nir(albedo_band)
    abs_vis, abs_nir = absorbed[:, 0], nir(absorbed)

    if direct:
        # CLM's correction of the near-infrared albedo of a low sun
        low = mu_not < _MU_75
        c1 = _SZA_A[0] + _SZA_A[1] * mu_not + _SZA_A[2] * (mu_not * mu_not)
        c0 = _SZA_B[0] + _SZA_B[1] * mu_not + _SZA_B[2] * (mu_not * mu_not)
        rds_top = jnp.sum(jnp.where(rows == first, rds, 0.0))
        factor = c1 * (jnp.log10(rds_top * 1.0) - 6.0) + c0
        adjust = alb_nir * (factor - 1.0) * nir_wgt
        alb_nir = jnp.where(low, alb_nir * factor, alb_nir)
        abs_nir = jnp.where(low & (np.arange(NLEVSNO + 1) == first), abs_nir - adjust, abs_nir)

    lit = (coszen > 0.0) & (h2osno_total > MIN_SNW)
    thin = (coszen > 0.0) & (h2osno_total < MIN_SNW) & (h2osno_total > 0.0)
    albedo = jnp.where(
        lit, jnp.stack([alb_vis, alb_nir]), jnp.where(thin, albsfc, jnp.zeros(2, dtype))
    )
    flx = jnp.where(lit, jnp.stack([abs_vis, abs_nir]), 0.0)  # (2, row + soil)
    # back to slots from the ground: row i is slot 11 - i; the soil stays last
    flx = jnp.concatenate([flx[:, :NLEVSNO][:, ::-1], flx[:, NLEVSNO:]], axis=1)
    return SnicarResult(albedo, flx)


class GroundAlbedo(NamedTuple):
    albgrd: Array  # (2,) direct-beam albedo of the ground with snow
    albgri: Array  # (2,) diffuse albedo
    albsnd: Array  # (2,) the snow's direct-beam albedo
    albsni: Array  # (2,) the snow's diffuse albedo
    flx_absd: Array  # (2, slot + 1) absorbed share of direct light (per band) in each
    #                  slot and the soil, weighted for the covered fraction
    flx_absi: Array  # (2, slot + 1) the same for diffuse light


def ground_albedo(
    coszen,
    layers_ice: Array,
    layers_liq: Array,
    n,
    h2osno_total,
    grain_radius: Array,
    frac_sno,
    albsod: Array,
    albsoi: Array,
    tables: SnicarTables,
    snw_rds_min,
    *,
    derivative: str = "interpolated",
) -> GroundAlbedo:
    """The albedo of the ground, soil and snow weighted by the covered fraction, and the
    shares of the absorbed light in each snow layer and the soil, weighted as CLM weights
    them without subgrid fluxes (the bare part's absorption scaled into the snow's
    profile, for energy conservation).

    Fortran reference: CTSM SurfaceAlbedoMod.F90::SurfaceAlbedo (the ground; SNICAR called
    with the diffuse soil albedo below the snow).
    """
    kw = dict(derivative=derivative)
    args = (layers_ice, layers_liq, n, h2osno_total, grain_radius, albsoi, tables, snw_rds_min)
    d = snicar(coszen, True, *args, **kw)
    i = snicar(coszen, False, *args, **kw)
    lit = coszen > 0.0
    albgrd = jnp.where(lit, albsod * (1.0 - frac_sno) + d.albedo * frac_sno, 0.0)
    albgri = jnp.where(lit, albsoi * (1.0 - frac_sno) + i.albedo * frac_sno, 0.0)

    def weight(flx, alb_soil, alb_snow):
        safe = jnp.where(alb_snow < 1.0, 1.0 - alb_snow, 1.0)
        return flx * frac_sno + (
            (1.0 - frac_sno) * (1.0 - alb_soil)[:, None] * (flx / safe[:, None])
        )

    flx_absd = jnp.where(lit, weight(d.flx_abs, albsod, d.albedo), 0.0)
    flx_absi = jnp.where(lit, weight(i.flx_abs, albsoi, i.albedo), 0.0)
    return GroundAlbedo(albgrd, albgri, d.albedo, i.albedo, flx_absd, flx_absi)


def absorbed_by_layer(
    n, flx_absd: Array, flx_absi: Array, trd: Array, tri: Array, sabg, snow_depth
) -> Array:
    """The sunlight absorbed in each snow slot and the soil under the snow (W m⁻²; (slot +
    1,), the soil last): the shares of the direct and diffuse light reaching the ground
    (``trd``, ``tri``, per band) from :func:`ground_albedo`. Without layers all of the
    ground's absorbed sunlight ``sabg`` goes to the soil; under snow thinner than 10 cm, all
    of it to the top layer (one layer) or three quarters and a quarter to the top two
    (CLM's rule without subgrid fluxes, against an unrealistic warming of the soil).

    Fortran reference: CTSM SurfaceRadiationMod.F90::SurfaceRadiation (``sabg_lyr``).
    """
    levels = jnp.arange(NLEVSNO + 1)  # slots, then the soil
    soil = levels == NLEVSNO
    profile = (
        flx_absd[0] * trd[0] + flx_absd[1] * trd[1] + flx_absi[0] * tri[0] + flx_absi[1] * tri[1]
    )
    top = n - 1
    in_use = (levels < n) | soil
    profile = jnp.where(in_use, profile, 0.0)

    # CLM's rule when the profile does not add up to the absorbed sunlight (the
    # redistribution for a layering changed since the albedo was found)
    total = jnp.sum(jnp.where(in_use, profile, 0.0))
    one_layer = jnp.where(levels == 0, sabg * 0.6, jnp.where(soil, sabg * 0.4, 0.0))
    two = jnp.where(levels == top, sabg * 0.75, jnp.where(levels == top - 1, sabg * 0.25, 0.0))
    mismatch = jnp.abs(total - sabg) > 0.00001
    profile = jnp.where(mismatch, jnp.where(n == 1, one_layer, two), profile)

    thin = snow_depth < 0.10
    shallow = jnp.where(
        n == 1,
        jnp.where(levels == 0, sabg, 0.0),
        jnp.where(levels == top, sabg * 0.75, jnp.where(levels == top - 1, sabg * 0.25, 0.0)),
    )
    profile = jnp.where(thin, shallow, profile)
    return jnp.where(n > 0, profile, jnp.where(soil, sabg, 0.0))


def surface_sunlight(n, flx_absd, flx_absi, trd, tri, sabg, snow_depth) -> Array:
    """The part of the ground's absorbed sunlight ``sabg`` (W m⁻²) that enters the surface
    energy balance: with snow layers the top layer's (:func:`absorbed_by_layer`), the rest
    being absorbed below it; without layers all of it.

    Fortran reference: CTSM SoilTemperatureMod.F90::ComputeGroundHeatFluxAndDeriv
    (``sabg_lyr(p, snl+1)`` in ``eflx_gnet_top``).
    """
    profile = absorbed_by_layer(n, flx_absd, flx_absi, trd, tri, sabg, snow_depth)
    return jnp.where(n > 0, jnp.take(profile, jnp.maximum(n - 1, 0)), sabg)


# ---------------------------------------------------------------------------
# Grain growth
# ---------------------------------------------------------------------------


def fresh_snow_radius(forc_t, snw_rds_min, fresh_snw_rds_max) -> Array:
    """Effective radius of fresh snow (µm): the smallest below -30 °C, the largest fresh
    radius at and above freezing, linear between.

    Fortran reference: CTSM SnowSnicarMod.F90::FreshSnowRadius.
    """
    tmin, tmax = tfrz - 30.0, tfrz - 0.0
    ramp = (tmax - forc_t) / (tmax - tmin) * snw_rds_min + (forc_t - tmin) / (
        tmax - tmin
    ) * fresh_snw_rds_max
    value = jnp.where(forc_t < tmin, snw_rds_min, jnp.where(forc_t > tmax, fresh_snw_rds_max, ramp))
    return jnp.where(fresh_snw_rds_max <= snw_rds_min, snw_rds_min, value)


def snow_grain_growth(
    layers,
    t_soil_top,
    dz_soil_top,
    frac_sno_eff,
    qflx_snow_grnd,
    qflx_snofrz_lyr: Array,
    forc_t,
    h2osno_no_layers,
    dtime,
    tables: SnicarTables,
    *,
    snw_rds_min,
    snw_rds_refrz,
    fresh_snw_rds_max,
    xdrdt,
    c2_liq_brun89,
    derivative: str = "interpolated",
) -> Array:
    """The effective grain radius of each snow layer after a step (µm).

    Dry growth from the table of Flanner and Zender (2006) at the layer's temperature,
    temperature gradient (across its interfaces, the interface temperatures weighted by
    thickness) and density; wet growth from its liquid fraction (Brun 1989); the sum
    scaled by ``xdrdt``. The layer's new snow (top layer) takes the fresh-snow radius and
    its refrozen water the refrozen radius, in their mass proportions. Snow without layers
    keeps the smallest radius.

    Fortran reference: CTSM SnowSnicarMod.F90::SnowAge_grain.

    Args:
        layers: the pack (:class:`clm_ml.processes.snow.SnowLayers`).
        t_soil_top, dz_soil_top: temperature (K) and thickness (m) of the top soil level.
        frac_sno_eff: covered fraction; qflx_snow_grnd: snowfall reaching the ground
            (mm s⁻¹); qflx_snofrz_lyr: (slot,) refreezing in each layer (mm s⁻¹).
        forc_t: air temperature (K); h2osno_no_layers: snow without layers (kg m⁻²).
        dtime: model step (s); tables: :class:`SnicarTables`.
    """
    in_use = SLOTS < layers.n
    top = in_use & (SLOTS == layers.n - 1)
    dz, t = layers.dz, layers.temperature
    # the level below each slot (the soil under slot 0) and above it
    dz_below = jnp.concatenate([jnp.asarray(dz_soil_top)[None], dz[:-1]])
    t_below = jnp.concatenate([jnp.asarray(t_soil_top)[None], t[:-1]])
    dz_above = jnp.concatenate([dz[1:], dz[-1:]])
    t_above = jnp.concatenate([t[1:], t[-1:]])
    safe = lambda x: jnp.where(in_use, x, 1.0)  # noqa: E731
    t_snobtm = (t_below * dz + t * dz_below) / safe(dz + dz_below)
    t_snotop = jnp.where(top, t, (t_above * dz + t * dz_above) / safe(dz + dz_above))
    cdz = safe(frac_sno_eff * dz)
    dtdz = jnp.abs((t_snotop - t_snobtm) / cdz)
    water = layers.liquid + layers.ice
    rhos = jnp.maximum(50.0, water / cdz)

    coords = ((t - 223.0) / 5.0, dtdz / 10.0, (rhos - 50.0) / 50.0)
    bounds = tables.aging_tau.shape
    tau = _lookup_aging(tables.aging_tau, coords, bounds, derivative)
    kappa = _lookup_aging(tables.aging_kappa, coords, bounds, derivative)
    drdt0 = _lookup_aging(tables.aging_drdt0, coords, bounds, derivative)

    rds = jnp.maximum(layers.grain_radius, snw_rds_min)
    dr_fresh = rds - snw_rds_min
    tau_s = jnp.where(in_use, tau, 1.0)
    kappa_s = jnp.where(in_use, kappa, 1.0)
    dr = (drdt0 * (tau_s / (dr_fresh + tau_s)) ** (1.0 / kappa_s)) * (dtime / 3600.0)
    water_s = safe(water)
    frc_liq = jnp.minimum(0.1, layers.liquid / water_s)
    dr_wet = 1e18 * (dtime * (c2_liq_brun89 * (frc_liq**3)) / (4.0 * PI_CLM * (rds * rds)))
    dr = dr + dr_wet
    dr = dr * xdrdt

    newsnow = jnp.maximum(0.0, qflx_snow_grnd * dtime)
    refrz = jnp.maximum(0.0, qflx_snofrz_lyr * dtime)
    frc_refrz = refrz / water_s
    frc_new = jnp.where(top, newsnow / water_s, 0.0)
    over = (frc_refrz + frc_new) > 1.0
    total = jnp.where(over, frc_refrz + frc_new, 1.0)
    frc_refrz_o = frc_refrz / total
    frc_new = jnp.where(over, 1.0 - frc_refrz_o, frc_new)
    frc_refrz = jnp.where(over, frc_refrz_o, frc_refrz)
    frc_old = jnp.where(over, 0.0, 1.0 - frc_refrz - frc_new)
    fresh = fresh_snow_radius(forc_t, snw_rds_min, fresh_snw_rds_max)
    new_rds = (rds + dr) * frc_old + fresh * frc_new + snw_rds_refrz * frc_refrz
    new_rds = jnp.minimum(jnp.maximum(new_rds, snw_rds_min), SNW_RDS_MAX)
    radius = jnp.where(in_use, new_rds, layers.grain_radius)
    store = (layers.n == 0) & (h2osno_no_layers > 0.0) & (SLOTS == 0)
    return jnp.where(store, snw_rds_min, radius)
