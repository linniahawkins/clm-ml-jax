"""CLM's excess ice at the start of a run without a CLM restart: the excess ice
concentration of CLM's initial dataset (``EXICE``, 0.125°, Brown et al. 2002) at each
gridcell, and CLM's cold start of the soil levels from it.

CLM maps the dataset to its grid with ESMF's bilinear regridding (``stream_mapalgo_exice``);
here it is bilinear interpolation between the four surrounding cell centres of the regular
latitude-longitude grid (periodic in longitude, the nearest row beyond the first and last
latitudes). Differs from CLM: not ESMF's weights, which on a sphere differ slightly from
plane bilinear weights.

Fortran reference: CTSM ``ExcessIceStreamType.F90`` (``CalcExcessIce``),
``WaterStateType.F90::InitCold``.
"""

from __future__ import annotations

import netCDF4 as nc
import numpy as np

from clm_ml.io.yaml_schema import ConfigError

#: Depth (m) below which CLM's cold start puts excess ice (``excess_ice_coldstart_depth``)
COLDSTART_DEPTH = 0.5


def excess_ice_concentration(path, latitude, longitude) -> np.ndarray:
    """``EXICE`` (volume of excess ice per volume of soil, 0-1) at each point (degrees),
    bilinear between cell centres; missing values count as 0."""
    with nc.Dataset(path) as ds:
        if "EXICE" not in ds.variables:
            raise ConfigError(f"{path}: no EXICE (CLM's excess ice initial dataset)")
        lat = np.asarray(ds["lat"][:], dtype=float)
        lon = np.mod(np.asarray(ds["lon"][:], dtype=float), 360.0)
        field = np.ma.filled(ds["EXICE"][0], 0.0).astype(float)
    field = np.where(np.isfinite(field), field, 0.0)
    order = np.argsort(lon)
    lon, field = lon[order], field[:, order]
    rows = np.argsort(lat)  # the dataset runs from north to south
    lat, field = lat[rows], field[rows]
    y = np.asarray(latitude, dtype=float)
    x = np.mod(np.asarray(longitude, dtype=float), 360.0)

    # rows: clamped to the grid's first and last latitude
    i1 = np.clip(np.searchsorted(lat, y) - 1, 0, lat.size - 2)
    wy = np.clip((y - lat[i1]) / (lat[i1 + 1] - lat[i1]), 0.0, 1.0)
    # columns: periodic
    lon_ext = np.concatenate([lon, [lon[0] + 360.0]])
    x = np.where(x < lon[0], x + 360.0, x)
    j1 = np.clip(np.searchsorted(lon_ext, x) - 1, 0, lon.size - 1)
    wx = (x - lon_ext[j1]) / (lon_ext[j1 + 1] - lon_ext[j1])
    j2 = (j1 + 1) % lon.size
    return (1.0 - wy) * ((1.0 - wx) * field[i1, j1] + wx * field[i1, j2]) + wy * (
        (1.0 - wx) * field[i1 + 1, j1] + wx * field[i1 + 1, j2]
    )


def cold_start_excess_ice(concentration, t_soisno, dz, zi, nbedrock, nlevsoi: int):
    """CLM's cold start of excess ice (kg m⁻²) in the ``nlevsoi`` soil levels of each column:
    ``dz × denice × concentration`` in every level from the one holding 0.5 m down to the
    level above the bedrock level (exclusive, as CLM), where the level is at or below
    freezing; never in the top level.

    ``concentration`` (C,); ``t_soisno`` (C, ≥ nlevsoi) K; ``dz`` (nlevsoi,) or (C, nlevsoi)
    m; ``zi`` (nlevsoi,) bottom interfaces (m); ``nbedrock`` (C,) 1-based index of the
    deepest level above the bedrock.

    Differs from CLM: CLM's cold start first sets every level from the one holding 0.5 m
    down to -5 C where the concentration is positive (``TemperatureType.F90::InitCold``),
    so its frozen-level condition always holds there; here the temperatures are the run's
    initial ones (a CLM history's), and a level thawed at the start gets no excess ice.
    Also used where CLM would use its rule for an initial file without excess ice
    (``WaterStateType.F90::Restart``: the levels below last year's active layer, which a
    CLM history does not give).

    Fortran reference: WaterStateType.F90::InitCold."""
    from clm_ml.processes.constants import denice, tfrz

    zi = np.asarray(zi, dtype=float)[:nlevsoi]
    # the 1-based level whose interfaces hold the depth (find_soil_layer_containing_depth)
    if zi[nlevsoi - 1] >= COLDSTART_DEPTH:
        top = np.concatenate([[0.0], zi[:-1]])
        nexice = int(np.flatnonzero((COLDSTART_DEPTH > top) & (COLDSTART_DEPTH <= zi))[0]) + 1
    else:
        nexice = nlevsoi - 1
    nbed = np.minimum(np.asarray(nbedrock, dtype=int), nlevsoi)
    j = np.arange(1, nlevsoi + 1)[None, :]
    t = np.asarray(t_soisno, dtype=float)[:, :nlevsoi]
    dz = np.broadcast_to(np.asarray(dz, dtype=float)[..., :nlevsoi], t.shape)
    conc = np.asarray(concentration, dtype=float)[:, None]
    put = (nexice < nbed[:, None]) & (j >= 2) & (j >= nexice) & (j < nbed[:, None]) & (t <= tfrz)
    return np.where(put, dz * denice * conc, 0.0)
