"""CLM restart files as the initial state of a run: the soil column of each gridcell.

A CLM restart holds the state of every column. CLM has one soil column for all the
natural vegetation of a gridcell (land unit type 1, ``istsoil``); CLM-ML has one per patch,
and every patch of a gridcell starts from that column. Crop, lake, urban and glacier
columns are not read.

Gridcells are matched by latitude and longitude (``grid1d_lat``, ``grid1d_lon``): exactly on
the restart's own grid (grid runs on the surface-data grid of the CLM run), or the nearest
gridcell within ``max_distance`` degrees (towers).

Levels: CLM's arrays over snow and soil (``levtot``) start with its ``nlevsno`` snow levels;
the soil levels follow, the first ``nlevsoi`` of them hydrologically active. The snowpack
is not read (no snow layers in this model).

Fortran reference: CTSM ``restFileMod.F90`` (the fields of ``TemperatureType``,
``WaterStateType``, ``SoilHydrologyType`` restarts), ``subgridRestMod.F90`` (``cols1d_*``).
"""

from __future__ import annotations

from typing import NamedTuple

import netCDF4 as nc
import numpy as np

from clm_ml.io.yaml_schema import ConfigError
from clm_ml.setup.soil import NLEVGRND, NLEVSOI

#: CLM's land unit type of natural vegetation (``istsoil``)
ISTSOIL = 1
#: Points matched at a time (the distances of a block to every restart gridcell are held)
BLOCK = 256


class ClmRestartColumns(NamedTuple):
    """The natural vegetated column of each requested gridcell, as CLM's restart holds it."""

    t_soisno: np.ndarray  # (G, nlevgrnd) soil temperature (K)
    h2osoi_liq: np.ndarray  # (G, nlevsoi) liquid water (kg m-2)
    h2osoi_ice: np.ndarray  # (G, nlevsoi) ice (kg m-2)
    excess_ice: np.ndarray  # (G, nlevsoi) excess ice (kg m-2; 0 if the file has none)
    zwt: np.ndarray  # (G,) water table depth (m)
    zwt_perched: np.ndarray  # (G,) perched water table depth (m)
    frost_table: np.ndarray  # (G,) frost table depth (m)
    h2osfc: np.ndarray  # (G,) ponded water (mm)
    has_excess_ice: bool  # whether the file holds EXCESS_ICE
    date: int  # the restart's date, yyyymmdd
    distance: np.ndarray  # (G,) degrees between each gridcell and its restart gridcell


def _great_circle_degrees(lat1, lon1, lat2, lon2):
    """Angular distance (degrees) between points (degrees); the haversine form, exact 0 for
    equal points."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    h = (
        np.sin(0.5 * (p2 - p1)) ** 2
        + np.cos(p1) * np.cos(p2) * np.sin(0.5 * np.radians(lon2 - lon1)) ** 2
    )
    return np.degrees(2.0 * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0))))


def read_clm_restart(
    path, latitude, longitude, *, exact: bool, max_distance: float = 1.5
) -> ClmRestartColumns:
    """The natural vegetated column of the restart gridcell of each (``latitude``,
    ``longitude``) (degrees north and east): the same coordinates (``exact``, grid runs) or
    the nearest gridcell no more than ``max_distance`` degrees away (towers)."""
    latitude = np.asarray(latitude, dtype=float)
    longitude = np.mod(np.asarray(longitude, dtype=float), 360.0)
    with nc.Dataset(path) as ds:
        v = ds.variables
        for name in ("cols1d_ityplun", "cols1d_gridcell_index", "grid1d_lat", "grid1d_lon",
                     "T_SOISNO", "H2OSOI_LIQ", "H2OSOI_ICE", "ZWT", "H2OSFC"):  # fmt: skip
            if name not in v:
                raise ConfigError(f"{path}: not a CLM restart file (no {name})")
        nlevsno = ds.dimensions["levsno"].size
        glat = np.asarray(v["grid1d_lat"][:], dtype=float)
        glon = np.mod(np.asarray(v["grid1d_lon"][:], dtype=float), 360.0)
        natural = np.asarray(v["cols1d_ityplun"][:]) == ISTSOIL
        col_of_grid = np.full(glat.size, -1)
        gidx = np.asarray(v["cols1d_gridcell_index"][:]) - 1  # 1-based in the file
        col_of_grid[gidx[natural]] = np.flatnonzero(natural)

        # the restart gridcell of each requested point: the nearest one with a natural
        # column, searched in blocks of points (memory: block x restart gridcells)
        candidates = np.flatnonzero(col_of_grid >= 0)
        clat, clon = glat[candidates], glon[candidates]
        g = np.empty(latitude.size, dtype=int)
        d = np.empty(latitude.size)
        for start in range(0, latitude.size, BLOCK):
            rows = slice(start, start + BLOCK)
            dist = _great_circle_degrees(
                latitude[rows, None], longitude[rows, None], clat[None, :], clon[None, :]
            )
            nearest = np.argmin(dist, axis=1)
            g[rows] = candidates[nearest]
            d[rows] = dist[np.arange(nearest.size), nearest]
        tol = 1.0e-6 if exact else max_distance
        far = d > tol
        if far.any():
            i = int(np.flatnonzero(far)[0])
            raise ConfigError(
                f"{path}: {int(far.sum())} gridcells have no natural vegetated column in the "
                f"restart {'at their coordinates' if exact else f'within {max_distance}°'}, "
                f"e.g. {latitude[i]:.3f}N {longitude[i]:.3f}E (nearest {d[i]:.3f}° away)"
            )
        cols = col_of_grid[g]
        order = np.argsort(cols)  # netCDF reads indices in increasing order
        back = np.empty_like(order)
        back[order] = np.arange(order.size)

        def column(name, levels=None, default=None):
            if name not in v:
                if default is None:
                    raise ConfigError(f"{path}: no {name}")
                shape = (cols.size,) if levels is None else (cols.size, levels.stop - levels.start)
                return np.full(shape, default)
            a = np.ma.filled(v[name][cols[order]], np.nan).astype(float)[back]
            return a if levels is None else a[:, levels]

        soil = slice(nlevsno, nlevsno + NLEVGRND)
        water = slice(nlevsno, nlevsno + NLEVSOI)
        date = int(v["timemgr_rst_curr_ymd"][:]) if "timemgr_rst_curr_ymd" in v else 0
        return ClmRestartColumns(
            t_soisno=column("T_SOISNO", soil),
            h2osoi_liq=column("H2OSOI_LIQ", water),
            h2osoi_ice=column("H2OSOI_ICE", water),
            excess_ice=column("EXCESS_ICE", water, 0.0),
            zwt=column("ZWT"),
            zwt_perched=column("ZWT_PERCH", None, np.nan),
            frost_table=column("FROST_TABLE", None, np.nan),
            h2osfc=column("H2OSFC"),
            has_excess_ice="EXCESS_ICE" in v,
            date=date,
            distance=d,
        )
