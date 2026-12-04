"""The reader of CLM restart files (``clm_ml.io.clm_restart``): the natural vegetated column
of each gridcell, matched by coordinates, its soil levels after CLM's snow levels."""

from __future__ import annotations

import netCDF4 as nc
import numpy as np
import pytest

from clm_ml.io.clm_restart import read_clm_restart
from clm_ml.io.yaml_schema import ConfigError

NLEVSNO, NLEVTOT = 12, 37


def _restart(path, perched=True):
    """Three gridcells; columns: gridcell 1 crop + natural, gridcell 2 natural + lake,
    gridcell 3 lake only. Each column's value at level j is 1000 * column + j."""
    with nc.Dataset(path, "w") as ds:
        ds.createDimension("gridcell", 3)
        ds.createDimension("column", 5)
        ds.createDimension("levsno", NLEVSNO)
        ds.createDimension("levtot", NLEVTOT)
        ds.createVariable("grid1d_lat", "f8", ("gridcell",))[:] = [10.0, 20.0, 30.0]
        ds.createVariable("grid1d_lon", "f8", ("gridcell",))[:] = [350.0, 5.0, 100.0]
        ds.createVariable("cols1d_gridcell_index", "i4", ("column",))[:] = [1, 1, 2, 2, 3]
        ds.createVariable("cols1d_ityplun", "i4", ("column",))[:] = [2, 1, 1, 5, 5]
        ds.createVariable("timemgr_rst_curr_ymd", "i4", ())[:] = 20000101
        levels = 1000.0 * np.arange(5)[:, None] + np.arange(NLEVTOT)[None, :]
        for name in ("T_SOISNO", "H2OSOI_LIQ", "H2OSOI_ICE"):
            ds.createVariable(name, "f8", ("column", "levtot"))[:] = levels + (name == "T_SOISNO")
        for name in ("ZWT", "H2OSFC") + (("ZWT_PERCH", "FROST_TABLE") if perched else ()):
            ds.createVariable(name, "f8", ("column",))[:] = np.arange(5) + 0.5


def test_natural_column_of_each_gridcell(tmp_path):
    _restart(tmp_path / "r.nc")
    # gridcell 2 then 1, longitudes given west of Greenwich: order and wrapping kept
    r = read_clm_restart(tmp_path / "r.nc", [20.0, 10.0], [5.0, -10.0], exact=True)
    assert r.date == 20000101
    np.testing.assert_array_equal(r.zwt, [2.5, 1.5])  # columns 2 and 1 (0-based)
    np.testing.assert_array_equal(r.h2osoi_liq[0], 2000.0 + NLEVSNO + np.arange(20))
    np.testing.assert_array_equal(r.t_soisno[1], 1001.0 + NLEVSNO + np.arange(25))
    np.testing.assert_array_equal(r.excess_ice, 0.0)  # not in the file
    np.testing.assert_array_equal(r.distance, 0.0)


def test_many_points_are_matched_in_blocks(tmp_path):
    """More points than one block: each gets the same column as alone."""
    from clm_ml.io.clm_restart import BLOCK

    _restart(tmp_path / "r.nc")
    n = 2 * BLOCK + 7
    lat = np.where(np.arange(n) % 2 == 0, 10.0, 20.0)
    lon = np.where(np.arange(n) % 2 == 0, -10.0, 5.0)
    r = read_clm_restart(tmp_path / "r.nc", lat, lon, exact=True)
    np.testing.assert_array_equal(r.zwt, np.where(np.arange(n) % 2 == 0, 1.5, 2.5))


def test_nearest_gridcell_for_towers_and_errors(tmp_path):
    _restart(tmp_path / "r.nc", perched=False)
    r = read_clm_restart(tmp_path / "r.nc", [10.4], [-10.3], exact=False)
    assert r.zwt[0] == 1.5 and 0.0 < r.distance[0] < 1.0
    assert np.isnan(r.frost_table[0]) and np.isnan(r.zwt_perched[0])
    with pytest.raises(ConfigError, match="no natural vegetated column"):
        read_clm_restart(tmp_path / "r.nc", [10.4], [-10.3], exact=True)
    with pytest.raises(ConfigError, match="no natural vegetated column"):  # lake only
        read_clm_restart(tmp_path / "r.nc", [30.0], [100.0], exact=True)
