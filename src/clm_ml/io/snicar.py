"""SNICAR's tables (``clm_ml.processes.snow_albedo.SnicarTables``).

The tables ship with the package (``clm_ml/data/snicar.nc``): the parts of CESM's
``snicar_optics_5bnd_c013122.nc`` that clean snow of ``clm6_0`` reads (ice grains
``pic16``, mid-latitude winter spectrum, 5 bands) and the grain growth table
``snicar_drdt_bst_fit_60_c070416.nc``, values unchanged.

Fortran reference: CTSM SnowSnicarMod.F90::SnowOptics_init, SnowAge_init.
"""

from __future__ import annotations

import functools
from importlib import resources
from pathlib import Path

import numpy as np

from clm_ml.io import netcdf
from clm_ml.processes.snow_albedo import SnicarTables


def snicar_table_file() -> Path:
    """The package's SNICAR table file."""
    return Path(str(resources.files("clm_ml") / "data" / "snicar.nc"))


def read_snicar_tables(path=None) -> SnicarTables:
    """The tables in ``path`` (default: :func:`snicar_table_file`) as float64 numpy arrays:
    the optical properties by band and radius (30 to 1500 µm), the bands' weights, and the
    grain growth parameters by temperature, temperature gradient and density."""
    path = snicar_table_file() if path is None else Path(path)
    with netcdf.dataset(path, "r") as ds:

        def read(name):
            if name not in ds.variables:
                raise ValueError(f"{path}: variable {name} missing")
            return np.asarray(ds.variables[name][:], dtype=np.float64)

        tables = SnicarTables(
            ss_alb_dir=read("ss_alb_ice_pic16_dir_mlw"),
            ext_cff_dir=read("ext_cff_mss_ice_pic16_dir_mlw"),
            ss_alb_dif=read("ss_alb_ice_pic16_dif_mlw"),
            ext_cff_dif=read("ext_cff_mss_ice_pic16_dif_mlw"),
            flx_wgt_dir=read("flx_wgt_dir5_mlw"),
            flx_wgt_dif=read("flx_wgt_dif5_mlw"),
            aging_tau=read("tau"),
            aging_kappa=read("kappa"),
            aging_drdt0=read("drdsdt0"),
        )
    if tables.ss_alb_dir.shape != (5, 1471) or tables.aging_tau.shape != (11, 31, 8):
        raise ValueError(f"{path}: the tables' shapes are not CLM's (5 x 1471; 11 x 31 x 8)")
    return tables


@functools.lru_cache(maxsize=None)
def default_snicar_tables() -> SnicarTables:
    """The package's tables, read once per process (immutable)."""
    return read_snicar_tables()
