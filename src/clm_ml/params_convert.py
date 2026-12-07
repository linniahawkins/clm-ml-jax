"""
Write a complete ``params.yaml`` (every parameter of every PFT 1-16) from a CLM parameter
file, or a copy of a params file to edit::

    clm-ml params ctsm60_params.c260410.nc -o params_clm6.yaml        # CLM file
    clm-ml params ctsm60_params.c260410.nc --base chats -o out.yaml   # other CLM-ml values
    clm-ml params chats -o mine.yaml                                  # a copy to edit

From a CLM parameter file (netCDF with ``pftname``), the parameters CLM defines
(:data:`CLM_PARAMETER_FILE_FIELDS`) take the file's values; the CLM-ml-specific ones
(stomatal optimization, plant hydraulics, ``vcmax25``, ...), which a CLM file does not have,
take the ``--base`` params file's (default ``clm5_defaults``). The soil hydrology parameters
(the ``hydrology`` section) are read from the CLM file where it has them; ``baseflow_scalar``
is a CLM namelist value and comes from the base. The header of the written file records the
sources. The model reads only the YAML.

Fortran reference: CTSM pftconMod.F90 (InitRead).
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np

from clm_ml.io import netcdf
from clm_ml.io.yaml_schema import ConfigError
from clm_ml.params import (
    BARE_GROUND_SPECS,
    HYDROLOGY_SPECS,
    MPA_PER_MM,
    PARAM_SPECS,
    PFT_NAMES,
    SNOW_SPECS,
    Params,
)

#: params.yaml name -> (CLM parameter-file variable(s), scale). Spectral parameters take a
#: (vis, nir) pair of variables. ``rootprof_beta`` has two variants; CLM's root profile for
#: water (``rooting_profile_varindex_water`` = 1), which CLM-ml's root profile is, is the
#: first. ``psi50`` and ``ck`` have a row per segment of the plant (sunlit leaves, shaded
#: leaves, xylem, root): the root's is taken.
CLM_PARAMETER_FILE_FIELDS: Mapping[str, tuple] = {
    "c3_photosynthesis": (("c3psn",), 1.0),
    "root_profile_beta": (("rootprof_beta",), 1.0),
    "root_to_leaf_ratio": (("froot_leaf",), 1.0),
    "root_conductance_max": (("krmax",), 1.0),
    "root_psi50": (("psi50",), MPA_PER_MM),  # mm of water -> MPa
    "root_ck": (("ck",), 1.0),
    "leaf_dimension": (("dleaf",), 1.0),
    "leaf_angle_index": (("xl",), 1.0),
    "sla_top": (("slatop",), 1.0),
    "leaf_reflectance": (("rholvis", "rholnir"), 1.0),
    "leaf_transmittance": (("taulvis", "taulnir"), 1.0),
    "stem_reflectance": (("rhosvis", "rhosnir"), 1.0),
    "stem_transmittance": (("tausvis", "tausnir"), 1.0),
    "g1_medlyn": (("medlynslope",), 1.0),
    "g0_medlyn": (("medlynintercept",), 1.0e-6),  # umol H2O m-2 s-1 -> mol H2O m-2 s-1
    "g1_ball_berry": (("mbbopt",), 1.0),
    "z0m_to_height_ratio": (("z0mr",), 1.0),
    "displacement_to_height_ratio": (("displar",), 1.0),
}


def read_clm_parameter_file(path: Path) -> dict[str, dict]:
    """``{pft name: {params.yaml name: value}}`` for PFTs 1-16 of a CLM parameter file
    (:data:`CLM_PARAMETER_FILE_FIELDS`). The file's PFT names must match
    :data:`clm_ml.params.PFT_NAMES` row by row."""
    import netCDF4 as nc

    path = Path(path)
    if not path.exists():
        raise ConfigError(f"CLM parameter file not found: {path}")
    n = len(PFT_NAMES)
    with netcdf.dataset(path) as ds:
        names = [str(x).strip() for x in nc.chartostring(ds.variables["pftname"][:n])]
        if names != list(PFT_NAMES):
            raise ConfigError(f"{path}: pftname rows 0-{n - 1} are {names}, not {PFT_NAMES}")

        def read(var):
            if var not in ds.variables:
                raise ConfigError(f"{path}: variable {var} not found")
            v = np.asarray(ds.variables[var][:], dtype=float)
            row = 3 if var in ("psi50", "ck") else 0  # the root segment; the first variant
            return v[row, :n] if v.ndim == 2 else v[:n]

        values: dict[str, dict] = {name: {} for name in PFT_NAMES[1:]}
        for key, (variables, scale) in CLM_PARAMETER_FILE_FIELDS.items():
            columns = [read(v) * scale for v in variables]
            for row, name in enumerate(PFT_NAMES[1:], start=1):
                if key == "c3_photosynthesis":
                    values[name][key] = bool(round(columns[0][row]) == 1)
                elif len(columns) == 2:
                    values[name][key] = [float(columns[0][row]), float(columns[1][row])]
                else:
                    values[name][key] = float(columns[0][row])
    return values


def read_clm_hydrology(path: Path) -> dict[str, float]:
    """The soil hydrology parameters (:data:`clm_ml.params.HYDROLOGY_SPECS`) that a CLM
    parameter file holds (scalars under CLM's names; older files lack some)."""
    with netcdf.dataset(Path(path)) as ds:
        return {
            s.name: float(np.asarray(ds.variables[s.name][:]).reshape(-1)[0])
            for s in HYDROLOGY_SPECS
            if s.source == "parameter file" and s.name in ds.variables
        }


#: The snowpack parameters a CLM parameter file holds, by their CLM names
_CLM_SNOW_NAMES = {
    "wimp": "wimp", "ssi": "ssi", "drift_gs": "drift_gs", "eta0_vionnet": "eta0_vionnet",
    "ceta": "ceta", "rho_max": "rho_max", "tau_ref": "tau_ref",
    "wind_snowcompact_fact": "wind_snowcompact_fact",
    "upplim_destruct_metamorph": "upplim_destruct_metamorph", "snw_rds_min": "snw_rds_min",
    "snw_rds_refrz": "snw_rds_refrz", "fresh_snw_rds_max": "fresh_snw_rds_max",
    "xdrdt": "xdrdt", "c2_liq_brun89": "C2_liq_Brun89", "accum_factor": "accum_factor",
    "n_melt_coef": "n_melt_coef",
}  # fmt: skip


def read_clm_snow(path: Path) -> dict[str, float]:
    """The snowpack parameters (:data:`clm_ml.params.SNOW_SPECS`) that a CLM parameter file
    holds (scalars under CLM's names; older files lack some)."""
    with netcdf.dataset(Path(path)) as ds:
        return {
            ours: float(np.asarray(ds.variables[clm][:]).reshape(-1)[0])
            for ours, clm in _CLM_SNOW_NAMES.items()
            if clm in ds.variables
        }


def read_clm_bare_ground(path: Path) -> dict[str, float]:
    """The bare-ground parameters (:data:`clm_ml.params.BARE_GROUND_SPECS`) that a CLM
    parameter file holds (scalars under CLM's names; older files lack some)."""
    with netcdf.dataset(Path(path)) as ds:
        return {
            s.name: float(np.asarray(ds.variables[s.name][:]).reshape(-1)[0])
            for s in BARE_GROUND_SPECS
            if s.source == "parameter file" and s.name in ds.variables
        }


def complete_table(
    source: str | Path, base: str | Path = "clm5_defaults"
) -> tuple[dict, str, dict, dict]:
    """``({pft name: {name: value}}, description, hydrology, snow, bare_ground)``: every
    parameter of every PFT, the soil hydrology, snowpack and bare-ground parameters from
    ``source`` (a CLM parameter file ``.nc``, or a params file / built-in name), the values a
    CLM file lacks from ``base``."""
    text = str(source)
    if text.endswith(".nc"):
        clm = read_clm_parameter_file(Path(text))
        base_params = Params.from_yaml(base)
        table = params_table(base_params)
        for pft, entries in clm.items():
            table[pft].update(entries)
        clm_hydrology = read_clm_hydrology(Path(text))
        clm_snow = read_clm_snow(Path(text))
        clm_bare = read_clm_bare_ground(Path(text))
        taken = ", ".join(
            list(CLM_PARAMETER_FILE_FIELDS) + list(clm_hydrology) + list(clm_snow) + list(clm_bare)
        )
        about = (
            f"From the CLM parameter file {Path(text).resolve()}: {taken}.\n"
            f"Everything else (CLM-ml-specific parameters, CLM namelist values) from {base}."
        )
        return (
            table, about, {**base_params.hydrology, **clm_hydrology},
            {**base_params.snow, **clm_snow}, {**base_params.bare_ground, **clm_bare},
        )  # fmt: skip
    params = Params.from_yaml(text)
    about = f"A copy of the params file {params.source}."
    return params_table(params), about, params.hydrology, params.snow, params.bare_ground


def params_table(params: Params) -> dict:
    """``{pft name: {name: value}}`` of a :class:`Params` (NaN entries left out)."""
    table = {}
    for row, pft in enumerate(PFT_NAMES[1:], start=1):
        entries = {}
        for spec in PARAM_SPECS:
            v = params.values[spec.name][row]
            if np.isnan(v).any():
                continue
            if spec.spectral:
                entries[spec.name] = [float(v[0]), float(v[1])]
            elif spec.name == "c3_photosynthesis":
                entries[spec.name] = bool(v == 1.0)
            else:
                entries[spec.name] = float(v)
        table[pft] = entries
    return table


def write_params_yaml(source, out: Path, base="clm5_defaults") -> Path:
    """Write the complete params file of ``source`` (:func:`complete_table`) to ``out``."""
    table, about, hydrology, snow, bare = complete_table(source, base)
    lines = [f"Generated by `clm-ml params {source}` (clm_ml.params_convert).",
             "A complete table: every parameter of PFTs 1-16. Edit it like any params.yaml."]  # fmt: skip
    return write_table(table, out, lines + about.splitlines(), hydrology, snow, bare)


def params_text(
    table: dict,
    header: list[str],
    hydrology: Mapping | None = None,
    snow: Mapping | None = None,
    bare_ground: Mapping | None = None,
) -> str:
    """A params file of ``{pft: {name: value}}`` (:func:`params_table`): the comment lines
    ``header``, the ``units`` of every parameter with its description, the soil hydrology
    parameters ``hydrology``, the snowpack parameters ``snow`` and the bare-ground parameters
    ``bare_ground`` (``Params.hydrology``, ``Params.snow``, ``Params.bare_ground``; None:
    CLM's values), then the table."""
    import textwrap

    import yaml

    from clm_ml.io.yaml_schema import flow

    order = [s.name for s in PARAM_SPECS]
    table = {pft: {k: e[k] for k in order if k in e} for pft, e in table.items()}
    lines = []
    for paragraph in header:
        lines += textwrap.wrap(paragraph, 94, break_on_hyphens=False, break_long_words=False) or [
            ""
        ]
    text = "".join(f"# {line}".rstrip() + "\n" for line in lines) + "\n"
    text += "# Units and meaning of each parameter (spectral ones are [visible, near-infrared]).\n"
    text += "units:\n"
    for s in PARAM_SPECS:
        about = s.description + (" Optional: only grid runs use it." if s.optional else "")
        text += f"  # {about}\n  {s.name}: {flow(s.units)}\n"
    text += (
        "# Soil hydrology (CLM's parameters; the same for every PFT). Used by runs with\n"
        "# predicted soil water (model.yaml soil.water: predicted).\n"
        "hydrology:\n"
    )
    for h in HYDROLOGY_SPECS:
        value = h.default if hydrology is None else hydrology[h.name]
        where = "" if h.source == "parameter file" else f"; a CLM {h.source} value"
        text += f"  # {h.description} ({h.units}{where}).\n  {h.name}: {_yaml_float(value)}\n"
    text += (
        "# The snowpack (the same for every PFT), used by runs with model.yaml snow.pack:\n"
        "# layers. Its physics is CTSM 5.4's (clm6_0: hexagonal-plate grains, Sturm's\n"
        "# conductivity, Meier's roughness), whose values these are unless the CLM parameter\n"
        "# file gave its own (an older file can hold another version's values).\n"
        "snow:\n"
    )
    for h in SNOW_SPECS:
        value = h.default if snow is None else snow[h.name]
        where = "" if h.source == "parameter file" else f"; a CLM {h.source} value"
        text += f"  # {h.description} ({h.units}{where}).\n  {h.name}: {_yaml_float(value)}\n"
    text += (
        "# Bare ground (the bare-soil patch, PFT 0; the same for every PFT). Its fluxes are\n"
        "# CTSM 5.4's (clm6_0: Meier's roughness for heat), whose values these are unless the\n"
        "# CLM parameter file gave its own.\n"
        "bare_ground:\n"
    )
    for h in BARE_GROUND_SPECS:
        value = h.default if bare_ground is None else bare_ground[h.name]
        where = "" if h.source == "parameter file" else f"; a CLM {h.source} value"
        text += f"  # {h.description} ({h.units}{where}).\n  {h.name}: {_yaml_float(value)}\n"
    text += yaml.safe_dump({"pft": table}, sort_keys=False, width=100)
    return text


def _yaml_float(value) -> str:
    """A number as YAML reads it back as a number: with a decimal point before an exponent
    (``1.0e-05``; YAML takes ``1e-05`` for text)."""
    text = repr(float(value))
    mantissa, e, exponent = text.partition("e")
    return text if not e or "." in mantissa else f"{mantissa}.0e{exponent}"


def write_table(
    table: dict,
    out: Path,
    header: list[str],
    hydrology: Mapping | None = None,
    snow: Mapping | None = None,
    bare_ground: Mapping | None = None,
) -> Path:
    """Write ``{pft: {name: value}}`` (:func:`params_table`) as a params file with the
    comment lines ``header`` and the soil hydrology parameters (:func:`params_text`); it
    must load as a complete params file."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(params_text(table, header, hydrology, snow, bare_ground))
    Params.from_yaml(out)  # it must load
    return out
