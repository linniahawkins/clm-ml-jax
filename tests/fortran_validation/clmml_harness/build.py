"""Build and run the CLM-ml v2 harness: CLM-ml v2's own Fortran run over CHATS April and May
2007, recording the canopy state just before and just after each routine on chosen steps.

The Fortran checkout is never changed. The script copies it to a work directory on scratch,
makes the changes listed below, checks that nothing else differs from the checkout, builds
the copy with the repository's Makefile and runs it in a batch job (``qcmd``).

    python tests/fortran_validation/clmml_harness/build.py [--work-dir DIR] [--fortran DIR]

The changes to the copy:

- ``multilayer_canopy/MLCaptureMod.F90`` is added: it is written by this script from the
  declarations of ``MLCanopyFluxesType.F90``, ``MLpftconMod.F90``, ``pftconMod.F90``,
  ``MLclm_varcon.F90`` and ``MLclm_varctl.F90``, and writes every field of the canopy type for
  one patch, with the patch's parameters and the model's constants and settings;
- ``MLCanopyFluxesMod.F90``: one ``use MLCaptureMod`` line, and a ``call capture_state`` line
  just before and just after each routine call listed in ``CAPTURED_CALLS``; no other line
  changes;
- ``offline_executable/Makefile``: the new module added to the object list, with its rule.

The run is done twice for each month. The first run, without capture, gives the ``.out``
files from which ``choose_steps`` picks the steps to record (``capture_steps.txt``); the
second run records them in ``capture/`` (one file per model step, sub-step and Runge-Kutta
stage). ``generate_golden.py`` turns the records into golden JSON files.
"""

from __future__ import annotations

import argparse
import difflib
import filecmp
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]

FORTRAN_URL = "https://github.com/gbonan/CLM-ml_v2.CHATS.git"
FORTRAN_COMMIT = "8d1cc40f210c82b2be9f2ba80c10f3325270b928"
SCRATCH = Path(os.environ.get("SCRATCH", "/glade/derecho/scratch/linnia"))
DEFAULT_FORTRAN = Path(os.environ.get("CLMML_FORTRAN", SCRATCH / "CLM-ml_v2.CHATS"))
DEFAULT_WORK = SCRATCH / "clmml_harness"
PBS_ACCOUNT = "P93300041"
MODULES = "ncarenv/25.10 nvhpc/25.9 netcdf/4.9.3"
MONTHS = {"2007-04": "nl.CHATS7.04.2007", "2007-05": "nl.CHATS7.05.2007"}

# The routine calls of MLCanopyFluxes that are recorded, with where they are called:
# "step" once per CLM step, "substep" once per 5-min sub-step, "stage" once per
# Runge-Kutta stage of a sub-step. A call with ``isun`` or ``isha`` among its arguments is
# recorded as <routine>_sun or <routine>_sha.
CAPTURED_CALLS = {
    "getPADparameters": "step",
    "initVerticalStructure": "step",
    "initVerticalProfiles": "step",
    "SoilResistance": "step",
    "PlantResistance": "step",
    "LeafHeatCapacity": "step",
    "GetAtmForcing": "substep",
    "SolarRadiation": "substep",
    "CanopyNitrogenProfile": "substep",
    "CanopyWettedFraction": "stage",
    "LongwaveRadiation": "stage",
    "CanopyTurbulence": "stage",
    "LeafBoundaryLayer": "stage",
    "LeafPhotosynthesis": "stage",
    "FluxProfileSolution": "stage",
    "LeafWaterPotential": "stage",
    "CanopyInterception": "stage",
    "CanopyEvaporation": "stage",
    "RungeKuttaUpdate": "stage",
    "MLTimeStepFluxIntegration": "substep",
    "CanopyFluxesDiagnostics": "step",
}
# The routine calls of the offline driver (clm_driver.F90, once per CLM step) recorded: the
# soil column's processes around the canopy.
DRIVER_CALLS = (
    "SoilAlbedo",
    "calc_soilevap_resis",
    "SoilThermProp",
    "SoilWater",
    "SoilTemperature",
)
# How many times each routine is called in MLCanopyFluxes (a check of the instrumentation).
CALL_COUNT = {"LeafBoundaryLayer": 2, "LeafPhotosynthesis": 2, "LeafWaterPotential": 2}

# The sub-steps (1-6) and Runge-Kutta stages (1-5) recorded on each chosen step.
STAGES = [(1, 1), (4, 3)]
# On these of the chosen steps (by their order) every sub-step is recorded (stage 0: the
# routines called once per sub-step), for the averaging over the step's sub-steps.
ALL_SUBSTEPS = (1, 4)
SUBSTEPS = 6

# Soil column types recorded beside the canopy's, every field: (type file, instance as the
# capture module reaches it).
COLUMN_TYPES = [
    ("clm_src_main/ColumnType.F90", "col"),
    ("clm_src_biogeophys/SoilStateType.F90", "soilstate_inst"),
    ("clm_src_biogeophys/WaterStateBulkType.F90", "waterstatebulk_inst"),
    ("clm_src_biogeophys/WaterDiagnosticBulkType.F90", "waterdiagnosticbulk_inst"),
    ("clm_src_biogeophys/WaterType.F90", "water_inst"),
    ("clm_src_biogeophys/TemperatureType.F90", "temperature_inst"),
    ("clm_src_biogeophys/SurfaceAlbedoType.F90", "surfalb_inst"),
    ("clm_src_biogeophys/CanopyStateType.F90", "canopystate_inst"),
]

USE_LINE = "  use MLCanopyFluxesType     , only : mlcanopy_type"
CAPTURE_USE = "  use MLCaptureMod           , only : capture_state"
DRIVER_USE_LINE = "  use clm_instMod"
DRIVER_USES = [
    "  use MLCaptureMod, only : capture_state",
    "  use clm_time_manager, only : get_nstep",
]
STEP_ARGS = {"step": "0, 0", "substep": "nstep_ml, 0", "stage": "nstep_ml, irk"}


# ---------------------------------------------------------------------------------------------
# The checkout
# ---------------------------------------------------------------------------------------------


def get_checkout(fortran: Path) -> None:
    """Clone CLM-ml v2's Fortran at ``FORTRAN_COMMIT`` if absent; stop if it is at another
    commit or has local changes."""
    if not fortran.exists():
        subprocess.run(["git", "clone", "-q", FORTRAN_URL, str(fortran)], check=True)
        subprocess.run(["git", "-C", str(fortran), "checkout", "-q", FORTRAN_COMMIT], check=True)
    head = subprocess.run(
        ["git", "-C", str(fortran), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    if head != FORTRAN_COMMIT:
        sys.exit(f"{fortran} is at {head}, not {FORTRAN_COMMIT}")
    status = subprocess.run(
        ["git", "-C", str(fortran), "status", "--porcelain"], capture_output=True, text=True
    ).stdout.strip()
    if status:
        sys.exit(f"{fortran} has local changes:\n{status}")


# ---------------------------------------------------------------------------------------------
# MLCaptureMod.F90, written from the declarations
# ---------------------------------------------------------------------------------------------

_POINTER = re.compile(r"^\s*(real\(r8\)|integer)\s*,\s*pointer\s*::\s*(\w+)\s*\(([:,\s]+)\)")
_ALLOCATE = re.compile(r"allocate\s*\(\s*this%(\w+)\s*\(([^)]*)\)\s*\)")
_ALLOCATABLE = re.compile(r"^\s*real\(r8\)\s*,\s*allocatable\s*::\s*(\w+)\s*\(([:,\s]+)\)")
_SCALAR = re.compile(r"^\s*(real\(r8\)|integer)\s*::\s*(\w+)\s*(=|!|$)")


def canopy_fields(type_file: Path) -> list[tuple[str, str, list[str]]]:
    """The fields of ``mlcanopy_type``: (name, "real" or "integer", the bounds of each
    dimension after the patch's, as in the ``allocate`` statement)."""
    text = type_file.read_text()
    kinds = {}
    for line in text.splitlines():
        m = _POINTER.match(line)
        if m:
            kinds[m.group(2)] = "real" if m.group(1).startswith("real") else "integer"
    fields = []
    for name, bounds in _ALLOCATE.findall(text):
        dims = [b.strip() for b in bounds.split(",")]
        assert dims[0] == "begp:endp", (name, dims)
        fields.append((name, kinds[name], dims[1:]))
    missing = set(kinds) - {f[0] for f in fields}
    assert not missing, f"fields without an allocate statement: {missing}"
    return fields


def column_fields(src: Path) -> list[tuple[str, str, str, list[str]]]:
    """Every field of the soil column types (``COLUMN_TYPES``): (name in the record, kind,
    the Fortran expression for the patch ``p`` or its column ``c``, the bounds after the
    first)."""
    out = []
    for rel, instance in COLUMN_TYPES:
        text = (src / rel).read_text()
        kinds = {}
        for line in text.splitlines():
            m = _POINTER.match(line)
            if m:
                kinds[m.group(2)] = "real" if m.group(1).startswith("real") else "integer"
        for name, bounds in _ALLOCATE.findall(text):
            dims = [b.strip() for b in bounds.split(",")]
            index = {"begc:endc": "c", "begp:endp": "p"}[dims[0]]
            expr = f"{instance}%{name}({index}" + "".join(f",{d}" for d in dims[1:]) + ")"
            out.append((f"{instance}%{name}", kinds[name], expr, dims[1:]))
    return out


def parameter_fields(module_file: Path) -> list[tuple[str, int]]:
    """The PFT parameters of a parameter module: (name, rank)."""
    out = []
    for line in module_file.read_text().splitlines():
        m = _ALLOCATABLE.match(line)
        if m:
            out.append((m.group(1), m.group(2).count(":")))
    return out


def scalar_variables(module_file: Path) -> list[tuple[str, str]]:
    """The scalar module variables (constants or settings) of a module: (name, kind)."""
    out = []
    for line in module_file.read_text().splitlines():
        m = _SCALAR.match(line)
        if m and "parameter" not in line.split("::")[0]:
            out.append((m.group(2), "real" if m.group(1).startswith("real") else "integer"))
    return out


def _layer_slice(bound: str) -> str:
    """A dimension's slice in the written record: layer dimensions stop at the patch's number
    of layers; the others are written whole."""
    lower, upper = bound.split(":")
    if upper == "nlevmlcan":
        return f"{lower}:nc"
    return bound


def write_capture_module(src: Path) -> str:
    """The text of MLCaptureMod.F90."""
    can = src / "multilayer_canopy"
    fields = canopy_fields(can / "MLCanopyFluxesType.F90")
    ml_params = parameter_fields(can / "MLpftconMod.F90")
    clm_params = parameter_fields(src / "clm_src_main" / "pftconMod.F90")
    constants = scalar_variables(can / "MLclm_varcon.F90")
    settings = scalar_variables(can / "MLclm_varctl.F90")
    local = {
        "u",
        "fp",
        "p",
        "c",
        "nc",
        "ivt",
        "fname",
        "routine",
        "when",
        "nstep",
        "nstep_ml",
        "irk",
    }
    clashes = local & {name.lower() for name, _ in constants + settings}
    assert not clashes, f"module variables named like the capture's local variables: {clashes}"

    lines = [
        "module MLCaptureMod",
        "",
        "  ! Records the canopy state of one patch, the patch's parameters and the model's",
        "  ! constants and settings to a text file, on the steps listed in capture_steps.txt.",
        "  ! Written by tests/fortran_validation/clmml_harness/build.py of CLM-ML-JAX.",
        "  ! A record: one line per variable, 'name lower1 size1 lower2 size2 ... : values',",
        "  ! the values in Fortran (column-major) order with 17 significant digits.",
        "",
        "  use shr_kind_mod, only : r8 => shr_kind_r8",
        "  use MLCanopyFluxesType, only : mlcanopy_type",
        "  implicit none",
        "  private",
        "  public :: capture_state",
        "",
        "  logical, save :: initialized = .false.",
        "  integer, save :: nlist = 0",
        "  integer, save :: list(3,10000)",
        "",
        "contains",
        "",
        "  subroutine read_list()",
        "    integer :: u, ios, a, b, c",
        "    initialized = .true.",
        "    open (newunit=u, file='capture_steps.txt', status='old', action='read', iostat=ios)",
        "    if (ios /= 0) return",
        "    do",
        "      read (u, *, iostat=ios) a, b, c",
        "      if (ios /= 0) exit",
        "      nlist = nlist + 1",
        "      list(:,nlist) = (/ a, b, c /)",
        "    end do",
        "    close (u)",
        "  end subroutine read_list",
        "",
        "  logical function wanted(nstep, nstep_ml, irk)",
        "    ! A step-level call is recorded on every listed step; a sub-step-level call on",
        "    ! every listed sub-step of the step; a stage-level call only on its listed stage.",
        "    integer, intent(in) :: nstep, nstep_ml, irk",
        "    integer :: i",
        "    wanted = .false.",
        "    do i = 1, nlist",
        "      if (list(1,i) /= nstep) cycle",
        "      if (nstep_ml > 0 .and. list(2,i) /= nstep_ml) cycle",
        "      if (irk > 0 .and. list(3,i) /= irk) cycle",
        "      wanted = .true.",
        "    end do",
        "  end function wanted",
        "",
        "  subroutine put_real(u, name, lb, n, values)",
        "    integer, intent(in) :: u, lb(:), n(:)",
        "    character(len=*), intent(in) :: name",
        "    real(r8), intent(in) :: values(:)",
        "    integer :: i",
        "    write (u, '(a)', advance='no') trim(name)",
        "    do i = 1, size(n)",
        "      write (u, '(1x,i0,1x,i0)', advance='no') lb(i), n(i)",
        "    end do",
        "    write (u, '(a)', advance='no') ' :'",
        "    do i = 1, size(values)",
        "      write (u, '(1x,es24.16e3)', advance='no') values(i)",
        "    end do",
        "    write (u, '(a)') ''",
        "  end subroutine put_real",
        "",
        "  subroutine put_int(u, name, lb, n, values)",
        "    integer, intent(in) :: u, lb(:), n(:)",
        "    character(len=*), intent(in) :: name",
        "    integer, intent(in) :: values(:)",
        "    integer :: i",
        "    write (u, '(a)', advance='no') trim(name)",
        "    do i = 1, size(n)",
        "      write (u, '(1x,i0,1x,i0)', advance='no') lb(i), n(i)",
        "    end do",
        "    write (u, '(a)', advance='no') ' :'",
        "    do i = 1, size(values)",
        "      write (u, '(1x,i0)', advance='no') values(i)",
        "    end do",
        "    write (u, '(a)') ''",
        "  end subroutine put_int",
        "",
        "  subroutine capture_state(routine, when, nstep, nstep_ml, irk, num_filter, filter, mlc)",
        "    use clm_time_manager, only : get_curr_calday",
        "    use PatchType, only : patch",
        "    use ColumnType, only : col",
        "    use clm_varpar, only : nlevsno, nlevsoi",
        "    use clm_instMod, only : " + ", ".join(i for _, i in COLUMN_TYPES if i != "col"),
        "    use pftconMod, only : pftcon",
        "    use MLpftconMod, only : MLpftcon",
        "    use clm_varpar, only : numrad, nlevgrnd",
        "    use MLclm_varpar, only : nlevmlcan, nleaf",
        "    use MLclm_varcon, only : " + ", ".join([c for c, _ in constants] + ["aH12"]),
        "    use MLclm_varctl, only : nrk, " + ", ".join(s for s, _ in settings),
        "    character(len=*), intent(in) :: routine, when",
        "    integer, intent(in) :: nstep, nstep_ml, irk, num_filter, filter(:)",
        "    type(mlcanopy_type), intent(in) :: mlc",
        "    integer :: u, fp, p, c, nc, ivt",
        "    character(len=64) :: fname",
        "    if (.not. initialized) call read_list()",
        "    if (.not. wanted(nstep, nstep_ml, irk)) return",
        "    write (fname, '(a,i5.5,a,i1,a,i1,a)') 'capture/n', nstep, '_s', nstep_ml, '_k', irk, '.txt'",
        "    open (newunit=u, file=trim(fname), position='append', action='write')",
        "    do fp = 1, num_filter",
        "      p = filter(fp)",
        "      ivt = patch%itype(p)",
        "      c = patch%column(p)",
        "      nc = mlc%ncan_canopy(p)",
        "      if (nc < 1 .or. nc > nlevmlcan) nc = nlevmlcan",
        "      write (u, '(a,1x,a,1x,a,1x,i0,1x,i0,1x,i0,1x,i0,1x,es24.16e3)') 'record', &",
        "        trim(routine), trim(when), nstep, nstep_ml, irk, p, get_curr_calday(offset=0)",
    ]

    def put(kind: str, name: str, expr: str, bounds: list[str]) -> list[str]:
        """The statement that writes one variable (bounds of its dimensions, Fortran text)."""
        sub = "put_real" if kind == "real" else "put_int"
        if not bounds:
            return [
                f"      call {sub}(u, '{name}', (/ integer :: /), (/ integer :: /), (/ {expr} /))"
            ]
        lbs, ns = [], []
        for b in bounds:
            lo, hi = b.split(":")
            lbs.append(lo)
            ns.append(f"{hi}-({lo})+1")
        lb = ", ".join(lbs)
        n = ", ".join(ns)
        return [
            f"      call {sub}(u, '{name}', (/ {lb} /), (/ {n} /), &",
            f"        reshape({expr}, (/ product((/ {n} /)) /)))",
        ]

    for name, kind, dims in fields:
        sliced = [_layer_slice(d) for d in dims]
        expr = f"mlc%{name}(p" + "".join(f",{s}" for s in sliced) + ")"
        written = [s.replace("nlevmlcan", "nc") for s in sliced]
        lines += put(kind, name, expr, written)
    for name, kind, expr, bounds in column_fields(src):
        lines += put(kind, name, expr, bounds)
    for name, rank in ml_params:
        expr = f"MLpftcon%{name}(ivt" + (",:" * (rank - 1)) + ")"
        bounds = ["1:2"] * (rank - 1)
        lines += put("real", "MLpftcon%" + name, expr, bounds)
    for name, rank in clm_params:
        expr = f"pftcon%{name}(ivt" + (",:" * (rank - 1)) + ")"
        bounds = ["1:2"] * (rank - 1)
        lines += put("real", "pftcon%" + name, expr, bounds)
    for name, kind in constants:
        lines += put(kind, "MLclm_varcon%" + name, name, [])
    lines += put("real", "MLclm_varcon%aH12", "aH12", ["1:3"])
    for name, kind in settings:
        lines += put(kind, "MLclm_varctl%" + name, name, [])
    lines += [
        "    end do",
        "    close (u)",
        "  end subroutine capture_state",
        "",
        "end module MLCaptureMod",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# The instrumented copy
# ---------------------------------------------------------------------------------------------


def _statement_end(lines: list[str], start: int) -> int:
    """The index of the last line of the Fortran statement that starts at ``start``."""
    i = start
    while lines[i].split("!")[0].rstrip().endswith("&"):
        i += 1
    return i


def instrument_canopy_fluxes(path: Path) -> None:
    """Add the use line and the capture calls around each routine of ``CAPTURED_CALLS``."""
    lines = path.read_text().splitlines()
    lines.insert(lines.index(USE_LINE) + 1, CAPTURE_USE)
    start = next(
        i for i, x in enumerate(lines) if x.strip().startswith("subroutine MLCanopyFluxes ")
    )
    stop = next(i for i, x in enumerate(lines) if x.strip() == "end subroutine MLCanopyFluxes")
    found = {name: 0 for name in CAPTURED_CALLS}
    out = lines[:start]
    i = start
    while i < stop:
        m = re.match(r"^(\s*)call (\w+)\s*\(", lines[i])
        if m and m.group(2) in CAPTURED_CALLS:
            indent, name = m.group(1), m.group(2)
            end = _statement_end(lines, i)
            statement = " ".join(lines[i : end + 1])
            label = name + (
                "_sun" if "isun" in statement else "_sha" if "isha" in statement else ""
            )
            args = STEP_ARGS[CAPTURED_CALLS[name]]
            capture = (
                f"{indent}call capture_state('{label}', '{{when}}', nstep, {args}, "
                "num_mlcan, filter_mlcan, mlcanopy_inst)"
            )
            out.append(capture.format(when="before"))
            out += lines[i : end + 1]
            out.append(capture.format(when="after"))
            found[name] += 1
            i = end + 1
        else:
            out.append(lines[i])
            i += 1
    out += lines[stop:]
    for name, n in found.items():
        expected = CALL_COUNT.get(name, 1)
        assert n == expected, f"{name}: {n} calls found in MLCanopyFluxes, {expected} expected"
    path.write_text("\n".join(out) + "\n")


def instrument_driver(path: Path) -> None:
    """Add the use lines and the capture calls around each routine of ``DRIVER_CALLS`` in
    clm_drv (the filter of the vegetated patches is set before them)."""
    lines = path.read_text().splitlines()
    at = lines.index(DRIVER_USE_LINE) + 1
    lines[at:at] = DRIVER_USES
    out, i, found = [], 0, {name: 0 for name in DRIVER_CALLS}
    while i < len(lines):
        m = re.match(r"^(\s*)call (\w+)\s*\(", lines[i])
        if m and m.group(2) in DRIVER_CALLS:
            indent, name = m.group(1), m.group(2)
            end = _statement_end(lines, i)
            capture = (
                f"{indent}call capture_state('{name}', '{{when}}', get_nstep(), 0, 0, "
                "filter%num_exposedvegp, filter%exposedvegp, mlcanopy_inst)"
            )
            out.append(capture.format(when="before"))
            out += lines[i : end + 1]
            out.append(capture.format(when="after"))
            found[name] += 1
            i = end + 1
        else:
            out.append(lines[i])
            i += 1
    for name, n in found.items():
        assert n == 1, f"{name}: {n} calls found in clm_driver, 1 expected"
    path.write_text("\n".join(out) + "\n")


def instrument_makefile(path: Path) -> None:
    """Add MLCaptureMod.o to the object list and its compile rule."""
    text = path.read_text()
    old = "${O}/MLMathToolsMod.o ${O}/MLpftconMod.o\n"
    assert text.count(old) == 1
    text = text.replace(old, "${O}/MLMathToolsMod.o ${O}/MLpftconMod.o ${O}/MLCaptureMod.o\n")
    anchor = "# clean up object and mod files"
    rule = (
        "${O}/MLCaptureMod.o: ${can}/MLCaptureMod.F90 ${O}/shr_kind_mod.o ${O}/MLCanopyFluxesType.o "
        "${O}/PatchType.o ${O}/pftconMod.o ${O}/MLpftconMod.o ${O}/MLclm_varcon.o ${O}/MLclm_varctl.o "
        "${O}/MLclm_varpar.o ${O}/clm_varpar.o ${O}/clm_time_manager.o ${O}/ColumnType.o "
        "${O}/clm_instMod.o ${O}/WaterType.o ${O}/WaterDiagnosticBulkType.o "
        "${O}/SurfaceAlbedoType.o ${O}/CanopyStateType.o\n"
        "\t$(cmplr) -c ${can}/MLCaptureMod.F90\n"
        "\tmv MLCaptureMod.o ${O}\n\n"
    )
    assert text.count(anchor) == 1
    text = text.replace(anchor, rule + anchor)
    text = text.replace(
        "${O}/MLCanopyFluxesMod.o: ${can}/MLCanopyFluxesMod.F90",
        "${O}/MLCanopyFluxesMod.o: ${can}/MLCanopyFluxesMod.F90 ${O}/MLCaptureMod.o",
    )
    assert text.count("${O}/clm_driver.o: ${main}/clm_driver.F90") == 1
    text = text.replace(
        "${O}/clm_driver.o: ${main}/clm_driver.F90",
        "${O}/clm_driver.o: ${main}/clm_driver.F90 ${O}/MLCaptureMod.o",
    )
    path.write_text(text)


def prepare_sources(fortran: Path, work: Path) -> Path:
    """Copy the checkout to ``work/src`` and instrument the copy."""
    src = work / "src"
    if src.exists():
        shutil.rmtree(src)
    shutil.copytree(fortran, src, ignore=shutil.ignore_patterns(".git", "output_files"))
    (src / "offline_executable" / "obj").mkdir(exist_ok=True)
    (src / "multilayer_canopy" / "MLCaptureMod.F90").write_text(write_capture_module(src))
    instrument_canopy_fluxes(src / "multilayer_canopy" / "MLCanopyFluxesMod.F90")
    instrument_driver(src / "clm_src_main" / "clm_driver.F90")
    instrument_makefile(src / "offline_executable" / "Makefile")
    return src


def verify_sources(fortran: Path, src: Path) -> None:
    """Stop unless the copy differs from the checkout only by the harness's changes."""
    added = {"multilayer_canopy/MLCaptureMod.F90"}
    changed = {
        "multilayer_canopy/MLCanopyFluxesMod.F90",
        "clm_src_main/clm_driver.F90",
        "offline_executable/Makefile",
    }
    for path in sorted(p for p in fortran.rglob("*") if p.is_file() and ".git" not in p.parts):
        rel = path.relative_to(fortran).as_posix()
        if rel.startswith("output_files/"):
            continue
        copy = src / rel
        if not copy.exists():
            sys.exit(f"missing from the copy: {rel}")
        if rel not in changed and not filecmp.cmp(path, copy, shallow=False):
            sys.exit(f"changed in the copy: {rel}")
    for rel in added:
        assert (src / rel).exists()
    # The two instrumented sources: only added lines, each a capture call or a use line.
    for rel, uses in (
        ("multilayer_canopy/MLCanopyFluxesMod.F90", [CAPTURE_USE]),
        ("clm_src_main/clm_driver.F90", DRIVER_USES),
    ):
        old = (fortran / rel).read_text().splitlines()
        new = (src / rel).read_text().splitlines()
        for line in difflib.ndiff(old, new):
            if line.startswith("- "):
                sys.exit(f"{rel}: a line removed or changed: {line}")
            if line.startswith("+ ") and not (
                line[2:].strip().startswith("call capture_state(") or line[2:] in uses
            ):
                sys.exit(f"{rel}: an unexpected line: {line}")


# ---------------------------------------------------------------------------------------------
# Choosing the steps
# ---------------------------------------------------------------------------------------------


def choose_steps(out_dir: Path, month: str, n_random: int = 6, seed: int = 2007) -> list[int]:
    """The CLM steps to record for one month (1-based, as Fortran's ``nstep``), picked from the
    run's own ``.out`` files to cover the regimes the routines meet.

    flux.out columns used: sensible heat (3), friction velocity (6), canopy evaporation (15);
    aux.out: top-layer leaf water potential (3); fsun.out: solar zenith angle (0, degrees;
    capped below 90 at night) and visible sunlight (1, W/m2; night below 1).
    """
    flux = np.loadtxt(out_dir / f"CHATS7_{month}_flux.out")
    aux = np.loadtxt(out_dir / f"CHATS7_{month}_aux.out")
    fsun = np.loadtxt(out_dir / f"CHATS7_{month}_fsun.out")
    zenith, sunlight = fsun[:, 0], fsun[:, 1]
    night = sunlight < 1.0
    day = ~night
    low_sun = day & (zenith > 75.0)
    rows = np.arange(len(flux))
    picks = {
        "most unstable": np.argmax(flux[:, 3]),
        "most stable night": rows[night][np.argmin(flux[night, 3])],
        "calmest night": rows[night][np.argmin(flux[night, 6])],
        "driest leaves": np.argmin(aux[:, 3]),
        "wettest canopy evaporating": np.argmax(flux[:, 15]),
        "dew forming": np.argmin(flux[:, 15]),
        "low sun, morning": rows[low_sun & (np.roll(night, 2))][0],
        "low sun, evening": rows[low_sun & (np.roll(night, -2))][-1],
        "midday": rows[day][np.argmin(zenith[day])],
    }
    rng = np.random.default_rng(seed + int(month[-2:]))
    chosen = sorted(
        {int(r) for r in picks.values()}
        | set(rng.choice(len(flux), n_random, replace=False).tolist())
    )
    return [r + 1 for r in chosen]


# ---------------------------------------------------------------------------------------------
# Building and running
# ---------------------------------------------------------------------------------------------


def namelist(src: Path, month: str, run_dir: Path) -> Path:
    """The month's namelist with absolute input paths and output to ``run_dir/out``."""
    text = (src / "offline_executable" / MONTHS[month]).read_text()
    text = text.replace("'../input_files/", f"'{src}/input_files/")
    text = re.sub(r"dirout\s*=\s*'[^']*'", f"dirout           = '{run_dir}/out/'", text)
    path = run_dir / "namelist"
    path.write_text(text)
    return path


def job_script(src: Path, work: Path) -> Path:
    """The batch job: build, run each month without capture, choose the steps, run again
    with capture."""
    exe = src / "offline_executable" / "prgm.exe"
    lines = [
        "#!/bin/bash",
        "set -e",
        "module purge",
        f"module load {MODULES}",
        "export LD_LIBRARY_PATH=$NETCDF/lib:$LD_LIBRARY_PATH",
        f"cd {src / 'offline_executable'}",
        "make NETCDF_PATH=$NETCDF > build.log 2>&1",
    ]
    for month in MONTHS:
        for kind in ("plain", "capture"):
            run_dir = work / "runs" / f"{month}_{kind}"
            lines += [f"cd {run_dir}"]
            if kind == "capture":
                lines += [
                    f"{sys.executable} {Path(__file__).resolve()} --choose {month} "
                    f"--work-dir {work}"
                ]
            lines += [f"{exe} < namelist > run.log 2>&1"]
    script = work / "job.sh"
    script.write_text("\n".join(lines) + "\n")
    script.chmod(0o750)
    return script


def prepare_runs(src: Path, work: Path) -> None:
    """Empty run directories with their namelists."""
    runs = work / "runs"
    if runs.exists():
        shutil.rmtree(runs)
    runs.mkdir(parents=True)
    # The Fortran reads the psihat tables from ../rsl_lookup_tables/psihat.nc.
    (runs / "rsl_lookup_tables").symlink_to(src / "rsl_lookup_tables")
    for month in MONTHS:
        for kind in ("plain", "capture"):
            run_dir = runs / f"{month}_{kind}"
            (run_dir / "out").mkdir(parents=True)
            if kind == "capture":
                (run_dir / "capture").mkdir()
            namelist(src, month, run_dir)


def write_steps(work: Path, month: str) -> None:
    """``capture_steps.txt`` of a month's capture run, from its plain run's outputs."""
    steps = choose_steps(work / "runs" / f"{month}_plain" / "out", month)
    steps = sorted(set(steps) | {1})  # step 1: the initialization of the layers
    lines = [f"{n} {s} {k}" for n in steps for s, k in STAGES]
    for i in ALL_SUBSTEPS:
        lines += [f"{steps[i]} {s} 0" for s in range(1, SUBSTEPS + 1)]
    (work / "runs" / f"{month}_capture" / "capture_steps.txt").write_text("\n".join(lines) + "\n")


def build(fortran: Path = DEFAULT_FORTRAN, work: Path = DEFAULT_WORK, local: bool = False) -> None:
    """Copy, instrument, check, then build and run in a batch job (or here with ``local``)."""
    get_checkout(fortran)
    work.mkdir(parents=True, exist_ok=True)
    src = prepare_sources(fortran, work)
    verify_sources(fortran, src)
    prepare_runs(src, work)
    script = job_script(src, work)
    if local:
        command = ["bash", str(script)]
    else:
        command = [
            "qcmd", "-A", PBS_ACCOUNT, "-q", "develop", "-l", "walltime=00:40:00",
            "-l", "select=1:ncpus=1:mem=8GB", "--", "bash", str(script),
        ]  # fmt: skip
    with open(work / "last_run.log", "w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--fortran", type=Path, default=DEFAULT_FORTRAN)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--local", action="store_true", help="run here, not in a batch job")
    parser.add_argument("--prepare-only", action="store_true", help="copy and check only")
    parser.add_argument("--choose", metavar="MONTH", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.choose:
        write_steps(args.work_dir, args.choose)
    elif args.prepare_only:
        get_checkout(args.fortran)
        args.work_dir.mkdir(parents=True, exist_ok=True)
        src = prepare_sources(args.fortran, args.work_dir)
        verify_sources(args.fortran, src)
        prepare_runs(src, args.work_dir)
        job_script(src, args.work_dir)
    else:
        build(args.fortran, args.work_dir, args.local)


if __name__ == "__main__":
    main()
