"""Make the golden data of CLM-ml v2's canopy routines from the records of the harness's
Fortran run (``build.py``): ``golden_IO/clmml/<routine>.json.gz``.

    python tests/fortran_validation/clmml_harness/generate_golden.py [--work-dir DIR]
        [--fortran DIR] [--no-run]

Without ``--no-run`` the Fortran is first copied, built and run (``build.py``, a batch job).

A golden file holds, for each recorded call of the routine, the values before and after the
call of every canopy field the routine (or a routine it calls) refers to, the patch's PFT
parameters and the model's constants and settings. The fields are found in the Fortran:
every ``mlcanopy_inst%<field>`` in the routine's text and in the text of the routines it
names, followed through every module of ``multilayer_canopy/``.

Before writing, two checks: the run with records gives the same ``.out`` files as the run
without (recording does not change the model), and the records' parameters, constants and
settings are the same in every record.
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import json
import re
import subprocess
from pathlib import Path

import numpy as np
from build import (
    DEFAULT_FORTRAN,
    DEFAULT_WORK,
    DRIVER_CALLS,
    FORTRAN_COMMIT,
    MODULES,
    MONTHS,
    build,
)

GOLDEN_DIR = Path(__file__).resolve().parent.parent / "golden_IO" / "clmml"

# Prefixes of the records' variables that are not canopy fields.
SHARED_PREFIXES = ("MLpftcon%", "pftcon%", "MLclm_varcon%", "MLclm_varctl%")

# The patch's layer grid, kept in every golden file (a test builds the grid from it).
GRID_FIELDS = (
    "ncan_canopy",
    "ntop_canopy",
    "nbot_canopy",
    "dz_profile",
    "zs_profile",
    "zw_profile",
)

# Soil column fields that are recorded beside the canopy's, and the routines that read them.
COLUMN_READERS = {"SoilResistance", "initVerticalStructure", *DRIVER_CALLS}


# ---------------------------------------------------------------------------------------------
# Reading the records
# ---------------------------------------------------------------------------------------------


def _parse_values(text: str) -> list:
    """Numbers as written by Fortran: integers without a decimal point, reals with one."""
    return [float(v) if "." in v else int(v) for v in text.split()]


def read_records(path: Path) -> list[dict]:
    """The records of one capture file, in order. Each record: routine, when (before or
    after), nstep, nstep_ml, irk, patch, calday, and ``values`` {name: {"lower": [...],
    "shape": [...], "data": [...]}} (data in Fortran order; a scalar has empty shape)."""
    records = []
    current = None
    with open(path) as f:
        for line in f:
            if line.startswith("record "):
                _, routine, when, nstep, nstep_ml, irk, patch, calday = line.split()
                current = {
                    "routine": routine,
                    "when": when,
                    "nstep": int(nstep),
                    "nstep_ml": int(nstep_ml),
                    "irk": int(irk),
                    "patch": int(patch),
                    "calday": float(calday),
                    "values": {},
                }
                records.append(current)
                continue
            head, values = line.split(":", 1)
            words = head.split()
            name, dims = words[0], [int(w) for w in words[1:]]
            current["values"][name] = {
                "lower": dims[0::2],
                "shape": dims[1::2],
                "data": _parse_values(values),
            }
    return records


# ---------------------------------------------------------------------------------------------
# The fields a routine refers to
# ---------------------------------------------------------------------------------------------

_ROUTINE_START = re.compile(
    r"^\s*(?:(?:pure|elemental|recursive)\s+)*(?:(?:real\(r8\)|integer|logical)\s+)?"
    r"(subroutine|function)\s+(\w+)",
    re.IGNORECASE,
)


def routine_texts(src: Path) -> dict[tuple[str, str], str]:
    """The text of every subroutine and function of ``multilayer_canopy/``, comments
    removed, by (module file, name): two modules have a routine named ``Norman``."""
    texts = {}
    for path in sorted((src / "multilayer_canopy").glob("*.F90")):
        name, body = None, []
        for line in path.read_text().splitlines():
            code = line.split("!")[0]
            m = _ROUTINE_START.match(code)
            if m and name is None:
                name, body = m.group(2), []
            if name is not None:
                body.append(code)
                if re.match(rf"^\s*end\s+(subroutine|function)\s+{name}\b", code, re.IGNORECASE):
                    texts[(path.stem, name)] = "\n".join(body)
                    name = None
    return texts


def fields_of(routine: str, texts: dict[tuple[str, str], str]) -> set[str]:
    """Every canopy field that ``routine`` or a routine it names refers to. A name is looked
    for first in the routine's own module, then in every module."""
    seen, todo, fields = set(), [key for key in texts if key[1] == routine], set()
    while todo:
        key = todo.pop()
        if key in seen:
            continue
        seen.add(key)
        text = texts[key]
        fields |= set(re.findall(r"mlcanopy_inst%(\w+)", text))
        names = {name for _, name in texts if name != key[1] and re.search(rf"\b{name}\b", text)}
        for name in names:
            same_module = (key[0], name)
            if same_module in texts:
                todo.append(same_module)
            else:
                todo += [k for k in texts if k[1] == name]
    return fields


# ---------------------------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------------------------


def check_outputs_unchanged(work: Path) -> None:
    """The run with records must give the same ``.out`` files as the run without."""
    for month in MONTHS:
        plain = work / "runs" / f"{month}_plain" / "out"
        captured = work / "runs" / f"{month}_capture" / "out"
        for path in sorted(plain.glob("*.out")):
            if path.read_bytes() != (captured / path.name).read_bytes():
                raise SystemExit(f"recording changed the model's output: {month} {path.name}")


def shared_values(records: list[dict]) -> dict:
    """The parameters, constants and settings of a run: those of its last record, checked to
    be the same in every record, except that a value may still be unset (``spval`` or
    ``ispval``) in the records before the model sets it (the acclimation terms of
    ``MLclm_varcon``, set by ``LeafPhotosynthesis`` from the run's mean air temperature). The
    flag that the layers are set up (``ml_vert_init``) is left out."""
    unset = (1.0e36, -9999)
    last = {
        k: v
        for k, v in records[-1]["values"].items()
        if k.startswith(SHARED_PREFIXES) and k != "MLclm_varctl%ml_vert_init"
    }
    for r in records:
        for k, v in last.items():
            got = r["values"][k]
            if got != v and got["data"][0] not in unset:
                raise SystemExit(f"{k} differs between records")
    return last


def compiler_version() -> str:
    """The nvfortran version used (from the module environment)."""
    out = subprocess.run(
        ["bash", "-lc", f"module purge; module load {MODULES}; nvfortran --version"],
        capture_output=True,
        text=True,
    ).stdout
    line = next((x for x in out.splitlines() if x.startswith("nvfortran")), "nvfortran")
    return line.strip()


# ---------------------------------------------------------------------------------------------
# Writing the golden files
# ---------------------------------------------------------------------------------------------


def base_name(label: str) -> tuple[str, int | None]:
    """The routine and the leaf (0 sunlit, 1 shaded, None) of a record's label."""
    if label.endswith("_sun"):
        return label[:-4], 0
    if label.endswith("_sha"):
        return label[:-4], 1
    return label, None


def generate(work: Path = DEFAULT_WORK) -> list[Path]:
    """Write ``golden_IO/clmml/<routine>.json.gz`` from the records in ``work``."""
    src = work / "src"
    check_outputs_unchanged(work)
    texts = routine_texts(src)
    cases: dict[str, list[dict]] = {}
    shared = {}
    for month in MONTHS:
        month_records = []
        for path in sorted((work / "runs" / f"{month}_capture" / "capture").glob("*.txt")):
            records = read_records(path)
            month_records += records
            for before, after in zip(records[0::2], records[1::2]):
                assert before["routine"] == after["routine"], path
                assert (before["when"], after["when"]) == ("before", "after"), path
                routine, leaf = base_name(before["routine"])
                fields = sorted(fields_of(routine, texts) | set(GRID_FIELDS))
                if routine in COLUMN_READERS:
                    fields += sorted(
                        k
                        for k in before["values"]
                        if "%" in k and not k.startswith(SHARED_PREFIXES)
                    )
                case = {
                    "month": month,
                    "nstep": before["nstep"],
                    "nstep_ml": before["nstep_ml"],
                    "irk": before["irk"],
                    "calday": before["calday"],
                    "leaf": leaf,
                    "before": {f: before["values"][f] for f in fields},
                    "after": {f: after["values"][f] for f in fields},
                }
                cases.setdefault(routine, []).append(case)
        shared[month] = shared_values(month_records)
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    compiler = compiler_version()
    written = []
    for routine, routine_cases in sorted(cases.items()):
        doc = {
            "routine": routine,
            "fortran": f"gbonan/CLM-ml_v2.CHATS {FORTRAN_COMMIT}",
            "compiler": compiler,
            "generated_utc": stamp,
            "run": "CHATS7, April and May 2007 (the repository's namelists)",
            "layout": (
                "values in Fortran order (column-major) with each dimension's lower bound; "
                "the patch dimension removed; layer dimensions cut at ncan_canopy"
            ),
            "fields": sorted(routine_cases[0]["before"]),
            "shared": shared,  # by month (the case's "month")
            "cases": routine_cases,
        }
        path = GOLDEN_DIR / f"{routine}.json.gz"
        with gzip.open(path, "wt") as f:
            json.dump(doc, f, separators=(",", ":"))
        written.append(path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--fortran", type=Path, default=DEFAULT_FORTRAN)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    parser.add_argument(
        "--no-run", action="store_true", help="use the records already in the work directory"
    )
    args = parser.parse_args()
    if not args.no_run:
        build(args.fortran, args.work_dir)
    for path in generate(args.work_dir):
        print(f"{path.name}: {path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
