#!/usr/bin/env python3
# Copyright 2018-2027 the samurai's authors
# SPDX-License-Identifier:  BSD-3-Clause

"""Check a change of samurai on a small kernel of demos and tests.

A full build of samurai takes too long for the edit, compile and check loop:
the test translation units need about 2000 s of CPU in Release, and the demos
about 50 s each. Since samurai is header-only and almost every file includes
the whole library, the files a change touches do not tell which programs to
rebuild. devcheck therefore builds a fixed kernel of demos, listed in
cases.toml next to this script, and answers two questions:

- did the change alter the results? (`verify`)
- did it slow anything down? (`perf`)

It complements the full test suite and the CI; it does not replace them.

Commands
--------

build-ref [REF]
    Build the demos of the kernel at REF (default: HEAD) once, in a temporary
    git worktree under worktree/ of the main checkout, and keep the binaries
    and their outputs in the cache. The worktree is removed afterwards. A
    reference is cached by commit, flavour and build environment (CMake
    options, compiler, conda packages): build-ref reuses it only when all
    three match, unless --force is given.

verify
    Build the demos of the kernel from the current tree in build-devcheck/,
    run each case and compare its .h5 files with those of the reference: h5diff
    compares the HDF5 structure and the values, with a zero absolute tolerance
    unless the case sets one. Then build and run the tests of the change:

    - the tests of the [[area]] tables of cases.toml whose paths match a file
      changed since the reference (`git diff --name-status REF`, plus the
      untracked files);
    - for each changed file under tests/, the test executables that compile
      it, as CMake reports them, each test file being built alone
      (SPLIT_TESTS, at -O1).

    The changed files of include/ and tests/ that select no test are listed
    at the end: their verification is partial. The exit code is 1 when a file
    differs or a test fails, 0 otherwise.

perf
    Run each case with --timers, alternately with the reference and the
    current binaries, and compare the timers the case lists (by default the
    total runtime, the ghost update and the mesh adaptation). Each
    repetition pairs a reference run with a current run; the change of a
    timer is the median of the paired ratios, and it is called significant
    when it exceeds the threshold and every pair agrees on its sign, with at
    least 3 pairs (--repeat 3); with fewer, a change is always "unsure". The
    control case (a domain with a hole) shows the drift of the machine. perf
    reports and always exits with 0.

list
    Print the cases, the tests and the areas.

Flavours
--------

Each build is sequential (default), MPI (--mpi) or PETSc (--petsc), and runs
the cases of that flavour only. The script does not activate any environment:
run it from the conda environment that matches the flavour, the same one for
build-ref and for verify:

    micromamba activate samurai-env      # default flavour, and --petsc once
                                         # petsc and pkg-config are installed
    micromamba activate samurai-mpi-env  # --mpi

Example
-------

    python tools/devcheck/devcheck.py build-ref upstream/main
    # edit include/samurai/...
    python tools/devcheck/devcheck.py verify
    python tools/devcheck/devcheck.py perf --repeat 5

The cache lives in ${XDG_CACHE_HOME:-~/.cache}/samurai-devcheck, or in
--cache-dir. It only needs Python 3.11 or later, CMake, Ninja, h5diff and,
for --mpi, mpiexec.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time

if sys.version_info < (3, 11):
    sys.exit("devcheck needs Python 3.11 or later (tomllib)")

import tomllib  # noqa: E402  (after the version check)
from dataclasses import dataclass, field
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
CASES_FILE = SCRIPT_DIR / "cases.toml"

FLAVOURS = ("seq", "mpi", "petsc")
FLAVOUR_CMAKE_OPTIONS = {
    "seq": [],
    "mpi": ["-DWITH_MPI=ON"],
    "petsc": ["-DWITH_PETSC=ON"],
}
# Common configuration of the reference and of the current tree. The git SHA is
# left out of the binaries so that ccache can share objects between commits.
CMAKE_OPTIONS = [
    "-G",
    "Ninja",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DBUILD_DEMOS=ON",
    "-DSAMURAI_EMBED_GIT_SHA=OFF",
]
TEST_CMAKE_OPTIONS = [
    "-DBUILD_TESTS=ON",
    "-DSPLIT_TESTS=ON",
    "-DSAMURAI_TESTS_COMPILE_OPTIONS=-O1",
]
# Build directory of the current tree, relative to its root. The reference is
# built under the same relative path in its worktree, so that ccache, with
# CCACHE_BASEDIR set to the root, sees the same command lines.
BUILD_DIR_NAME = {
    "seq": "build-devcheck",
    "mpi": "build-devcheck-mpi",
    "petsc": "build-devcheck-petsc",
}
# Version of the cache layout and of the manifest that identifies a reference.
MANIFEST_FORMAT = 1
# A changed file compiled into more test executables than this, such as
# tests/main.cpp, selects none of them: it is reported instead.
MAX_TARGETS_PER_FILE = 8
# The changed files whose tests verify looks for; the others (demos, docs,
# tools) are left to the kernel of demos and to the CI.
MAPPED_DIRS = ("include/", "tests/")

MPI_ENV = {"FI_PROVIDER": "tcp", "OMP_NUM_THREADS": "1"}

DEFAULT_METRICS = ("total runtime", "ghost update", "mesh adaptation")
# The timers are printed in seconds with three decimals.
TIMER_RESOLUTION = 0.001
# Fewer paired runs than this cannot tell a change from noise.
MIN_PAIRS_FOR_VERDICT = 3
DECIMAL = re.compile(r"\d+\.\d+")
ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")
TIMER_LINE = re.compile(r"^[\s|+`-]*(?P<name>[A-Za-z][^\d\[]*?)\s+(?P<numbers>\d[\d.\s\[\]%]*)")


class DevcheckError(Exception):
    """An error that stops the command, reported without a traceback."""


# --------------------------------------------------------------------------- #
# Configuration                                                                #
# --------------------------------------------------------------------------- #


@dataclass
class Case:
    """A demo run of the kernel, as described in cases.toml."""

    name: str
    target: str
    args: list[str]
    flavour: str = "seq"
    ranks: int | None = None
    tolerance: float = 0.0
    control: bool = False
    env: dict[str, str] = field(default_factory=dict)
    metrics: list[str] = field(default_factory=lambda: list(DEFAULT_METRICS))
    covers: str = ""

    def command(self, binary: Path, out_dir: Path, extra: list[str] | None = None) -> list[str]:
        """Return the command line that runs the case and writes into out_dir."""
        cmd = [str(binary), *self.args, "--path", str(out_dir), *(extra or [])]
        if self.ranks is not None:
            cmd = ["mpiexec", "-n", str(self.ranks), *cmd]
        return cmd

    def environment(self) -> dict[str, str]:
        """Return the environment of a run of the case."""
        env = dict(os.environ)
        if self.flavour == "mpi":
            env.update(MPI_ENV)
        env.update(self.env)
        return env


@dataclass
class TestSpec:
    """A test verify can run: the targets it builds and how it runs them.

    Without a label, each target is run through the CTest tests that call its
    executable, or directly when CTest knows none (the SPLIT_TESTS
    executables). With a label, the CTest tests of that label are run.
    """

    __test__ = False  # not a unittest class

    name: str
    flavour: str = "seq"
    targets: list[str] = field(default_factory=list)
    label: str | None = None

    def __post_init__(self) -> None:
        if not self.targets:
            self.targets = [self.name]


@dataclass
class Area:
    """Files of the library and the tests that check them."""

    paths: list[str]
    tests: list[str]

    def matches(self, filename: str) -> bool:
        """Tell whether filename belongs to the area."""
        return any(filename.startswith(p) for p in self.paths)


@dataclass
class Config:
    """The content of cases.toml."""

    cases: list[Case]
    tests: dict[str, TestSpec]
    areas: list[Area]
    aggregate_targets: list[str] = field(default_factory=list)


def _non_empty_string(v) -> bool:
    return isinstance(v, str) and v != ""


def _strings(v) -> bool:
    return isinstance(v, list) and all(_non_empty_string(x) for x in v)


def _distinct_strings(v) -> bool:
    return _strings(v) and len(v) > 0 and len(set(v)) == len(v)


def _number(v) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)


# The type each field of cases.toml must have, and how an error names it.
FIELD_CHECKS = {
    "string": (_non_empty_string, "a non-empty string"),
    "text": (lambda v: isinstance(v, str), "a string"),
    "strings": (_strings, "a list of non-empty strings"),
    "distinct strings": (_distinct_strings, "a non-empty list of distinct non-empty strings"),
    "bool": (lambda v: isinstance(v, bool), "true or false"),
    "positive int": (
        lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 1,
        "a positive integer",
    ),
    "non-negative number": (lambda v: _number(v) and v >= 0, "a non-negative number"),
    "string map": (
        lambda v: isinstance(v, dict) and all(isinstance(x, str) for x in [*v, *v.values()]),
        "a table of strings",
    ),
}
SCHEMAS = {
    "case": {
        "name": "string",
        "target": "string",
        "args": "strings",
        "flavour": "string",
        "ranks": "positive int",
        "tolerance": "non-negative number",
        "control": "bool",
        "env": "string map",
        "metrics": "distinct strings",
        "covers": "text",
    },
    "test": {
        "name": "string",
        "flavour": "string",
        "targets": "distinct strings",
        "label": "string",
    },
    "area": {"paths": "distinct strings", "tests": "distinct strings"},
}


def _entries(data: dict, key: str, cls: type) -> list:
    """Build the objects of the [[key]] tables, checking the type of every field."""
    schema = SCHEMAS[key]
    entries = data.get(key, [])
    if not isinstance(entries, list):
        raise DevcheckError(f"cases.toml: {key} must be written [[{key}]]")
    objects = []
    for i, entry in enumerate(entries):
        where = f"cases.toml: [[{key}]] #{i + 1}"
        if not isinstance(entry, dict):
            raise DevcheckError(f"{where}: expected a table, not {entry!r}")
        if _non_empty_string(entry.get("name")):
            where += f" ({entry['name']})"
        unknown = set(entry) - set(schema)
        if unknown:
            raise DevcheckError(f"{where}: unknown field(s) {', '.join(sorted(unknown))}")
        for name, value in entry.items():
            check, expected = FIELD_CHECKS[schema[name]]
            if not check(value):
                raise DevcheckError(f"{where}: {name} must be {expected}, not {value!r}")
        try:
            objects.append(cls(**entry))
        except TypeError as e:
            raise DevcheckError(f"{where}: {e}") from None
    return objects


def _validate_case(case: Case, names: set[str]) -> None:
    where = f"cases.toml: case {case.name}"
    if case.name in names:
        raise DevcheckError(f"{where}: duplicate name")
    if case.flavour not in FLAVOURS:
        raise DevcheckError(f"{where}: unknown flavour {case.flavour!r}")
    if case.ranks is not None and case.flavour != "mpi":
        raise DevcheckError(f"{where}: ranks needs the mpi flavour")
    if "total runtime" not in case.metrics:
        raise DevcheckError(f"{where}: metrics must include the total runtime")


def load_config(path: Path = CASES_FILE) -> Config:
    """Read and check cases.toml."""
    try:
        with path.open("rb") as f:
            data = tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise DevcheckError(f"{path}: {e}") from None
    cases = _entries(data, "case", Case)
    names: set[str] = set()
    for case in cases:
        _validate_case(case, names)
        names.add(case.name)

    tests: dict[str, TestSpec] = {}
    for test in _entries(data, "test", TestSpec):
        if test.name in tests:
            raise DevcheckError(f"cases.toml: test {test.name}: duplicate name")
        if test.flavour not in FLAVOURS:
            raise DevcheckError(f"cases.toml: test {test.name}: unknown flavour {test.flavour!r}")
        tests[test.name] = test

    areas = _entries(data, "area", Area)
    for area in areas:
        unknown = [t for t in area.tests if t not in tests]
        if unknown:
            raise DevcheckError(
                f"cases.toml: area {', '.join(area.paths)}: undeclared test(s) {', '.join(unknown)}"
            )
    aggregates = data.get("aggregate_targets", [])
    if not _strings(aggregates):
        raise DevcheckError("cases.toml: aggregate_targets must be a list of non-empty strings")
    unknown = set(data) - {"case", "test", "area", "aggregate_targets"}
    if unknown:
        raise DevcheckError(f"cases.toml: unknown key(s) {', '.join(sorted(unknown))}")
    return Config(cases, tests, areas, list(aggregates))


def stale_area_paths(areas: list[Area], tracked: list[str]) -> list[str]:
    """Return the area paths that match no file of the repository."""
    return [p for area in areas for p in area.paths if not any(f.startswith(p) for f in tracked)]


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #


def log(message: str = "") -> None:
    """Print a progress line at once, even when the output is a pipe."""
    print(message, flush=True)


def git(*args: str, cwd: Path) -> str:
    """Run git in cwd and return its standard output, stripped."""
    result = subprocess.run(["git", *args], cwd=cwd, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise DevcheckError(f"git {' '.join(args)}: {result.stderr.strip()}")
    return result.stdout.strip()


def source_root(path: Path) -> Path:
    """Return the root of the working tree that contains path."""
    return Path(git("rev-parse", "--show-toplevel", cwd=path))


def main_checkout(root: Path) -> Path:
    """Return the main checkout of the repository, where worktree/ lives."""
    common = Path(git("rev-parse", "--path-format=absolute", "--git-common-dir", cwd=root))
    return common.parent


def resolve_sha(ref: str, root: Path) -> str:
    """Return the full SHA of the commit ref names."""
    return git("rev-parse", "--verify", f"{ref}^{{commit}}", cwd=root)


def absolute(path: str) -> Path:
    """Return a path of the command line as an absolute path.

    The demos and the tests run in other directories than the current one, and
    CTest names the executables by absolute paths.
    """
    return Path(path).expanduser().resolve()


def default_cache_dir() -> Path:
    """Return ${XDG_CACHE_HOME:-~/.cache}/samurai-devcheck."""
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "samurai-devcheck"


def fresh_dir(path: Path) -> Path:
    """Empty a directory owned by devcheck, or create it."""
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def elapsed(start: float) -> str:
    """Format the time since start."""
    return f"{time.monotonic() - start:.0f} s"


def flavour_of(args: argparse.Namespace) -> str:
    """Return the flavour the command line asks for."""
    if args.mpi:
        return "mpi"
    if args.petsc:
        return "petsc"
    return "seq"


def flavour_command(flavour: str, command: str = "verify") -> str:
    """Return the devcheck command line of a flavour."""
    return command if flavour == "seq" else f"{command} --{flavour}"


def select_cases(cases: list[Case], flavour: str, names: str | None) -> list[Case]:
    """Keep the cases of the flavour, and of --cases if given."""
    selected = [c for c in cases if c.flavour == flavour]
    if names:
        wanted = [n.strip() for n in names.split(",") if n.strip()]
        unknown = set(wanted) - {c.name for c in selected}
        if unknown:
            raise DevcheckError(f"unknown {flavour} case(s): {', '.join(sorted(unknown))}")
        selected = [c for c in selected if c.name in wanted]
    if not selected:
        raise DevcheckError(f"no case for the {flavour} flavour")
    return selected


# --------------------------------------------------------------------------- #
# Build environment                                                            #
# --------------------------------------------------------------------------- #


def cmake_options(flavour: str, with_tests: bool) -> list[str]:
    """Return the CMake options of a build of the flavour."""
    options = CMAKE_OPTIONS + FLAVOUR_CMAKE_OPTIONS[flavour]
    return options + TEST_CMAKE_OPTIONS if with_tests else options


def compiler_identity() -> dict[str, str]:
    """Return the path and the version of the C++ compiler CMake would pick.

    A fresh CMake configuration takes $CXX, or else c++ from the PATH;
    configure() checks afterwards that CMake picked this one.
    """
    name = os.environ.get("CXX") or "c++"
    path = shutil.which(name)
    if path is None:
        raise DevcheckError(f"no C++ compiler {name!r} on the PATH: activate the conda environment")
    path = os.path.realpath(path)
    result = subprocess.run([path, "--version"], check=False, capture_output=True, text=True)
    lines = result.stdout.splitlines()
    return {"path": path, "version": lines[0].strip() if lines else ""}


def conda_packages_digest(prefix: str) -> str:
    """Return a digest of the packages installed in a conda environment.

    Each package leaves a conda-meta/<name>-<version>-<build>.json file, so an
    update of any of them changes the digest.
    """
    if not prefix:
        return ""
    meta = Path(prefix) / "conda-meta"
    names = sorted(p.name for p in meta.glob("*.json")) if meta.is_dir() else []
    return hashlib.sha256("\n".join(names).encode()).hexdigest()


def environment_manifest(flavour: str, targets: list[str]) -> dict:
    """Return what identifies a build of the targets in this environment."""
    prefix = os.environ.get("CONDA_PREFIX", "")
    return {
        "format": MANIFEST_FORMAT,
        "flavour": flavour,
        "cmake_options": cmake_options(flavour, with_tests=False),
        "targets": sorted(targets),
        "compiler": compiler_identity(),
        "conda_prefix": prefix,
        "conda_packages": conda_packages_digest(prefix),
    }


def manifest_key(manifest: dict) -> str:
    """Return a short digest of a manifest, part of the cache path."""
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:12]


def environment_key(manifest: dict) -> str:
    """Return a digest of the compiler and conda environment of a manifest."""
    return manifest_key({k: manifest[k] for k in ("compiler", "conda_prefix", "conda_packages")})


def manifest_differences(a: dict, b: dict) -> list[str]:
    """Return the fields where two manifests differ."""
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


# --------------------------------------------------------------------------- #
# Build                                                                        #
# --------------------------------------------------------------------------- #


def build_env(root: Path) -> dict[str, str]:
    """Return the environment of a build: ccache paths relative to the root."""
    env = dict(os.environ)
    env.setdefault("CCACHE_BASEDIR", str(root))
    return env


def file_api_query(build_dir: Path) -> Path:
    """Return the CMake file API query that asks for the code model."""
    return build_dir / ".cmake" / "api" / "v1" / "query" / "client-devcheck" / "codemodel-v2"


def cmake_cache_value(build_dir: Path, name: str) -> str | None:
    """Return a variable of CMakeCache.txt, or None."""
    cache = build_dir / "CMakeCache.txt"
    if not cache.exists():
        return None
    prefix = f"{name}:"
    for line in cache.read_text(errors="replace").splitlines():
        if line.startswith(prefix):
            return line.split("=", 1)[1]
    return None


def configure(root: Path, build_dir: Path, flavour: str, with_tests: bool, manifest: dict) -> None:
    """Configure build_dir for the flavour and the environment, unless it already is."""
    stamp = build_dir / "devcheck-configure.json"
    options = cmake_options(flavour, with_tests)
    wanted = {"source": str(root), "options": options, "environment": environment_key(manifest)}
    configured = stamp.exists() and (build_dir / "build.ninja").exists()
    if configured and json.loads(stamp.read_text()) == wanted and code_model_reply(build_dir):
        return
    build_dir.mkdir(parents=True, exist_ok=True)
    if configured and json.loads(stamp.read_text()).get("environment") != wanted["environment"]:
        # Another compiler or another environment: CMake keeps the compiler of
        # its cache, so start from an empty one.
        (build_dir / "CMakeCache.txt").unlink(missing_ok=True)
        shutil.rmtree(build_dir / "CMakeFiles", ignore_errors=True)
    query = file_api_query(build_dir)
    query.parent.mkdir(parents=True, exist_ok=True)
    query.touch()
    log_file = build_dir / "devcheck-configure.log"
    with log_file.open("w") as f:
        cmd = ["cmake", "-S", str(root), "-B", str(build_dir), *options]
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=False)
    if result.returncode != 0:
        tail = "\n".join(log_file.read_text(errors="replace").splitlines()[-20:])
        raise DevcheckError(f"configuration failed, see {log_file}:\n{tail}")
    picked = cmake_cache_value(build_dir, "CMAKE_CXX_COMPILER")
    expected = manifest["compiler"]["path"]
    if picked is not None and os.path.realpath(picked) != expected:
        raise DevcheckError(
            f"CMake picked the compiler {picked} in {build_dir}, devcheck expected {expected}: "
            "set CXX to the compiler of the environment"
        )
    stamp.write_text(json.dumps(wanted))


def build_targets(root: Path, build_dir: Path, targets: list[str], jobs: int) -> None:
    """Build the targets with ninja; its output goes to devcheck-build.log."""
    if not targets:
        return
    cmd = ["ninja", "-C", str(build_dir), f"-j{int(jobs)}", *targets]
    log_file = build_dir / "devcheck-build.log"
    log(f"  {' '.join(cmd)}  (output in {log_file})")
    with log_file.open("w") as f:
        result = subprocess.run(
            cmd, env=build_env(root), stdout=f, stderr=subprocess.STDOUT, check=False
        )
    if result.returncode != 0:
        lines = log_file.read_text(errors="replace").splitlines()
        errors = [line for line in lines if "error" in line or line.startswith("FAILED")]
        raise DevcheckError("build failed:\n" + "\n".join((errors or lines)[-20:]))


def find_binary(build_dir: Path, target: str) -> Path:
    """Return the executable a target produced in build_dir."""
    for path in build_dir.rglob(target):
        if "CMakeFiles" not in path.parts and path.is_file() and os.access(path, os.X_OK):
            return path
    raise DevcheckError(f"no executable {target} in {build_dir}")


# --------------------------------------------------------------------------- #
# What the build defines: CMake code model and CTest tests                     #
# --------------------------------------------------------------------------- #


@dataclass
class BuildModel:
    """The targets of a configured build, their sources and their tests."""

    targets: set[str]
    # Executable targets: path of the executable, and sources relative to the root.
    artifacts: dict[str, Path]
    sources: dict[str, set[str]]
    # CTest tests: name and the command they run.
    ctest: dict[str, list[str]]

    def targets_of(self, source: str) -> list[str]:
        """Return the executable targets that compile a source file."""
        return sorted(t for t, files in self.sources.items() if source in files)

    def ctest_tests_of(self, target: str) -> list[str]:
        """Return the CTest tests that run the executable of a target."""
        artifact = self.artifacts.get(target)
        if artifact is None:
            return []
        return sorted(
            name for name, cmd in self.ctest.items() if any(Path(a) == artifact for a in cmd)
        )


def code_model_reply(build_dir: Path) -> Path | None:
    """Return the last index file of the CMake file API, if any."""
    reply = build_dir / ".cmake" / "api" / "v1" / "reply"
    indices = sorted(reply.glob("index-*.json")) if reply.is_dir() else []
    return indices[-1] if indices else None


def read_build_model(root: Path, build_dir: Path) -> BuildModel:
    """Read the code model of the CMake file API and the CTest test list."""
    index_file = code_model_reply(build_dir)
    if index_file is None:
        raise DevcheckError(f"no CMake file API reply in {build_dir}: configure it again")
    reply = index_file.parent
    index = json.loads(index_file.read_text())
    codemodel = next(
        (r for r in index["reply"]["client-devcheck"].values() if r.get("kind") == "codemodel"),
        None,
    )
    if codemodel is None:
        raise DevcheckError(f"no code model in {index_file}")
    model = json.loads((reply / codemodel["jsonFile"]).read_text())
    targets: set[str] = set()
    artifacts: dict[str, Path] = {}
    sources: dict[str, set[str]] = {}
    for entry in model["configurations"][0]["targets"]:
        targets.add(entry["name"])
        target = json.loads((reply / entry["jsonFile"]).read_text())
        if target.get("type") != "EXECUTABLE":
            continue
        artifact = Path(target["artifacts"][0]["path"])
        artifacts[entry["name"]] = artifact if artifact.is_absolute() else build_dir / artifact
        files = set()
        for source in target.get("sources", []):
            path = Path(source["path"])
            if path.is_absolute():
                try:
                    path = path.relative_to(root)
                except ValueError:
                    continue
            files.add(path.as_posix())
        sources[entry["name"]] = files

    result = subprocess.run(
        ["ctest", "--test-dir", str(build_dir), "--show-only=json-v1"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise DevcheckError(f"ctest --show-only failed in {build_dir}: {result.stderr.strip()}")
    ctest = {t["name"]: t.get("command", []) for t in json.loads(result.stdout).get("tests", [])}
    return BuildModel(targets, artifacts, sources, ctest)


# --------------------------------------------------------------------------- #
# Runs and comparisons                                                         #
# --------------------------------------------------------------------------- #


def run_case(case: Case, binary: Path, out_dir: Path, extra: list[str] | None = None) -> str:
    """Run a case in its own empty directory and return its output."""
    # The run happens in out_dir: a relative path would no longer name the files.
    binary, out_dir = binary.resolve(), out_dir.resolve()
    fresh_dir(out_dir)
    cmd = case.command(binary, out_dir, extra)
    result = subprocess.run(
        cmd, cwd=out_dir, env=case.environment(), check=False, capture_output=True, text=True
    )
    (out_dir / "devcheck-stdout.txt").write_text(result.stdout + result.stderr)
    if result.returncode != 0:
        tail = "\n".join((result.stdout + result.stderr).splitlines()[-15:])
        raise DevcheckError(
            f"case {case.name} failed ({result.returncode}): {' '.join(cmd)}\n{tail}"
        )
    return result.stdout


def h5_files(directory: Path) -> set[str]:
    """Return the .h5 files under directory, relative to it."""
    return {str(p.relative_to(directory)) for p in directory.rglob("*.h5")}


def compare_outputs(case: Case, ref_dir: Path, cur_dir: Path) -> tuple[int, int, list[str]]:
    """Compare the .h5 files of two runs with h5diff: structure and values.

    Return the number of files, the number of matching ones and the differences.
    """
    ref_files, cur_files = h5_files(ref_dir), h5_files(cur_dir)
    differences = [f"{name} (missing)" for name in sorted(ref_files - cur_files)]
    differences += [f"{name} (new)" for name in sorted(cur_files - ref_files)]
    identical = 0
    for name in sorted(ref_files & cur_files):
        cmd = ["h5diff", "-d", repr(case.tolerance), str(ref_dir / name), str(cur_dir / name)]
        result = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if result.returncode == 0:
            identical += 1
        elif result.returncode == 1:
            # h5diff prints "<n> differences found" once per differing dataset.
            count = [
                int(line.split()[0])
                for line in result.stdout.splitlines()
                if line.strip().endswith(" differences found") and line.split()[0].isdigit()
            ]
            detail = f"{sum(count)} values" if count else "structure"
            differences.append(f"{name} ({detail})")
        else:
            differences.append(
                f"{name} (h5diff error: {result.stderr.strip() or result.stdout.strip()})"
            )
    return len(ref_files | cur_files), identical, differences


# --------------------------------------------------------------------------- #
# Reference cache                                                              #
# --------------------------------------------------------------------------- #


class Reference:
    """The binaries and outputs of a reference commit in the cache.

    It lives in <cache>/<sha>/<flavour>-<manifest key>/, so that the builds of
    one commit in several environments do not replace each other.
    """

    def __init__(self, cache_dir: Path, sha: str, manifest: dict):
        self.sha = sha
        self.flavour = manifest["flavour"]
        self.manifest = manifest
        self.dir = cache_dir / sha / f"{self.flavour}-{manifest_key(manifest)}"
        self.bin_dir = self.dir / "bin"
        self.out_dir = self.dir / "outputs"
        self.meta_file = self.dir / "meta.json"

    @staticmethod
    def latest(cache_dir: Path, flavour: str) -> str | None:
        """Return the SHA of the last reference built for the flavour."""
        path = cache_dir / f"latest-{flavour}"
        return path.read_text().strip() if path.exists() else None

    def set_latest(self, cache_dir: Path) -> None:
        """Make this reference the default one of its flavour."""
        (cache_dir / f"latest-{self.flavour}").write_text(self.sha + "\n")

    def meta(self) -> dict:
        """Return what build-ref recorded about the reference."""
        return json.loads(self.meta_file.read_text()) if self.meta_file.exists() else {}

    def is_complete(self) -> bool:
        """Tell whether build-ref finished, for this manifest and every target."""
        meta = self.meta()
        return meta.get("manifest") == self.manifest and all(
            (self.bin_dir / t).exists() for t in self.manifest["targets"]
        )

    def others(self, cache_dir: Path) -> list[dict]:
        """Return the manifests of the other builds of this commit and flavour."""
        manifests = []
        for meta_file in sorted((cache_dir / self.sha).glob(f"{self.flavour}-*/meta.json")):
            manifest = json.loads(meta_file.read_text()).get("manifest")
            if manifest and manifest != self.manifest:
                manifests.append(manifest)
        return manifests

    def binary(self, target: str) -> Path:
        """Return the cached binary of a target."""
        path = self.bin_dir / target
        if not path.exists():
            raise DevcheckError(
                f"the reference {self.sha[:10]} has no {target}: run build-ref again with --force"
            )
        return path

    def outputs(self, case: Case) -> Path:
        """Return the reference outputs of a case, running it again if they are stale."""
        out = self.out_dir / case.name
        command_file = self.out_dir / f"{case.name}.json"
        wanted = {"args": case.args, "ranks": case.ranks, "env": case.env}
        if not command_file.exists() or json.loads(command_file.read_text()) != wanted:
            log(f"  reference run of {case.name}")
            run_case(case, self.binary(case.target), out)
            command_file.write_text(json.dumps(wanted))
        return out


def flavour_targets(config: Config, flavour: str) -> list[str]:
    """Return the demo targets of every case of the flavour."""
    return sorted({c.target for c in config.cases if c.flavour == flavour})


def find_reference(args: argparse.Namespace, root: Path, config: Config, flavour: str) -> Reference:
    """Return the reference of --ref, or the last one built, for this environment."""
    cache_dir = absolute(args.cache_dir)
    if args.ref:
        sha = resolve_sha(args.ref, root)
    else:
        sha = Reference.latest(cache_dir, flavour)
        if sha is None:
            raise DevcheckError(f"no {flavour} reference in {cache_dir}: run build-ref first")
    ref = Reference(cache_dir, sha, environment_manifest(flavour, flavour_targets(config, flavour)))
    rebuild = (
        f"python tools/devcheck/devcheck.py {flavour_command(flavour, 'build-ref')} {sha[:10]}"
    )
    if not ref.is_complete():
        others = ref.others(cache_dir)
        if others:
            fields = sorted({f for m in others for f in manifest_differences(m, ref.manifest)})
            raise DevcheckError(
                f"the {flavour} reference {sha[:10]} was built in another environment "
                f"(differs in: {', '.join(fields)}): its results would not be comparable; "
                f"run `{rebuild}` from this one"
            )
        raise DevcheckError(
            f"no {flavour} reference for {sha[:10]} in {cache_dir}: run `{rebuild}`"
        )
    log(f"reference: {sha[:10]} ({ref.meta().get('ref', '?')}), {flavour} build")
    return ref


def cmd_build_ref(args: argparse.Namespace) -> int:
    """Build and run the kernel at a reference commit, and cache the results."""
    start = time.monotonic()
    root = source_root(Path.cwd())
    flavour = flavour_of(args)
    config = load_config()
    cases = select_cases(config.cases, flavour, None)
    cache_dir = absolute(args.cache_dir)
    sha = resolve_sha(args.ref, root)
    ref = Reference(cache_dir, sha, environment_manifest(flavour, flavour_targets(config, flavour)))
    targets = ref.manifest["targets"]
    log(f"reference {args.ref} = {sha[:10]}, {flavour} build, targets: {' '.join(targets)}")

    if ref.is_complete() and not args.force:
        log(f"binaries already in {ref.dir}")
    else:
        if ref.dir.exists():
            shutil.rmtree(ref.dir)
        build_reference(root, ref, args)
        ref.meta_file.write_text(
            json.dumps(
                {
                    "sha": sha,
                    "ref": args.ref,
                    "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "manifest": ref.manifest,
                },
                indent=2,
            )
        )

    ref.out_dir.mkdir(parents=True, exist_ok=True)
    for case in cases:
        ref.outputs(case)
    ref.set_latest(cache_dir)
    log(f"reference ready in {ref.dir} ({elapsed(start)})")
    return 0


def build_reference(root: Path, ref: Reference, args: argparse.Namespace) -> None:
    """Build the targets at the reference commit in a temporary worktree."""
    checkout = main_checkout(root)
    worktree = checkout / "worktree" / f"devcheck-ref-{ref.sha[:10]}"
    if worktree.exists():
        raise DevcheckError(
            f"{worktree} already exists (an interrupted build-ref?): "
            f"remove it with `git worktree remove --force {worktree}`"
        )
    log(f"  git worktree add --detach {worktree} {ref.sha[:10]}")
    git("worktree", "add", "--detach", str(worktree), ref.sha, cwd=checkout)
    try:
        build_dir = worktree / BUILD_DIR_NAME[ref.flavour]
        targets = ref.manifest["targets"]
        start = time.monotonic()
        configure(worktree, build_dir, ref.flavour, False, ref.manifest)
        build_targets(worktree, build_dir, targets, args.jobs or len(targets))
        log(f"  built in {elapsed(start)}")
        fresh_dir(ref.bin_dir)
        for target in targets:
            shutil.copy2(find_binary(build_dir, target), ref.bin_dir / target)
    finally:
        # The build directory is ignored by git, so the worktree is clean and
        # `git worktree remove` deletes it with its build.
        log(f"  git worktree remove {worktree}")
        try:
            git("worktree", "remove", str(worktree), cwd=checkout)
        except DevcheckError as e:
            log(f"warning: could not remove {worktree}: {e}")


# --------------------------------------------------------------------------- #
# verify: test selection                                                       #
# --------------------------------------------------------------------------- #


@dataclass
class Change:
    """A file changed since the reference."""

    path: str
    deleted: bool = False


@dataclass
class Selection:
    """The tests a change selects, and what the selection leaves out."""

    tests: list[TestSpec] = field(default_factory=list)
    # Declared tests of another flavour, which this build cannot run.
    other_flavour: list[TestSpec] = field(default_factory=list)
    # Changed files of MAPPED_DIRS that select no test, with the reason.
    unmapped: list[tuple[str, str]] = field(default_factory=list)

    def add(self, test: TestSpec, flavour: str) -> None:
        """Add a test once, to the tests of the flavour or to the others."""
        bucket = self.tests if test.flavour == flavour else self.other_flavour
        if all(t.name != test.name for t in bucket):
            bucket.append(test)


def changed_files(root: Path, sha: str) -> list[Change]:
    """Return the files changed since sha, committed or not, and the new ones."""
    changes: dict[str, Change] = {}
    for line in git("diff", "--name-status", "--no-renames", sha, cwd=root).splitlines():
        if not line.strip():
            continue
        status, path = line.split("\t", 1)
        changes[path] = Change(path, deleted=status.startswith("D"))
    for path in git("ls-files", "--others", "--exclude-standard", cwd=root).splitlines():
        if path:
            changes[path] = Change(path)
    return [changes[p] for p in sorted(changes)]


def select_tests(
    config: Config, changes: list[Change], model: BuildModel, flavour: str
) -> Selection:
    """Map the changed files to the tests of their areas and to the test executables that compile them."""
    selection = Selection()
    aggregates = set(config.aggregate_targets)
    for change in changes:
        # A test file compiled into test executables selects them; the areas
        # cover the other files, such as the helpers of tests/mpi/.
        targets = []
        if change.path.startswith("tests/") and not change.deleted:
            targets = [t for t in model.targets_of(change.path) if t not in aggregates]
        if len(targets) > MAX_TARGETS_PER_FILE:
            selection.unmapped.append(
                (change.path, f"compiled into {len(targets)} test executables: run the full suite")
            )
            continue
        for target in targets:
            selection.add(config.tests.get(target) or TestSpec(target, flavour), flavour)
        if targets:
            continue
        areas = [a for a in config.areas if a.matches(change.path)]
        for area in areas:
            for name in area.tests:
                selection.add(config.tests[name], flavour)
        if not areas and change.path.startswith(MAPPED_DIRS):
            if change.deleted:
                reason = "deleted, in no area"
            elif change.path.startswith("tests/"):
                reason = f"in no area, and no test executable of the {flavour} build lists it as a source"
            else:
                reason = "in no area"
            selection.unmapped.append((change.path, reason))
    return selection


def requested_tests(config: Config, tests: str, flavour: str) -> list[str]:
    """Return the names of --tests, refusing a declared test of another flavour.

    It needs no build, so verify calls it before building anything.
    """
    names = [t.strip() for t in tests.split(",") if t.strip()]
    if not names:
        raise DevcheckError(f"--tests {tests!r} names no test: use --no-tests to run none")
    for name in names:
        test = config.tests.get(name)
        if test is not None and test.flavour != flavour:
            raise DevcheckError(
                f"test {name} needs the {test.flavour} build: "
                f"run `{flavour_command(test.flavour)} --tests {name}`"
            )
    return names


def tests_from_names(
    config: Config, names: list[str], model: BuildModel, flavour: str
) -> Selection:
    """Resolve the names of requested_tests(): declared tests, or executable targets of the build."""
    selection = Selection()
    for name in names:
        if name in config.tests:
            selection.add(config.tests[name], flavour)
        elif name in model.artifacts:
            selection.add(TestSpec(name, flavour), flavour)
        else:
            raise DevcheckError(
                f"unknown test {name}: neither a test of cases.toml nor an executable target of the {flavour} build"
            )
    return selection


def check_declared_targets(tests: list[TestSpec], model: BuildModel, flavour: str) -> None:
    """Fail early when cases.toml names a target the build does not define."""
    for test in tests:
        missing = [t for t in test.targets if t not in model.targets]
        if missing:
            raise DevcheckError(
                f"cases.toml: test {test.name} needs target(s) {', '.join(missing)}, "
                f"which the {flavour} build does not define"
            )


# --------------------------------------------------------------------------- #
# verify: runs                                                                 #
# --------------------------------------------------------------------------- #


def ctest_command(build_dir: Path, jobs: int, *selector: str) -> list[str]:
    """Return a CTest command line."""
    return [
        "ctest",
        "--test-dir",
        str(build_dir),
        *selector,
        "--output-on-failure",
        f"-j{int(jobs)}",
    ]


def test_commands(test: TestSpec, model: BuildModel, build_dir: Path, jobs: int) -> list[list[str]]:
    """Return the command lines that run a test."""
    if test.label:
        return [ctest_command(build_dir, jobs, "-L", f"^{re.escape(test.label)}$")]
    commands = []
    for target in test.targets:
        names = model.ctest_tests_of(target)
        if names:
            pattern = "^(" + "|".join(re.escape(n) for n in names) + ")$"
            commands.append(ctest_command(build_dir, jobs, "-R", pattern))
        elif target in model.artifacts:
            commands.append([str(model.artifacts[target])])
    if not commands:
        raise DevcheckError(
            f"test {test.name}: none of {', '.join(test.targets)} is an executable or a CTest test"
        )
    return commands


def run_tests(
    root: Path, build_dir: Path, tests: list[TestSpec], model: BuildModel, jobs: int
) -> list[str]:
    """Build and run the tests, and return those that failed."""
    build_targets(root, build_dir, sorted({t for test in tests for t in test.targets}), jobs)
    failed = []
    for test in tests:
        start = time.monotonic()
        env = dict(os.environ, **MPI_ENV) if test.flavour == "mpi" else None
        outputs, returncode = [], 0
        for cmd in test_commands(test, model, build_dir, jobs):
            result = subprocess.run(
                cmd, cwd=build_dir, env=env, check=False, capture_output=True, text=True
            )
            outputs.append(result.stdout + result.stderr)
            returncode = returncode or result.returncode
        output = "\n".join(outputs)
        summary = [
            line.strip()
            for line in output.splitlines()
            if "PASSED" in line or "FAILED" in line or "tests passed" in line
        ]
        status = "ok" if returncode == 0 else "FAILED"
        log(f"  {test.name:<40} {status:<7} {elapsed(start):>6}  {summary[0] if summary else ''}")
        if returncode != 0:
            failed.append(test.name)
            log("\n".join("    " + line for line in output.splitlines()[-30:]))
    return failed


def cmd_verify(args: argparse.Namespace) -> int:
    """Build the current tree, compare its outputs with the reference and run the tests."""
    start = time.monotonic()
    root = source_root(Path.cwd())
    flavour = flavour_of(args)
    config = load_config()
    cases = select_cases(config.cases, flavour, args.cases)
    ref = find_reference(args, root, config, flavour)
    build_dir = absolute(args.build_dir) if args.build_dir else root / BUILD_DIR_NAME[flavour]
    names = requested_tests(config, args.tests, flavour) if args.tests is not None else []

    log(f"build of the current tree in {build_dir}")
    phase = time.monotonic()
    configure(root, build_dir, flavour, True, ref.manifest)
    targets = sorted({c.target for c in cases})
    build_targets(root, build_dir, targets, args.jobs or len(targets))
    log(f"  built in {elapsed(phase)}")

    selection = Selection()
    model: BuildModel | None = None
    if not args.no_tests:
        model = read_build_model(root, build_dir)
        if args.tests is not None:
            selection = tests_from_names(config, names, model, flavour)
        else:
            stale = stale_area_paths(config.areas, git("ls-files", cwd=root).splitlines())
            if stale:
                log(f"warning: cases.toml: area path(s) matching no file: {', '.join(stale)}")
            changes = changed_files(root, ref.sha)
            selection = select_tests(config, changes, model, flavour)
            log(
                f"{len(changes)} file(s) changed since the reference; "
                f"tests: {', '.join(t.name for t in selection.tests) or 'none'}"
            )
        check_declared_targets(selection.tests, model, flavour)
        for t in selection.other_flavour:
            log(f"note: {t.name} needs the {t.flavour} build: run `{flavour_command(t.flavour)}`")

    phase = time.monotonic()
    runs_dir = build_dir / "devcheck-runs"
    failures = 0
    log(f"\n{'case':<24} {'files':>5} {'identical':>9}  differences")
    for case in cases:
        ref_out = ref.outputs(case)
        cur_out = runs_dir / case.name
        try:
            run_case(case, find_binary(build_dir, case.target), cur_out)
        except DevcheckError as e:
            log(f"{case.name:<24} run failed: {e}")
            failures += 1
            continue
        n, identical, differences = compare_outputs(case, ref_out, cur_out)
        tolerance = f" (tolerance {case.tolerance:g})" if case.tolerance else ""
        log(
            f"{case.name:<24} {n:>5} {identical:>9}  {'none' if not differences else ''}{tolerance}"
        )
        for d in differences:
            log(f"{'':<42}{d}")
        if differences or n == 0:
            failures += 1
    log(f"cases run and compared in {elapsed(phase)}")

    failed_tests: list[str] = []
    if selection.tests and model is not None:
        log(f"\ntests ({args.test_jobs} build jobs)")
        phase = time.monotonic()
        failed_tests = run_tests(root, build_dir, selection.tests, model, args.test_jobs)
        log(f"tests built and run in {elapsed(phase)}")

    if selection.unmapped:
        log("\npartial verification: these changed files select no test")
        for path, reason in selection.unmapped:
            log(f"  {path}  ({reason})")
    log(
        f"\nverify: {failures} case(s) differ or failed, {len(selection.tests)} test(s) run, "
        f"{len(failed_tests)} failed, {len(selection.unmapped)} changed file(s) without test ({elapsed(start)})"
    )
    return 1 if failures or failed_tests else 0


# --------------------------------------------------------------------------- #
# perf                                                                         #
# --------------------------------------------------------------------------- #


def parse_timers(
    output: str, metrics: list[str] | tuple[str, ...] = DEFAULT_METRICS
) -> dict[str, float]:
    """Return the timers of metrics found in the --timers table of a run.

    A timer that appears at several depths of the tree, such as the ghost
    update, is summed. In the MPI layout (min, max, average), the maximum over
    the processes is taken. A timer absent from the table is absent from the
    result.
    """
    values: dict[str, float] = {}
    in_table = False
    for raw in output.splitlines():
        line = ANSI_ESCAPE.sub("", raw)
        if line.strip() == "Timers":
            in_table = True
            values.clear()
            continue
        if not in_table:
            continue
        match = TIMER_LINE.match(line)
        if not match:
            continue
        name = match.group("name").strip()
        if name.startswith("total runtime"):
            name = "total runtime"
        if name not in metrics:
            continue
        # The seconds are the decimal numbers; the ranks "[r]" and the
        # percentages "12.3%" are not.
        numbers = [float(t) for t in match.group("numbers").split() if DECIMAL.fullmatch(t)]
        if not numbers:
            continue
        mpi_layout = "[" in match.group("numbers")
        seconds = numbers[1] if mpi_layout and len(numbers) >= 2 else numbers[0]
        if name == "total runtime":
            # The footer repeats the total runtime of the first line.
            values.setdefault(name, seconds)
        else:
            values[name] = values.get(name, 0.0) + seconds
    return values


@dataclass
class Comparison:
    """The change of one timer of one case between the reference and the current tree."""

    case: str
    metric: str
    ref_median: float
    cur_median: float
    # Median, minimum and maximum of the paired changes cur / ref - 1, in percent;
    # None when the reference is below the resolution of the timers.
    change: float | None
    low: float | None
    high: float | None
    verdict: str


def compare_timers(
    case: Case, ref_runs: list[dict[str, float]], cur_runs: list[dict[str, float]], threshold: float
) -> list[Comparison]:
    """Compare the timers of the paired runs of a case.

    A change above the threshold is "slower" or "faster" when every pair
    agrees on its sign, and "unsure" otherwise or with fewer than
    MIN_PAIRS_FOR_VERDICT pairs.
    """
    if len(ref_runs) != len(cur_runs) or not ref_runs:
        raise DevcheckError(
            f"{case.name}: {len(ref_runs)} reference and {len(cur_runs)} current runs"
        )
    comparisons = []
    for metric in case.metrics:
        for side, runs in (("reference", ref_runs), ("current", cur_runs)):
            for i, run in enumerate(runs):
                if metric not in run:
                    raise DevcheckError(
                        f"{case.name}: no {metric!r} timer in run {i + 1} of the {side} binary; "
                        "list the timers of this case in its metrics field of cases.toml"
                    )
        ref_values = [r[metric] for r in ref_runs]
        cur_values = [r[metric] for r in cur_runs]
        ref_median, cur_median = statistics.median(ref_values), statistics.median(cur_values)
        if min(ref_values) < TIMER_RESOLUTION:
            comparisons.append(
                Comparison(case.name, metric, ref_median, cur_median, None, None, None, "n/a")
            )
            continue
        changes = [100.0 * (c / r - 1.0) for r, c in zip(ref_values, cur_values, strict=True)]
        change = statistics.median(changes)
        low, high = min(changes), max(changes)
        verdict = ""
        if abs(change) > threshold:
            agree = low > 0 or high < 0
            if agree and len(changes) >= MIN_PAIRS_FOR_VERDICT:
                verdict = "slower" if change > 0 else "faster"
            else:
                verdict = "unsure"
        comparisons.append(
            Comparison(case.name, metric, ref_median, cur_median, change, low, high, verdict)
        )
    return comparisons


def power_check(args: argparse.Namespace) -> None:
    """Remind that timings on battery mean nothing, and ask for a confirmation."""
    log("perf: timings taken on battery power are not comparable; plug a laptop in.")
    if args.yes:
        return
    if not sys.stdin.isatty():
        raise DevcheckError("no terminal to confirm the power supply: pass --yes")
    answer = input("Is the machine on mains power and otherwise idle? [y/N] ")
    if answer.strip().lower() not in ("y", "yes"):
        raise DevcheckError("perf cancelled")


def report_perf(cases: list[Case], comparisons: list[Comparison], args: argparse.Namespace) -> None:
    """Print the comparison table and its reading."""
    log(f"\nmedians of {args.repeat} runs per side; change: median of the paired ratios cur / ref")
    if args.repeat < MIN_PAIRS_FOR_VERDICT:
        rule = f"never conclusive with fewer than {MIN_PAIRS_FOR_VERDICT} pairs: every change is unsure"
    else:
        chance = 100 * 2 ** (1 - args.repeat)
        rule = f"when all {args.repeat} pairs agree (chance {chance:.0f} % without a real change)"
    log(f"range: smallest and largest paired change; flagged above {args.threshold:g} % {rule}\n")
    log(
        f"{'case':<24} {'timer':<16} {'ref (s)':>9} {'cur (s)':>9} {'change':>8} {'range':>17}  verdict"
    )
    for c in comparisons:
        if c.change is None:
            numbers = f"{'n/a':>8} {'':>17}  below the {TIMER_RESOLUTION * 1000:g} ms resolution"
        else:
            numbers = f"{c.change:>+7.1f}% [{c.low:>+6.1f}, {c.high:>+6.1f}]%  {c.verdict}"
        log(f"{c.case:<24} {c.metric:<16} {c.ref_median:>9.3f} {c.cur_median:>9.3f} {numbers}")
    log()

    control = [c for c in cases if c.control]
    if not control:
        log("no control case among the selected cases: the drift of the machine is not measured")
    for case in control:
        total = next(c for c in comparisons if c.case == case.name and c.metric == "total runtime")
        if total.verdict in ("slower", "faster", "unsure"):
            log(
                f"note: the control case {case.name} moved too ({total.change:+.1f} %): either the "
                "change affects it, or the machine drifted; compare its range with the others"
            )
    significant = [c for c in comparisons if c.verdict in ("slower", "faster")]
    unsure = [c for c in comparisons if c.verdict == "unsure"]
    for c in significant:
        log(f"{c.verdict}: {c.case} {c.metric} {c.change:+.1f} %")
    for c in unsure:
        log(
            f"unsure: {c.case} {c.metric} {c.change:+.1f} % (range {c.low:+.1f} to {c.high:+.1f} %)"
        )
    if not significant and not unsure:
        log(f"no change above {args.threshold:g} %")


def cmd_perf(args: argparse.Namespace) -> int:
    """Compare the timers of the reference and of the current binaries."""
    root = source_root(Path.cwd())
    flavour = flavour_of(args)
    config = load_config()
    cases = select_cases(config.cases, flavour, args.cases)
    ref = find_reference(args, root, config, flavour)
    build_dir = absolute(args.build_dir) if args.build_dir else root / BUILD_DIR_NAME[flavour]
    power_check(args)

    # The same configuration as verify, which shares this build directory:
    # configuring without the tests would reconfigure it at every switch
    # between the two commands. The test options only apply under tests/, so
    # the demos compile as in the reference build.
    configure(root, build_dir, flavour, True, ref.manifest)
    targets = sorted({c.target for c in cases})
    build_targets(root, build_dir, targets, args.jobs or len(targets))

    start = time.monotonic()
    runs_dir = build_dir / "devcheck-perf"
    samples: dict[tuple[str, str], list[dict[str, float]]] = {}
    binaries = {
        "ref": {c.name: ref.binary(c.target) for c in cases},
        "cur": {c.name: find_binary(build_dir, c.target) for c in cases},
    }
    for rep in range(args.repeat):
        # Alternate the order so that a drift of the machine weighs on both sides.
        order = ("ref", "cur") if rep % 2 == 0 else ("cur", "ref")
        for case in cases:
            for side in order:
                output = run_case(
                    case, binaries[side][case.name], runs_dir / f"{case.name}-{side}", ["--timers"]
                )
                samples.setdefault((case.name, side), []).append(parse_timers(output, case.metrics))
        log(f"  repetition {rep + 1}/{args.repeat} done ({elapsed(start)})")

    comparisons = []
    for case in cases:
        comparisons += compare_timers(
            case, samples[(case.name, "ref")], samples[(case.name, "cur")], args.threshold
        )
    log(f"\nref = {ref.sha[:10]}")
    report_perf(cases, comparisons, args)
    log(f"perf done in {elapsed(start)}")
    return 0


# --------------------------------------------------------------------------- #
# list and command line                                                        #
# --------------------------------------------------------------------------- #


def cmd_list(args: argparse.Namespace) -> int:
    """Print the cases, the tests and the areas of cases.toml."""
    config = load_config()
    log(f"{'case':<24} {'flavour':<7} {'ranks':>5}  command / covers")
    for case in config.cases:
        ranks = str(case.ranks) if case.ranks else "-"
        log(f"{case.name:<24} {case.flavour:<7} {ranks:>5}  {case.target} {' '.join(case.args)}")
        log(f"{'':<40}{case.covers}{'  [control]' if case.control else ''}")
    log("\ntest -> targets")
    for test in config.tests.values():
        how = f"CTest label {test.label}" if test.label else "executables or their CTest tests"
        log(f"{test.name:<32} {test.flavour:<6} {', '.join(test.targets)} ({how})")
    log("\narea -> tests")
    for area in config.areas:
        log(f"{', '.join(area.paths)}\n    -> {', '.join(area.tests)}")
    return 0


def positive_int(text: str) -> int:
    """argparse type: an integer of at least 1."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1: {value}")
    return value


def non_negative_float(text: str) -> float:
    """argparse type: a finite number of at least 0."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError(f"must be a finite number of at least 0: {text}")
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        prog="devcheck.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--cache-dir",
        default=str(default_cache_dir()),
        help="cache of the references (default: %(default)s)",
    )
    flavour = common.add_mutually_exclusive_group()
    flavour.add_argument("--mpi", action="store_true", help="MPI build and cases (samurai-mpi-env)")
    flavour.add_argument(
        "--petsc",
        action="store_true",
        help="PETSc build and cases (samurai-env with petsc and pkg-config installed)",
    )
    common.add_argument(
        "--jobs", "-j", type=positive_int, help="build jobs for the demos (default: one per demo)"
    )

    p = sub.add_parser(
        "build-ref", parents=[common], help="build and run the kernel at a reference commit"
    )
    p.add_argument("ref", nargs="?", default="HEAD", help="reference commit (default: HEAD)")
    p.add_argument("--force", action="store_true", help="rebuild a reference already in the cache")
    p.set_defaults(func=cmd_build_ref)

    current = argparse.ArgumentParser(add_help=False)
    current.add_argument("--ref", help="reference commit (default: the last one built)")
    current.add_argument(
        "--build-dir", help="build directory of the current tree (default: build-devcheck*)"
    )
    current.add_argument(
        "--cases", help="comma-separated cases to run (default: all of the flavour)"
    )

    p = sub.add_parser(
        "verify", parents=[common, current], help="compare the outputs with the reference"
    )
    tests = p.add_mutually_exclusive_group()
    tests.add_argument(
        "--tests",
        help="comma-separated tests of cases.toml or test targets of the build, instead of those of the change",
    )
    tests.add_argument("--no-tests", action="store_true", help="run no test")
    p.add_argument(
        "--test-jobs",
        type=positive_int,
        default=4,
        help="build jobs for the tests (default: %(default)s)",
    )
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser(
        "perf", parents=[common, current], help="compare the timers with the reference"
    )
    p.add_argument(
        "--repeat", "-n", type=positive_int, default=5, help="runs per side (default: %(default)s)"
    )
    p.add_argument(
        "--threshold",
        type=non_negative_float,
        default=3.0,
        help="report a change above this percentage (default: %(default)s)",
    )
    p.add_argument(
        "--yes", "-y", action="store_true", help="do not ask to confirm the power supply"
    )
    p.set_defaults(func=cmd_perf)

    p = sub.add_parser("list", help="print the cases, the tests and the areas")
    p.set_defaults(func=cmd_list)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the command of the command line."""
    args = parse_args(argv)
    try:
        return args.func(args)
    except DevcheckError as e:
        print(f"devcheck: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("devcheck: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
