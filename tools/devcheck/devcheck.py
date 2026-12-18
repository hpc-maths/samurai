#!/usr/bin/env python3
"""Check a change of samurai on a small kernel of demos and tests.

A full build of samurai takes too long for the edit, compile and check loop:
the test translation units need about 2000 s of CPU in Release, and the demos
about 50 s each. Since samurai is header-only and almost every file includes
the whole library, the files a change touches do not tell which programs to
rebuild. devcheck therefore builds a fixed kernel of demos, listed in
cases.toml next to this script, and answers two questions:

- did the change alter the results? (`verify`)
- did it slow anything down? (`perf`)

Commands
--------

build-ref [REF]
    Build the demos of the kernel at REF (default: HEAD) once, in a temporary
    git worktree under worktree/ of the main checkout, and keep the binaries
    and their outputs in the cache, under <cache>/<sha>/<flavour>/. The
    worktree is removed afterwards. A reference already in the cache is not
    rebuilt (use --force).

verify
    Build the demos of the kernel from the current tree in build-devcheck/,
    run each case and compare its .h5 files with those of the reference
    (h5diff, bit-identical unless the case sets a tolerance). Then build and
    run the tests of the areas the change touches: `git diff --name-only REF`
    maps the changed files to tests through the [[area]] tables of
    cases.toml, each test file being built alone (SPLIT_TESTS, at -O1). The
    exit code is 1 when a file differs or a test fails.

perf
    Run each case with --timers, alternately with the reference and the
    current binaries, and compare the medians of the total runtime, the ghost
    update and the mesh adaptation. A difference above the threshold is
    flagged; if the control case (a domain with a hole) moves as much, the
    machine is too noisy to conclude.

list
    Print the cases and the areas.

Flavours
--------

Each build is sequential (default), MPI (--mpi) or PETSc (--petsc), and runs
the cases of that flavour only. The script does not activate any environment:
run it from the conda environment that matches the flavour, the same one for
build-ref and for verify:

    micromamba activate samurai-env            # default flavour
    micromamba activate samurai-mpi-env        # --mpi
    micromamba activate samurai-mpi-petsc-env  # --petsc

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
import fnmatch
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import tomllib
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

# The CTest label of the MPI tests and the targets its tests run (see the MPI
# job of .github/workflows/ci.yml).
MPI_SUITE = "mpi"
MPI_SUITE_TARGETS = [
    "mpi_tests",
    "mpi-load-balancing-2d",
    "mpi-load-balancing-3d",
    "mpi-ghost-cases",
]

MPI_ENV = {"FI_PROVIDER": "tcp", "OMP_NUM_THREADS": "1"}

PERF_METRICS = ("total runtime", "ghost update", "mesh adaptation")
ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")
TIMER_LINE = re.compile(r"^[\s|+`-]*(?P<name>[A-Za-z][^\d\[]*?)\s+(?P<numbers>\d[\d.\s\[\]%]*)")


class DevcheckError(Exception):
    """An error that stops the command, reported without a traceback."""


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
class Area:
    """Files of the library and the tests that check them."""

    paths: list[str]
    tests: list[str]

    def matches(self, filename: str) -> bool:
        """Tell whether filename belongs to the area."""
        return any(filename.startswith(p) for p in self.paths)


def load_config(path: Path = CASES_FILE) -> tuple[list[Case], list[Area]]:
    """Read the cases and the areas of cases.toml."""
    with path.open("rb") as f:
        data = tomllib.load(f)
    cases = [Case(**entry) for entry in data.get("case", [])]
    areas = [Area(**entry) for entry in data.get("area", [])]
    for case in cases:
        if case.flavour not in FLAVOURS:
            raise DevcheckError(f"case {case.name}: unknown flavour {case.flavour!r}")
        if case.ranks is not None and case.flavour != "mpi":
            raise DevcheckError(f"case {case.name}: ranks needs the mpi flavour")
    return cases, areas


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #


def log(message: str = "") -> None:
    """Print a progress line at once, even when the output is a pipe."""
    print(message, flush=True)


def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    """Run a command and raise DevcheckError if it fails."""
    result = subprocess.run(cmd, check=False, **kwargs)
    if result.returncode != 0:
        raise DevcheckError(f"command failed ({result.returncode}): {' '.join(cmd)}")
    return result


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
# Build                                                                        #
# --------------------------------------------------------------------------- #


def build_env(root: Path) -> dict[str, str]:
    """Return the environment of a build: ccache paths relative to the root."""
    env = dict(os.environ)
    env.setdefault("CCACHE_BASEDIR", str(root))
    return env


def configure(root: Path, build_dir: Path, flavour: str, with_tests: bool) -> None:
    """Configure build_dir for the flavour, unless it already is."""
    stamp = build_dir / "devcheck-configure.json"
    options = CMAKE_OPTIONS + FLAVOUR_CMAKE_OPTIONS[flavour]
    if with_tests:
        options = options + TEST_CMAKE_OPTIONS
    wanted = {"source": str(root), "options": options}
    configured = stamp.exists() and (build_dir / "build.ninja").exists()
    if configured and json.loads(stamp.read_text()) == wanted:
        return
    build_dir.mkdir(parents=True, exist_ok=True)
    log_file = build_dir / "devcheck-configure.log"
    with log_file.open("w") as f:
        cmd = ["cmake", "-S", str(root), "-B", str(build_dir), *options]
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=False)
    if result.returncode != 0:
        tail = "\n".join(log_file.read_text(errors="replace").splitlines()[-20:])
        raise DevcheckError(f"configuration failed, see {log_file}:\n{tail}")
    stamp.write_text(json.dumps(wanted))


def build_targets(root: Path, build_dir: Path, targets: list[str], jobs: int) -> None:
    """Build the targets with ninja; its output goes to devcheck-build.log."""
    if not targets:
        return
    cmd = ["ninja", "-C", str(build_dir), f"-j{jobs}", *targets]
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
# Runs and comparisons                                                         #
# --------------------------------------------------------------------------- #


def run_case(case: Case, binary: Path, out_dir: Path, extra: list[str] | None = None) -> str:
    """Run a case in its own empty directory and return its output."""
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
    """Compare the .h5 files of two runs: number of files, identical ones, differences."""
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
            count = re.findall(r"(\d+) differences found", result.stdout)
            detail = f"{sum(map(int, count))} values" if count else "structure"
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
    """The binaries and outputs of a reference commit in the cache."""

    def __init__(self, cache_dir: Path, sha: str, flavour: str):
        self.sha = sha
        self.flavour = flavour
        self.dir = cache_dir / sha / flavour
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


def find_reference(args: argparse.Namespace, root: Path, flavour: str) -> Reference:
    """Return the reference of --ref, or the last one built."""
    cache_dir = Path(args.cache_dir)
    if args.ref:
        sha = resolve_sha(args.ref, root)
    else:
        sha = Reference.latest(cache_dir, flavour)
        if sha is None:
            raise DevcheckError(f"no {flavour} reference in {cache_dir}: run build-ref first")
    ref = Reference(cache_dir, sha, flavour)
    if not ref.meta_file.exists():
        raise DevcheckError(f"no {flavour} reference for {sha[:10]} in {cache_dir}: run build-ref")
    meta = ref.meta()
    log(f"reference: {sha[:10]} ({meta.get('ref', '?')}), {flavour} build")
    prefix = os.environ.get("CONDA_PREFIX", "")
    if meta.get("conda_prefix", "") != prefix:
        log(
            f"warning: the reference was built in {meta.get('conda_prefix') or 'no conda environment'}, "
            f"this run is in {prefix or 'no conda environment'}: the outputs may differ"
        )
    return ref


def cmd_build_ref(args: argparse.Namespace) -> int:
    """Build and run the kernel at a reference commit, and cache the results."""
    start = time.monotonic()
    root = source_root(Path.cwd())
    flavour = flavour_of(args)
    cases, _ = load_config()
    cases = select_cases(cases, flavour, None)
    cache_dir = Path(args.cache_dir)
    sha = resolve_sha(args.ref, root)
    ref = Reference(cache_dir, sha, flavour)
    targets = sorted({c.target for c in cases})
    log(f"reference {args.ref} = {sha[:10]}, {flavour} build, targets: {' '.join(targets)}")

    have_all = all((ref.bin_dir / t).exists() for t in targets)
    if ref.meta_file.exists() and have_all and not args.force:
        log(f"binaries already in {ref.dir}")
    else:
        build_reference(root, ref, targets, args)
        ref.meta_file.write_text(
            json.dumps(
                {
                    "sha": sha,
                    "ref": args.ref,
                    "flavour": flavour,
                    "conda_prefix": os.environ.get("CONDA_PREFIX", ""),
                    "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
                },
                indent=2,
            )
        )
        if args.force and ref.out_dir.exists():
            shutil.rmtree(ref.out_dir)

    ref.out_dir.mkdir(parents=True, exist_ok=True)
    for case in cases:
        ref.outputs(case)
    ref.set_latest(cache_dir)
    log(f"reference ready in {ref.dir} ({elapsed(start)})")
    return 0


def build_reference(
    root: Path, ref: Reference, targets: list[str], args: argparse.Namespace
) -> None:
    """Build the targets at the reference commit in a temporary worktree."""
    checkout = main_checkout(root)
    worktree = checkout / "worktree" / f"devcheck-ref-{ref.sha[:10]}"
    if worktree.exists():
        raise DevcheckError(
            f"{worktree} already exists (an interrupted build-ref?): "
            f"remove it with `git worktree remove --force {worktree}`"
        )
    log(f"  git worktree add --detach {worktree} {ref.sha[:10]}")
    run(
        ["git", "worktree", "add", "--detach", str(worktree), ref.sha],
        cwd=checkout,
        check=False,
        capture_output=True,
    )
    try:
        build_dir = worktree / BUILD_DIR_NAME[ref.flavour]
        start = time.monotonic()
        configure(worktree, build_dir, ref.flavour, with_tests=False)
        build_targets(worktree, build_dir, targets, args.jobs or len(targets))
        log(f"  built in {elapsed(start)}")
        fresh_dir(ref.bin_dir)
        for target in targets:
            shutil.copy2(find_binary(build_dir, target), ref.bin_dir / target)
    finally:
        # The build directory is ignored by git, so the worktree is clean and
        # `git worktree remove` deletes it with its build.
        log(f"  git worktree remove {worktree}")
        result = subprocess.run(
            ["git", "worktree", "remove", str(worktree)],
            cwd=checkout,
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            log(f"warning: could not remove {worktree}: {result.stderr.strip()}")


# --------------------------------------------------------------------------- #
# verify                                                                       #
# --------------------------------------------------------------------------- #


def changed_files(root: Path, sha: str) -> list[str]:
    """Return the files changed since sha, committed or not, and the new ones."""
    files = git("diff", "--name-only", sha, cwd=root).splitlines()
    files += git("ls-files", "--others", "--exclude-standard", cwd=root).splitlines()
    return sorted(set(filter(None, files)))


def select_tests(areas: list[Area], files: list[str]) -> list[str]:
    """Map the changed files to the tests of their areas."""
    tests: list[str] = []
    for area in areas:
        if any(area.matches(f) for f in files):
            tests += area.tests
    for f in files:
        if fnmatch.fnmatch(f, "tests/test_*.cpp"):
            tests.append(Path(f).stem)
    return list(dict.fromkeys(tests))


def test_flavour(test: str) -> str:
    """Return the flavour a test needs."""
    if test == MPI_SUITE:
        return "mpi"
    if test.endswith("_petsc"):
        return "petsc"
    return "seq"


def run_tests(root: Path, build_dir: Path, tests: list[str], jobs: int) -> list[str]:
    """Build and run the tests, and return those that failed."""
    targets = [t for t in tests if t != MPI_SUITE]
    if MPI_SUITE in tests:
        targets += MPI_SUITE_TARGETS
    build_targets(root, build_dir, targets, jobs)
    failed = []
    for test in tests:
        start = time.monotonic()
        if test == MPI_SUITE:
            cmd = [
                "ctest",
                "--test-dir",
                str(build_dir),
                "-L",
                "mpi",
                "--output-on-failure",
                f"-j{jobs}",
            ]
            env = dict(os.environ, **MPI_ENV)
        else:
            cmd = [str(find_binary(build_dir / "tests", test))]
            env = None
        result = subprocess.run(
            cmd, cwd=build_dir, env=env, check=False, capture_output=True, text=True
        )
        output = result.stdout + result.stderr
        summary = [
            line.strip()
            for line in output.splitlines()
            if "PASSED" in line or "FAILED" in line or "tests passed" in line
        ]
        status = "ok" if result.returncode == 0 else "FAILED"
        log(f"  {test:<40} {status:<7} {elapsed(start):>6}  {summary[0] if summary else ''}")
        if result.returncode != 0:
            failed.append(test)
            log("\n".join("    " + line for line in output.splitlines()[-30:]))
    return failed


def cmd_verify(args: argparse.Namespace) -> int:
    """Build the current tree, compare its outputs with the reference and run the tests."""
    start = time.monotonic()
    root = source_root(Path.cwd())
    flavour = flavour_of(args)
    cases_all, areas = load_config()
    cases = select_cases(cases_all, flavour, args.cases)
    ref = find_reference(args, root, flavour)
    build_dir = Path(args.build_dir) if args.build_dir else root / BUILD_DIR_NAME[flavour]

    if args.no_tests:
        tests = []
    elif args.tests:
        tests = [t.strip() for t in args.tests.split(",") if t.strip()]
    else:
        files = changed_files(root, ref.sha)
        tests = select_tests(areas, files)
        log(
            f"{len(files)} file(s) changed since the reference; tests of their areas: {', '.join(tests) or 'none'}"
        )
    other = [t for t in tests if test_flavour(t) != flavour]
    tests = [t for t in tests if test_flavour(t) == flavour]
    for t in other:
        log(f"note: {t} needs the {test_flavour(t)} flavour: run verify --{test_flavour(t)}")

    log(f"build of the current tree in {build_dir}")
    phase = time.monotonic()
    configure(root, build_dir, flavour, with_tests=True)
    targets = sorted({c.target for c in cases})
    build_targets(root, build_dir, targets, args.jobs or len(targets))
    log(f"  built in {elapsed(phase)}")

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
    if tests:
        log(f"\ntests ({args.test_jobs} build jobs)")
        phase = time.monotonic()
        failed_tests = run_tests(root, build_dir, tests, args.test_jobs)
        log(f"tests built and run in {elapsed(phase)}")

    log(
        f"\nverify: {failures} case(s) differ or failed, {len(failed_tests)} test(s) failed ({elapsed(start)})"
    )
    return 1 if failures or failed_tests else 0


# --------------------------------------------------------------------------- #
# perf                                                                         #
# --------------------------------------------------------------------------- #


def parse_timers(output: str) -> dict[str, float]:
    """Return the metrics of PERF_METRICS from the --timers table of a run.

    A timer that appears at several depths of the tree, such as the ghost
    update, is summed. In the MPI layout (min, max, average), the maximum over
    the processes is taken.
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
        if name not in PERF_METRICS:
            continue
        numbers = [
            float(x) for x in re.findall(r"(?<![\[\d.])\d+\.\d+(?![%\d])", match.group("numbers"))
        ]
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


def relative_spread(values: list[float]) -> float:
    """Return (max - min) / median of the values, in percent."""
    median = statistics.median(values)
    return 100.0 * (max(values) - min(values)) / median if median > 0 else 0.0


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


def cmd_perf(args: argparse.Namespace) -> int:
    """Compare the timers of the reference and of the current binaries."""
    root = source_root(Path.cwd())
    flavour = flavour_of(args)
    cases_all, _ = load_config()
    cases = select_cases(cases_all, flavour, args.cases)
    ref = find_reference(args, root, flavour)
    build_dir = Path(args.build_dir) if args.build_dir else root / BUILD_DIR_NAME[flavour]
    power_check(args)

    configure(root, build_dir, flavour, with_tests=True)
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
                timers = parse_timers(output)
                if "total runtime" not in timers:
                    raise DevcheckError(f"no timers table in the output of {case.name}")
                samples.setdefault((case.name, side), []).append(timers)
        log(f"  repetition {rep + 1}/{args.repeat} done ({elapsed(start)})")

    log(
        f"\nmedians of {args.repeat} runs, ref = {ref.sha[:10]}, "
        f"flagged above {args.threshold:g} %\n"
    )
    log("spread: (max - min) / median over the runs, the larger of the two sides\n")
    log(f"{'case':<24} {'timer':<16} {'ref (s)':>9} {'cur (s)':>9} {'diff':>8} {'spread':>7}")
    flagged = []
    control_moved = False
    for case in cases:
        for metric in PERF_METRICS:
            ref_values = [s.get(metric) for s in samples[(case.name, "ref")]]
            cur_values = [s.get(metric) for s in samples[(case.name, "cur")]]
            if None in ref_values or None in cur_values:
                continue
            ref_median = statistics.median(ref_values)
            cur_median = statistics.median(cur_values)
            diff = 100.0 * (cur_median - ref_median) / ref_median if ref_median > 0 else 0.0
            spread = max(relative_spread(ref_values), relative_spread(cur_values))
            mark = " *" if abs(diff) > args.threshold else ""
            log(
                f"{case.name:<24} {metric:<16} {ref_median:>9.3f} {cur_median:>9.3f} "
                f"{diff:>+7.1f}% {spread:>6.1f}%{mark}"
            )
            if mark:
                flagged.append((case, metric, diff))
                if case.control:
                    control_moved = True
    log()
    if control_moved:
        log(
            "warning: the control case moved beyond the threshold too: the machine is noisy, "
            "rerun with more repetitions before concluding"
        )
    elif flagged:
        for case, metric, diff in flagged:
            log(f"flagged: {case.name} {metric} {diff:+.1f} %")
    else:
        log(f"no difference above {args.threshold:g} %")
    log(f"perf done in {elapsed(start)}")
    return 0


# --------------------------------------------------------------------------- #
# list                                                                         #
# --------------------------------------------------------------------------- #


def cmd_list(args: argparse.Namespace) -> int:
    """Print the cases and the areas of cases.toml."""
    cases, areas = load_config()
    log(f"{'case':<24} {'flavour':<7} {'ranks':>5}  command / covers")
    for case in cases:
        ranks = str(case.ranks) if case.ranks else "-"
        log(f"{case.name:<24} {case.flavour:<7} {ranks:>5}  {case.target} {' '.join(case.args)}")
        log(f"{'':<40}{case.covers}{'  [control]' if case.control else ''}")
    log("\narea -> tests")
    for area in areas:
        log(f"{', '.join(area.paths)}\n    -> {', '.join(area.tests)}")
    return 0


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
        "--petsc", action="store_true", help="PETSc build and cases (samurai-mpi-petsc-env)"
    )
    common.add_argument(
        "--jobs", "-j", type=int, help="build jobs for the demos (default: one per demo)"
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
        "--tests", help="comma-separated tests to run instead of those of the changed areas"
    )
    tests.add_argument("--no-tests", action="store_true", help="run no test")
    p.add_argument(
        "--test-jobs", type=int, default=4, help="build jobs for the tests (default: %(default)s)"
    )
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser(
        "perf", parents=[common, current], help="compare the timers with the reference"
    )
    p.add_argument(
        "--repeat", "-n", type=int, default=5, help="runs per side (default: %(default)s)"
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=3.0,
        help="flag above this percentage (default: %(default)s)",
    )
    p.add_argument(
        "--yes", "-y", action="store_true", help="do not ask to confirm the power supply"
    )
    p.set_defaults(func=cmd_perf)

    p = sub.add_parser("list", help="print the cases and the areas")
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
