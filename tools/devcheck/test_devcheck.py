# Copyright 2018-2027 the samurai's authors
# SPDX-License-Identifier:  BSD-3-Clause

"""Tests of devcheck.py that need neither a compiler nor a build.

Run them from the root of the repository:

    python -m unittest discover -s tools/devcheck
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import devcheck
from devcheck import (
    Area,
    BuildModel,
    Case,
    Change,
    Config,
    DevcheckError,
    Reference,
    TestSpec,
)

ROOT = Path(__file__).resolve().parents[2]

SEQ_TIMERS = """\
 Timers
Timer                                          Elapsed (s)  % total   % parent   Calls   Mcells/s
-------------------------------------------------------------------------------------------------
total runtime                                        1.032   100.0%                  1
+-- mesh adaptation                                  0.552    53.4%      53.4%     412
|   +-- mesh update                                  0.258    25.0%      46.7%     422
|   +-- ghost update                                 0.054     5.2%       9.7%     422      401.8
+-- convection operator                              0.222    21.5%      21.5%     410
+-- ghost update                                     0.173    16.8%      16.8%     408      107.9
-------------------------------------------------------------------------------------------------
(untimed)                                            0.010     1.0%
-------------------------------------------------------------------------------------------------
total runtime                                        1.032   100.0%
"""

MPI_TIMERS = """\
 Timers
Timer                                                   Min (s)   [r]    Max (s)   [r]    Ave (s)  % total   % parent   Calls
-----------------------------------------------------------------------------------------------------------------------------
total runtime                                             0.159   [1]      0.169   [0]      0.164   100.0%                  1
+-- mesh adaptation                                       0.086   [0]      0.100   [1]      0.093    58.4%      58.4%      44
|   +-- ghost update                                      0.010   [0]      0.020   [1]      0.015     9.0%      15.0%      54
+-- ghost update                                          0.030   [0]      0.040   [1]      0.035    20.0%      20.0%      54
"""


def manifest(flavour: str = "seq", **changes) -> dict:
    """Return a manifest as environment_manifest() builds it."""
    m = {
        "format": devcheck.MANIFEST_FORMAT,
        "flavour": flavour,
        "cmake_options": devcheck.cmake_options(flavour, with_tests=False),
        "targets": ["demo-a", "demo-b"],
        "compiler": {"path": "/env/bin/c++", "version": "g++ 14.2"},
        "conda_prefix": "/env",
        "conda_packages": "abc",
    }
    m.update(changes)
    return m


def completed(
    returncode: int = 0, stdout: str = "", stderr: str = ""
) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


def config(**kwargs) -> Config:
    tests = {
        "test_bc": TestSpec("test_bc"),
        "mpi": TestSpec("mpi", flavour="mpi", label="mpi", targets=["mpi_tests"]),
        "test_fv_operators_petsc": TestSpec("test_fv_operators_petsc", flavour="petsc"),
    }
    areas = [
        Area(["include/samurai/bc/"], ["test_bc"]),
        Area(["include/samurai/mpi/", "tests/mpi/"], ["mpi"]),
        Area(["include/samurai/petsc/"], ["test_fv_operators_petsc"]),
    ]
    defaults = {
        "cases": [],
        "tests": tests,
        "areas": areas,
        "aggregate_targets": ["test_samurai_lib"],
    }
    defaults.update(kwargs)
    return Config(**defaults)


def model(build_dir: Path = Path("/b"), **sources: set[str]) -> BuildModel:
    """A build model whose executable targets compile the given sources."""
    artifacts = {t: build_dir / "tests" / t for t in sources}
    return BuildModel(set(sources) | {"mpi_tests"}, artifacts, dict(sources), {})


class TempDir(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)


# --------------------------------------------------------------------------- #
# Configuration                                                                #
# --------------------------------------------------------------------------- #


class ConfigTest(TempDir):
    def write(self, text: str) -> Path:
        path = self.tmp / "cases.toml"
        path.write_text(text)
        return path

    def test_repository_cases_load(self) -> None:
        cfg = devcheck.load_config()
        self.assertTrue(any(c.control for c in cfg.cases))
        self.assertEqual(cfg.tests["mpi"].flavour, "mpi")
        self.assertEqual(cfg.tests["test_fv_operators_petsc"].flavour, "petsc")

    def test_repository_area_paths_match_files(self) -> None:
        tracked = subprocess.run(
            ["git", "ls-files"], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout.splitlines()
        self.assertEqual(devcheck.stale_area_paths(devcheck.load_config().areas, tracked), [])

    def test_stale_area_paths(self) -> None:
        areas = [Area(["include/a/", "include/gone.hpp"], [])]
        self.assertEqual(
            devcheck.stale_area_paths(areas, ["include/a/x.hpp"]), ["include/gone.hpp"]
        )

    def test_test_defaults_to_its_own_target(self) -> None:
        self.assertEqual(TestSpec("test_x").targets, ["test_x"])

    def test_invalid_values(self) -> None:
        case = '[[case]]\nname = "c"\ntarget = "t"\nargs = []\n'
        for extra, message in [
            ('flavour = "gpu"', "unknown flavour"),
            ("ranks = 2", "ranks needs the mpi flavour"),
            ('flavour = "mpi"\nranks = 0', "positive integer"),
            ("tolerance = -1.0", "non-negative"),
            ("tolerance = nan", "non-negative"),
            ('metrics = ["ghost update"]', "total runtime"),
            ("metrics = []", "non-empty"),
            ('metrics = ["total runtime", "total runtime"]', "distinct"),
            ('metrics = "total runtime"', "metrics must be a non-empty list"),
            ('args = "--nfiles 4"', "args must be a list"),
            ("covers = 1", "covers must be a string"),
            ('control = "false"', "control must be true or false"),
            ("env = { OMP_NUM_THREADS = 1 }", "env must be a table of strings"),
            ('flavour = ""', "flavour must be a non-empty string"),
            ("ranks = true", "positive integer"),
            ("unknown = 1", "unknown field"),
        ]:
            with self.subTest(extra=extra):
                with self.assertRaisesRegex(DevcheckError, message):
                    base = case if not extra.startswith("args") else case.replace("args = []\n", "")
                    devcheck.load_config(self.write(base + extra + "\n"))

    def test_invalid_test_and_area_types(self) -> None:
        for text, message in [
            ('[[test]]\nname = "t"\ntargets = "mpi_tests"\n', "targets must be a non-empty list"),
            ('[[test]]\nname = "t"\ntargets = ["a", "a"]\n', "distinct"),
            ('[[test]]\nname = "t"\nlabel = 1\n', "label must be a non-empty string"),
            ('[[area]]\npaths = "include/"\ntests = []\n', "paths must be a non-empty list"),
            ('aggregate_targets = "test_samurai_lib"\n', "aggregate_targets must be a list"),
            ("case = 1\n", "must be written"),
            ("case = [1]\n", "expected a table"),
            ('test = ["not-a-table"]\n', "expected a table"),
            ("area = [[]]\n", "expected a table"),
            ("other = 1\n", "unknown key"),
        ]:
            with self.subTest(text=text):
                with self.assertRaisesRegex(DevcheckError, message):
                    devcheck.load_config(self.write(text))

    def test_syntax_error_names_the_file(self) -> None:
        path = self.write("[[case]\n")
        with self.assertRaisesRegex(DevcheckError, str(path)):
            devcheck.load_config(path)

    def test_duplicate_case(self) -> None:
        case = '[[case]]\nname = "c"\ntarget = "t"\nargs = []\n'
        with self.assertRaisesRegex(DevcheckError, "duplicate"):
            devcheck.load_config(self.write(case + case))

    def test_area_needs_declared_tests(self) -> None:
        text = '[[area]]\npaths = ["include/"]\ntests = ["test_nowhere"]\n'
        with self.assertRaisesRegex(DevcheckError, "undeclared test"):
            devcheck.load_config(self.write(text))


# --------------------------------------------------------------------------- #
# Command line                                                                 #
# --------------------------------------------------------------------------- #


class CommandLineTest(unittest.TestCase):
    def assert_rejected(self, argv: list[str]) -> None:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            devcheck.parse_args(argv)
        self.assertEqual(cm.exception.code, 2)

    def test_invalid_values(self) -> None:
        for argv in [
            ["perf", "--repeat", "0"],
            ["perf", "--repeat", "-1"],
            ["perf", "--threshold", "-1"],
            ["perf", "--threshold", "nan"],
            ["perf", "--threshold", "inf"],
            ["verify", "--jobs", "0"],
            ["verify", "--test-jobs", "0"],
            ["build-ref", "--jobs", "x"],
            ["verify", "--mpi", "--petsc"],
            ["verify", "--tests", "a", "--no-tests"],
        ]:
            with self.subTest(argv=argv):
                self.assert_rejected(argv)

    def test_valid_values(self) -> None:
        args = devcheck.parse_args(["perf", "--repeat", "3", "--threshold", "0", "--mpi"])
        self.assertEqual((args.repeat, args.threshold, devcheck.flavour_of(args)), (3, 0.0, "mpi"))

    def test_flavour_command(self) -> None:
        self.assertEqual(devcheck.flavour_command("seq"), "verify")
        self.assertEqual(devcheck.flavour_command("mpi"), "verify --mpi")
        self.assertEqual(devcheck.flavour_command("petsc", "build-ref"), "build-ref --petsc")

    def test_error_exit_code(self) -> None:
        def fail(_args):
            raise DevcheckError("boom")

        with mock.patch.object(devcheck, "parse_args", return_value=argparse.Namespace(func=fail)):
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                self.assertEqual(devcheck.main([]), 2)
        self.assertIn("devcheck: boom", stderr.getvalue())


# --------------------------------------------------------------------------- #
# Reference cache                                                              #
# --------------------------------------------------------------------------- #


class ReferenceTest(TempDir):
    def args(self, **kwargs) -> argparse.Namespace:
        defaults = {
            "cache_dir": str(self.tmp),
            "ref": "HEAD",
            "force": False,
            "jobs": None,
            "mpi": False,
            "petsc": False,
        }
        defaults.update(kwargs)
        return argparse.Namespace(**defaults)

    def fake_build(self, root, ref, args) -> None:
        ref.bin_dir.mkdir(parents=True)
        for target in ref.manifest["targets"]:
            (ref.bin_dir / target).write_text("")
        self.builds += 1

    def build_ref(self, m: dict, **kwargs) -> None:
        cfg = config(cases=[Case("a", "demo-a", []), Case("b", "demo-b", [])])
        with (
            mock.patch.object(devcheck, "source_root", return_value=self.tmp),
            mock.patch.object(devcheck, "resolve_sha", return_value="f" * 40),
            mock.patch.object(devcheck, "load_config", return_value=cfg),
            mock.patch.object(devcheck, "environment_manifest", return_value=m),
            mock.patch.object(devcheck, "build_reference", side_effect=self.fake_build),
            mock.patch.object(Reference, "outputs"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(devcheck.cmd_build_ref(self.args(**kwargs)), 0)

    def test_created_then_reused(self) -> None:
        self.builds = 0
        self.build_ref(manifest())
        self.build_ref(manifest())
        self.assertEqual(self.builds, 1)
        self.assertEqual(Reference.latest(self.tmp, "seq"), "f" * 40)

    def test_force_rebuilds(self) -> None:
        self.builds = 0
        self.build_ref(manifest())
        self.build_ref(manifest(), force=True)
        self.assertEqual(self.builds, 2)

    def test_other_environment_builds_beside(self) -> None:
        self.builds = 0
        self.build_ref(manifest())
        self.build_ref(manifest(conda_packages="updated"))
        self.build_ref(manifest(compiler={"path": "/other/c++", "version": "clang 20"}))
        self.build_ref(manifest(cmake_options=["-DNEW=ON"]))
        self.assertEqual(self.builds, 4)
        self.assertEqual(len(list((self.tmp / ("f" * 40)).glob("seq-*"))), 4)

    def test_missing_binary_rebuilds(self) -> None:
        self.builds = 0
        self.build_ref(manifest())
        next((self.tmp / ("f" * 40)).glob("seq-*/bin/demo-a")).unlink()
        self.build_ref(manifest())
        self.assertEqual(self.builds, 2)

    def find(self, m: dict) -> Reference:
        with (
            mock.patch.object(devcheck, "environment_manifest", return_value=m),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            return devcheck.find_reference(self.args(ref=None), self.tmp, config(), "seq")

    def test_find_matching_environment(self) -> None:
        self.builds = 0
        self.build_ref(manifest())
        self.assertEqual(self.find(manifest()).sha, "f" * 40)

    def test_find_refuses_another_environment(self) -> None:
        self.builds = 0
        self.build_ref(manifest())
        with self.assertRaisesRegex(
            DevcheckError, r"another environment \(differs in: conda_packages\)"
        ):
            self.find(manifest(conda_packages="updated"))

    def test_find_without_reference(self) -> None:
        with self.assertRaisesRegex(DevcheckError, "run build-ref first"):
            self.find(manifest())

    def test_build_reference_git_calls(self) -> None:
        checkout = self.tmp / "repo"
        ref = Reference(self.tmp / "cache", "a" * 40, manifest())
        calls = []

        def run(cmd, **kwargs):
            calls.append((cmd, kwargs.get("cwd")))
            return completed()

        with (
            mock.patch.object(devcheck, "main_checkout", return_value=checkout),
            mock.patch.object(devcheck.subprocess, "run", side_effect=run),
            mock.patch.object(devcheck, "configure"),
            mock.patch.object(devcheck, "build_targets"),
            mock.patch.object(devcheck, "find_binary", return_value=Path(__file__)),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            devcheck.build_reference(checkout, ref, self.args())
        worktree = str(checkout / "worktree" / f"devcheck-ref-{'a' * 10}")
        self.assertEqual(
            calls,
            [
                (["git", "worktree", "add", "--detach", worktree, "a" * 40], checkout),
                (["git", "worktree", "remove", worktree], checkout),
            ],
        )

    def test_build_reference_reports_git_errors(self) -> None:
        checkout = self.tmp / "repo"
        ref = Reference(self.tmp / "cache", "a" * 40, manifest())
        with (
            mock.patch.object(devcheck, "main_checkout", return_value=checkout),
            mock.patch.object(
                devcheck.subprocess,
                "run",
                return_value=completed(128, stderr="fatal: invalid reference"),
            ),
            contextlib.redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(DevcheckError, "git worktree add .*fatal: invalid reference"),
        ):
            devcheck.build_reference(checkout, ref, self.args())

    def test_manifest_records_compiler_and_packages(self) -> None:
        conda = self.tmp / "env"
        (conda / "conda-meta").mkdir(parents=True)
        (conda / "conda-meta" / "petsc-3.22-h1.json").write_text("{}")
        with (
            mock.patch.dict(devcheck.os.environ, {"CONDA_PREFIX": str(conda), "CXX": "c++"}),
            mock.patch.object(devcheck.shutil, "which", return_value="/usr/bin/c++"),
            mock.patch.object(
                devcheck.subprocess, "run", return_value=completed(stdout="g++ 14.2\nCopyright")
            ),
        ):
            first = devcheck.environment_manifest("petsc", ["b", "a"])
            (conda / "conda-meta" / "petsc-3.23-h1.json").write_text("{}")
            second = devcheck.environment_manifest("petsc", ["b", "a"])
        self.assertEqual(first["compiler"]["version"], "g++ 14.2")
        self.assertEqual(first["targets"], ["a", "b"])
        self.assertIn("-DWITH_PETSC=ON", first["cmake_options"])
        self.assertEqual(devcheck.manifest_differences(first, second), ["conda_packages"])


# --------------------------------------------------------------------------- #
# Build                                                                        #
# --------------------------------------------------------------------------- #


class BuildTest(TempDir):
    def test_configure_arguments_and_compiler_check(self) -> None:
        build = self.tmp / "build"
        calls = []

        def run(cmd, **kwargs):
            calls.append(cmd)
            (build / "build.ninja").write_text("")
            (build / "CMakeCache.txt").write_text("CMAKE_CXX_COMPILER:FILEPATH=/env/bin/c++\n")
            reply = build / ".cmake" / "api" / "v1" / "reply"
            reply.mkdir(parents=True, exist_ok=True)
            (reply / "index-1.json").write_text("{}")
            return completed()

        with mock.patch.object(devcheck.subprocess, "run", side_effect=run):
            devcheck.configure(self.tmp, build, "mpi", True, manifest("mpi"))
            devcheck.configure(self.tmp, build, "mpi", True, manifest("mpi"))
        self.assertEqual(len(calls), 1, "the second configure is skipped")
        self.assertEqual(calls[0][:5], ["cmake", "-S", str(self.tmp), "-B", str(build)])
        self.assertIn("-DWITH_MPI=ON", calls[0])
        self.assertIn("-DSPLIT_TESTS=ON", calls[0])
        self.assertTrue(devcheck.file_api_query(build).exists())

        other = manifest("mpi", compiler={"path": "/other/c++", "version": "x"})
        with mock.patch.object(devcheck.subprocess, "run", side_effect=run):
            with self.assertRaisesRegex(
                DevcheckError, "CMake picked the compiler /env/bin/c\\+\\+"
            ):
                devcheck.configure(self.tmp, build, "mpi", True, other)

    def test_build_targets_arguments(self) -> None:
        with mock.patch.object(devcheck.subprocess, "run", return_value=completed()) as run:
            with contextlib.redirect_stdout(io.StringIO()):
                devcheck.build_targets(self.tmp, self.tmp, ["b", "a"], 3)
        self.assertEqual(run.call_args.args[0], ["ninja", "-C", str(self.tmp), "-j3", "b", "a"])

    def test_read_build_model(self) -> None:
        build = self.tmp / "build"
        reply = build / ".cmake" / "api" / "v1" / "reply"
        reply.mkdir(parents=True)
        index = {
            "reply": {
                "client-devcheck": {"codemodel-v2": {"kind": "codemodel", "jsonFile": "cm.json"}}
            }
        }
        (reply / "index-1.json").write_text(json.dumps(index))
        targets = [
            {"name": "test_lb_graph", "jsonFile": "t1.json"},
            {"name": "mpi_tests", "jsonFile": "t2.json"},
        ]
        (reply / "cm.json").write_text(json.dumps({"configurations": [{"targets": targets}]}))
        (reply / "t1.json").write_text(
            json.dumps(
                {
                    "type": "EXECUTABLE",
                    "artifacts": [{"path": "tests/mpi/test_lb_graph"}],
                    "sources": [
                        {"path": "tests/mpi/test_lb_graph.cpp"},
                        {"path": str(self.tmp / "tests/mpi/main.cpp")},
                        {"path": "/outside/file.cpp"},
                    ],
                }
            )
        )
        (reply / "t2.json").write_text(json.dumps({"type": "UTILITY"}))
        artifact = str(build / "tests/mpi/test_lb_graph")
        ctest = {
            "tests": [{"name": "test_lb_graph_np2", "command": ["mpiexec", "-n", "2", artifact]}]
        }
        with mock.patch.object(
            devcheck.subprocess, "run", return_value=completed(stdout=json.dumps(ctest))
        ):
            m = devcheck.read_build_model(self.tmp, build)
        self.assertEqual(m.targets, {"test_lb_graph", "mpi_tests"})
        self.assertEqual(
            m.sources["test_lb_graph"], {"tests/mpi/test_lb_graph.cpp", "tests/mpi/main.cpp"}
        )
        self.assertEqual(m.targets_of("tests/mpi/test_lb_graph.cpp"), ["test_lb_graph"])
        self.assertEqual(m.ctest_tests_of("test_lb_graph"), ["test_lb_graph_np2"])
        self.assertEqual(m.ctest_tests_of("mpi_tests"), [])


# --------------------------------------------------------------------------- #
# verify: test selection and runs                                              #
# --------------------------------------------------------------------------- #


class SelectionTest(unittest.TestCase):
    def select(self, changes, flavour="seq", **sources):
        return devcheck.select_tests(config(), changes, model(**sources), flavour)

    def names(self, tests):
        return [t.name for t in tests]

    def test_area(self) -> None:
        s = self.select([Change("include/samurai/bc/bc.hpp")])
        self.assertEqual(self.names(s.tests), ["test_bc"])
        self.assertEqual(s.unmapped, [])

    def test_area_of_another_flavour(self) -> None:
        s = self.select(
            [Change("include/samurai/mpi/a.hpp"), Change("include/samurai/petsc/b.hpp")]
        )
        self.assertEqual(s.tests, [])
        self.assertEqual(self.names(s.other_flavour), ["mpi", "test_fv_operators_petsc"])

    def test_petsc_sources_select_their_target(self) -> None:
        sources = {
            "test_fv_operators": {"tests/test_fv_operators.cpp"},
            "test_fv_operators_petsc": {
                "tests/test_fv_operators.cpp",
                "tests/test_petsc_solvers.cpp",
                "tests/test_petsc_block_ownership.cpp",
            },
            "test_samurai_lib": {"tests/test_fv_operators.cpp", "tests/test_petsc_solvers.cpp"},
        }
        for path in ("tests/test_petsc_solvers.cpp", "tests/test_petsc_block_ownership.cpp"):
            with self.subTest(path=path):
                s = self.select([Change(path)], "petsc", **sources)
                self.assertEqual(self.names(s.tests), ["test_fv_operators_petsc"])
                self.assertEqual(s.tests[0].flavour, "petsc")
        s = self.select([Change("tests/test_fv_operators.cpp")], "petsc", **sources)
        self.assertEqual(self.names(s.tests), ["test_fv_operators", "test_fv_operators_petsc"])

    def test_mpi_test_source(self) -> None:
        s = self.select(
            [Change("tests/mpi/test_lb_graph.cpp")],
            "mpi",
            test_lb_graph={"tests/mpi/test_lb_graph.cpp"},
        )
        self.assertEqual(self.names(s.tests), ["test_lb_graph"])
        self.assertEqual(s.tests[0].flavour, "mpi")
        # Outside the MPI build, the area of tests/mpi/ points to the MPI flavour.
        s = self.select([Change("tests/mpi/test_lb_graph.cpp")], "seq")
        self.assertEqual(self.names(s.other_flavour), ["mpi"])

    def test_added_modified_deleted(self) -> None:
        sources = {"test_new": {"tests/test_new.cpp"}, "test_old": {"tests/test_old.cpp"}}
        s = self.select(
            [
                Change("tests/test_new.cpp"),
                Change("tests/test_old.cpp"),
                Change("tests/test_gone.cpp", deleted=True),
            ],
            **sources,
        )
        self.assertEqual(self.names(s.tests), ["test_new", "test_old"])
        self.assertEqual(s.unmapped, [("tests/test_gone.cpp", "deleted, in no area")])

    def test_unmapped_files(self) -> None:
        s = self.select(
            [
                Change("include/samurai/mesh.hpp"),
                Change("tests/helper.hpp"),
                Change("docs/x.md"),
                Change("demos/a.cpp"),
            ]
        )
        self.assertEqual(s.tests, [])
        self.assertEqual(
            [p for p, _ in s.unmapped], ["include/samurai/mesh.hpp", "tests/helper.hpp"]
        )

    def test_shared_source(self) -> None:
        sources = {
            f"test_{i}": {"tests/main.cpp"} for i in range(devcheck.MAX_TARGETS_PER_FILE + 1)
        }
        s = self.select([Change("tests/main.cpp")], **sources)
        self.assertEqual(s.tests, [])
        self.assertIn("run the full suite", s.unmapped[0][1])

    def test_tests_from_names(self) -> None:
        m = model(test_lb_graph={"tests/mpi/test_lb_graph.cpp"})
        s = devcheck.tests_from_names(config(), ["test_lb_graph", "mpi"], m, "mpi")
        self.assertEqual(self.names(s.tests), ["test_lb_graph", "mpi"])
        with self.assertRaisesRegex(DevcheckError, "unknown test test_nowhere"):
            devcheck.tests_from_names(config(), ["test_nowhere"], m, "mpi")

    def test_declared_targets_checked(self) -> None:
        with self.assertRaisesRegex(DevcheckError, "test_bc needs target"):
            devcheck.check_declared_targets([TestSpec("test_bc")], model(), "seq")


class ChangedFilesTest(TempDir):
    def test_name_status(self) -> None:
        outputs = {
            "diff": "M\tinclude/a.hpp\nD\ttests/test_gone.cpp\nA\ttests/test_new.cpp\n",
            "ls-files": "tests/test_untracked.cpp\n",
        }
        with mock.patch.object(devcheck, "git", side_effect=lambda *a, cwd: outputs[a[0]]) as git:
            changes = devcheck.changed_files(self.tmp, "abc")
        self.assertEqual(
            git.call_args_list[0].args, ("diff", "--name-status", "--no-renames", "abc")
        )
        self.assertEqual(
            [(c.path, c.deleted) for c in changes],
            [
                ("include/a.hpp", False),
                ("tests/test_gone.cpp", True),
                ("tests/test_new.cpp", False),
                ("tests/test_untracked.cpp", False),
            ],
        )


class RunTestsTest(unittest.TestCase):
    def test_commands(self) -> None:
        build = Path("/b")
        m = model(
            build, test_bc={"tests/test_bc.cpp"}, test_lb_graph={"tests/mpi/test_lb_graph.cpp"}
        )
        m.ctest = {
            "test_lb_graph_np2": ["mpiexec", "-n", "2", str(build / "tests" / "test_lb_graph")],
            "test_lb_graph_np3": ["mpiexec", "-n", "3", str(build / "tests" / "test_lb_graph")],
        }
        self.assertEqual(
            devcheck.test_commands(TestSpec("test_bc"), m, build, 2), [["/b/tests/test_bc"]]
        )
        self.assertEqual(
            devcheck.test_commands(TestSpec("test_lb_graph", "mpi"), m, build, 2),
            [
                [
                    "ctest",
                    "--test-dir",
                    "/b",
                    "-R",
                    "^(test_lb_graph_np2|test_lb_graph_np3)$",
                    "--output-on-failure",
                    "-j2",
                ]
            ],
        )
        suite = TestSpec("mpi", "mpi", ["mpi_tests"], label="mpi")
        self.assertEqual(
            devcheck.test_commands(suite, m, build, 4),
            [["ctest", "--test-dir", "/b", "-L", "^mpi$", "--output-on-failure", "-j4"]],
        )
        with self.assertRaisesRegex(DevcheckError, "none of"):
            devcheck.test_commands(TestSpec("mpi_tests"), m, build, 1)

    def test_failures_and_environment(self) -> None:
        build = Path("/b")
        m = model(build, test_ok={"tests/test_ok.cpp"}, test_ko={"tests/test_ko.cpp"})
        results = {
            "/b/tests/test_ok": completed(0, "[  PASSED  ] 3 tests."),
            "/b/tests/test_ko": completed(1, "[  FAILED  ] 1 test"),
        }
        envs = []

        def run(cmd, **kwargs):
            envs.append(kwargs["env"])
            return results[cmd[0]]

        with (
            mock.patch.object(devcheck, "build_targets") as build_targets,
            mock.patch.object(devcheck.subprocess, "run", side_effect=run),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            failed = devcheck.run_tests(
                build, build, [TestSpec("test_ok"), TestSpec("test_ko", "mpi")], m, 2
            )
        self.assertEqual(failed, ["test_ko"])
        self.assertEqual(build_targets.call_args.args[2], ["test_ko", "test_ok"])
        self.assertIsNone(envs[0])
        self.assertEqual(envs[1]["FI_PROVIDER"], "tcp")


class CompareOutputsTest(TempDir):
    def test_h5diff(self) -> None:
        ref, cur = self.tmp / "ref", self.tmp / "cur"
        for d, names in (
            (ref, ["same.h5", "diff.h5", "broken.h5", "gone.h5"]),
            (cur, ["same.h5", "diff.h5", "broken.h5", "new.h5"]),
        ):
            d.mkdir()
            for name in names:
                (d / name).write_text("")
        results = {
            "same.h5": completed(0),
            "diff.h5": completed(1, "12 differences found\n3 differences found\n"),
            "broken.h5": completed(2, stderr="unable to open"),
        }
        commands = []

        def run(cmd, **kwargs):
            commands.append(cmd)
            return results[Path(cmd[-1]).name]

        with mock.patch.object(devcheck.subprocess, "run", side_effect=run):
            n, identical, differences = devcheck.compare_outputs(
                Case("c", "t", [], tolerance=1e-12), ref, cur
            )
        self.assertEqual(commands[0][:3], ["h5diff", "-d", "1e-12"])
        self.assertEqual((n, identical), (5, 1))
        self.assertEqual(
            differences,
            [
                "gone.h5 (missing)",
                "new.h5 (new)",
                "broken.h5 (h5diff error: unable to open)",
                "diff.h5 (15 values)",
            ],
        )


class VerifyExitCodeTest(TempDir):
    def run_verify(
        self, differences: list[str], failed_tests: list[str], build_dir: str | None = None
    ) -> tuple[int, str]:
        cfg = config(cases=[Case("c", "demo", [])])
        ref = mock.Mock(sha="a" * 40, manifest=manifest())
        args = devcheck.parse_args(
            ["verify", "--build-dir", build_dir or str(self.tmp), "--tests", "test_bc"]
        )
        out = io.StringIO()
        with (
            mock.patch.object(devcheck, "source_root", return_value=self.tmp),
            mock.patch.object(devcheck, "load_config", return_value=cfg),
            mock.patch.object(devcheck, "find_reference", return_value=ref),
            mock.patch.object(devcheck, "configure") as self.configure,
            mock.patch.object(devcheck, "build_targets"),
            mock.patch.object(
                devcheck, "read_build_model", return_value=model(test_bc={"tests/test_bc.cpp"})
            ),
            mock.patch.object(devcheck, "find_binary"),
            mock.patch.object(devcheck, "run_case"),
            mock.patch.object(
                devcheck, "compare_outputs", return_value=(2, 2 - len(differences), differences)
            ),
            mock.patch.object(devcheck, "run_tests", return_value=failed_tests),
            contextlib.redirect_stdout(out),
        ):
            return devcheck.cmd_verify(args), out.getvalue()

    def test_exit_codes(self) -> None:
        self.assertEqual(self.run_verify([], [])[0], 0)
        self.assertEqual(self.run_verify(["a.h5 (3 values)"], [])[0], 1)
        self.assertEqual(self.run_verify([], ["test_bc"])[0], 1)

    def test_summary(self) -> None:
        _, out = self.run_verify([], ["test_bc"])
        self.assertIn("0 case(s) differ or failed, 1 test(s) run, 1 failed", out)

    def test_relative_build_dir_becomes_absolute(self) -> None:
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.tmp)
        self.run_verify([], [], build_dir="build-custom")
        self.assertEqual(self.configure.call_args.args[1], self.tmp.resolve() / "build-custom")


class ExplicitTestsTest(unittest.TestCase):
    def test_other_flavour_is_an_error(self) -> None:
        cfg = config(tests={**config().tests, "test_fv_operators": TestSpec("test_fv_operators")})
        for name, flavour, expected in [
            ("mpi", "seq", "test mpi needs the mpi build: run `verify --mpi --tests mpi`"),
            (
                "test_fv_operators",
                "mpi",
                "test test_fv_operators needs the seq build: run `verify --tests test_fv_operators`",
            ),
        ]:
            with self.subTest(name=name, flavour=flavour):
                with self.assertRaisesRegex(DevcheckError, re.escape(expected)):
                    devcheck.requested_tests(cfg, name, flavour)

    def test_undeclared_names_wait_for_the_build(self) -> None:
        self.assertEqual(
            devcheck.requested_tests(config(), " test_lb_graph, ,mpi", "mpi"),
            ["test_lb_graph", "mpi"],
        )

    def test_empty_list_is_an_error(self) -> None:
        for tests in ("", ",", " , "):
            with self.subTest(tests=tests):
                with self.assertRaisesRegex(DevcheckError, "names no test"):
                    devcheck.requested_tests(config(), tests, "seq")

    def test_verify_fails_before_building(self) -> None:
        for tests, message in (("mpi", "test mpi needs the mpi build"), (",", "names no test")):
            with self.subTest(tests=tests):
                self.check_verify_fails_before_building(tests, message)

    def check_verify_fails_before_building(self, tests: str, message: str) -> None:
        stderr = io.StringIO()
        ref = mock.Mock(sha="a" * 40, manifest=manifest())
        with (
            mock.patch.object(devcheck, "source_root", return_value=Path("/repo")),
            mock.patch.object(
                devcheck, "load_config", return_value=config(cases=[Case("c", "d", [])])
            ),
            mock.patch.object(devcheck, "find_reference", return_value=ref),
            mock.patch.object(devcheck, "configure") as configure,
            mock.patch.object(devcheck, "build_targets") as build_targets,
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(stderr),
        ):
            self.assertEqual(devcheck.main(["verify", "--tests", tests]), 2)
        configure.assert_not_called()
        build_targets.assert_not_called()
        self.assertIn(message, stderr.getvalue())


class RelativePathsTest(TempDir):
    """A real executable, run with paths relative to the current directory."""

    def setUp(self) -> None:
        super().setUp()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.tmp)
        demo = self.tmp / "build" / "demo"
        demo.parent.mkdir()
        demo.write_text('#!/bin/sh\n[ "$1" = --path ] && echo out > "$2/out.h5" && echo ran\n')
        demo.chmod(0o755)

    def test_run_case(self) -> None:
        output = devcheck.run_case(Case("c", "demo", []), Path("build/demo"), Path("build/runs/c"))
        self.assertEqual(output.strip(), "ran")
        self.assertTrue((self.tmp / "build/runs/c/out.h5").exists())

    def test_reference_with_relative_cache(self) -> None:
        with mock.patch.object(devcheck, "environment_manifest", return_value=manifest()):
            cache = devcheck.absolute("cache")
        self.assertTrue(cache.is_absolute())
        ref = Reference(cache, "a" * 40, manifest(targets=["demo"]))
        ref.bin_dir.mkdir(parents=True)
        (ref.bin_dir / "demo").write_bytes((self.tmp / "build" / "demo").read_bytes())
        (ref.bin_dir / "demo").chmod(0o755)
        with contextlib.redirect_stdout(io.StringIO()):
            out = ref.outputs(Case("c", "demo", []))
        self.assertTrue((out / "out.h5").exists())


# --------------------------------------------------------------------------- #
# perf                                                                         #
# --------------------------------------------------------------------------- #


class TimersTest(unittest.TestCase):
    def test_sequential_layout(self) -> None:
        values = devcheck.parse_timers(SEQ_TIMERS)
        self.assertEqual(values["total runtime"], 1.032)
        self.assertEqual(values["mesh adaptation"], 0.552)
        self.assertAlmostEqual(values["ghost update"], 0.054 + 0.173)

    def test_mpi_layout_takes_the_maximum(self) -> None:
        values = devcheck.parse_timers(MPI_TIMERS)
        self.assertEqual(values["total runtime"], 0.169)
        self.assertAlmostEqual(values["ghost update"], 0.020 + 0.040)

    def test_absent_timer(self) -> None:
        values = devcheck.parse_timers(SEQ_TIMERS, ["total runtime", "mesh graduation"])
        self.assertEqual(set(values), {"total runtime"})
        self.assertEqual(devcheck.parse_timers("no table"), {})

    def test_ansi_colours(self) -> None:
        values = devcheck.parse_timers(
            "\x1b[1m Timers\x1b[0m\n\x1b[1mtotal runtime\x1b[0m   2.500   100.0%   1\n"
        )
        self.assertEqual(values["total runtime"], 2.5)


class CompareTimersTest(unittest.TestCase):
    case = Case("c", "t", [], metrics=["total runtime"])

    def compare(self, ref: list[float], cur: list[float], threshold: float = 3.0):
        runs = lambda values: [{"total runtime": v} for v in values]
        return devcheck.compare_timers(self.case, runs(ref), runs(cur), threshold)[0]

    def test_slower_when_all_pairs_agree(self) -> None:
        c = self.compare([1.0, 1.0, 1.0], [1.1, 1.12, 1.09])
        self.assertEqual(c.verdict, "slower")
        self.assertAlmostEqual(c.change, 10.0)

    def test_faster(self) -> None:
        self.assertEqual(self.compare([1.0, 1.0, 1.0], [0.9, 0.9, 0.92]).verdict, "faster")

    def test_pairs_that_disagree_are_unsure(self) -> None:
        self.assertEqual(self.compare([1.0, 1.0, 1.0], [1.2, 1.2, 0.9]).verdict, "unsure")

    def test_too_few_pairs_are_unsure(self) -> None:
        self.assertEqual(self.compare([1.0, 1.0], [1.2, 1.2]).verdict, "unsure")

    def test_below_threshold(self) -> None:
        self.assertEqual(self.compare([1.0, 1.0, 1.0], [1.01, 1.02, 1.01]).verdict, "")

    def test_zero_reference_is_not_a_zero_change(self) -> None:
        c = self.compare([0.0, 0.0, 0.0], [0.004, 0.004, 0.004])
        self.assertIsNone(c.change)
        self.assertEqual(c.verdict, "n/a")

    def test_missing_metric(self) -> None:
        case = Case("c", "t", [])
        runs = [{"total runtime": 1.0, "ghost update": 0.1}]
        with self.assertRaisesRegex(
            DevcheckError, "no 'mesh adaptation' timer in run 1 of the reference"
        ):
            devcheck.compare_timers(case, runs, runs, 3.0)

    def test_report_without_control(self) -> None:
        args = argparse.Namespace(repeat=3, threshold=3.0)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            devcheck.report_perf([self.case], [self.compare([1.0] * 3, [1.2] * 3)], args)
        self.assertIn("no control case", out.getvalue())
        self.assertIn("slower: c total runtime +20.0 %", out.getvalue())

    def test_control_does_not_hide_other_results(self) -> None:
        control = Case("obstacle", "t", [], control=True, metrics=["total runtime"])
        comparisons = [
            devcheck.compare_timers(
                control, [{"total runtime": 1.0}] * 3, [{"total runtime": 1.1}] * 3, 3.0
            )[0],
            self.compare([1.0] * 3, [1.2] * 3),
        ]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            devcheck.report_perf(
                [control, self.case], comparisons, argparse.Namespace(repeat=3, threshold=3.0)
            )
        self.assertIn("control case obstacle moved too", out.getvalue())
        self.assertIn("slower: c total runtime", out.getvalue())


if __name__ == "__main__":
    unittest.main()
