"""Check the compile definitions a project using find_package(samurai) gets.

The features samurai is built with are not exported: the consuming project
chooses its own with the options of samuraiConfig.cmake.
"""

import json
import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CONSUMER = ROOT / "docs" / "source" / "howto" / "snippet" / "cmake"
DEFINITION = re.compile(r"-D(SAMURAI_FLUX_CONTAINER_\w+|SAMURAI_CHECK_NAN|SAMURAI_WITH_MPI|SAMURAI_WITH_OPENMP)\b")


def run(*args):
    return subprocess.run(args, capture_output=True, text=True)


def install_samurai(tmp_path_factory, *options):
    """Configure samurai with `options` and install it; return the prefix."""
    tmp = tmp_path_factory.mktemp("install")
    build, prefix = tmp / "build", tmp / "prefix"
    result = run("cmake", "-S", str(ROOT), "-B", str(build), "-DSAMURAI_EMBED_GIT_SHA=OFF", *options)
    assert result.returncode == 0, result.stderr
    result = run("cmake", "--install", str(build), "--prefix", str(prefix))
    assert result.returncode == 0, result.stderr
    return prefix


def consumer_definitions(prefix, build, *options):
    """The feature macros the consuming project compiles with, sorted."""
    result = run(
        "cmake",
        "-S",
        str(CONSUMER),
        "-B",
        str(build),
        f"-DCMAKE_PREFIX_PATH={prefix}",
        "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
        *options,
    )
    assert result.returncode == 0, result.stderr
    commands = json.loads((build / "compile_commands.json").read_text())
    return sorted(DEFINITION.findall(commands[0]["command"]))


@pytest.fixture(scope="module")
def installed_with_array_and_nan_checks(tmp_path_factory):
    return install_samurai(tmp_path_factory, "-DSAMURAI_FLUX_CONTAINER=array", "-DSAMURAI_CHECK_NAN=ON")


def test_consumer_gets_the_defaults(installed_with_array_and_nan_checks, tmp_path):
    assert consumer_definitions(installed_with_array_and_nan_checks, tmp_path) == ["SAMURAI_FLUX_CONTAINER_XTENSOR"]


def test_consumer_chooses_its_features(installed_with_array_and_nan_checks, tmp_path):
    definitions = consumer_definitions(
        installed_with_array_and_nan_checks,
        tmp_path,
        "-DSAMURAI_FLUX_CONTAINER=array",
        "-DSAMURAI_CHECK_NAN=ON",
    )
    assert definitions == ["SAMURAI_CHECK_NAN", "SAMURAI_FLUX_CONTAINER_ARRAY"]


# Installing samurai with MPI needs Boost.MPI and a parallel HDF5: these tests
# run in the MPI environment of the CI, which sets SAMURAI_MPI_BUILD_DIR.
needs_mpi = pytest.mark.skipif(
    "SAMURAI_MPI_BUILD_DIR" not in os.environ,
    reason="set SAMURAI_MPI_BUILD_DIR in an environment with MPI, Boost.MPI and a parallel HDF5",
)


@pytest.fixture(scope="module")
def installed_with_mpi_and_openmp(tmp_path_factory):
    return install_samurai(tmp_path_factory, "-DWITH_MPI=ON", "-DWITH_OPENMP=ON")


# Before, the exported target linked OpenMP::OpenMP_CXX and Boost::mpi, which a
# consumer without these options does not find: its configuration failed.
@needs_mpi
def test_consumer_without_mpi_and_openmp(installed_with_mpi_and_openmp, tmp_path):
    assert consumer_definitions(installed_with_mpi_and_openmp, tmp_path) == ["SAMURAI_FLUX_CONTAINER_XTENSOR"]


@needs_mpi
def test_consumer_with_mpi_and_openmp(installed_with_mpi_and_openmp, tmp_path):
    definitions = consumer_definitions(
        installed_with_mpi_and_openmp,
        tmp_path,
        "-DSAMURAI_WITH_MPI=ON",
        "-DSAMURAI_WITH_OPENMP=ON",
    )
    assert definitions == ["SAMURAI_FLUX_CONTAINER_XTENSOR", "SAMURAI_WITH_MPI", "SAMURAI_WITH_OPENMP"]
