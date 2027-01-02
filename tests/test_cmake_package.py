# Copyright 2018-2027 the samurai's authors
# SPDX-License-Identifier:  BSD-3-Clause

"""Build a project against an installed samurai, the way a user does.

The features samurai is built with are not exported: the consuming project
chooses its own with the options of samuraiConfig.cmake, and the --info output
of its program reports them.
"""

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CONSUMER = ROOT / "docs" / "source" / "howto" / "snippet" / "cmake"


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


# Included by the consuming project after project(): writes the path of its
# program, which depends on the generator and the platform.
PROGRAM_PATH = """file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/program-$<CONFIG>.txt" CONTENT "$<TARGET_FILE:my_executable>")\n"""


def configure_consumer(prefix, build, *options):
    build.mkdir(parents=True, exist_ok=True)
    include = build / "program-path.cmake"
    include.write_text(PROGRAM_PATH)
    return run(
        "cmake",
        "-S",
        str(CONSUMER),
        "-B",
        str(build),
        f"-DCMAKE_PREFIX_PATH={prefix}",
        f"-DCMAKE_PROJECT_INCLUDE={include}",
        "-DCMAKE_BUILD_TYPE=Release",
        *options,
    )


def build_consumer(prefix, build, *options):
    """Configure and build the consuming project; return its program."""
    result = configure_consumer(prefix, build, *options)
    assert result.returncode == 0, result.stdout + result.stderr
    result = run("cmake", "--build", str(build), "--config", "Release", "--target", "my_executable")
    assert result.returncode == 0, result.stdout + result.stderr
    return Path((build / "program-Release.txt").read_text())


def build_configuration(program, *names):
    """The values of `names` in the Build configuration section of `program --info`."""
    result = run(str(program), "--info")
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    start = next(i for i, line in enumerate(lines) if "Build configuration" in line)
    configuration = dict(line.split(":", 1) for line in lines[start + 1 :])
    configuration = {name.strip(): value.strip() for name, value in configuration.items()}
    return {name: configuration[name] for name in names}


@pytest.fixture(scope="module")
def installed_with_array_and_nan_checks(tmp_path_factory):
    return install_samurai(tmp_path_factory, "-DSAMURAI_FLUX_CONTAINER=array", "-DSAMURAI_CHECK_NAN=ON")


def test_consumer_gets_the_defaults(installed_with_array_and_nan_checks, tmp_path):
    program = build_consumer(installed_with_array_and_nan_checks, tmp_path)
    assert build_configuration(program, "flux container", "NaN checks") == {"flux container": "xtensor", "NaN checks": "OFF"}


def test_consumer_chooses_its_features(installed_with_array_and_nan_checks, tmp_path):
    program = build_consumer(
        installed_with_array_and_nan_checks,
        tmp_path,
        "-DSAMURAI_FLUX_CONTAINER=array",
        "-DSAMURAI_CHECK_NAN=ON",
    )
    assert build_configuration(program, "flux container", "NaN checks") == {"flux container": "array", "NaN checks": "ON"}


# The graph partitioners need MPI: both the samurai build and its package say so
# before looking for the partitioner.
PARTITIONERS = ("SAMURAI_WITH_PARMETIS", "SAMURAI_WITH_PTSCOTCH")


@pytest.mark.parametrize("option", PARTITIONERS)
def test_samurai_build_refuses_a_partitioner_without_mpi(option, tmp_path):
    result = run("cmake", "-S", str(ROOT), "-B", str(tmp_path), "-DSAMURAI_EMBED_GIT_SHA=OFF", f"-D{option}=ON")
    assert result.returncode != 0
    assert f"{option}=ON needs WITH_MPI=ON" in result.stderr


@pytest.mark.parametrize("option", PARTITIONERS)
def test_consumer_refuses_a_partitioner_without_mpi(installed_with_array_and_nan_checks, option, tmp_path):
    result = configure_consumer(installed_with_array_and_nan_checks, tmp_path, f"-D{option}=ON")
    assert result.returncode != 0
    assert f"{option}=ON needs SAMURAI_WITH_MPI=ON" in result.stderr


# Installing samurai with MPI needs Boost.MPI, a parallel HDF5, ParMETIS and
# nlohmann_json: these tests run in the MPI environment of the CI, which sets
# SAMURAI_MPI_BUILD_DIR.
needs_mpi = pytest.mark.skipif(
    "SAMURAI_MPI_BUILD_DIR" not in os.environ,
    reason="set SAMURAI_MPI_BUILD_DIR in an environment with MPI, Boost.MPI, a parallel HDF5, ParMETIS and nlohmann_json",
)

MPI_FEATURES = ("MPI", "OpenMP", "ParMETIS", "statistics")


@pytest.fixture(scope="module")
def installed_with_mpi_features(tmp_path_factory):
    return install_samurai(tmp_path_factory, "-DWITH_MPI=ON", "-DWITH_OPENMP=ON", "-DSAMURAI_WITH_PARMETIS=ON", "-DWITH_STATS=ON")


# Before, the exported target linked OpenMP::OpenMP_CXX, Boost::mpi and
# ParMETIS::ParMETIS, which a consumer without these options does not find: its
# configuration failed.
@needs_mpi
def test_consumer_without_mpi_features(installed_with_mpi_features, tmp_path):
    program = build_consumer(installed_with_mpi_features, tmp_path)
    assert build_configuration(program, *MPI_FEATURES) == dict.fromkeys(MPI_FEATURES, "OFF")


@needs_mpi
def test_consumer_with_mpi_features(installed_with_mpi_features, tmp_path):
    program = build_consumer(
        installed_with_mpi_features,
        tmp_path,
        "-DSAMURAI_WITH_MPI=ON",
        "-DSAMURAI_WITH_OPENMP=ON",
        "-DSAMURAI_WITH_PARMETIS=ON",
        "-DSAMURAI_WITH_STATS=ON",
    )
    assert build_configuration(program, *MPI_FEATURES) == dict.fromkeys(MPI_FEATURES, "ON")
    # --info exits before MPI starts: run the program on two ranks as well.
    result = run("mpiexec", "-n", "2", str(program))
    assert result.returncode == 0, result.stdout + result.stderr
