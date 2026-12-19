"""Check the compile definitions a project using find_package(samurai) gets."""

import json
import re
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parent.parent
CONSUMER = ROOT / "docs" / "source" / "howto" / "snippet" / "cmake"


def run(*args):
    return subprocess.run(args, capture_output=True, text=True)


@pytest.fixture(scope="module")
def installed_with_array(tmp_path_factory):
    """samurai configured with SAMURAI_FLUX_CONTAINER=array and installed."""
    tmp = tmp_path_factory.mktemp("install")
    build, prefix = tmp / "build", tmp / "prefix"
    result = run(
        "cmake",
        "-S",
        str(ROOT),
        "-B",
        str(build),
        "-DSAMURAI_FLUX_CONTAINER=array",
        "-DSAMURAI_EMBED_GIT_SHA=OFF",
    )
    if result.returncode != 0:
        pytest.skip(f"samurai cannot be configured here:\n{result.stderr}")
    result = run("cmake", "--install", str(build), "--prefix", str(prefix))
    assert result.returncode == 0, result.stderr
    return prefix


def flux_containers(prefix, build, *options):
    """The SAMURAI_FLUX_CONTAINER_* macros the consuming project compiles with."""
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
    return re.findall(r"SAMURAI_FLUX_CONTAINER_(\w+)", commands[0]["command"])


# The flux container samurai was installed with is not exported: the consuming
# project gets exactly one, the one it asks for.
def test_consumer_keeps_the_default_flux_container(installed_with_array, tmp_path):
    assert flux_containers(installed_with_array, tmp_path) == ["XTENSOR"]


def test_consumer_chooses_its_flux_container(installed_with_array, tmp_path):
    assert flux_containers(installed_with_array, tmp_path, "-DSAMURAI_FLUX_CONTAINER=array") == ["ARRAY"]
