# Copyright 2018-2027 the samurai's authors
# SPDX-License-Identifier:  BSD-3-Clause

"""Check the SAMURAI_MAX_LEVEL option of the build tree and of the installed package."""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CHECK_SCRIPT = ROOT / "cmake" / "samuraiMaxLevel.cmake"
CONSUMER = ROOT / "docs" / "source" / "howto" / "snippet" / "cmake"


def run(*args, **kwargs):
    return subprocess.run(args, capture_output=True, text=True, **kwargs)


def check_value(value):
    return run("cmake", f"-DSAMURAI_MAX_LEVEL={value}", "-P", str(CHECK_SCRIPT))


@pytest.mark.parametrize("value", ["0", "20", "30"])
def test_accepts_decimal_levels_up_to_30(value):
    result = check_value(value)
    assert result.returncode == 0, result.stderr


# 024 would be the octal literal 20 for the compiler, and 08 is not a literal at all.
@pytest.mark.parametrize("value", ["", "abc", "-1", "024", "08", "31", "100"])
def test_refuses_other_values(value):
    result = check_value(value)
    assert result.returncode != 0
    assert "SAMURAI_MAX_LEVEL must be a decimal integer from 0 to 30" in result.stderr


def compile_config(level, tmp_path):
    cxx = os.environ.get("CXX") or shutil.which("c++")
    if cxx is None:
        pytest.skip("no C++ compiler found")
    source = tmp_path / "config.cpp"
    source.write_text("#include <samurai/samurai_config.hpp>\n")
    return run(
        cxx,
        "-std=c++20",
        "-fsyntax-only",
        f"-I{ROOT / 'include'}",
        f"-DSAMURAI_MAX_LEVEL={level}",
        str(source),
    )


def test_header_accepts_30(tmp_path):
    result = compile_config(30, tmp_path)
    assert result.returncode == 0, result.stderr


def test_header_refuses_31(tmp_path):
    result = compile_config(31, tmp_path)
    assert result.returncode != 0
    assert "SAMURAI_MAX_LEVEL is too large" in result.stderr


@pytest.fixture(scope="module")
def installed_with_24(tmp_path_factory):
    """samurai configured with SAMURAI_MAX_LEVEL=24 and installed."""
    tmp = tmp_path_factory.mktemp("install")
    build, prefix = tmp / "build", tmp / "prefix"
    result = run(
        "cmake",
        "-S",
        str(ROOT),
        "-B",
        str(build),
        "-DSAMURAI_MAX_LEVEL=24",
        "-DSAMURAI_EMBED_GIT_SHA=OFF",
    )
    assert result.returncode == 0, result.stderr
    result = run("cmake", "--install", str(build), "--prefix", str(prefix))
    assert result.returncode == 0, result.stderr
    return prefix


def consumer_definitions(prefix, build, *options):
    """The SAMURAI_MAX_LEVEL definitions a project using find_package(samurai) compiles with."""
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
    return re.findall(r"SAMURAI_MAX_LEVEL=(\d+)", commands[0]["command"])


# The installed package does not export the level samurai was built with:
# the consuming project gets exactly one definition, its own.
def test_consumer_keeps_the_default(installed_with_24, tmp_path):
    assert consumer_definitions(installed_with_24, tmp_path) == ["20"]


def test_consumer_sets_its_own_level(installed_with_24, tmp_path):
    assert consumer_definitions(installed_with_24, tmp_path, "-DSAMURAI_MAX_LEVEL=22") == ["22"]


def test_consumer_level_is_checked(installed_with_24, tmp_path):
    result = run(
        "cmake",
        "-S",
        str(CONSUMER),
        "-B",
        str(tmp_path),
        f"-DCMAKE_PREFIX_PATH={installed_with_24}",
        "-DSAMURAI_MAX_LEVEL=024",
    )
    assert result.returncode != 0
    assert "SAMURAI_MAX_LEVEL must be a decimal integer from 0 to 30" in result.stderr
