# Copyright 2018-2027 the samurai's authors
# SPDX-License-Identifier:  BSD-3-Clause

import h5py
import os
import pytest
import subprocess
import sys
from pathlib import Path

path = "finite_volume"


@pytest.fixture
def config():
    return {"path": path}


def get_executable(path, filename):
    if os.path.exists(os.path.join(path, filename)):
        return os.path.join(path, filename)
    return os.path.join(path, "Release", filename)


@pytest.mark.h5diff()
@pytest.mark.parametrize(
    "exec, Tf",
    [
        ("finite-volume-advection-1d", "0.1"),
        ("finite-volume-scalar-burgers-2d", "0.001"),
    ],
)
def test_finite_volume_demo_with_restart(exec, Tf, config):
    cmd = [
        get_executable(Path("../build/demos/FiniteVolume/"), exec),
        "--path",
        config["path"],
        "--filename",
        config["filename"],
        "--Tf",
        Tf,
    ]
    output = subprocess.run(cmd, check=True, capture_output=True)

    cmd = [
        get_executable(Path("../build/demos/FiniteVolume/"), exec),
        "--path",
        config["path"],
        "--filename",
        config["filename"],
        "--Tf",
        Tf,
        "--restart-file",
        os.path.join(config["path"], f"{config['filename']}_restart_init"),
    ]
    output = subprocess.run(cmd, check=True, capture_output=True)


@pytest.mark.h5diff()
@pytest.mark.parametrize(
    "exec, Tf",
    [
        ("finite-volume-advection-2d", "0.01"),
    ],
)
def test_finite_volume_advection_2d(exec, Tf, config):
    cmd = [
        get_executable(Path("../build/demos/FiniteVolume/"), exec),
        "--path",
        config["path"],
        "--filename",
        config["filename"],
        "--Tf",
        Tf,
    ]
    output = subprocess.run(cmd, check=True, capture_output=True)


@pytest.mark.h5diff()
@pytest.mark.parametrize(
    "exec, Tf",
    [
        ("finite-volume-amr-burgers-hat", "1"),
        ("finite-volume-level-set-amr", "0.1"),
        ("finite-volume-level-set-mra", "0.1"),
        ("finite-volume-level-set-from-scratch", "0.1"),
    ],
)
def test_finite_volume_demo(exec, Tf, config):
    # TODO: add the restart for AMR example
    cmd = [
        get_executable(Path("../build/demos/FiniteVolume/"), exec),
        "--path",
        config["path"],
        "--filename",
        config["filename"],
        "--Tf",
        Tf,
    ]
    output = subprocess.run(cmd, check=True, capture_output=True)


def test_finite_volume_level_set_amr_corners(tmp_path):
    # --min-corner and --max-corner take one value per dimension: the mesh must
    # cover exactly the box they describe.
    cmd = [
        get_executable(Path("../build/demos/FiniteVolume/"), "finite-volume-level-set-amr"),
        "--path",
        str(tmp_path),
        "--filename",
        "corners",
        "--Tf",
        "0.01",
        "--min-corner",
        "-1",
        "0.5",
        "--max-corner",
        "1",
        "2",
    ]
    subprocess.run(cmd, check=True, capture_output=True)

    with h5py.File(tmp_path / "corners.h5", "r") as f:
        points = f["mesh"]["points"][:]
    assert points[:, 0].min() == pytest.approx(-1)
    assert points[:, 0].max() == pytest.approx(1)
    assert points[:, 1].min() == pytest.approx(0.5)
    assert points[:, 1].max() == pytest.approx(2)


@pytest.mark.parametrize("min_level, max_level", [(1, 5), (1, 6)])
def test_finite_volume_amr_burgers_hat_adaptation_ends(min_level, max_level, tmp_path):
    # A pass of the mesh adaptation moves a cell by one level at most, so the
    # adaptation reaches its fixed point within one pass per level, plus the
    # pass that finds nothing left to change. With these levels it used to
    # flip between two meshes forever: the demo is stopped as soon as it
    # exceeds that bound, so that the test fails instead of hanging.
    max_passes = max_level - min_level + 2
    cmd = [
        get_executable(
            Path("../build/demos/FiniteVolume/"), "finite-volume-amr-burgers-hat"
        ),
        "--path",
        str(tmp_path),
        "--min-level",
        str(min_level),
        "--max-level",
        str(max_level),
        "--Tf",
        "0.6",
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as process:
        for line in process.stdout:
            if line.strip().startswith("mesh adaptation:"):
                n_passes = int(line.split(":")[1]) + 1
                if n_passes > max_passes:
                    process.kill()
                    pytest.fail(
                        f"the mesh adaptation did not end after {max_passes} passes"
                    )
    assert process.returncode == 0


@pytest.mark.h5diff()
@pytest.mark.parametrize("time_scheme", ["explicit", "implicit"])
def test_finite_volume_demo_heat(time_scheme, config):
    cmd = [
        get_executable(Path("../build/demos/FiniteVolume/"), "finite-volume-heat"),
        "--path",
        config["path"],
        "--filename",
        config["filename"],
        "--save-final-state-only",
        "--init-sol=dirac",
        "--Tf=0.1",
        "--min-level=3",
        "--max-level=6",
    ]
    if time_scheme == "explicit":
        cmd.append("--explicit")
    output = subprocess.run(cmd, check=True, capture_output=True)


@pytest.mark.h5diff()
@pytest.mark.parametrize("time_scheme", ["explicit", "implicit"])
def test_finite_volume_demo_heat_heterogeneous(time_scheme, config):
    cmd = [
        get_executable(
            Path("../build/demos/FiniteVolume/"), "finite-volume-heat-heterogeneous"
        ),
        "--path",
        config["path"],
        "--filename",
        config["filename"],
        "--save-final-state-only",
        "--Tf=0.1",
        "--min-level=3",
        "--max-level=6",
    ]
    if time_scheme == "explicit":
        cmd.append("--explicit")
    else:
        cmd.extend(["-ksp_type", "preonly", "-pc_type", "lu"])
    output = subprocess.run(cmd, check=True, capture_output=True)


@pytest.mark.h5diff()
def test_finite_volume_demo_stokes_stationary(config):
    cmd = [
        get_executable(Path("../build/demos/FiniteVolume/"), "finite-volume-stokes-2d"),
        "--path",
        config["path"],
        "--filename",
        config["filename"],
        "--test-case=s",
        "--min-level=5",
        "--max-level=5",
    ]
    output = subprocess.run(cmd, check=True, capture_output=True)


@pytest.mark.h5diff()
def test_finite_volume_demo_stokes_nonstationary(config):
    cmd = [
        get_executable(Path("../build/demos/FiniteVolume/"), "finite-volume-stokes-2d"),
        "--path",
        config["path"],
        "--filename",
        config["filename"],
        "--test-case=ns",
        "--nfiles=1",
        "--min-level=3",
        "--max-level=6",
        "--Tf=0.1",
    ]
    output = subprocess.run(cmd, check=True, capture_output=True)


@pytest.mark.h5diff()
def test_finite_volume_demo_burgers(config):
    cmd = [
        get_executable(Path("../build/demos/FiniteVolume/"), "finite-volume-burgers"),
        "--path",
        config["path"],
        "--filename",
        config["filename"],
        "--nfiles=1",
        "--min-level=3",
        "--max-level=6",
        "--init-sol=hat",
        "--Tf=0.1",
    ]
    output = subprocess.run(cmd, check=True, capture_output=True)


@pytest.mark.h5diff()
def test_finite_volume_demo_mra_burgers(config):
    cmd = [
        get_executable(
            Path("../build/demos/FiniteVolume/"), "finite-volume-burgers-mra"
        ),
        "--path",
        config["path"],
        "--filename",
        config["filename"],
        "--nfiles=1",
        "--min-level=2",
        "--max-level=9",
        "--init-sol=hat",
        "--mr-eps=1e-5",
    ]
    output = subprocess.run(cmd, check=True, capture_output=True)


@pytest.mark.h5diff()
@pytest.mark.parametrize(
    "scheme",
    [
        "imp_diff_imp_react",
        "exp_diff_imp_react",
        "imp_diff_exp_react",
        "exp_diff_exp_react",
    ],
)
def test_finite_volume_demo_nagumo(scheme, config):
    cmd = [
        get_executable(Path("../build/demos/FiniteVolume/"), "finite-volume-nagumo"),
        "--path",
        config["path"],
        "--filename",
        config["filename"],
        "--save-final-state-only",
        "--min-level=4",
        "--max-level=8",
    ]
    if scheme == "imp_diff_imp_react":
        cmd.extend(["--Tf=0.1", "--dt=0.02"])
    elif scheme == "exp_diff_imp_react":
        cmd.extend(["--Tf=0.01", "--explicit-diffusion"])
    elif scheme == "imp_diff_exp_react":
        cmd.extend(["--Tf=0.1", "--dt=0.02", "--explicit-reaction"])
    elif scheme == "exp_diff_exp_react":
        cmd.extend(["--Tf=0.01", "--explicit-diffusion", "--explicit-reaction"])
    output = subprocess.run(cmd, check=True, capture_output=True)


@pytest.mark.h5diff(atol=1e-6, rtol=1e-5)
def test_finite_volume_demo_lid_driven_cavity(config):
    cmd = [
        get_executable(
            Path("../build/demos/FiniteVolume/"), "finite-volume-lid-driven-cavity"
        ),
        "--path",
        config["path"],
        "--filename",
        config["filename"],
        "--nfiles=1",
        "--min-level=3",
        "--max-level=6",
        "--Tf=0.03",
        "-pc_type",
        "qr",  # we use QR because MUMPS yields different results on macos and linux, so the comparison fails on the CI
    ]
    output = subprocess.run(cmd, check=True, capture_output=True)


@pytest.mark.h5diff(atol=1e-4, rtol=1e-4)
def test_finite_volume_demo_diff_heated_cavity(config):
    cmd = [
        get_executable(
            Path("../build/demos/FiniteVolume/"), "finite-volume-diff-heated-cavity"
        ),
        "--path",
        config["path"],
        "--filename",
        config["filename"],
        "--nfiles=1",
        "--Tf=0.7",
        "-pc_type",
        "qr",  # we use QR because MUMPS yields different results on macos and linux, so the comparison fails on the CI
    ]
    output = subprocess.run(cmd, check=True, capture_output=True)


@pytest.mark.h5diff()
@pytest.mark.parametrize("time_scheme", ["explicit", "implicit"])
def test_finite_volume_demo_linear_convection(time_scheme, config):
    cmd = [
        get_executable(
            Path("../build/demos/FiniteVolume/"), "finite-volume-linear-convection"
        ),
        "--path",
        config["path"],
        "--filename",
        config["filename"],
        "--nfiles=1",
        "--min-level=1",
        "--max-level=6",
        "--Tf=0.1",
    ]
    if time_scheme == "implicit":
        cmd.append("--implicit")
    output = subprocess.run(cmd, check=True, capture_output=True)


# The 3D variants share the source of the 2D demos: check that they run.
@pytest.mark.parametrize("time_scheme", ["explicit", "implicit"])
@pytest.mark.parametrize(
    "exec, options",
    [
        ("finite-volume-heat-3d", ["--save-final-state-only", "--init-sol=crenel"]),
        ("finite-volume-linear-convection-3d", ["--nfiles=1"]),
    ],
)
def test_finite_volume_demo_3d(exec, options, time_scheme, tmp_path):
    cmd = [
        get_executable(Path("../build/demos/FiniteVolume/"), exec),
        "--path",
        str(tmp_path),
        "--min-level=2",
        "--max-level=4",
        "--Tf=0.01",
        *options,
    ]
    if time_scheme == "explicit" and exec == "finite-volume-heat-3d":
        cmd.append("--explicit")
    if time_scheme == "implicit" and exec == "finite-volume-linear-convection-3d":
        cmd.append("--implicit")
    subprocess.run(cmd, check=True, capture_output=True)


@pytest.mark.h5diff()
def test_finite_volume_demo_obstacle_linear_convection(config):
    cmd = [
        get_executable(
            Path("../build/demos/FiniteVolume/"),
            "finite-volume-linear-convection-obstacle",
        ),
        "--path",
        config["path"],
        "--filename",
        config["filename"],
        "--nfiles=1",
        "--Tf=0.3",
    ]
    output = subprocess.run(cmd, check=True, capture_output=True)


@pytest.mark.parametrize("max_level", range(8, 14))
@pytest.mark.parametrize("enable_flux_reconstruction", [True, False])
@pytest.mark.parametrize("eps", [1e-2, 1e-3, 1e-4])
def test_finite_volume_burgers_os(max_level, enable_flux_reconstruction, eps, config):
    cmd = [
        get_executable(
            Path("../build/demos/FiniteVolume/"), "finite-volume-burgers-os"
        ),
        "--Tf=0.6",
        "--nfiles=1",
        "--min-level=3",
        f"--max-level={max_level}",
        f"--mr-eps={eps}",
    ]
    if enable_flux_reconstruction:
        cmd.append("--enable-max-level-flux")
    output = subprocess.run(cmd, check=True, capture_output=True)


def test_finite_volume_burgers_os_default_options(tmp_path):
    # The default mesh is uniform (min level == max level), so the adaptation does
    # nothing and leaves the ghost update to the scheme.
    cmd = [
        get_executable(
            Path("../build/demos/FiniteVolume/"), "finite-volume-burgers-os"
        ),
        "--path",
        str(tmp_path),
        "--nfiles=1",
    ]
    output = subprocess.run(cmd, check=True, capture_output=True)


def _datasets(filename):
    """Return the bytes of every dataset of an HDF5 file, by name.

    A compound dataset is compared member by member: the padding between
    its members is not part of its values.
    """

    def values(data):
        if data.dtype.names:
            return {member: data[member].tobytes() for member in data.dtype.names}
        return data.tobytes()

    datasets = {}
    with h5py.File(filename, "r") as f:
        f.visititems(
            lambda name, obj: datasets.__setitem__(name, values(obj[()]))
            if isinstance(obj, h5py.Dataset)
            else None
        )
    return datasets


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="MALLOC_PERTURB_ is a glibc feature"
)
@pytest.mark.parametrize(
    "exec, Tf",
    [
        ("finite-volume-advection-1d", "0.1"),
        ("finite-volume-advection-2d", "0.01"),
    ],
)
def test_finite_volume_demo_ignores_uninitialized_memory(exec, Tf, tmp_path):
    # glibc fills each new allocation with the byte given in MALLOC_PERTURB_.
    # A demo that reads memory it never wrote (or writes it to a file) gives
    # different files from one value to the other.
    outputs = []
    for perturb in ["0", "165", "42"]:
        path = tmp_path / f"perturb_{perturb}"
        cmd = [
            get_executable(Path("../build/demos/FiniteVolume/"), exec),
            "--path",
            str(path),
            "--Tf",
            Tf,
        ]
        env = dict(os.environ, MALLOC_PERTURB_=perturb)
        subprocess.run(cmd, check=True, capture_output=True, env=env)
        outputs.append(
            {f.name: _datasets(f) for f in sorted(path.glob("*.h5"))}
        )

    assert outputs[0], "the demo wrote no HDF5 file"
    for output in outputs[1:]:
        assert output.keys() == outputs[0].keys()
        for filename, datasets in output.items():
            assert datasets.keys() == outputs[0][filename].keys(), filename
            for name, data in datasets.items():
                assert data == outputs[0][filename][name], f"{filename}:{name}"
