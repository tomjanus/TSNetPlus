"""Smoke tests for the `tsnetplus` package.

These tests exercise the public API on the small network shipped with the
benchmark suite, so that a broken installation or a broken solver is caught
quickly.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

import tsnetplus
from tsnetplus.backends import ComputeBackend

NETWORK = (
    Path(__file__).resolve().parents[1]
    / "benchmarks"
    / "networks"
    / "Tnet0.inp"
)

# A short simulation is enough to exercise the whole solver.
SIMULATION_PERIOD = 2.0
TIME_STEP = 0.01


def run_simulation(kernel: ComputeBackend, friction: str = "steady"):
    """Run a short valve-closure transient simulation with ``kernel``."""
    tm = tsnetplus.network.TransientModel(NETWORK)
    tm.set_wavespeed(1200.0)
    tm.set_time(SIMULATION_PERIOD, TIME_STEP)
    tm.valve_closure("3", [0.4, 0.0, 0.0, 1.0])
    tm = tsnetplus.simulation.initialize(tm, 0.0, "PDD", kernel)
    return tsnetplus.simulation.MOCSimulator(tm, "no", friction, kernel)


def test_package_metadata():
    """The package exposes a version and the two public helpers."""
    assert isinstance(tsnetplus.__version__, str)
    assert callable(tsnetplus.configure_logging)


def test_compute_backend_members():
    """All documented kernels are selectable."""
    for name in ("PYTHON", "NUMBA", "ORIGINAL"):
        assert hasattr(ComputeBackend, name)


def test_python_kernel_produces_results():
    """The default kernel simulates the network and returns results."""
    tm = run_simulation(ComputeBackend.PYTHON)

    assert len(tm.simulation_timestamps) > 0
    head = np.asarray(tm.get_node("2").head, dtype=float)
    assert head.size > 0
    assert np.isfinite(head).any()
    assert np.nanmax(head) > 0.0


def test_backends_agree():
    """The optimised kernels agree with the upstream kernel closely.

    The kernels are not bit-identical (see the performance page of the
    documentation), so the comparison uses a tolerance rather than exact
    equality.
    """
    reference = run_simulation(ComputeBackend.ORIGINAL)

    for kernel in (ComputeBackend.PYTHON, ComputeBackend.NUMBA):
        tm = run_simulation(kernel)
        expected = np.asarray(reference.get_node("2").head, dtype=float)
        actual = np.asarray(tm.get_node("2").head, dtype=float)

        assert expected.shape == actual.shape
        finite = np.isfinite(expected) & np.isfinite(actual)
        assert finite.any()
        np.testing.assert_allclose(
            actual[finite],
            expected[finite],
            rtol=1e-3,
            atol=0.1,
            err_msg=f"{kernel.value} deviates from the original kernel",
        )


def test_quasi_steady_python_and_reference_kernels_agree():
    """The corrected quasi-steady factor is used by maintained kernels."""
    reference = run_simulation(ComputeBackend.ORIGINAL, "quasi-steady")
    expected_head = np.asarray(reference.get_node("2").head, dtype=float)
    backends = [ComputeBackend.PYTHON]
    if importlib.util.find_spec("numba") is not None:
        backends.append(ComputeBackend.NUMBA)

    for backend in backends:
        actual = run_simulation(backend, "quasi-steady")
        actual_head = np.asarray(actual.get_node("2").head, dtype=float)
        assert expected_head.shape == actual_head.shape
        finite = np.isfinite(expected_head) & np.isfinite(actual_head)
        assert finite.any()
        np.testing.assert_allclose(
            actual_head[finite],
            expected_head[finite],
            rtol=1e-3,
            atol=0.1,
        )


def test_unsteady_python_and_reference_kernels_agree():
    """The corrected IAB source is integrated consistently by each kernel."""
    reference = run_simulation(ComputeBackend.ORIGINAL, "unsteady")
    expected_head = np.asarray(reference.get_node("2").head, dtype=float)
    backends = [ComputeBackend.PYTHON]
    if importlib.util.find_spec("numba") is not None:
        backends.append(ComputeBackend.NUMBA)

    for backend in backends:
        actual = run_simulation(backend, "unsteady")
        actual_head = np.asarray(actual.get_node("2").head, dtype=float)
        assert expected_head.shape == actual_head.shape
        finite = np.isfinite(expected_head) & np.isfinite(actual_head)
        assert finite.any()
        np.testing.assert_allclose(
            actual_head[finite],
            expected_head[finite],
            rtol=1e-3,
            atol=0.1,
        )


@pytest.mark.parametrize(
    ("backend", "expected_last_head"),
    [
        (ComputeBackend.PYTHON, 755.3478944928222),
        (ComputeBackend.ORIGINAL, 755.3595581054688),
        (ComputeBackend.NUMBA, 755.3478944921683),
    ],
)
def test_unsteady_legacy_warns_and_preserves_previous_result(
    backend, expected_last_head
):
    """Legacy mode stays reproducible while the active mode is corrected."""
    if (
        backend == ComputeBackend.NUMBA
        and importlib.util.find_spec("numba") is None
    ):
        pytest.skip("Numba is not installed")

    with pytest.warns(DeprecationWarning, match="unsteady_legacy"):
        tm = run_simulation(backend, "unsteady_legacy")

    head = np.asarray(tm.get_node("3").head, dtype=float)
    assert head[-1] == pytest.approx(expected_last_head, rel=1e-10)
