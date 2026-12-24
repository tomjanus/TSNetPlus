"""Smoke tests for the `tsnetplus` package.

These tests exercise the public API on the small network shipped with the
benchmark suite, so that a broken installation or a broken solver is caught
quickly.
"""

import importlib.util
import math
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


def run_simulation(kernel: ComputeBackend, friction: str = "steady", **iab_options):
    """Run a short valve-closure transient simulation with ``kernel``.

    ``iab_options`` are forwarded to the public simulator as the optional
    ``iab_normalization``, ``iab_k`` and ``iab_laminar_c_star`` keywords.
    """
    tm = tsnetplus.network.TransientModel(NETWORK)
    tm.set_wavespeed(1200.0)
    tm.set_time(SIMULATION_PERIOD, TIME_STEP)
    tm.valve_closure("3", [0.4, 0.0, 0.0, 1.0])
    tm = tsnetplus.simulation.initialize(tm, 0.0, "PDD", kernel)
    return tsnetplus.simulation.MOCSimulator(
        tm, "no", friction, kernel, **iab_options
    )


def _head(kernel: ComputeBackend, friction: str, **iab_options) -> np.ndarray:
    tm = run_simulation(kernel, friction, **iab_options)
    return np.asarray(tm.get_node("2").head, dtype=float)


def _first_step_valve_head(
    backend: ComputeBackend, friction: str = "unsteady", **iab_options
) -> tuple[float, float]:
    """Return public valve head and the equation-derived IAB head increment."""
    tm = tsnetplus.network.TransientModel(NETWORK)
    tm.set_wavespeed(1200.0)
    tm.set_time(0.1, TIME_STEP)
    tm = tsnetplus.simulation.initialize(tm, 0.0, "PDD", backend)
    pipe = next(pipe for _, pipe in tm.pipes() if pipe.name == "2")

    velocity = np.linspace(0.1, 0.5, len(pipe.initial_velocity))
    head = np.full_like(pipe.initial_head, 100.0)
    pipe.initial_velocity = velocity
    pipe.initial_head = head

    # Independent first-step oracle from docs/transient.rst: at the terminal
    # valve, the compatibility equation adds the integrated IAB gradient to
    # the quasi-steady Darcy increment. The first temporal acceleration is
    # zero; the spatial derivative follows from the prescribed initial profile.
    velocity_upstream = velocity[-2]
    velocity_at_valve = velocity[-1]
    spatial_acceleration = (
        velocity_at_valve - velocity_upstream
    ) / (pipe.length / pipe.number_of_segments)
    reynolds = abs(velocity_at_valve) * pipe.diameter / 1.004e-6
    if reynolds <= 2000.0:
        c_star = iab_options.get("iab_laminar_c_star", 0.00476)
    else:
        c_star = 7.41 / reynolds ** math.log10(
            14.3 / reynolds**0.05
        )
    k = iab_options.get("iab_k")
    if k is None:
        k = math.sqrt(c_star) / 2.0
    normalization = (
        2.0
        if iab_options.get("iab_normalization", "friction-factor")
        == "momentum-source"
        else 1.0
    )
    gravity = 9.8 if backend == ComputeBackend.ORIGINAL else 9.81
    expected_iab_head_increment = (
        normalization
        * k
        * pipe.wavev**2
        * TIME_STEP
        / (2.0 * gravity)
        * math.copysign(1.0, velocity_at_valve)
        * abs(spatial_acceleration)
    )

    tm = tsnetplus.simulation.MOCSimulator(
        tm, "no", friction, backend, **iab_options
    )
    actual_head = float(np.asarray(tm.get_node("3").head, dtype=float)[1])
    return actual_head, expected_iab_head_increment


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


@pytest.mark.parametrize("backend", [
    ComputeBackend.PYTHON,
    ComputeBackend.ORIGINAL,
    *([ComputeBackend.NUMBA] if importlib.util.find_spec("numba") else []),
])
def test_unsteady_spatial_secants_use_the_current_known_velocity(backend, monkeypatch):
    """Each update's interval secants belong to the velocity it receives."""
    import importlib

    simulator_module = importlib.import_module(
        {
            ComputeBackend.PYTHON: "tsnetplus.kernels.python.simulator",
            ComputeBackend.ORIGINAL: "tsnetplus.kernels.python_original.simulator",
            ComputeBackend.NUMBA: "tsnetplus.kernels.numba.simulator",
        }[backend]
    )
    tm = tsnetplus.network.TransientModel(NETWORK)
    tm.set_wavespeed(1200.0)
    tm.set_time(0.11, TIME_STEP)
    tm = tsnetplus.simulation.initialize(tm, 0.0, "PDD", backend)
    pipe = next(pipe for _, pipe in tm.pipes() if pipe.name == "2")
    pipe.initial_velocity = np.linspace(-0.2, 0.4, len(pipe.initial_velocity)) ** 2
    pipe.initial_head = np.full_like(pipe.initial_head, 100.0)

    updates = []

    def observe_call(kind, *args, **kwargs):
        if args[0] is pipe:
            if kind == "inner_pipe":
                velocity, secants = args[9], args[20]
            elif kind == "left_boundary":
                velocity, secants = args[5], args[17]
            else:
                velocity, secants = args[3], args[17]
            updates.append((velocity.copy(), secants.copy()))
        return originals[kind](*args, **kwargs)

    originals = {
        kind: getattr(simulator_module, kind)
        for kind in ("inner_pipe", "left_boundary", "right_boundary")
    }
    for kind in originals:
        monkeypatch.setattr(
            simulator_module,
            kind,
            lambda *args, _kind=kind, **kwargs: observe_call(
                _kind, *args, **kwargs
            ),
        )
    tsnetplus.simulation.MOCSimulator(tm, "no", "unsteady", backend)

    assert len(updates) >= 2
    spacing = pipe.length / pipe.number_of_segments
    assert not np.allclose(updates[0][0], updates[1][0])
    for known_velocity, supplied_secants in updates:
        np.testing.assert_allclose(
            supplied_secants,
            np.diff(known_velocity) / spacing,
            rtol=1e-13,
            atol=1e-13,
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


# ---------------------------------------------------------------------------
# Active IAB parameterization (issue #4)
# ---------------------------------------------------------------------------

# Documented tolerance for the iab_k=0 limiting case: the two modes share
# every arithmetic expression once the IAB source vanishes, so the head
# histories agree to floating-point noise rather than to a modelling
# assumption. Observed on the Tnet0 valve-closure case: the histories are
# bit-identical (max |difference| = 0.0) for the python, numba and original
# kernels; the declared tolerance only allows for reordering of the same
# operations.
ZERO_K_RTOL = 1e-12
ZERO_K_ATOL = 1e-12  # [m]


def _available_backends():
    backends = [ComputeBackend.PYTHON, ComputeBackend.ORIGINAL]
    if importlib.util.find_spec("numba") is not None:
        backends.append(ComputeBackend.NUMBA)
    return backends


@pytest.mark.parametrize("backend", _available_backends())
def test_zero_iab_k_unsteady_matches_quasi_steady(backend):
    """iab_k=0 removes the IAB source, so unsteady reduces to quasi-steady.

    The comparison is code-to-code (same kernel, two selectors), not a
    physical validation, and it uses the tolerance declared above.
    """
    quasi = _head(backend, "quasi-steady")
    zero_k = _head(backend, "unsteady", iab_k=0.0)

    assert quasi.shape == zero_k.shape
    finite = np.isfinite(quasi) & np.isfinite(zero_k)
    assert finite.any()
    assert np.abs(quasi[finite]).max() > 1.0  # not trivially zero
    np.testing.assert_allclose(
        zero_k[finite],
        quasi[finite],
        rtol=ZERO_K_RTOL,
        atol=ZERO_K_ATOL,
        err_msg=f"{backend.value} unsteady with iab_k=0 deviates from quasi-steady",
    )


def test_explicit_default_iab_options_reproduce_the_default_unsteady_run():
    """Passing the documented defaults leaves the active model unchanged."""
    default = _head(ComputeBackend.PYTHON, "unsteady")
    explicit = _head(
        ComputeBackend.PYTHON,
        "unsteady",
        iab_normalization="friction-factor",
        iab_k=None,
        iab_laminar_c_star=0.00476,
    )

    np.testing.assert_array_equal(explicit, default)


@pytest.mark.parametrize("backend", _available_backends())
def test_momentum_source_normalization_matches_documented_transient_equation(
    backend,
):
    """The documented factor of two holds through each public backend."""
    quasi_steady, _ = _first_step_valve_head(backend, "quasi-steady")
    default, expected_default_increment = _first_step_valve_head(backend)
    momentum, expected_momentum_increment = _first_step_valve_head(
        backend, iab_normalization="momentum-source"
    )

    assert default - quasi_steady == pytest.approx(
        expected_default_increment, rel=1e-3, abs=2e-5
    )
    assert momentum - quasi_steady == pytest.approx(
        expected_momentum_increment, rel=1e-3, abs=2e-5
    )
    assert expected_momentum_increment == pytest.approx(
        2.0 * expected_default_increment
    )


@pytest.mark.parametrize("backend", _available_backends())
def test_constant_iab_k_matches_documented_transient_equation(backend):
    """A constant run-level k matches the first-step equation in each backend."""
    quasi_steady, _ = _first_step_valve_head(backend, "quasi-steady")
    constant, expected_constant_increment = _first_step_valve_head(
        backend, iab_k=0.015
    )

    assert constant - quasi_steady == pytest.approx(
        expected_constant_increment, rel=1e-3, abs=2e-5
    )


def test_unsteady_legacy_ignores_the_iab_options():
    """The compatibility selector keeps its historical outputs."""
    with pytest.warns(DeprecationWarning, match="unsteady_legacy"):
        baseline = _head(ComputeBackend.PYTHON, "unsteady_legacy")
    with pytest.warns(DeprecationWarning, match="unsteady_legacy"):
        overridden = _head(
            ComputeBackend.PYTHON,
            "unsteady_legacy",
            iab_normalization="momentum-source",
            iab_k=0.0,
            iab_laminar_c_star=0.000476,
        )

    np.testing.assert_array_equal(overridden, baseline)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"iab_normalization": "jensen"}, "iab_normalization"),
        ({"iab_k": -1.0}, "iab_k"),
        ({"iab_k": float("nan")}, "iab_k"),
        ({"iab_laminar_c_star": 0.0}, "iab_laminar_c_star"),
    ],
)
def test_invalid_iab_options_raise_before_simulation(kwargs, match):
    """Option validation happens before any transient computation."""
    tm = tsnetplus.network.TransientModel(NETWORK)

    with pytest.raises(ValueError, match=match):
        tsnetplus.simulation.MOCSimulator(
            tm, "no", "unsteady", ComputeBackend.PYTHON, **kwargs
        )


@pytest.mark.parametrize("backend", _available_backends())
@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"iab_normalization": "jensen"}, "iab_normalization"),
        ({"iab_k": -1.0}, "iab_k"),
        ({"iab_laminar_c_star": 0.0}, "iab_laminar_c_star"),
    ],
)
def test_invalid_iab_options_raise_even_in_steady_mode(backend, kwargs, match):
    """IAB options are validated at entry regardless of the friction model.

    The options only change the calculations in active 'unsteady' mode,
    but an out-of-domain value is rejected in every mode.
    """
    tm = tsnetplus.network.TransientModel(NETWORK)

    with pytest.raises(ValueError, match=match):
        tsnetplus.simulation.MOCSimulator(tm, "no", "steady", backend, **kwargs)


def test_invalid_laminar_c_star_raises_when_constant_iab_k_is_supplied():
    """iab_k takes precedence for k, but iab_laminar_c_star is validated."""
    tm = tsnetplus.network.TransientModel(NETWORK)

    with pytest.raises(ValueError, match="iab_laminar_c_star"):
        tsnetplus.simulation.MOCSimulator(
            tm,
            "no",
            "steady",
            ComputeBackend.PYTHON,
            iab_k=0.015,
            iab_laminar_c_star=0.0,
        )
