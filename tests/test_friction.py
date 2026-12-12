"""Formula and regression tests for the Darcy friction models."""

import importlib.util
import math
from types import SimpleNamespace

import numpy as np
import pytest

from tsnetplus.kernels.python import solver as python_solver
from tsnetplus.kernels.python_original import solver as original_solver
from tsnetplus.kernels.python.initialize import _calculate_roughness_coefficient
from tsnetplus.kernels.friction import calibrate_quasi_steady_roughness


SOLVERS = [python_solver, original_solver]
if importlib.util.find_spec("numba") is not None:
    from tsnetplus.kernels.numba import solver as numba_solver

    SOLVERS.append(numba_solver)


def _epanet_reference(Re, relative_roughness):
    """Independent EPANET 2.2 Darcy factor calculation used as the oracle."""
    if Re <= 2000.0:
        return 64.0 / Re
    if Re >= 4000.0:
        argument = relative_roughness / 3.7 + 5.74 / Re**0.9
        return 0.25 / math.log10(argument) ** 2

    # Dunlop cubic interpolation as specified in the EPANET 2.2 manual.
    ab = 0.00328895476345399058690
    ac = -0.00514214965799093883760
    y2 = relative_roughness / 3.7 + ab
    y3 = -2.0 / math.log(10.0) * math.log(y2)
    fa = 1.0 / y3**2
    fb = (2.0 + ac / (y2 * y3)) * fa
    r = Re / 2000.0
    x1 = 7.0 * fa - fb
    x2 = 0.128 - 17.0 * fa + 2.5 * fb
    x3 = -0.128 + 13.0 * fa - 2.0 * fb
    x4 = 0.032 - 3.0 * fa + 0.5 * fb
    return x1 + r * (x2 + r * (x3 + r * x4))


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize(
    ("Re", "relative_roughness", "expected"),
    [
        (1000.0, 0.0002, 0.064),
        (1999.999, 0.0002, 0.032000016000008),
        (2000.0, 0.0002, 0.032),
        (2500.0, 0.0002, 0.029169384728759767),
        (3000.0, 0.0002, 0.03318367034117206),
        (3999.999, 0.0002, 0.040783735940949556),
        (4000.0, 0.0002, 0.04078373277375147),
        (4000.001, 0.0002, 0.04078372960653623),
        (10000.0, 0.0002, 0.03132355757005697),
    ],
)
def test_quasi_steady_factor_matches_epanet_regimes(
    solver, Re, relative_roughness, expected
):
    actual = solver.quasi_steady_friction_factor(Re, relative_roughness)
    assert actual == pytest.approx(expected, rel=1e-12)
    assert actual == pytest.approx(
        _epanet_reference(Re, relative_roughness), rel=1e-12
    )


@pytest.mark.parametrize("solver", SOLVERS)
def test_quasi_steady_resistance_is_signed_and_zero_at_zero_velocity(solver):
    def resistance(velocity):
        args = (
            "quasi-steady",
            0.03,
            0.1,
            velocity,
            0.0002,
            0.1,
            0.0,
            0.0,
            1000.0,
        )
        if solver is original_solver:
            args += (9.81,)
        return solver.cal_friction(*args)

    positive = resistance(0.5)
    negative = resistance(-0.5)
    zero = resistance(0.0)

    assert positive == pytest.approx(-negative)
    assert zero == 0.0


@pytest.mark.parametrize("solver", SOLVERS)
def test_steady_resistance_keeps_the_supplied_initial_factor(solver):
    args = ("steady", 0.025, 0.1, -0.5, 0.0002, 0.1, 0.0, 0.0, 1000.0)
    if solver is original_solver:
        args += (9.81,)

    actual = solver.cal_friction(*args)
    expected = 0.025 * 0.1 / (2.0 * 0.1) * -0.5 * abs(-0.5)
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize("Re", [2500.0, 8000.0])
def test_quasi_steady_initial_factor_calibrates_equivalent_roughness(Re):
    initial_factor = _epanet_reference(Re, 0.0025)
    roughness = calibrate_quasi_steady_roughness(
        initial_factor, Re, input_roughness=None, diameter=0.4
    )

    assert roughness == pytest.approx(0.0025, rel=1e-8, abs=1e-10)
    assert _epanet_reference(Re, roughness) == pytest.approx(
        initial_factor, rel=1e-10
    )


@pytest.mark.parametrize("Re", [2500.0, 8000.0])
def test_initializer_calibrates_nonzero_initial_factor(Re):
    diameter = 0.01
    input_roughness = 0.00001
    velocity = Re * 1.004e-6 / diameter
    expected_factor = _epanet_reference(Re, input_roughness / diameter)
    headloss = (
        expected_factor
        * (100.0 / diameter)
        * velocity**2
        / (2.0 * 9.81)
    )
    pipe = SimpleNamespace(
        name="calibrated",
        roughness=input_roughness,
        diameter=diameter,
        length=100.0,
        initial_Re=Re,
    )

    _calculate_roughness_coefficient(pipe, velocity, headloss)

    assert pipe.roughness == pytest.approx(expected_factor)
    assert pipe.quasi_steady_roughness_height == pytest.approx(
        input_roughness / diameter, rel=1e-8, abs=1e-10
    )


def test_laminar_and_zero_flow_roughness_fallbacks():
    assert calibrate_quasi_steady_roughness(
        0.04, 1000.0, input_roughness=0.001, diameter=0.5
    ) == pytest.approx(0.002)
    assert calibrate_quasi_steady_roughness(
        0.04, 1000.0, input_roughness=None, diameter=0.5
    ) == 0.0
    assert calibrate_quasi_steady_roughness(
        0.035, 0.0, input_roughness=0.001, diameter=0.5
    ) == pytest.approx(0.002)
    assert calibrate_quasi_steady_roughness(
        0.035, 0.0, input_roughness=None, diameter=0.5
    ) == 0.0
    assert calibrate_quasi_steady_roughness(
        0.01, 8000.0, input_roughness=None, diameter=0.5
    ) == 0.0


def test_zero_initial_flow_preserves_steady_factor_and_sets_quasi_roughness():
    pipe = SimpleNamespace(
        name="zero-flow",
        roughness=0.001,
        diameter=0.5,
        length=100.0,
        initial_Re=0.0,
    )
    _calculate_roughness_coefficient(pipe, v_init=0.0, hl_init=0.0)

    # The steady-mode friction factor remains the pre-existing fixed fallback.
    assert pipe.roughness == pytest.approx(1e-6)
    assert pipe.quasi_steady_roughness_height == pytest.approx(0.002)
    assert np.isfinite(pipe.roughness_height)


def test_zero_initial_flow_without_input_roughness_uses_smooth_fallback():
    pipe = SimpleNamespace(
        name="zero-flow-smooth",
        roughness=0.0,
        diameter=0.5,
        length=100.0,
        initial_Re=0.0,
    )
    _calculate_roughness_coefficient(pipe, v_init=0.0, hl_init=0.0)

    assert pipe.quasi_steady_roughness_height == 0.0
    assert pipe.quasi_steady_initial_factor == pytest.approx(0.035)
