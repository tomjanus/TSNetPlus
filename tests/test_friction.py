"""Formula and regression tests for the Darcy friction models."""

import importlib.util
import math
from types import SimpleNamespace

import numpy as np
import pytest

from tsnetplus.kernels.python import solver as python_solver
from tsnetplus.kernels.python_original import solver as original_solver
from tsnetplus.kernels.python.initialize import _calculate_roughness_coefficient
from tsnetplus.kernels.python_original.initialize import cal_roughness_coef
from tsnetplus.kernels.friction import (
    DEFAULT_IAB_LAMINAR_C_STAR,
    build_iab_options,
    calibrate_quasi_steady_roughness,
)
from tsnetplus.kernels.constants import ST_GRAVITY


SOLVERS = [python_solver, original_solver]
INITIALIZERS = [
    lambda pipe, method: _calculate_roughness_coefficient(
        pipe, 0.0, 0.0, headloss_method=method
    ),
    lambda pipe, method: cal_roughness_coef(
        pipe, 0.0, 0.0, headloss_method=method
    ),
]
if importlib.util.find_spec("numba") is not None:
    from tsnetplus.kernels.numba import solver as numba_solver
    from tsnetplus.kernels.numba.initialize import (
        _calculate_roughness_coefficient as numba_calculate_roughness_coefficient,
    )

    SOLVERS.append(numba_solver)
    INITIALIZERS.append(
        lambda pipe, method: numba_calculate_roughness_coefficient(
            pipe, 0.0, 0.0, headloss_method=method
        )
    )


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

    _calculate_roughness_coefficient(
        pipe, velocity, headloss, headloss_method="D-W"
    )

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


@pytest.mark.parametrize("initializer", INITIALIZERS)
@pytest.mark.parametrize("headloss_method", ["H-W", None])
def test_non_darcy_roughness_is_not_used_as_darcy_roughness(
    initializer, headloss_method
):
    pipe = SimpleNamespace(
        name="hazen-williams-zero-flow",
        roughness=130.0,
        diameter=0.5,
        length=100.0,
        initial_Re=0.0,
    )

    initializer(pipe, headloss_method)

    assert pipe.quasi_steady_roughness_height == 0.0
    assert pipe.quasi_steady_initial_factor == pytest.approx(0.035)


@pytest.mark.parametrize("initializer", INITIALIZERS)
def test_zero_initial_flow_preserves_steady_factor_and_sets_quasi_roughness(
    initializer,
):
    pipe = SimpleNamespace(
        name="zero-flow",
        roughness=0.001,
        diameter=0.5,
        length=100.0,
        initial_Re=0.0,
    )
    initializer(pipe, "D-W")

    # The steady-mode friction factor remains the pre-existing fixed fallback.
    assert pipe.roughness == pytest.approx(1e-6)
    assert pipe.quasi_steady_roughness_height == pytest.approx(0.002)
    assert np.isfinite(pipe.roughness_height)


@pytest.mark.parametrize("initializer", INITIALIZERS)
def test_zero_initial_flow_without_input_roughness_uses_smooth_fallback(
    initializer,
):
    pipe = SimpleNamespace(
        name="zero-flow-smooth",
        roughness=0.0,
        diameter=0.5,
        length=100.0,
        initial_Re=0.0,
    )
    initializer(pipe, "D-W")

    assert pipe.quasi_steady_roughness_height == 0.0
    assert pipe.quasi_steady_initial_factor == pytest.approx(0.035)


def _unsteady_friction(solver, Re, dVdt, dVdx, velocity, wave_speed, iab=None):
    if solver is original_solver:
        return solver.unsteady_friction(
            Re, dVdt, dVdx, velocity, wave_speed, ST_GRAVITY, iab=iab
        )
    return solver.unsteady_friction(
        Re, dVdt, dVdx, velocity, wave_speed, iab=iab
    )


def _cal_friction(solver, friction, velocity, dt=0.1, dVdt=0.0, dVdx=0.0, iab=None):
    args = (
        friction,
        0.03,
        0.1,
        velocity,
        0.0002,
        dt,
        dVdt,
        dVdx,
        1000.0,
    )
    if solver is original_solver:
        args += (ST_GRAVITY,)
    return solver.cal_friction(*args, iab=iab)


def _unsteady_increment(solver, dt, dVdt, velocity=0.0, dVdx=0.0, iab=None):
    return _cal_friction(
        solver, "unsteady", velocity, dt=dt, dVdt=dVdt, dVdx=dVdx, iab=iab
    )


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("Re", [0.0, 1000.0, 2000.0, 2000.0001, 8000.0])
def test_iab_uses_correct_coefficient_sign_and_head_gradient_units(solver, Re):
    if Re <= 2000.0:
        C_star = 0.00476
    else:
        C_star = 7.41 / Re ** math.log10(14.3 / Re**0.05)
    coefficient = math.sqrt(C_star) / 2.0
    expected_gradient = coefficient / (2.0 * ST_GRAVITY) * (
        2.0 - 1000.0 * 1.5
    )
    actual = _unsteady_friction(solver, Re, 2.0, 1.5, 0.5, 1000.0)
    assert actual == pytest.approx(expected_gradient)

    reverse = _unsteady_friction(solver, Re, 2.0, 1.5, -0.5, 1000.0)
    assert reverse == pytest.approx(
        coefficient / (2.0 * ST_GRAVITY) * (2.0 + 1000.0 * 1.5)
    )


@pytest.mark.parametrize("solver", SOLVERS)
def test_unsteady_moc_increment_is_integrated_with_g_dt(solver):
    coefficient = math.sqrt(0.00476) / 2.0
    increment_1 = _unsteady_increment(solver, 0.01, 2.0)
    increment_2 = _unsteady_increment(solver, 0.02, 2.0)

    assert increment_1 == pytest.approx(0.01 * coefficient)
    assert increment_2 == pytest.approx(2.0 * increment_1)


@pytest.mark.parametrize("solver", SOLVERS)
def test_unsteady_quasi_steady_part_uses_regime_aware_factor(solver):
    velocity = 0.5
    diameter = 0.1
    reynolds = velocity * diameter / 1.004e-6
    expected_factor = _epanet_reference(reynolds, 0.0002)
    expected = expected_factor * 0.01 / (2.0 * diameter) * velocity**2

    actual = _unsteady_increment(solver, 0.01, 0.0, velocity)
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize("solver", SOLVERS)
def test_initial_unsteady_step_has_zero_temporal_acceleration(solver):
    increment = _unsteady_increment(solver, 0.01, 0.0)
    assert increment == 0.0


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("node_index", [0, 1])
def test_quasi_steady_dead_end_uses_same_friction_increment_for_head_and_velocity(
    solver, node_index
):
    endpoint = SimpleNamespace(demand_coeff=0.0, emitter_coeff=0.0)
    pipe = SimpleNamespace(
        diameter=0.1,
        theta=0.0,
        start_node=endpoint,
        end_node=endpoint,
    )
    head_0 = 100.0
    velocity_0 = 0.5
    wave_speed = 1000.0
    friction_factor = 0.03
    diameter = 0.1
    dt = 0.01
    args = (
        pipe,
        head_0,
        velocity_0,
        0.0,
        node_index,
        wave_speed,
    )
    if solver is original_solver:
        args += (ST_GRAVITY,)
    args += (
        friction_factor,
        diameter,
        dt,
        0.0002,
        "quasi-steady",
        0.0,
        0.0,
    )

    head, velocity = solver.dead_end(*args)

    reynolds = velocity_0 * diameter / 1.004e-6
    local_factor = _epanet_reference(reynolds, 0.0002)
    friction_increment = (
        local_factor
        * dt
        / (2.0 * diameter)
        * velocity_0
        * abs(velocity_0)
    )
    head_sign = -1.0 if node_index == 0 else 1.0
    assert head == pytest.approx(
        head_0
        + head_sign * wave_speed / ST_GRAVITY
        * (velocity_0 - friction_increment)
    )
    assert velocity == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("node_index", [0, 1])
def test_unsteady_dead_end_uses_same_friction_increment_for_head_and_velocity(
    solver, node_index
):
    endpoint = SimpleNamespace(demand_coeff=0.0, emitter_coeff=0.0)
    pipe = SimpleNamespace(
        diameter=0.1,
        theta=0.0,
        start_node=endpoint,
        end_node=endpoint,
    )
    args = (
        pipe,
        100.0,
        0.0,
        0.0,
        node_index,
        1000.0,
    )
    if solver is original_solver:
        args += (ST_GRAVITY,)
    args += (
        0.03,
        0.1,
        0.01,
        0.0002,
        "unsteady",
        0.0,
        2.0,
    )
    head, velocity = solver.dead_end(*args)

    increment = _unsteady_increment(solver, 0.01, 2.0)
    head_sign = 1.0 if node_index == 0 else -1.0
    assert head == pytest.approx(
        100.0 + head_sign * 1000.0 / ST_GRAVITY * increment
    )
    assert velocity == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("node_index", [0, 1])
def test_legacy_dead_end_preserves_historical_velocity_friction(
    solver, node_index
):
    endpoint = SimpleNamespace(demand_coeff=0.0, emitter_coeff=0.0)
    pipe = SimpleNamespace(
        diameter=0.1,
        theta=0.0,
        start_node=endpoint,
        end_node=endpoint,
    )
    velocity_0 = 0.5
    head_0 = 100.0
    wave_speed = 1000.0
    friction_factor = 0.03
    diameter = 0.1
    dt = 0.01
    relative_roughness = 0.0002
    dVdt = 2.0
    dVdx = 1.5
    args = (
        pipe,
        head_0,
        velocity_0,
        0.0,
        node_index,
        wave_speed,
    )
    if solver is original_solver:
        args += (ST_GRAVITY,)
    args += (
        friction_factor,
        diameter,
        dt,
        relative_roughness,
        "unsteady_legacy",
        dVdx,
        dVdt,
    )

    head, velocity = solver.dead_end(*args)

    reynolds = velocity_0 * diameter / 1.004e-6
    legacy_factor = 1.0 / (
        -1.8 * math.log10(6.9 / reynolds + relative_roughness)
    ) ** 2
    steady_increment = (
        friction_factor * dt / (2.0 * diameter) * velocity_0 * abs(velocity_0)
    )
    if reynolds < 2000.0:
        C_star = 0.00476
    else:
        C_star = 7.41 / reynolds ** math.log10(14.3 / reynolds**0.05)
    legacy_unsteady_increment = (
        math.sqrt(C_star) / 2.0 / (2.0 * ST_GRAVITY)
        * (dVdt + wave_speed * abs(dVdx))
    )
    head_increment = (
        legacy_factor * dt / (2.0 * diameter) * velocity_0 * abs(velocity_0)
        + legacy_unsteady_increment
    )
    if node_index == 0:
        expected_head = head_0 + wave_speed / ST_GRAVITY * (
            head_increment - velocity_0
        )
        expected_velocity = (
            velocity_0
            - ST_GRAVITY / wave_speed * head_0
            - steady_increment
            + ST_GRAVITY / wave_speed * expected_head
        )
    else:
        expected_head = head_0 + wave_speed / ST_GRAVITY * (
            velocity_0 - head_increment
        )
        expected_velocity = (
            velocity_0
            + ST_GRAVITY / wave_speed * head_0
            - steady_increment
            - ST_GRAVITY / wave_speed * expected_head
        )

    assert head == pytest.approx(expected_head)
    assert velocity == pytest.approx(expected_velocity)


# ---------------------------------------------------------------------------
# Active IAB parameterization: normalization, constant k, laminar C*
# ---------------------------------------------------------------------------

MOMENTUM_SOURCE_IAB = build_iab_options(iab_normalization="momentum-source")
ALTERNATE_LAMINAR_IAB = build_iab_options(iab_laminar_c_star=0.000476)
CONSTANT_K_IAB = build_iab_options(iab_k=0.015)
ZERO_K_IAB = build_iab_options(iab_k=0.0)
OVERRIDE_IAB = build_iab_options(
    iab_normalization="momentum-source",
    iab_k=0.02,
    iab_laminar_c_star=0.000476,
)


def test_iab_option_defaults_match_the_documented_values():
    options = build_iab_options()

    assert options.normalization == "friction-factor"
    assert options.k is None
    assert options.laminar_c_star == pytest.approx(0.00476)
    assert DEFAULT_IAB_LAMINAR_C_STAR == pytest.approx(0.00476)
    assert options.normalization_factor == 1.0
    assert (
        build_iab_options(iab_normalization="momentum-source").normalization_factor
        == 2.0
    )


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"iab_normalization": "jensen"}, "iab_normalization"),
        ({"iab_normalization": None}, "iab_normalization"),
        ({"iab_normalization": 1}, "iab_normalization"),
        ({"iab_k": -1e-12}, "iab_k"),
        ({"iab_k": float("nan")}, "iab_k"),
        ({"iab_k": float("inf")}, "iab_k"),
        ({"iab_k": True}, "iab_k"),
        ({"iab_k": np.bool_(False)}, "iab_k"),
        ({"iab_k": np.array([0.015])}, "iab_k"),
        ({"iab_k": np.array(0.015)}, "iab_k"),
        ({"iab_k": "0.015"}, "iab_k"),
        ({"iab_laminar_c_star": 0.0}, "iab_laminar_c_star"),
        ({"iab_laminar_c_star": -0.00476}, "iab_laminar_c_star"),
        ({"iab_laminar_c_star": float("inf")}, "iab_laminar_c_star"),
        ({"iab_laminar_c_star": np.bool_(True)}, "iab_laminar_c_star"),
        ({"iab_laminar_c_star": np.array([0.00476])}, "iab_laminar_c_star"),
        ({"iab_laminar_c_star": np.array(0.00476)}, "iab_laminar_c_star"),
        ({"iab_laminar_c_star": None}, "iab_laminar_c_star"),
    ],
)
def test_invalid_iab_options_are_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        build_iab_options(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"iab_k": 0.0},
        {"iab_k": 0.015},
        {"iab_laminar_c_star": 0.000476},
        {"iab_normalization": "momentum-source"},
    ],
)
def test_valid_iab_options_are_accepted(kwargs):
    options = build_iab_options(**kwargs)
    assert options.laminar_c_star > 0.0


def test_invalid_laminar_c_star_is_rejected_when_constant_k_is_supplied():
    """The laminar C* option is validated even though iab_k wins for k."""
    with pytest.raises(ValueError, match="iab_laminar_c_star"):
        build_iab_options(iab_k=0.015, iab_laminar_c_star=0.0)
    with pytest.raises(ValueError, match="iab_laminar_c_star"):
        build_iab_options(iab_k=0.015, iab_laminar_c_star=float("nan"))

    # A valid combination is accepted and keeps the constant k.
    options = build_iab_options(iab_k=0.015, iab_laminar_c_star=0.000476)
    assert options.k == pytest.approx(0.015)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("Re", [1000.0, 2000.0, 8000.0])
@pytest.mark.parametrize("velocity", [0.5, -0.5])
def test_iab_momentum_source_normalization_doubles_the_gradient(
    solver, Re, velocity
):
    """The alternative normalization changes the prefactor by a factor of two."""
    default = _unsteady_friction(solver, Re, 2.0, 1.5, velocity, 1000.0)
    momentum = _unsteady_friction(
        solver, Re, 2.0, 1.5, velocity, 1000.0, MOMENTUM_SOURCE_IAB
    )

    assert default != 0.0
    assert momentum == pytest.approx(2.0 * default, rel=1e-12)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("Re", [1000.0, 8000.0])
def test_iab_constant_k_overrides_the_reynolds_dependent_coefficient(solver, Re):
    dVdt, dVdx, velocity, wave_speed = 2.0, 1.5, 0.5, 1000.0
    expected = 0.015 / (2.0 * ST_GRAVITY) * (dVdt - wave_speed * abs(dVdx))

    actual = _unsteady_friction(
        solver, Re, dVdt, dVdx, velocity, wave_speed, CONSTANT_K_IAB
    )

    # The same k is used at both Reynolds numbers.
    assert actual == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("velocity", [-0.5, 0.0, 0.5])
def test_zero_iab_k_reduces_unsteady_friction_to_quasi_steady(solver, velocity):
    """iab_k=0 removes the IAB source, leaving only the quasi-steady part."""
    gradient = _unsteady_friction(
        solver, 1000.0, 2.0, 1.5, velocity, 1000.0, ZERO_K_IAB
    )
    assert gradient == 0.0

    unsteady = _unsteady_increment(
        solver, 0.01, 2.0, velocity=velocity, dVdx=1.5, iab=ZERO_K_IAB
    )
    quasi = _cal_friction(solver, "quasi-steady", velocity, dt=0.01, dVdx=1.5)
    assert unsteady == pytest.approx(quasi, rel=1e-12, abs=1e-15)


@pytest.mark.parametrize("solver", SOLVERS)
def test_iab_laminar_c_star_alternate_scales_only_the_laminar_branch(solver):
    laminar_default = _unsteady_friction(solver, 1000.0, 2.0, 1.5, 0.5, 1000.0)
    laminar_alternate = _unsteady_friction(
        solver, 1000.0, 2.0, 1.5, 0.5, 1000.0, ALTERNATE_LAMINAR_IAB
    )
    assert laminar_default != 0.0
    assert laminar_alternate == pytest.approx(
        laminar_default * math.sqrt(0.000476 / 0.00476), rel=1e-12
    )

    turbulent_default = _unsteady_friction(solver, 8000.0, 2.0, 1.5, 0.5, 1000.0)
    turbulent_alternate = _unsteady_friction(
        solver, 8000.0, 2.0, 1.5, 0.5, 1000.0, ALTERNATE_LAMINAR_IAB
    )
    assert turbulent_alternate == pytest.approx(turbulent_default, rel=1e-15)


@pytest.mark.parametrize("solver", SOLVERS)
def test_iab_momentum_source_increment_differs_by_exactly_the_iab_part(solver):
    """Only the IAB contribution doubles; the quasi-steady part is shared."""
    quasi = _cal_friction(solver, "quasi-steady", 0.5, dt=0.01, dVdx=1.5)
    default = _unsteady_increment(
        solver, 0.01, 2.0, velocity=0.5, dVdx=1.5, iab=build_iab_options()
    )
    momentum = _unsteady_increment(
        solver, 0.01, 2.0, velocity=0.5, dVdx=1.5, iab=MOMENTUM_SOURCE_IAB
    )

    assert momentum - default == pytest.approx(default - quasi, rel=1e-12)
    assert default != pytest.approx(quasi, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("friction", ["steady", "quasi-steady", "unsteady_legacy"])
def test_iab_options_do_not_change_other_friction_modes(solver, friction):
    baseline = _cal_friction(solver, friction, 0.5, dt=0.01, dVdt=2.0, dVdx=1.5)
    overridden = _cal_friction(
        solver, friction, 0.5, dt=0.01, dVdt=2.0, dVdx=1.5, iab=OVERRIDE_IAB
    )

    assert overridden == pytest.approx(baseline, rel=1e-15, abs=1e-15)


@pytest.mark.parametrize("solver", SOLVERS)
def test_zero_iab_k_inner_nodes_match_quasi_steady_inner_nodes(solver):
    """The maintained inner-node kernels reduce to quasi-steady at iab_k=0."""
    link = SimpleNamespace(
        diameter=0.1,
        wavev=1000.0,
        theta=0.0,
        roughness=0.03,
        roughness_height=0.0002,
        quasi_steady_roughness_height=0.0002,
    )
    head = np.array([100.0, 100.1, 100.2, 100.3, 100.4])
    velocity = np.array([0.5, 0.48, 0.45, 0.42, 0.40])
    dt = 0.01
    dVdx = np.diff(velocity) / 10.0
    dVdt = np.full_like(velocity, 0.02)

    if solver is original_solver:
        unsteady = solver.inner_node_unsteady(
            link, head, velocity, dt, ST_GRAVITY, dVdx, dVdt, iab=ZERO_K_IAB
        )
        quasi = solver.inner_node_quasisteady(link, head, velocity, dt, ST_GRAVITY)
    else:
        unsteady = solver.inner_node_unsteady(
            link, head, velocity, dt, dVdx, dVdt, iab=ZERO_K_IAB
        )
        quasi = solver.inner_node_quasisteady(link, head, velocity, dt)

    np.testing.assert_allclose(unsteady[0], quasi[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(unsteady[1], quasi[1], rtol=1e-12, atol=1e-12)
