"""Shared Python utilities for regime-aware Darcy friction initialization."""

import math
import warnings


def warn_unsteady_legacy_deprecation(friction: str) -> None:
    """Warn when callers explicitly select the scientifically superseded mode."""
    if friction == "unsteady_legacy":
        warnings.warn(
            "'unsteady_legacy' preserves superseded TSNet Plus behavior; "
            "use 'unsteady' for the corrected Vítkovský/Brunone model.",
            DeprecationWarning,
            stacklevel=2,
        )


def quasi_steady_factor(reynolds: float, relative_roughness: float) -> float:
    """Return the EPANET 2.2 Darcy friction factor for a Reynolds regime."""
    if reynolds <= 0.0:
        return 0.0
    if reynolds <= 2000.0:
        return 64.0 / reynolds
    if reynolds >= 4000.0:
        argument = relative_roughness / 3.7 + 5.74 / reynolds**0.9
        return 0.25 / math.log10(argument) ** 2

    # Dunlop's cubic interpolation from the Moody diagram used by EPANET.
    aa = -1.5634601348517065795
    ab = 0.00328895476345399058690
    ac = -0.00514214965799093883760
    y2 = relative_roughness / 3.7 + ab
    y3 = -2.0 / math.log(10.0) * math.log(y2)
    fa = 1.0 / y3**2
    fb = (2.0 + ac / (y2 * y3)) * fa
    r = reynolds / 2000.0
    x1 = 7.0 * fa - fb
    x2 = 0.128 - 17.0 * fa + 2.5 * fb
    x3 = -0.128 + 13.0 * fa - 2.0 * fb
    x4 = 0.032 - 3.0 * fa + 0.5 * fb
    return x1 + r * (x2 + r * (x3 + r * x4))


def calibrate_quasi_steady_roughness(
    initial_factor: float,
    reynolds: float,
    input_roughness: float | None,
    diameter: float,
) -> float:
    """Find an equivalent relative roughness for quasi-steady friction.

    Turbulent roughness is inverted directly from the Swamee--Jain relation.
    Transitional roughness is found by bisection against EPANET's interpolation.
    In laminar or otherwise non-identifiable cases, the input Darcy roughness is
    used when positive; otherwise a smooth-pipe value of zero is returned.

    ``input_roughness`` is the absolute Darcy--Weisbach roughness [m], while the
    return value is the dimensionless relative roughness.
    """
    input_relative_roughness = 0.0
    if (
        input_roughness is not None
        and math.isfinite(input_roughness)
        and input_roughness > 0.0
        and diameter > 0.0
    ):
        input_relative_roughness = input_roughness / diameter

    if reynolds <= 2000.0:
        return input_relative_roughness

    if not math.isfinite(initial_factor) or initial_factor <= 0.0:
        return input_relative_roughness

    if reynolds >= 4000.0:
        smooth_term = 10.0 ** (-0.5 / math.sqrt(initial_factor))
        relative_roughness = 3.7 * (
            smooth_term - 5.74 / reynolds**0.9
        )
        if relative_roughness >= 0.0:
            return relative_roughness
        return input_relative_roughness

    lower = 0.0
    upper = 1.0
    factor_at_lower = quasi_steady_factor(reynolds, lower)
    factor_at_upper = quasi_steady_factor(reynolds, upper)
    if not factor_at_lower <= initial_factor <= factor_at_upper:
        return input_relative_roughness

    for _ in range(64):
        middle = (lower + upper) / 2.0
        if quasi_steady_factor(reynolds, middle) < initial_factor:
            lower = middle
        else:
            upper = middle
    return (lower + upper) / 2.0
