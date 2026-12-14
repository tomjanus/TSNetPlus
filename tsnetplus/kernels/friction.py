"""Shared Python utilities for regime-aware Darcy friction initialization."""

import math
import warnings
from dataclasses import dataclass

import numpy as np


#: Default coefficient normalization of the active IAB model. It keeps the
#: historical ``k/(2g)`` prefactor used as an increment to the Darcy factor.
DEFAULT_IAB_NORMALIZATION = "friction-factor"

#: Valid choices for :func:`build_iab_options`' ``iab_normalization``.
IAB_NORMALIZATIONS = ("friction-factor", "momentum-source")

#: Laminar shear-decay coefficient reported by Jensen et al. (2018); the
#: tenfold smaller published value ``0.000476`` is a sensitivity choice.
DEFAULT_IAB_LAMINAR_C_STAR = 0.00476


@dataclass(frozen=True)
class IABOptions:
    """Run-level parameterization of the active instantaneous-acceleration model.

    Attributes
    ----------
    normalization : str
        ``"friction-factor"`` (default) applies the ``k/(2g)`` prefactor of
        the Darcy friction-factor formulation; ``"momentum-source"`` doubles
        it to ``k/g``. The alternative only changes the prefactor, it does
        not reproduce every stencil and sign detail of the printed
        momentum-source equation it is named after.
    k : float or None
        Constant IAB coefficient used at every pipe point and time step.
        ``None`` (default) keeps the Reynolds-dependent value
        ``sqrt(C*)/2``; ``0.0`` removes the IAB source entirely.
    laminar_c_star : float
        Shear-decay coefficient used for ``Re <= 2000``. It is validated
        by :func:`build_iab_options` even when ``k`` is supplied, but it
        does not enter the calculation of ``k`` in that case.
    """

    normalization: str = DEFAULT_IAB_NORMALIZATION
    k: float | None = None
    laminar_c_star: float = DEFAULT_IAB_LAMINAR_C_STAR

    @property
    def normalization_factor(self) -> float:
        """Multiplier applied to the ``k/(2g)`` prefactor."""
        return 2.0 if self.normalization == "momentum-source" else 1.0


#: Options used when a caller does not supply any (backward-compatible default).
DEFAULT_IAB_OPTIONS = IABOptions()


def _validate_iab_scalar(value: float, name: str, *, allow_zero: bool) -> float:
    """Return a validated finite real-valued IAB scalar."""
    if (
        isinstance(value, (bool, np.bool_, str, np.ndarray))
        or np.ndim(value) != 0
        or not hasattr(value, "__float__")
    ):
        raise ValueError(f"{name} must be a finite real scalar")
    try:
        numeric_value = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite real scalar") from error
    if not math.isfinite(numeric_value) or (
        numeric_value < 0.0 if allow_zero else numeric_value <= 0.0
    ):
        comparison = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {comparison}")
    return numeric_value


def build_iab_options(
    iab_normalization: str = DEFAULT_IAB_NORMALIZATION,
    iab_k: float | None = None,
    iab_laminar_c_star: float = DEFAULT_IAB_LAMINAR_C_STAR,
) -> IABOptions:
    """Validate and package the active IAB options of a run.

    Parameters
    ----------
    iab_normalization : str
        ``"friction-factor"`` (default) or ``"momentum-source"``.
    iab_k : float or None
        Constant IAB coefficient for the whole run; ``None`` (default) keeps
        the Reynolds-dependent coefficient. Must be finite and
        non-negative.
    iab_laminar_c_star : float
        Laminar ``C*`` value; must be finite and positive. It is validated
        even when ``iab_k`` is supplied, where it does not enter the
        calculation of ``k``. The default is ``0.00476``; ``0.000476`` is
        accepted for sensitivity studies.

    Returns
    -------
    IABOptions
        The validated options.

    Raises
    ------
    ValueError
        If any option is outside its documented domain. The message names
        the offending option.
    """
    if (
        not isinstance(iab_normalization, str)
        or iab_normalization not in IAB_NORMALIZATIONS
    ):
        raise ValueError(
            "iab_normalization must be 'friction-factor' or 'momentum-source'"
        )
    k = None
    if iab_k is not None:
        k = _validate_iab_scalar(iab_k, "iab_k", allow_zero=True)
    laminar_c_star = _validate_iab_scalar(
        iab_laminar_c_star, "iab_laminar_c_star", allow_zero=False
    )
    return IABOptions(
        normalization=iab_normalization,
        k=k,
        laminar_c_star=laminar_c_star,
    )


def resolve_iab_options(iab: IABOptions | None) -> IABOptions:
    """Return ``iab``, or the documented defaults when it is ``None``."""
    return DEFAULT_IAB_OPTIONS if iab is None else iab


def iab_coefficient(reynolds: float, iab: IABOptions | None = None) -> float:
    """Return the IAB coefficient ``k`` for a Reynolds number.

    A constant ``k`` from the options takes precedence; otherwise the
    Vardy shear-decay relationship ``k = sqrt(C*)/2`` is used with the
    laminar ``C*`` for ``Re <= 2000`` and the turbulent
    ``7.41 / Re**log10(14.3/Re**0.05)`` branch above it.
    """
    options = resolve_iab_options(iab)
    if options.k is not None:
        return options.k
    if reynolds <= 2000.0:
        c_star = options.laminar_c_star
    else:
        c_star = 7.41 / reynolds ** math.log10(14.3 / reynolds**0.05)
    return math.sqrt(c_star) / 2.0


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
