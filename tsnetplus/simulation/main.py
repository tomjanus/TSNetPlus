""" """
from typing import TypeAlias, Literal
from ..backends import ComputeBackend
from ..network.model import TransientModel

Engine: TypeAlias = Literal["DD", "PDD"]

    
def MOCSimulator(
        tm: TransientModel,
        results_obj='results',
        friction='steady',
        kernel: ComputeBackend = ComputeBackend.PYTHON,
        iab_normalization: str = 'friction-factor',
        iab_k: float | None = None,
        iab_laminar_c_star: float = 0.00476):
    """Run a transient MOC simulation on the selected kernel.

    ``friction`` selects the friction model ('steady' by default, plus
    'quasi-steady', 'unsteady' and the deprecated 'unsteady_legacy').

    The remaining keyword arguments parameterize the active 'unsteady'
    instantaneous-acceleration (IAB) model. They are validated at entry in
    every friction mode, but they affect the calculations only when
    ``friction='unsteady'``:

    iab_normalization : str
        'friction-factor' (default, k/(2g)) or 'momentum-source' (k/g).
    iab_k : float or None
        constant IAB coefficient for the whole run; ``None`` (default)
        keeps the Reynolds-dependent value, ``0.0`` removes the IAB source
        so that 'unsteady' reduces to 'quasi-steady'.
    iab_laminar_c_star : float
        laminar shear-decay coefficient C*, default ``0.00476``;
        ``0.000476`` is accepted for sensitivity studies. It is validated
        even when ``iab_k`` is supplied, but it does not enter the
        calculation of ``k`` while ``iab_k`` is given.

    Raises
    ------
    ValueError
        If any IAB option is outside its documented domain, regardless of
        the selected friction model.
    """
    iab_options = dict(
        iab_normalization=iab_normalization,
        iab_k=iab_k,
        iab_laminar_c_star=iab_laminar_c_star,
    )
    if kernel == ComputeBackend.PYTHON:
        from tsnetplus.kernels.python import MOCSimulator
        return MOCSimulator(
            tm=tm,
            results_obj=results_obj,
            friction=friction,
            **iab_options,
        )
    if kernel == ComputeBackend.NUMBA:
        from tsnetplus.kernels.numba import MOCSimulator, precompile
        precompile()
        return MOCSimulator(
            tm=tm,
            results_obj=results_obj,
            friction=friction,
            **iab_options,
        )
    if kernel == ComputeBackend.ORIGINAL:
        from tsnetplus.kernels.python_original import MOCSimulator
        return MOCSimulator(
            tm=tm,
            results_obj=results_obj,
            friction=friction,
            **iab_options,
        )
    raise ValueError(
        f"Unsupported backend {kernel.value!r}."
    )


def initialize(
        tm: TransientModel,
        t0: float,
        engine: Engine='DD',
        kernel: ComputeBackend = ComputeBackend.PYTHON) -> TransientModel:
    """Caller for the
    
    Parameters
    ----------
    tm : tsnetplus.network.model.TransientModel
        Simulated network
    t0 : float
        time to calculate initial condition
    engine : Engine
        steady state calculation engine:
        DD: demand driven;
        PDD: pressure dependent demand,
        by default DD

    Returns
    -------
    tm : tsnetplus.network.model.TransientModel
        Network with updated parameters
    """
    if kernel == ComputeBackend.PYTHON:
        from tsnetplus.kernels.python import initialize
        return initialize(tm = tm, t0 = t0, engine = engine)
    if kernel == ComputeBackend.NUMBA:
        from tsnetplus.kernels.numba import initialize
        return initialize(tm = tm, t0 = t0, engine = engine)
    if kernel == ComputeBackend.ORIGINAL:
        from tsnetplus.kernels.python_original import initialize
        return initialize(tm = tm, t0 = t0, engine = engine)
    raise ValueError(
        f"Unsupported backend {kernel.value!r}."
    )
