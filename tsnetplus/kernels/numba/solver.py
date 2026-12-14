"""
The tsnetplus.simulation.solver module contains methods to solver MOC
for different grid configurations, including:
1. inner_node
2. valve_node
3. pump_node
4. source_pump
5. valve_end
6. dead_end
7. rev_end
8. add_leakage

"""
from __future__ import print_function
import numpy as np
import warnings
from numba import njit
from ..constants import KINEMATIC_VISCOSITY, ST_GRAVITY
from ..custom_exceptions import InvalidFrictionModelError
from ..friction import (
    IABOptions,
    iab_coefficient,
    resolve_iab_options,
)


def calculate_Re_number(V: float, D: float, nu: float = KINEMATIC_VISCOSITY) -> float:
    """ Calculate Reynold's number

    Parameters
    ----------
    V : float
        velocity, m/s
    D : float
        diameter, m
    nu: float
        kinematic viscosity of water, default is 1.004e-6 m^2/s

    Returns
    -------
    Re : float
        Reynold's number
    """
    return np.abs(V*D/nu)


@njit(cache=True, fastmath=True)
def quasi_steady_friction_factor(Re: float, KD: float) -> float:
    """ Update friction factor based on Reynold number

    Parameters
    ----------
    Re : float
        velocity
    KD : float
        relative roughness height (K/D)

    Returns
    -------
    f : float
        quasi-steady friction factor
    """
    if Re <= 0.0:
        return 0.0
    if Re <= 2000.0:
        return 64.0 / Re
    if Re >= 4000.0:
        argument = KD / 3.7 + 5.74 / Re**0.9
        return 0.25 / np.log10(argument) ** 2

    ab = 0.00328895476345399058690
    ac = -0.00514214965799093883760
    y2 = KD / 3.7 + ab
    y3 = -2.0 / np.log(10.0) * np.log(y2)
    fa = 1.0 / y3**2
    fb = (2.0 + ac / (y2 * y3)) * fa
    r = Re / 2000.0
    x1 = 7.0 * fa - fb
    x2 = 0.128 - 17.0 * fa + 2.5 * fb
    x3 = -0.128 + 13.0 * fa - 2.0 * fb
    x4 = 0.032 - 3.0 * fa + 0.5 * fb
    return x1 + r * (x2 + r * (x3 + r * x4))


def unsteady_friction(
    Re: float,
    dVdt: float,
    dVdx: float,
    V: float,
    a: float,
    iab: IABOptions | None = None,
) -> float:
    """Return the Vítkovský-modified Brunone head-loss gradient [m/m].

    Parameters
    ----------
    Re : float
        velocity
    dVdt : float
        local instantaneous acceleration
    dVdx : float
        instantaneous convective acceleration
    V : float
        velocity
    a : float
        wave speed
    iab : IABOptions, optional
        run-level IAB parameterization (normalization, constant k, laminar
        C*); ``None`` keeps the documented defaults

    Returns
    -------
    Ju : float
        friction head-loss gradient (dimensionless)
    """
    options = resolve_iab_options(iab)
    k = iab_coefficient(Re, options)
    return options.normalization_factor * k / (2.0 * ST_GRAVITY) * (
        dVdt - a * np.sign(V) * np.abs(dVdx)
    )


def unsteady_friction_legacy(Re, dVdt, dVdx, V, a):
    """Return the superseded unsteady friction gradient used by older releases."""
    if Re < 2000.0:
        C = 4.76e-3
    else:
        C = 7.41 / Re**(np.log10(14.3 / Re**0.05))
    k = np.sqrt(C) / 2.0
    return k / (2.0 * ST_GRAVITY) * (
        dVdt + a * np.sign(V) * np.abs(dVdx)
    )


def cal_friction(
        friction: str,
        f: float,
        D: float,
        V: float,
        KD: float,
        dt: float,
        dVdt: float,
        dVdx: float,
        a: float,
        tol: float = 1.0,
        iab: IABOptions | None = None) -> float:
    """ Calculate friction term

    Parameters
    ----------
    friction : str
        friction model, e.g., 'steady', 'quasi-steady', 'unsteady',
        by default 'steady'
    f : float
        steady friction factor
    D : float
        pipe diameter, m
    V : float
        pipe flow velocity, m/s
    KD : float
        relative roughness height
    dt : float
        time step
    dVdt : float
        local instantaneous acceleration
    dVdx : float
        convective instantaneous acceleration
    a : float
        wave speed, m/s

    Returns
    -------
    float
        MOC velocity increment due to steady/quasi-steady and unsteady friction [m/s]
    """
    if friction == 'steady':
        Ju = 0.0
        Js = f*dt/2./D*V*abs(V) #steady friction
        return Ju + Js
    # In quasi-steady mode, use EPANET's regime-aware Darcy factor.
    Re = calculate_Re_number(V, D)
    if friction == "quasi-steady":
        if V == 0.0:
            Js = 0.0
        else:
            f = quasi_steady_friction_factor(Re, KD)
            Js = f*dt/2./D*V*abs(V)
        return Js
    if friction == "unsteady":
        if V == 0.0:
            Js = 0.0
        else:
            f = quasi_steady_friction_factor(Re, KD)
            Js = f * dt / (2.0 * D) * V * abs(V)
        Ju = unsteady_friction(Re, dVdt, dVdx, V, a, iab=iab)
        return Js + ST_GRAVITY * dt * Ju
    if friction == "unsteady_legacy":
        if Re < tol:
            Js = 0.0
        else:
            r = -1.8*np.log10(6.9/Re + KD)
            f = 1.0 / (r * r)
            Js = f*dt/2./D*V*abs(V)
        Ju = unsteady_friction_legacy(Re, dVdt, dVdx, V, a)
        return Js + Ju
    raise InvalidFrictionModelError(
        f"Invalid friction model: {friction}. Must be 'steady', 'quasi-steady', "
        "'unsteady', or 'unsteady_legacy'.")


def cal_Cs( link1, link2, H1, V1, H2, V2, s1, s2, dt,
            friction, dVdx1, dVdx2, dVdt1, dVdt2, iab=None):
    """Calculate coefficients for MOC characteristic lines

    Parameters
    ----------
    link1 : object
        Pipe object of C+ charateristics curve
    link2 : object
        Pipe object of C- charateristics curve
    H1 : list
        List of the head of C+ charateristics curve
    V1 : list
        List of the velocity of C+ charateristics curve
    H2 : list
        List of the head of C- charateristics curve
    V2 : list
        List of the velocity of C- charateristics curve
    s1 : list
        List of signs that represent the direction of the flow
        in C+ charateristics curve
    s2 : list
        List of signs that represent the direction of the flow
        in C- charateristics curve
    dt : float
        Time step
    friction : str
        friction model, e.g., 'steady', 'quasi-steady', 'unsteady',
        by default 'steady'
    dVdx1 : list
        List of convective instantaneous acceleration on the
        C+ characteristic curve
    dVdx2 : list
        List of convective instantaneous acceleration on the
        C- characteristic curve
    dVdt1 : list
        List of local instantaneous acceleration on the
        C+ characteristic curve
    dVdt2 : list
        List of local instantaneous acceleration on the
        C- characteristic curve

    Returns
    -------
    A1: list
        list of left adjacent pipe cross-section area
    A2: list
        list of right adjacent pipe cross-section area
    C1: list
        list of left adjacent pipe MOC coefficients
    C2: list
        list of right adjacent pipe MOC coefficients
    """

    # property of left adjacent pipe
    f1 = [link1[i].roughness  for i in range(len(link1))]       # unitless
    D1 = [link1[i].diameter  for i in range(len(link1))]        # m
    a1 = [link1[i].wavev  for i in range(len(link1))]           # m/s
    A1 = [np.pi * D1[i]**2. / 4.  for i in range(len(link1))]   # m^2
    C1 = np.zeros((len(link1),2), dtype=np.float64)
    theta1 = [link1[i].theta for i in range((len(link1)))]
    KD1 = [
        getattr(link1[i], "quasi_steady_roughness_height", link1[i].roughness_height)
        if friction in ("quasi-steady", "unsteady")
        else link1[i].roughness_height
        for i in range(len(link1))
    ]

    for i in range(len(link1)):
        # J = f1[i]*dt/2./D1[i]*V1[i]*abs(V1[i])
        J = cal_friction(friction, f1[i], D1[i], V1[i], KD1[i],
            dt, dVdt1[i], dVdx1[i], a1[i], iab=iab)
        C1[i,0] = s1[i]*V1[i] + ST_GRAVITY/a1[i]*H1[i] - s1[i]*J + ST_GRAVITY/a1[i]* dt *V1[i]*theta1[i]
        C1[i,1] = ST_GRAVITY/a1[i]

    # property of right adjacent pipe
    f2 = [link2[i].roughness  for i in range(len(link2))]      # unitless
    D2 = [link2[i].diameter  for i in range(len(link2))]       # m
    a2 = [link2[i].wavev  for i in range(len(link2))]          # m/s
    A2 = [np.pi * D2[i]**2. / 4.  for i in range(len(link2))]  # m^2
    C2 = np.zeros((len(link2),2),dtype=np.float64)
    theta2 = [link2[i].theta for i in range((len(link2)))]
    KD2 = [
        getattr(link2[i], "quasi_steady_roughness_height", link2[i].roughness_height)
        if friction in ("quasi-steady", "unsteady")
        else link2[i].roughness_height
        for i in range(len(link2))
    ]

    for i in range(len(link2)):
        # J = f2[i]*dt/2./D2[i]*V2[i]*abs(V2[i])
        J = cal_friction(friction, f2[i], D2[i], V2[i], KD2[i],
            dt, dVdt2[i], dVdx2[i], a2[i], iab=iab)
        C2[i,0] = s2[i]*V2[i] + ST_GRAVITY/a2[i]*H2[i] - s2[i]* J + ST_GRAVITY/a2[i]* dt *V2[i]*theta2[i]
        C2[i,1] = ST_GRAVITY/a2[i]

    return A1, A2, C1, C2

# ---------------------------------------------------------------------------
# Steady friction
# ---------------------------------------------------------------------------

@njit(cache=True, fastmath=True)
def _inner_steady(f, D, a, theta, dt, H0, V0):
    n = H0.shape[0]
    HP = np.empty(n - 2)
    VP = np.empty(n - 2)
    ga = ST_GRAVITY / a
    c = f * dt / (2.0 * D)
    gadt_theta = ga * dt * theta
    for i in range(1, n - 1):
        V1 = V0[i - 1]; H1 = H0[i - 1]
        V2 = V0[i + 1]; H2 = H0[i + 1]
        J1 = c * V1 * abs(V1)
        J2 = c * V2 * abs(V2)
        C00 = V1 + ga * H1 - J1 + gadt_theta * V1
        C10 = -V2 + ga * H2 + J2 + gadt_theta * V2
        HP[i - 1] = (C00 + C10) / (2.0 * ga)
        VP[i - 1] = -C10 + ga * HP[i - 1]
    return HP, VP

def inner_node_steady(link, H0, V0, dt):
    """Inner boundary MOC using C+ and C- characteristic curve with steady friction

    Parameters
    ----------
    link : object
        current pipe
    H0 : list
        head at previous time step
    V0 : list
        velocity at previous time step
    dt : float
        Time step

    Returns
    -------
    HP : float
        Head at current pipe inner nodes  at current time
    VP : float
        Velocity at current pipe inner nodes at current time
    """
    H0 = np.ascontiguousarray(H0, dtype=np.float64)
    V0 = np.ascontiguousarray(V0, dtype=np.float64)
    return _inner_steady(
        link.roughness, link.diameter, link.wavev, link.theta,
        dt, H0, V0)

# ---------------------------------------------------------------------------
# Quasi-steady friction
# ---------------------------------------------------------------------------

@njit(cache=True, fastmath=True)
def _inner_quasisteady(D, a, theta, KD, dt, H0, V0):
    n = H0.shape[0]
    HP = np.empty(n - 2)
    VP = np.empty(n - 2)
    ga = ST_GRAVITY / a
    gadt_theta = ga * dt * theta
    cD = dt / (2.0 * D)
    D_nu = D * 1 / KINEMATIC_VISCOSITY  # Re = |V| * D / nu
    for i in range(1, n - 1):
        V1 = V0[i - 1]; H1 = H0[i - 1]
        V2 = V0[i + 1]; H2 = H0[i + 1]

        Re1 = abs(V1) * D_nu
        if V1 == 0.0:
            J1 = 0.0
        else:
            f = quasi_steady_friction_factor(Re1, KD)
            J1 = f * cD * V1 * abs(V1)

        Re2 = abs(V2) * D_nu
        if V2 == 0.0:
            J2 = 0.0
        else:
            f = quasi_steady_friction_factor(Re2, KD)
            J2 = f * cD * V2 * abs(V2)

        C00 = V1 + ga * H1 - J1 + gadt_theta * V1
        C10 = -V2 + ga * H2 + J2 + gadt_theta * V2
        HP[i - 1] = (C00 + C10) / (2.0 * ga)
        VP[i - 1] = -C10 + ga * HP[i - 1]
    return HP, VP

def inner_node_quasisteady(link, H0, V0, dt):
    """Inner boundary MOC using C+ and C- characteristic curve with unsteady friction

    Parameters
    ----------
    link : object
        current pipe
    H0 : list
        head at previous time step
    V0 : list
        velocity at previous time step
    dt : float
        Time step
    dVdx : list
        List of convective instantaneous acceleration
    dVdt : list
        List of local instantaneous acceleration
    Returns
    -------
    HP : float
        Head at current pipe inner nodes  at current time
    VP : float
        Velocity at current pipe inner nodes at current time
    """
    H0 = np.ascontiguousarray(H0, dtype=np.float64)
    V0 = np.ascontiguousarray(V0, dtype=np.float64)
    return _inner_quasisteady(
        link.diameter, link.wavev, link.theta,
        getattr(link, "quasi_steady_roughness_height", link.roughness_height),
        dt, H0, V0,
    )

# ---------------------------------------------------------------------------
# Unsteady friction
# ---------------------------------------------------------------------------

@njit(cache=True, fastmath=True)
def _inner_unsteady(
    D,
    a,
    theta,
    KD,
    dt,
    H0,
    V0,
    dVdx,
    dVdt,
    iab_k=0.0,
    use_iab_k=False,
    laminar_c_star=0.00476,
    momentum_factor=1.0,
):
    n = H0.shape[0]
    HP = np.empty(n - 2)
    VP = np.empty(n - 2)
    ga = ST_GRAVITY / a
    gadt_theta = ga * dt * theta
    cD = dt / (2.0 * D)
    D_nu = D * 1 / KINEMATIC_VISCOSITY

    for i in range(1, n - 1):
        V1 = V0[i - 1]; H1 = H0[i - 1]
        V2 = V0[i + 1]; H2 = H0[i + 1]
        dVdx1 = dVdx[i - 1]; dVdx2 = dVdx[i]
        dVdt1 = dVdt[i - 1]; dVdt2 = dVdt[i + 1]

        # -- C+ side ----
        Re1 = abs(V1) * D_nu
        if V1 == 0.0:
            Js1 = 0.0
        else:
            f = quasi_steady_friction_factor(Re1, KD)
            Js1 = f * cD * V1 * abs(V1)
        sV1 = 1.0 if V1 > 0 else (-1.0 if V1 < 0 else 0.0)
        if use_iab_k:
            k1 = iab_k
        else:
            if Re1 <= 2000.0:
                C1v = laminar_c_star
            else:
                C1v = 7.41 / Re1 ** (np.log10(14.3 / Re1 ** 0.05))
            k1 = np.sqrt(C1v) * 0.5
        Ju1 = momentum_factor * k1 * dt * 0.5 * (dVdt1 - a * sV1 * abs(dVdx1))
        J1 = Js1 + Ju1

        # -- C- side ----
        Re2 = abs(V2) * D_nu
        if V2 == 0.0:
            Js2 = 0.0
        else:
            f = quasi_steady_friction_factor(Re2, KD)
            Js2 = f * cD * V2 * abs(V2)
        sV2 = 1.0 if V2 > 0 else (-1.0 if V2 < 0 else 0.0)
        if use_iab_k:
            k2 = iab_k
        else:
            if Re2 <= 2000.0:
                C2v = laminar_c_star
            else:
                C2v = 7.41 / Re2 ** (np.log10(14.3 / Re2 ** 0.05))
            k2 = np.sqrt(C2v) * 0.5
        Ju2 = momentum_factor * k2 * dt * 0.5 * (dVdt2 - a * sV2 * abs(dVdx2))
        J2 = Js2 + Ju2

        C00 = V1 + ga * H1 - J1 + gadt_theta * V1
        C10 = -V2 + ga * H2 + J2 + gadt_theta * V2
        HP[i - 1] = (C00 + C10) / (2.0 * ga)
        VP[i - 1] = -C10 + ga * HP[i - 1]
    return HP, VP


@njit(cache=True, fastmath=True)
def _inner_unsteady_legacy(D, a, theta, KD, dt, H0, V0, dVdx, dVdt):
    """Apply the pre-correction unsteady friction equations to interior nodes."""
    n = H0.shape[0]
    HP = np.empty(n - 2)
    VP = np.empty(n - 2)
    ga = ST_GRAVITY / a
    gadt_theta = ga * dt * theta
    cD = dt / (2.0 * D)
    D_nu = D / KINEMATIC_VISCOSITY
    half_g_inv = 1.0 / (2.0 * ST_GRAVITY)

    for i in range(1, n - 1):
        V1 = V0[i - 1]; H1 = H0[i - 1]
        V2 = V0[i + 1]; H2 = H0[i + 1]
        dVdx1 = dVdx[i - 1]; dVdx2 = dVdx[i]
        dVdt1 = dVdt[i - 1]; dVdt2 = dVdt[i + 1]

        Re1 = abs(V1) * D_nu
        if Re1 < 0.1:
            Js1 = 0.0
        else:
            r1 = -1.8 * np.log10(6.9 / Re1 + KD)
            Js1 = cD / (r1 * r1) * V1 * abs(V1)
        if Re1 < 2000.0:
            C1 = 4.76e-3
        else:
            C1 = 7.41 / Re1 ** (np.log10(14.3 / Re1 ** 0.05))
        k1 = np.sqrt(C1) * 0.5
        sign1 = 1.0 if V1 > 0 else (-1.0 if V1 < 0 else 0.0)
        J1 = Js1 + k1 * half_g_inv * (
            dVdt1 + a * sign1 * abs(dVdx1)
        )

        Re2 = abs(V2) * D_nu
        if Re2 < 0.1:
            Js2 = 0.0
        else:
            r2 = -1.8 * np.log10(6.9 / Re2 + KD)
            Js2 = cD / (r2 * r2) * V2 * abs(V2)
        if Re2 < 2000.0:
            C2 = 4.76e-3
        else:
            C2 = 7.41 / Re2 ** (np.log10(14.3 / Re2 ** 0.05))
        k2 = np.sqrt(C2) * 0.5
        sign2 = 1.0 if V2 > 0 else (-1.0 if V2 < 0 else 0.0)
        J2 = Js2 + k2 * half_g_inv * (
            dVdt2 + a * sign2 * abs(dVdx2)
        )

        C00 = V1 + ga * H1 - J1 + gadt_theta * V1
        C10 = -V2 + ga * H2 + J2 + gadt_theta * V2
        HP[i - 1] = (C00 + C10) / (2.0 * ga)
        VP[i - 1] = -C10 + ga * HP[i - 1]
    return HP, VP


def inner_node_unsteady(link, H0, V0, dt, dVdx, dVdt, iab=None):
    """Inner boundary MOC using C+ and C- characteristic curve with unsteady friction

    Parameters
    ----------
    link : object
        current pipe
    H0 : list
        head at previous time step
    V0 : list
        velocity at previous time step
    dt : float
        Time step
    dVdx : list
        List of convective instantaneous acceleration
    dVdt : list
        List of local instantaneous acceleration
    iab : IABOptions, optional
        run-level IAB parameterization of the active unsteady model;
        ``None`` keeps the documented defaults
    Returns
    -------
    HP : float
        Head at current pipe inner nodes  at current time
    VP : float
        Velocity at current pipe inner nodes at current time
    """
    H0 = np.ascontiguousarray(H0, dtype=np.float64)
    V0 = np.ascontiguousarray(V0, dtype=np.float64)
    dVdx = np.ascontiguousarray(dVdx, dtype=np.float64)
    dVdt = np.ascontiguousarray(dVdt, dtype=np.float64)
    options = resolve_iab_options(iab)
    return _inner_unsteady(
        link.diameter, link.wavev, link.theta,
        getattr(link, "quasi_steady_roughness_height", link.roughness_height),
        dt, H0, V0, dVdx, dVdt,
        0.0 if options.k is None else float(options.k),
        options.k is not None,
        options.laminar_c_star,
        options.normalization_factor,
    )


def inner_node_unsteady_legacy(link, H0, V0, dt, dVdx, dVdt):
    """Return interior updates using the legacy unsteady-friction model."""
    H0 = np.ascontiguousarray(H0, dtype=np.float64)
    V0 = np.ascontiguousarray(V0, dtype=np.float64)
    dVdx = np.ascontiguousarray(dVdx, dtype=np.float64)
    dVdt = np.ascontiguousarray(dVdt, dtype=np.float64)
    return _inner_unsteady_legacy(
        link.diameter, link.wavev, link.theta, link.roughness_height,
        dt, H0, V0, dVdx, dVdt,
    )

def valve_node(KL_inv, link1, link2, H1, V1, H2, V2, dt, nn, s1, s2,
                friction, dVdx1, dVdx2, dVdt1, dVdt2, iab=None):
    """Inline valve node MOC calculation

    Parameters
    ----------
    KL_inv : int
        Inverse of the valve loss coefficient at current time
    link1 : object
        Pipe object of C+ charateristics curve
    link2 : object
        Pipe object of C- charateristics curve
    H1 : list
        List of the head of C+ charateristics curve
    V1 : list
        List of the velocity of C+ charateristics curve
    H2 : list
        List of the head of C- charateristics curve
    V2 : list
        List of the velocity of C- charateristics curve
    dt : float
        Time step
    nn : int
        The index of the calculation node
    s1 : list
        List of signs that represent the direction of the flow
        in C+ charateristics curve
    s2 : list
        List of signs that represent the direction of the flow
        in C- charateristics curve
    friction : str
        friction model, e.g., 'steady', 'quasi-steady', 'unsteady',
        by default 'steady'
    dVdx1 : list
        List of convective instantaneous acceleration on the
        C+ characteristic curve
    dVdx2 : list
        List of convective instantaneous acceleration on the
        C- characteristic curve
    dVdt1 : list
        List of local instantaneous acceleration on the
        C+ characteristic curve
    dVdt2 : list
        List of local instantaneous acceleration on the
        C- characteristic curve
    """

    try :
        list(link1)
    except:
        link1 = [link1]
        V1 = [V1] ; H1 = [H1]
        dVdx1 = [dVdx1]; dVdt1 = [dVdt1]

    try :
        list(link2)
    except:
        link2 = [link2]
        V2 = [V2] ; H2 = [H2]
        dVdx2 = [dVdx2]; dVdt2 = [dVdt2]

    A1, A2, C1, C2 = cal_Cs(link1, link2, H1, V1, H2, V2, s1, s2, dt,
            friction, dVdx1, dVdx2, dVdt1, dVdt2, iab=iab)

    # parameters of the quadratic polynomial
    aq = 1
    bq = 2*ST_GRAVITY*KL_inv* (A2[0]/A1[0]/C1[0,1] + 1/C2[0,1])
    cq = 2*ST_GRAVITY*KL_inv* (C2[0,0]/C2[0,1] - C1[0,0]/C1[0,1])

    # solve the quadratic equation
    delta = bq**2 - 4*aq*cq

    if delta >= 0:
        VP = (-bq + np.sqrt(delta))/(2*aq)
    elif delta > -1.0e-7 and delta <0 :
        VP = (-bq)/(2*aq)
    else:
        VP = (-bq)/(2*aq)
        warnings.warn('Error: The quadratic equation has no real solution (valve)')

    if VP >=0 : # positive flow
        if nn == 0:  # pipe start
            VP = VP
            HP = (C2[0,0] + VP) / C2[0,1]
        else:        # pipe end
            VP = VP*A2[0]/A1[0]
            HP = (C1[0,0] - VP) / C1[0,1]

    else : # reverse flow
        # reconstruct the quadratic equation
        # parameters of the quadratic polynomial
        aq = 1
        bq = 2*ST_GRAVITY*KL_inv* (-A1[0]/A2[0]/C2[0,1]-1/C1[0,1])
        cq = 2*ST_GRAVITY*KL_inv* (-C2[0,0]/C2[0,1]+C1[0,0]/C1[0,1])

        # solve the quadratic equation
        delta = bq**2 - 4*aq*cq

        if delta >= 0:
            VP = (-bq - np.sqrt(delta))/(2*aq)
        elif delta > -1.0e-7 and delta <0 :
            VP = (-bq)/(2*aq)
        else:
            VP = (-bq)/(2*aq)
            warnings.warn('Error: The quadratic equation has no real solution (valve)')

        if nn == 0:  # pipe start
            VP = VP*A1[0]/A2[0]
            HP = (C2[0,0] + VP ) / C2[0,1]
        else:        # pipe end
            VP = VP
            HP = (C1[0,0] - VP) / C1[0,1]
    return HP, VP


def pump_node(pumpc,link1, link2, H1, V1, H2, V2, dt, nn, s1, s2,
                friction, dVdx1, dVdx2, dVdt1, dVdt2, iab=None):
    """ Inline pump node MOC calculation

    Parameters
    ----------
    pumpc : list
        Parameters (a, b,c) to define pump characteristic cure,
        so that
        .. math:: h_p = a*Q**2 + b*Q + c
    link1 : object
        Pipe object of C+ charateristics curve
    link2 : object
        Pipe object of C- charateristics curve
    H1 : list
        List of the head of C+ charateristics curve
    V1 : list
        List of the velocity of C+ charateristics curve
    H2 : list
        List of the head of C- charateristics curve
    V2 : list
        List of the velocity of C- charateristics curve
    dt : float
        Time step
    nn : int
        The index of the calculation node
    s1 : list
        List of signs that represent the direction of the flow
        in C+ charateristics curve
    s2 : list
        List of signs that represent the direction of the flow
        in C- charateristics curve
    friction : str
        friction model, e.g., 'steady', 'quasi-steady', 'unsteady',
        by default 'steady'
    dVdx1 : list
        List of convective instantaneous acceleration on the
        C+ characteristic curve
    dVdx2 : list
        List of convective instantaneous acceleration on the
        C- characteristic curve
    dVdt1 : list
        List of local instantaneous acceleration on the
        C+ characteristic curve
    dVdt2 : list
        List of local instantaneous acceleration on the
        C- characteristic curve
    """

    try :
        list(link1)
    except:
        link1 = [link1]
        V1 = [V1] ; H1 = [H1]
        dVdx1 = [dVdx1]; dVdt1 = [dVdt1]

    try :
        list(link2)
    except:
        link2 = [link2]
        V2 = [V2] ; H2 = [H2]
        dVdx2 = [dVdx2]; dVdt2 = [dVdt2]

    A1, A2, C1, C2 = cal_Cs( link1, link2, H1, V1, H2, V2, s1, s2, dt,
            friction, dVdx1, dVdx2, dVdt1, dVdt2, iab=iab)

    # pump power function
    ap, bp, cp = pumpc[0]
    ap = ap * A1[0]**2.
    bp = bp * A1[0]

    # parameters of the quadratic polynomial
    aq = 1
    bq = 1/ap * (bp - 1/C1[0,1] - A1[0]/C2[0,1]/A2[0])
    cq = 1/ap * (-C2[0,0]/C2[0,1] + C1[0,0]/C1[0,1] + cp)

    # solve the quadratic equation
    delta = bq**2. - 4.*aq*cq
    if delta >= 0:
        VP = (-bq + np.sqrt(delta))/(2*aq)
    elif delta > -1.0e-7 and delta <0 :
        VP = (-bq)/(2*aq)
    else:
        VP = (-bq)/(2*aq)
        warnings.warn('Error: The quadratic equation has no real solution (pump)')

    hp = ap*VP**2. + bp*VP + cp # head gain

    if VP > 0 and hp >=0 : # positive flow & positive head gain
        if nn == 0:  # pipe start
            VP = VP*A1[0]/A2[0]
            HP = (C2[0,0] + VP ) / C2[0,1]
        else:        # pipe end
            VP = VP
            HP = (C1[0,0] - VP) / C1[0,1]
    elif VP<0 :
        warnings.warn( "Reverse flow stopped by check valve!")
        VP = 0
        if nn == 0:  # pipe start
             HP = (C2[0,0] + VP ) / C2[0,1]
        else :
             HP = (C1[0,0] - VP) / C1[0,1]
        # hp = cp
        # # suction or discharge side?
        # if pumpc[1] == "s": # suction side
        #     if nn == 0:  # pipe start
        #         HP = (C2[0,0] + VP ) / C2[0,1]
        #     else :
        #         HP = (C1[0,0] - VP) / C1[0,1]
        # else: #discharge
        #     if nn == 0:  # pipe start
        #         HP = (C1[0,0] - VP) / C1[0,1] + hp
        #     else :
        #         HP = (C2[0,0] + VP ) / C2[0,1] + hp
    else: # positive flow and negative head gain
        warnings.warn( "Negative head gain activates by-pass!")
        hp = 0
        # suction or discharge side?
        if pumpc[1] == "s": # suction side
            if nn == 0:  # pipe start
                HP = (C2[0,0] + VP ) / C2[0,1]
            else :
                HP = (C1[0,0] - VP) / C1[0,1]
        else:
            if nn == 0:  # pipe start
                HP = (C1[0,0] - VP) / C1[0,1] + hp
            else :
                HP = (C2[0,0] + VP ) / C2[0,1] +hp


    return HP, VP

def source_pump(pump, link2, H2, V2, dt, s2,
                friction, dVdx2, dVdt2, iab=None):
    """Source Pump boundary MOC calculation

    Parameters
    ----------
    pump : list
        pump[0]: elevation of the reservoir/tank
        pump[1]: Parameters (a, b,c) to define pump characteristic cure,
        so that
        .. math:: h_p = a*Q**2 + b*Q + c
    link2 : object
        Pipe object of C- charateristics curve
    H2 : list
        List of the head of C- charateristics curve
    V2 : list
        List of the velocity of C- charateristics curve
    dt : float
        Time step
    s2 : list
        List of signs that represent the direction of the flow
        in C- charateristics curve
    friction : str
        friction model, e.g., 'steady', 'quasi-steady', 'unsteady',
        by default 'steady'
    dVdx2 : list
        List of convective instantaneous acceleration on the
        C- characteristic curve
    dVdt2 : list
        List of local instantaneous acceleration on the
        C- characteristic curve
    """
    pumpc = pump[1]
    Hsump = pump[0]
    try :
        list(link2)
    except:
        link2 = [link2]
        V2 = [V2] ; H2 = [H2]
        dVdx2 = [dVdx2]; dVdt2 = [dVdt2]

    _, A2, _, C2 = cal_Cs( link2, link2, H2, V2, H2, V2, s2, s2, dt,
            friction, dVdx2, dVdx2, dVdt2, dVdt2, iab=iab)

    # pump power function
    ap, bp, cp = pumpc
    ap = ap * A2[0]**2.
    bp = bp * A2[0]

    # parameters of the quadratic polynomial
    aq = ap * C2[0,1]**2.
    bq = bp*C2[0,1] - 2.*ap*C2[0,0]*C2[0,1] - 1
    cq = ap*C2[0,0]**2. - bp*C2[0,0] + Hsump + cp

    # solve the quadratic equation
    delta = bq**2. - 4.*aq*cq
    if delta >= 0:
        HP = (-bq - np.sqrt(delta))/(2*aq)
    elif delta > -1.0e-7 and delta <0 :
        HP = (-bq)/(2*aq)
    else:
        HP = (-bq)/(2*aq)
        warnings.warn('The quadratic equation has no real solution (pump)')

    if HP > Hsump:
        VP = np.float64(-C2[0,0] + C2[0,1]*HP)
    else :
        HP = Hsump
        VP = np.float64(-C2[0,0] + C2[0,1]*HP)

    if VP <= 0 : # positive flow
        warnings.warn( "Reverse flow stopped by check valve!")
        VP = 0
        HP = (C2[0,0] + VP ) / C2[0,1]

    return HP, VP



def valve_end(H1, V1, V, nn, a, f, D, dt,
             KD, friction, dVdx2, dVdt2, iab=None):
    """ End Valve boundary MOC calculation

    Parameters
    ----------
    H1 : float
        Head of the C+ charateristics curve
    V1 : float
        Velocity of the C+ charateristics curve
    V : float
        Velocity at the valve end at current time
    nn : int
        The index of the calculation node
    a : float
        Wave speed at the valve end
    f : float
        friction factor of the current pipe
    D : float
        diameter of the current pipe
    dt : float
        Time step
    KD : float
        relative roughness height
    friction : str
        friction model, e.g., 'steady', 'quasi-steady', 'unsteady',
        by default 'steady'
    dVdx2 : list
        List of convective instantaneous acceleration on the
        C- characteristic curve
    dVdt2 : list
        List of local instantaneous acceleration on the
        C- characteristic curve
    """
    J = cal_friction(friction, f, D, V, KD, dt, dVdt2, dVdx2, a, iab=iab)
    if nn == 0 :
        # HP = H1 + a/ST_GRAVITY*(V - V1) + a/ST_GRAVITY*f*dt/(2.*D)*V1*abs(V1)
        HP = H1 + a/ST_GRAVITY*(V - V1) + a/ST_GRAVITY*J
        VP = V
    else :
        HP = H1 - a/ST_GRAVITY*(V - V1) - a/ST_GRAVITY*J
        VP = V
    return HP,VP

def dead_end(linkp, H1, V1, elev, nn, a, f, D, dt,
            KD, friction, dVdx1, dVdt1, iab=None):
    """Dead end boundary MOC calculation with pressure dependant demand

    Parameters
    ----------
    linkp : object
        Current pipe
    H1 : float
        Head of the C+ charateristics curve
    V1 : float
        Velocity of the C+ charateristics curve
    elev : float
        Elevation at the dead end node
    nn : int
        The index of the calculation node
    a : float
        Wave speed at the valve end
    f : float
        friction factor of the current pipe
    D : float
        diameter of the current pipe
    dt : float
        Time step
    KD : float
        relative roughness height
    friction : str
        friction model, e.g., 'steady', 'quasi-steady', 'unsteady',
        by default 'steady'
    dVdx1 : list
        List of convective instantaneous acceleration on the
        C+ characteristic curve
    dVdt1 : list
        List of local instantaneous acceleration on the
        C+ characteristic curve
    """

    A = np.pi/4. * linkp.diameter**2.
    J = cal_friction(friction, f, D, V1, KD, dt, dVdt1, dVdx1, a, iab=iab)
    velocity_friction = (
        f * dt / (2.0 * D) * V1 * abs(V1)
        if friction == "unsteady_legacy"
        else J
    )
    if nn == 0: # dead end is the start node of a pipe
        k = linkp.start_node.demand_coeff + linkp.start_node.emitter_coeff
        aq = 1
        bq = -a/ST_GRAVITY*k/A
        # cq = a/ST_GRAVITY *V1 - a/ST_GRAVITY*f*dt/(2.*D)*V1*abs(V1) - H1 - ST_GRAVITY/a*dt*V1*linkp.theta + elev
        cq = (
            a / ST_GRAVITY * V1
            - a / ST_GRAVITY * J
            - H1
            - ST_GRAVITY / a * dt * V1 * linkp.theta
            + elev
        )
        # solve the quadratic equation
        delta = bq**2. - 4.*aq*cq
        if delta >= 0:
            HP = (-bq - np.sqrt(delta))/(2*aq)
            HP = HP**2. + elev
        elif delta > -1.0e-7 and delta <0 :
            HP = (-bq)/(2*aq)
            HP = HP**2. +elev
        else:
            HP = (-bq)/(2*aq)
            HP = HP**2. +elev
            warnings.warn("""The quadratic equation has no real solution (dead end).
                            The results might not be accurate.""")
        VP = (
            V1 - ST_GRAVITY / a * H1 - velocity_friction
            + ST_GRAVITY / a * HP
            - ST_GRAVITY / a * dt * V1 * linkp.theta
        )
    else : # dead end is the end node of a pipe
        k = linkp.end_node.demand_coeff + linkp.end_node.emitter_coeff
        aq = 1
        bq = a/ST_GRAVITY*k/A
        # cq = -a/ST_GRAVITY *V1 + a/ST_GRAVITY*f*dt/(2.*D)*V1*abs(V1) - H1 - ST_GRAVITY/a*dt*V1*linkp.theta + elev
        cq = (
            -a / ST_GRAVITY * V1
            + a / ST_GRAVITY * J
            - H1
            - ST_GRAVITY / a * dt * V1 * linkp.theta
            + elev
        )
        # solve the quadratic equation
        delta = bq**2. - 4.*aq*cq
        if delta >= 0:
            HP = (-bq + np.sqrt(delta))/(2*aq)
            HP = HP**2. + elev
        elif delta > -1.0e-7 and delta <0 :
            HP = (-bq)/(2*aq)
            HP = HP**2. + elev
        else:
            HP = (-bq)/(2*aq)
            HP = HP**2. + elev
            warnings.warn("The quadratic equation has no real solution (dead end).\
The results might not be accurate.")
        VP = (
            V1 + ST_GRAVITY / a * H1 - velocity_friction
            - ST_GRAVITY / a * HP
            + ST_GRAVITY / a * dt * V1 * linkp.theta
        )
    return HP,VP

def rev_end( H2, V2, H, nn, a, f, D, dt,
            KD, friction, dVdx2, dVdt2, iab=None):
    """Reservoir/ Tank boundary MOC calculation

    Parameters
    ----------
    H2 : list
        List of the head of C- charateristics curve
    V2 : list
        List of the velocity of C- charateristics curve
    H : float
        Head of the reservoir/tank
    nn : int
        The index of the calculation node
    a : float
        Wave speed at the valve end
    f : float
        friction factor of the current pipe
    D : float
        diameter of the current pipe
    dt : float
        Time step
    KD : float
        relative roughness height
    friction : str
        friction model, e.g., 'steady', 'quasi-steady', 'unsteady',
        by default 'steady'
    dVdx2 : list
        List of convective instantaneous acceleration on the
        C- characteristic curve
    dVdt2 : list
        List of local instantaneous acceleration on the
        C- characteristic curve
    """
    J = cal_friction(friction, f, D, V2, KD, dt, dVdt2, dVdx2, a, iab=iab)
    if nn == 0 :
        VP = V2 + ST_GRAVITY/a*(H - H2) - J
        HP = H
    else:
        VP = V2 - ST_GRAVITY/a*(H - H2) - J
        HP = H
    return HP, VP

def add_leakage(emitter_coef, block_per, link1, link2, elev,
                 H1, V1, H2, V2, dt, nn, s1, s2,
                 friction, dVdx1=0, dVdx2=0, dVdt1=0, dVdt2=0, iab=None):
    r"""Leakage Node MOC calculation

    Parameters
    ----------
    emitter_coef : float
        float, optional
        Required if leak_loc is defined
        The leakage coefficient of the leakage
        .. math:: Q_leak = leak_A  [ m^3/s/(m H20)^(1/2)] * \sqrt(H)
    link1 : object
        Pipe object of C+ charateristics curve
    link2 : object
        Pipe object of C- charateristics curve
    H1 : list
        List of the head of C+ charateristics curve
    V1 : list
        List of the velocity of C+ charateristics curve
    H2 : list
        List of the head of C- charateristics curve
    V2 : list
        List of the velocity of C- charateristics curve
    dt : float
        Time step
    nn : int
        The index of the calculation node
    s1 : list
        List of signs that represent the direction of the flow
        in C+ charateristics curve
    s2 : list
        List of signs that represent the direction of the flow
        in C- charateristics curve
    friction : str
        friction model, e.g., 'steady', 'quasi-steady', 'unsteady',
        by default 'steady'
    dVdx1 : list
        List of convective instantaneous acceleration on the
        C+ characteristic curve
    dVdx2 : list
        List of convective instantaneous acceleration on the
        C- characteristic curve
    dVdt1 : list
        List of local instantaneous acceleration on the
        C+ characteristic curve
    dVdt2 : list
        List of local instantaneous acceleration on the
        C- characteristic curve
    """

    emitter_coef = emitter_coef  # m^3/s//(m H2O)^(1/2)

    try :
        list(link1)
    except:
        link1 = [link1]
        V1 = [V1] ; H1 = [H1]
        dVdx1 = [dVdx1]; dVdt1 = [dVdt1]
    try :
        list(link2)
    except:
        link2 = [link2]
        V2 = [V2] ; H2 = [H2]
        dVdx2 = [dVdx2]; dVdt2 = [dVdt2]

    A1, A2, C1, C2 = cal_Cs(link1, link2, H1, V1, H2, V2, s1, s2, dt,
            friction, dVdx1, dVdx2, dVdt1, dVdt2, iab=iab)

    a = np.dot(C1[:,0], A1) + np.dot(C2[:,0],A2)
    b = np.dot(C1[:,1], A1) + (1-block_per)*np.dot(C2[:,1],A2)
    # parameters of the quadratic polynomial
    # a1 = b**2.
    # b1 = -(2.*a*b +emitter_coef**2)
    # c1 = a**2.
    a1 = b**2
    b1 = -2*a*b - emitter_coef**2.
    c1 = a**2 + emitter_coef**2.*elev

    # solve the quadratic equation
    delta = b1**2 - 4*a1*c1
    if delta >= 0:
        HP = (-b1 - np.sqrt(delta))/(2*a1)
    elif delta > -1.0e-7 and delta <0 :
        HP = (-b1)/(2*a1)
    else:
        HP = (-b1)/(2*a1)
        warnings.warn('Error: The quadratic equation has no real solution (leakage)')

    if nn == 0:  # pipe start
        VP = np.float64(-C2[:,0]+ C2[:,1]*HP)
    else:        # pipe end
        VP = np.float64(C1[:,0] - C1[:,1]*HP)
    return np.asarray(HP).item(), np.asarray(VP).item()


def surge_tank(tank, link1, link2, H1, V1, H2, V2, dt, nn, s1, s2,
                friction, dVdx1, dVdx2, dVdt1, dVdt2, iab=None):

    """Surge tank node MOC calculation

    Parameters
    ----------
    tank : int
        tank shape parameters
        [As, z, Qs]
            As : cross-sectional area of the surge tank
            z : water level in the surge tank at previous time step
            Qs : water flow into the tank at last time step
    link1 : object
        Pipe object of C+ charateristics curve
    link2 : object
        Pipe object of C- charateristics curve
    H1 : list
        List of the head of C+ charateristics curve
    V1 : list
        List of the velocity of C+ charateristics curve
    H2 : list
        List of the head of C- charateristics curve
    V2 : list
        List of the velocity of C- charateristics curve
    dt : float
        Time step
    nn : int
        The index of the calculation node
    s1 : list
        List of signs that represent the direction of the flow
        in C+ charateristics curve
    s2 : list
        List of signs that represent the direction of the flow
        in C- charateristics curve
    friction : str
        friction model, e.g., 'steady', 'quasi-steady', 'unsteady',
        by default 'steady'
    dVdx1 : list
        List of convective instantaneous acceleration on the
        C+ characteristic curve
    dVdx2 : list
        List of convective instantaneous acceleration on the
        C- characteristic curve
    dVdt1 : list
        List of local instantaneous acceleration on the
        C+ characteristic curve
    dVdt2 : list
        List of local instantaneous acceleration on the
        C- characteristic curve
    """

    try :
        list(link1)
    except:
        link1 = [link1]
        V1 = [V1] ; H1 = [H1]
        dVdx1 = [dVdx1]; dVdt1 = [dVdt1]
    try :
        list(link2)
    except:
        link2 = [link2]
        V2 = [V2] ; H2 = [H2]
        dVdx2 = [dVdx2]; dVdt2 = [dVdt2]

    A1, A2, C1, C2 = cal_Cs(link1, link2, H1, V1, H2, V2, s1, s2, dt,
            friction, dVdx1, dVdx2, dVdt1, dVdt2, iab=iab)

    As, z, Qs = tank
    at = 2.* As/dt

    HP = ((np.dot(C1[:,0], A1) + np.dot(C2[:,0],A2) + at*z + Qs ) /
         (np.dot(C1[:,1], A1) + np.dot(C2[:,1],A2) + at))

    VP2 = -C2[:,0]+ C2[:,1]*HP
    VP1 = C1[:,0] - C1[:,1]*HP
    QPs = (np.sum(np.array(VP1)*np.array(A1)) -
            np.sum(np.array(VP2)*np.array(A2)))

    if nn == 0:  # pipe start
        VP = np.float64(VP2)
    else:        # pipe end
        VP = np.float64(VP1)
    return np.asarray(HP).item(), np.asarray(VP).item(), np.asarray(QPs).item()
    
    

def air_chamber(tank, link1, link2, H1, V1, H2, V2, dt, nn, s1, s2,
                friction, dVdx1, dVdx2, dVdt1, dVdt2, iab=None):

    """Surge tank node MOC calculation

    Parameters
    ----------
    tank : int
        tank shape parameters
        [As, ht, C, z, Qs]
            As : cross-sectional area of the surge tank
            ht : tank height
            C : air constant
            z : water level in the surge tank at previous time step
            Qs : water flow into the tank at last time step
    link1 : object
        Pipe object of C+ charateristics curve
    link2 : object
        Pipe object of C- charateristics curve
    H1 : list
        List of the head of C+ charateristics curve
    V1 : list
        List of the velocity of C+ charateristics curve
    H2 : list
        List of the head of C- charateristics curve
    V2 : list
        List of the velocity of C- charateristics curve
    dt : float
        Time step
    nn : int
        The index of the calculation node
    s1 : list
        List of signs that represent the direction of the flow
        in C+ charateristics curve
    s2 : list
        List of signs that represent the direction of the flow
        in C- charateristics curve
    friction : str
        friction model, e.g., 'steady', 'quasi-steady', 'unsteady',
        by default 'steady'
    dVdx1 : list
        List of convective instantaneous acceleration on the
        C+ characteristic curve
    dVdx2 : list
        List of convective instantaneous acceleration on the
        C- characteristic curve
    dVdt1 : list
        List of local instantaneous acceleration on the
        C+ characteristic curve
    dVdt2 : list
        List of local instantaneous acceleration on the
        C- characteristic curve
    """

    try :
        list(link1)
    except:
        link1 = [link1]
        V1 = [V1] ; H1 = [H1]
        dVdx1 = [dVdx1]; dVdt1 = [dVdt1]
    try :
        list(link2)
    except:
        link2 = [link2]
        V2 = [V2] ; H2 = [H2]
        dVdx2 = [dVdx2]; dVdt2 = [dVdt2]

    A1, A2, C1, C2 = cal_Cs(link1, link2, H1, V1, H2, V2, s1, s2, dt,
            friction, dVdx1, dVdx2, dVdt1, dVdt2, iab=iab)
    # parameters
    Hb = 10.3 # barometric pressure head
    m = 1.2
    As, ht, C, z, Qs = tank  # tank properties and results at last time step
    at = 2.* As/dt
    Va = (ht-z)*As  # air volume at last time step
    Cor = 0
    a = np.dot(C1[:,0], A1) + np.dot(C2[:,0],A2)
    b = np.dot(C1[:,1], A1) + np.dot(C2[:,1],A2)

    def tank_flow(QPs, Qs, a, b, As, ht, C, z, at, Va, Cor, m, Hb):
        return (((a-QPs)/b + Hb - z - (Qs+QPs)/at - Cor*QPs*np.abs(QPs))
                 * (Va- (Qs+QPs)*As/at)**m - C)

    def tank_flow_prime(QPs, Qs, a, b, As, ht, C, z, at, Va, Cor, m, Hb):
        p1 = (-m*As/at * (Va- (Qs+QPs)*As/at)**(m-1)*
            ((a-QPs)/b + Hb - z - (Qs+QPs)/at - Cor*QPs*np.abs(QPs)))
        p2 = (-1/b -1/at - Cor*2.*QPs*np.sign(QPs))* (Va- (Qs+QPs)*As/at)**m
        return p1+p2

    # solve nonlinear equation for tank flow at this time step
    from scipy import optimize
    QPs = optimize.newton(
            tank_flow, Qs, fprime=tank_flow_prime,
            args=(Qs, a, b, As, ht, C, z, at, Va, Cor, m, Hb),
            tol=1e-10)

    zp = z + (Qs+QPs)/at
    HP = (a - QPs)/b
    VP2 = -C2[:,0] + C2[:,1]*HP
    VP1 =  C1[:,0] - C1[:,1]*HP

    if nn == 0:  # pipe start
        VP = np.float64(VP2)
    else:        # pipe end
        VP = np.float64(VP1)
    return np.asarray(HP).item(), np.asarray(VP).item(), np.asarray(QPs).item(), zp
    
    
