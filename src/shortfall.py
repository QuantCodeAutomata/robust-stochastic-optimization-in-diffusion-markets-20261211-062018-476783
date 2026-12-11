"""Auxiliary (single-model, P*) shortfall-aversion problem of Section 4.1, d = 1, D = 1, L(h) = delta h, power utility.

Homogeneity: v*(x, h) = h^g w(x / h), J(y, h) = h^g Jt(y h^(1-g)) with g the utility exponent. The dual value Jt solves
the dual ODE (generator of Y* of eq. (4.4)) on eta >= eta_bar,
    (1/2) kappa^2 eta^2 Jt'' + (rho - r) eta Jt' - rho Jt + ubar(eta) = 0,
with ubar(eta) = sup_{delta <= c <= 1} {u(c - delta) - eta c} (eq. (4.1) at h = 1), the growth condition Jt(eta) + (delta/r) eta = o(eta)
at infinity, and at the habit-ratchet boundary eta_bar (= z_rho(1)) the conditions J_h = 0 and J_hy = 0, i.e.
    g Jt + (1-g) eta Jt' = 0,   Jt' + (1-g) eta Jt'' = 0.
The ratchet boundary of the habit in dual space is z_rho(h) = eta_bar h^(g-1) (strictly decreasing, -> 0 at infinity).
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from src import config as cfg


@dataclass(frozen=True)
class Spec:
    """Preference/market specification (parameters taken from src/config.py by the caller)."""
    gamma: float
    rho: float
    delta: float = cfg.EXP4_DELTA
    r: float = cfg.R
    kappa: float = cfg.KAPPA_STAR


def inner_w(eta: np.ndarray | float, s: Spec) -> np.ndarray | float:
    """Maximiser w = c - delta of u(w) - eta w over 0 <= w <= 1 - delta (u(w) = w^g / g)."""
    return np.minimum(np.asarray(eta, dtype=float) ** (-1.0 / (1.0 - s.gamma)), 1.0 - s.delta)


def g_fun(eta: np.ndarray | float, s: Spec) -> np.ndarray | float:
    """g(eta) = sup_{0 <= w <= 1-delta} {w^gamma / gamma - eta w}."""
    w = inner_w(eta, s)
    return w ** s.gamma / s.gamma - np.asarray(eta, dtype=float) * w


def ubar(eta: np.ndarray | float, s: Spec) -> np.ndarray | float:
    """Constrained conjugate ubar(eta, h=1) = sup_{delta <= c <= 1} {u(c - delta) - eta c} = -delta eta + g(eta)."""
    return -s.delta * np.asarray(eta, dtype=float) + g_fun(eta, s)


def consumption(eta: np.ndarray | float, s: Spec) -> np.ndarray | float:
    """c(eta, h = 1) = -ubar_y = delta + w(eta) (envelope theorem; continuous across the clipping point)."""
    return s.delta + inner_w(eta, s)


def _roots(s: Spec) -> tuple[float, float]:
    """Roots of (1/2) kappa^2 m (m - 1) + (rho - r) m - rho = 0 (homogeneous solutions eta^m)."""
    a, b, c = 0.5 * s.kappa ** 2, s.rho - s.r - 0.5 * s.kappa ** 2, -s.rho
    disc = np.sqrt(b * b - 4 * a * c)
    return (-b - disc) / (2 * a), (-b + disc) / (2 * a)


def _rhs(sv: float, k: np.ndarray, s: Spec) -> list[float]:
    """ODE in s = ln eta for K = Jt + (delta/r) eta:  K_ss = K_s - (2/kappa^2) [(rho - r) K_s - rho K + g]."""
    eta = np.exp(sv)
    return [k[1], k[1] - 2.0 / s.kappa ** 2 * ((s.rho - s.r) * k[1] - s.rho * k[0] + g_fun(eta, s))]


def solve_dual(s: Spec, eta_max: float = 1e7, eta_min: float = 1e-4) -> dict:
    """Solve the free-boundary dual problem; returns eta_bar, callables for Jt, Jt', Jt'' and diagnostics."""
    m_minus, m_plus = _roots(s)
    a = -s.gamma / (1.0 - s.gamma)  # particular solution K_p = P eta^a at large eta (unclipped regime)
    q_a = 0.5 * s.kappa ** 2 * a * (a - 1) + (s.rho - s.r) * a - s.rho
    p_coef = -((1.0 - s.gamma) / s.gamma) / q_a
    if not a < m_plus:
        raise ValueError("particular solution not dominated by the growing mode")
    s_hi, s_lo = np.log(eta_max), np.log(eta_min)
    y_p = [p_coef * eta_max ** a, a * p_coef * eta_max ** a]
    y_1 = [eta_max ** m_minus, m_minus * eta_max ** m_minus]
    opts = dict(method="DOP853", rtol=1e-12, atol=1e-14, dense_output=True)
    sol0 = solve_ivp(lambda t, k: _rhs(t, k, s), (s_hi, s_lo), y_p, **opts)
    sol1 = solve_ivp(lambda t, k: _rhs(t, k, s), (s_hi, s_lo), y_1, **opts)

    def parts(sv: float) -> tuple[np.ndarray, np.ndarray, float]:
        k0, k1 = sol0.sol(sv), sol1.sol(sv)
        kss0 = _rhs(sv, k0, s)[1]
        kss1 = _rhs_homog(sv, k1, s)
        return k0, k1, (kss0, kss1)

    def cond(sv: float) -> tuple[float, float]:
        """Conditions (a), (b) for K = K0 + C K1 as (c0 + C c1) pairs."""
        k0, k1, (kss0, kss1) = parts(sv)
        eta = np.exp(sv)
        lin = -s.delta * eta / s.r
        a0 = lin + s.gamma * k0[0] + (1 - s.gamma) * k0[1]
        a1 = s.gamma * k1[0] + (1 - s.gamma) * k1[1]
        b0 = lin + k0[1] + (1 - s.gamma) * (kss0 - k0[1])
        b1 = k1[1] + (1 - s.gamma) * (kss1 - k1[1])
        return (a0, a1), (b0, b1)

    def resid_b(sv: float) -> float:
        (a0, a1), (b0, b1) = cond(sv)
        c = -a0 / a1
        return b0 + c * b1

    grid = np.linspace(s_lo + 1.0, s_hi - 2.0, 4000)
    vals = np.array([resid_b(v) for v in grid])
    roots = [brentq(resid_b, grid[i], grid[i + 1], xtol=1e-14) for i in range(len(grid) - 1) if vals[i] * vals[i + 1] < 0]
    if not roots:
        raise RuntimeError("no free-boundary root found")
    s_bar = roots[0]
    (a0, a1), _ = cond(s_bar)
    c_coef = -a0 / a1

    def kfun(sv: np.ndarray | float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sv = np.atleast_1d(np.asarray(sv, dtype=float))
        k0, k1 = sol0.sol(sv), sol1.sol(sv)
        k = k0[0] + c_coef * k1[0]
        ks = k0[1] + c_coef * k1[1]
        kss = np.array([_rhs(v, np.array([k[i], ks[i]]), s)[1] for i, v in enumerate(sv)])
        return k, ks, kss

    def jt(eta: np.ndarray | float, order: int = 0) -> np.ndarray:
        """Jt (order 0), Jt' (1), Jt'' (2) as functions of eta >= eta_bar."""
        eta = np.atleast_1d(np.asarray(eta, dtype=float))
        k, ks, kss = kfun(np.log(eta))
        if order == 0:
            return -s.delta * eta / s.r + k
        if order == 1:
            return (-s.delta * eta / s.r + ks) / eta
        return (kss - ks) / eta ** 2

    return {"spec": s, "eta_bar": float(np.exp(s_bar)), "C": float(c_coef), "jt": jt, "n_roots": len(roots), "m_minus": m_minus,
            "m_plus": m_plus, "eta_clip": (1.0 - s.delta) ** (s.gamma - 1.0)}


def _rhs_homog(sv: float, k: np.ndarray, s: Spec) -> float:
    """Homogeneous part of K_ss."""
    return k[1] - 2.0 / s.kappa ** 2 * ((s.rho - s.r) * k[1] - s.rho * k[0])


def dual_value(y: np.ndarray, h: float, dual: dict) -> np.ndarray:
    """J^K(y, h) of eq. (4.3) for all y > 0: h^g Jt(y h^(1-g)) above the ratchet level z(h) = eta_bar h^(g-1), and
    h~^g Jt(eta_bar) below it (J_h = 0 there, h~ = (eta_bar / y)^(1/(1-g)) the habit that ratchets to level y)."""
    s: Spec = dual["spec"]
    y = np.asarray(y, dtype=float)
    eta = y * h ** (1.0 - s.gamma)
    inside = eta >= dual["eta_bar"]
    out = np.empty_like(y)
    out[inside] = h ** s.gamma * dual["jt"](eta[inside], 0)
    h_tilde = (dual["eta_bar"] / y[~inside]) ** (1.0 / (1.0 - s.gamma))
    out[~inside] = h_tilde ** s.gamma * dual["jt"](np.array([dual["eta_bar"]]), 0)[0]
    return out


def ode_residuals(dual: dict, n: int) -> dict:
    """Max residuals of the dual ODE on [eta_bar, 1e4 eta_bar] and of the two boundary conditions at eta_bar."""
    s: Spec = dual["spec"]
    eta = np.exp(np.linspace(np.log(dual["eta_bar"]), np.log(1e4 * dual["eta_bar"]), n))
    j0, j1, j2 = (dual["jt"](eta, k) for k in (0, 1, 2))
    res = 0.5 * s.kappa ** 2 * eta ** 2 * j2 + (s.rho - s.r) * eta * j1 - s.rho * j0 + ubar(eta, s)
    scale = np.abs(j0) + np.abs(eta * j1) + 1.0
    e0 = dual["eta_bar"]
    b0 = dual["jt"](e0, 0)[0], dual["jt"](e0, 1)[0], dual["jt"](e0, 2)[0]
    return {"ode_max_rel": float(np.max(np.abs(res) / scale)),
            "boundary_J_h": float(s.gamma * b0[0] + (1 - s.gamma) * e0 * b0[1]),
            "boundary_J_hy": float(b0[1] + (1 - s.gamma) * e0 * b0[2]),
            "min_Jyy": float(np.min(j2)), "min_neg_Jy": float(np.min(-j1))}
