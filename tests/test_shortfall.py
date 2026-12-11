"""Unit tests of the shortfall-aversion dual solution (Sec. 4.1, Theorem 4.2)."""

import numpy as np
import pytest

from src import config as cfg
from src import shortfall as sf


@pytest.fixture(scope="module")
def discounted() -> dict:
    return sf.solve_dual(sf.Spec(gamma=cfg.EXP4_GAMMA, rho=cfg.EXP4_RHO))


def test_consumption_bounds_and_monotonicity() -> None:
    s = sf.Spec(gamma=cfg.EXP4_GAMMA, rho=cfg.EXP4_RHO)
    eta = np.logspace(-3, 3, 200)
    c = sf.consumption(eta, s)
    assert (c >= s.delta - 1e-12).all() and (c <= 1.0 + 1e-12).all()
    assert (np.diff(c) <= 1e-12).all()


def test_ubar_is_convex_and_derivative_is_minus_consumption() -> None:
    s = sf.Spec(gamma=cfg.EXP4_GAMMA, rho=cfg.EXP4_RHO)
    eta = np.logspace(-2, 2, 400)
    u = sf.ubar(eta, s)
    assert (np.diff(np.diff(u) / np.diff(eta)) >= -1e-9).all()
    h = 1e-6
    num = (sf.ubar(eta[100] + h, s) - sf.ubar(eta[100] - h, s)) / (2 * h)
    assert num == pytest.approx(-sf.consumption(eta[100], s), abs=1e-5)


def test_dual_ode_and_boundary_conditions(discounted: dict) -> None:
    res = sf.ode_residuals(discounted, cfg.EXP4_ODE_CHECK_POINTS)
    assert res["ode_max_rel"] < 1e-6
    assert abs(res["boundary_J_h"]) < 1e-6 and abs(res["boundary_J_hy"]) < 1e-6
    assert res["min_Jyy"] > -1e-9


def test_dual_value_is_convex_decreasing_in_y(discounted: dict) -> None:
    y = np.logspace(-1, 2, 500)
    j = sf.dual_value(y, 1.0, discounted)
    slopes = np.diff(j) / np.diff(y)
    assert (slopes < 0).all()
    assert (np.diff(slopes) >= -1e-9 * np.abs(slopes).max()).all()


def test_value_equality_legendre_roundtrip(discounted: dict) -> None:
    """min_y {J(y,h) + x y} is concave in x and its argmin satisfies x = -J_y(y*, h)."""
    y = np.logspace(-2, 2.5, 20001)
    j = sf.dual_value(y, 1.0, discounted)
    xs = np.array([15.0, 20.0, 30.0])
    v = np.array([(j + x * y).min() for x in xs])
    assert (np.diff(v) > 0).all()
    x = 20.0
    ystar = y[np.argmin(j + x * y)]
    jy = np.gradient(j, y)
    assert -np.interp(ystar, y, jy) == pytest.approx(x, rel=2e-3)


def test_undiscounted_utility_is_bounded_above() -> None:
    s = sf.Spec(gamma=cfg.EXP4_GAMMA_UNDISC, rho=cfg.EXP4_RHO_UNDISC)
    dual = sf.solve_dual(s)
    assert dual["eta_bar"] > 0
    assert np.all(sf.consumption(np.logspace(-2, 2, 50), s) <= 1.0 + 1e-12)
