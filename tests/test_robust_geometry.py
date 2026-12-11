"""Unit tests of the worst-case model and the beta-map (Lemma 3.1)."""

import numpy as np
import pytest

from src import config as cfg
from src import robust_geometry as rg


def test_worst_case_d1_matches_closed_form() -> None:
    out = rg.worst_case_d1(cfg.R, cfg.MU_MIN, cfg.MU_MAX, cfg.SIGMA_MIN, cfg.SIGMA_MAX)
    assert out["mu_star"] == pytest.approx(cfg.MU_MIN, abs=1e-8)
    assert out["sigma_star"] == pytest.approx(cfg.SIGMA_MAX, abs=1e-8)
    assert out["kappa_star"] == pytest.approx(0.03 / 0.35, abs=1e-10)
    assert cfg.KAPPA_STAR == pytest.approx(0.0857142857, abs=1e-9)


def test_assumption_2_1_rejects_drift_below_rate() -> None:
    with pytest.raises(ValueError):
        rg.drift_box(1, 0.02, 0.12, cfg.R)


def test_beta_d1_identities_on_grid() -> None:
    lo, hi = cfg.MU_MIN - cfg.R, cfg.MU_MAX - cfg.R
    grid = rg.grid_C_d1(cfg.SIGMA_MIN, cfg.SIGMA_MAX, 101)
    a = grid.reshape(-1, 1, 1) if grid.ndim == 1 else grid
    beta = rg.beta_of_a(a, lo, hi, cfg.KAPPA_STAR)
    qaq = np.einsum("ni,nij,nj->n", beta, a, beta)
    assert np.abs(qaq - cfg.KAPPA_STAR ** 2).max() < 1e-12
    assert (rg.min_over_B(beta, lo, hi) - cfg.KAPPA_STAR ** 2).min() > -1e-12
    expected = cfg.KAPPA_STAR / np.sqrt(a[:, 0, 0])
    assert np.allclose(beta[:, 0], expected, atol=1e-12)


def test_p_norm_at_least_kappa_with_equality_at_a_star() -> None:
    lo, hi = cfg.MU_MIN - cfg.R, cfg.MU_MAX - cfg.R
    a = np.array([cfg.SIGMA_MIN ** 2, 0.1, cfg.SIGMA_MAX ** 2]).reshape(-1, 1, 1)
    norms = np.linalg.norm(rg.p_of_a(a, lo, hi), axis=1)
    assert (norms >= cfg.KAPPA_STAR - 1e-12).all()
    assert norms[-1] == pytest.approx(cfg.KAPPA_STAR, abs=1e-12)
    assert norms[0] > cfg.KAPPA_STAR


def test_beta_d2_identities_on_random_matrices() -> None:
    lo, hi = cfg.MU_MIN - cfg.R, cfg.MU_MAX - cfg.R
    rng = np.random.default_rng(0)
    eigs = rng.uniform(cfg.SIGMA_MIN, cfg.SIGMA_MAX, size=(50, 2))
    ang = rng.uniform(0, np.pi, size=50)
    sig = np.empty((50, 2, 2))
    for i in range(50):
        rot = np.array([[np.cos(ang[i]), -np.sin(ang[i])], [np.sin(ang[i]), np.cos(ang[i])]])
        sig[i] = rot @ np.diag(eigs[i]) @ rot.T
    a = sig @ sig
    beta = rg.beta_of_a(a, lo, hi, cfg.KAPPA_STAR)
    qaq = np.einsum("ni,nij,nj->n", beta, a, beta)
    assert np.abs(qaq - cfg.KAPPA_STAR ** 2).max() < 1e-10
    assert (rg.min_over_B(beta, lo, hi) - cfg.KAPPA_STAR ** 2).min() > -1e-10


def test_min_norm_b_cvxpy_agrees_with_exact() -> None:
    lo, hi = cfg.MU_MIN - cfg.R, cfg.MU_MAX - cfg.R
    a = np.array([[0.09, 0.02], [0.02, 0.05]])
    exact = rg.min_norm_b_exact(a[None], lo, hi)[0]
    num = rg.min_norm_b_cvxpy(rg.inv_sqrt_psd(a[None]), lo, hi)[0]
    assert np.allclose(exact, num, atol=1e-5)
