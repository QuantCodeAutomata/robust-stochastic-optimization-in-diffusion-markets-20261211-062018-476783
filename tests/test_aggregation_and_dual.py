"""Unit tests of the pathwise aggregation (Lemmas 3.2-3.4) and the dual comparison (Lemma 3.6)."""

import numpy as np
import pytest

from data import generate_synthetic as gs
from src import aggregation as ag
from src import config as cfg
from src import dual


def _sim(law: dict, horizon: float = 0.5, dt: float = 1 / 1000, n: int = 200) -> dict:
    return gs.simulate_paths(law, horizon, dt, n, np.random.SeedSequence(1))


def test_volatility_aggregator_recovers_constant_sigma() -> None:
    sim = _sim(gs.constant_law(0.09, 0.25), horizon=1.0, n=400)
    a_hat = ag.volatility_aggregator(sim["dlogS"], 1 / 1000, 100)
    assert abs(a_hat[:, 500:].mean() - 0.25 ** 2) < 0.004
    assert a_hat.min() >= cfg.SIGMA_MIN ** 2 and a_hat.max() <= cfg.SIGMA_MAX ** 2


def test_volatility_aggregator_is_predictable() -> None:
    sim = _sim(gs.constant_law(0.09, 0.25), n=20)
    base = ag.volatility_aggregator(sim["dlogS"], 1 / 1000, 50)
    perturbed = sim["dlogS"].copy()
    perturbed[:, 300:] += 0.5
    changed = ag.volatility_aggregator(perturbed, 1 / 1000, 50)
    assert np.array_equal(base[:, :301], changed[:, :301])


def test_volatility_aggregator_rejects_empty_window() -> None:
    with pytest.raises(ValueError):
        ag.volatility_aggregator(np.zeros((2, 10)), 0.01, 0)


def test_step_process_stays_within_threshold() -> None:
    rng = np.random.default_rng(0)
    q = np.cumsum(rng.normal(scale=0.01, size=(5, 500)), axis=1)
    for thr in (0.2, 0.05):
        qn, counts = ag.step_process(q, thr)
        assert np.abs(qn - q).max() <= thr + 1e-12
        assert (counts >= 1).all()
    assert ag.step_process(q, 0.05)[1].mean() > ag.step_process(q, 0.2)[1].mean()


def test_log_slope_recovers_geometric_decay() -> None:
    ns = np.arange(2, 8)
    slope, _ = ag.log_slope(ns, 3.0 * 4.0 ** (-ns.astype(float)))
    assert slope == pytest.approx(-np.log(4.0), abs=1e-10)


def test_pathwise_approximant_matches_ito_integral_for_oracle_q() -> None:
    dt = 1 / 2000
    sim = _sim(gs.constant_law(0.09, 0.25), horizon=0.5, dt=dt, n=50)
    a = np.full(sim["dlogS"].shape, 0.25 ** 2)
    q = ag.beta_d1(a)
    i_n = ag.pathwise_approximant(sim["dlogS"], a, q, dt, cfg.R)
    i_p = ag.ito_reference(sim["S"], q, dt, cfg.R)
    assert np.abs(i_n - i_p).max() < 0.05


def test_lambda_nonnegative_under_every_law_with_oracle_coefficients() -> None:
    for law in (gs.constant_law(0.06, 0.35), gs.constant_law(0.12, 0.15), gs.markov_law(5.0), gs.sinusoid_law(0.09)):
        coef = dual.dual_coefficients(_sim(law, n=100), 1 / 1000, 0.02, oracle=True)
        assert coef["lam"].min() >= -1e-12, law["name"]


def test_lambda_zero_under_worst_case_law() -> None:
    coef = dual.dual_coefficients(_sim(gs.worst_case_law(), n=50), 1 / 1000, 0.02, oracle=True)
    assert np.abs(coef["lam"]).max() < 1e-12


def test_lambda_closed_form_constant_law() -> None:
    mu, sigma = 0.09, 0.25
    coef = dual.dual_coefficients(_sim(gs.constant_law(mu, sigma), n=10), 1 / 1000, 0.02, oracle=True)
    theta = (mu - cfg.R) / sigma
    assert coef["lam"][0, 0] == pytest.approx(cfg.KAPPA_STAR * (theta - cfg.KAPPA_STAR), abs=1e-12)


def test_dual_dominance_and_zero_gap_under_worst_case() -> None:
    kw = dict(horizon=1.0, dt=1 / 500, n_paths=500, chunk=500, rhos=(0.02,), oracle=True)
    seeds = [np.random.SeedSequence(3)]
    res = dual.evaluate_dual_law(gs.constant_law(0.12, 0.15), window_years=0.02, seed_seqs=seeds, **kw)
    assert res[0.02]["viol_freq"] == 0.0
    assert res[0.02]["mean_gap_T"] > 0
    star = dual.evaluate_dual_law(gs.worst_case_law(), window_years=0.02, seed_seqs=seeds, **kw)
    assert star[0.02]["mean_sup_gap"] == pytest.approx(0.0, abs=1e-12)


def test_gap_increases_with_market_price_of_risk() -> None:
    kw = dict(horizon=1.0, dt=1 / 500, n_paths=1000, chunk=1000, rhos=(0.02,), oracle=True, window_years=0.02)
    seeds = [np.random.SeedSequence(5)]
    gaps = [dual.evaluate_dual_law(gs.constant_law(0.06, s), seed_seqs=seeds, **kw)["mean_Lam_T"] for s in (0.35, 0.25, 0.15)]
    assert gaps[0] < gaps[1] < gaps[2]


def test_transform_identity_residual_is_small() -> None:
    dt, horizon = 1 / 2000, 1.0
    sim = _sim(gs.constant_law(0.12, 0.15), horizon=horizon, dt=dt, n=100)
    coef = dual.dual_coefficients(sim, dt, 0.02, oracle=True)
    fac = dual.log_factors(coef, sim["dW"], dt)
    t = np.arange(sim["dW"].shape[1] + 1) * dt
    y, ybar, e = dual.pair_paths(fac, 0.02, t)
    res = dual.transform_identity_residual(y, ybar, e, coef["lam"], 0.02, dt)
    assert np.sqrt((res ** 2).mean()) < 0.05
