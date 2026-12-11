"""Robust dual process Y and unpenalised counterpart Ybar^P (Lemma 3.6, eqs. (3.42)-(3.44)), d = 1.

For the affine dual drift f(t, y) = (rho - r) y both SDEs are linear given the coefficient paths, so the pair is
advanced by exact per-step lognormal updates driven by the SAME Brownian increments. Y_0 = Ybar_0 = 1; by linearity
a general initial value y* only rescales both processes.
"""

import numpy as np

from data.generate_synthetic import simulate_paths
from src import aggregation as ag
from src import config as cfg


def dual_coefficients(sim: dict, dt: float, window_years: float, oracle: bool) -> dict:
    """q_t = beta(a_t), g_t = q_t sigma_t and lambda_t = q_t (mu_t - r) - kappa*^2 (Lemma 3.5).

    oracle=False: a_t is the pathwise aggregator a_hat of Lemma 3.2 (law-agnostic); oracle=True: a_t = sigma_t^2 (true).
    """
    mu, sg = sim["mu"], sim["sigma"]
    if oracle:
        a = sg ** 2
    else:
        a = ag.volatility_aggregator(sim["dlogS"], dt, max(1, int(round(window_years / dt))))
    q = ag.beta_d1(a)
    return {"q": q, "g": q * sg, "lam": q * (mu - cfg.R) - cfg.KAPPA_STAR ** 2}


def log_factors(coef: dict, dW: np.ndarray, dt: float) -> dict:
    """Cumulative integrals (left-point) at grid times t_0..t_N, shape (n_paths, N + 1).

    Lam = int lambda ds, M = int g dW, V = (1/2) int g^2 ds. Then
    Ybar_t = exp((rho - r) t - M - V), Y_t = Ybar_t exp(-Lam), E_t = exp(-Lam - M - V).
    """
    n_paths = dW.shape[0]

    def cum(x: np.ndarray) -> np.ndarray:
        out = np.zeros((n_paths, x.shape[1] + 1))
        np.cumsum(x, axis=1, out=out[:, 1:])
        return out

    return {"Lam": cum(coef["lam"] * dt), "M": cum(coef["g"] * dW), "V": cum(0.5 * coef["g"] ** 2 * dt)}


def pair_paths(fac: dict, rho: float, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(Y, Ybar, E) on the grid for dual drift f(t, y) = (rho - r) y, Y_0 = Ybar_0 = 1 (eqs. (3.42)-(3.43), (3.44))."""
    log_ybar = (rho - cfg.R) * t - fac["M"] - fac["V"]
    ybar = np.exp(log_ybar)
    return ybar * np.exp(-fac["Lam"]), ybar, np.exp(-fac["Lam"] - fac["M"] - fac["V"])


def transform_identity_residual(y: np.ndarray, ybar: np.ndarray, e: np.ndarray, lam: np.ndarray, rho: float, dt: float) -> np.ndarray:
    """Pathwise mismatch of eq. (3.44) at grid times: (Y-Ybar)/E minus the left-point quadrature of
    E^{-1} (f(Y) - f(Ybar) - lambda Ybar)."""
    integrand = ((rho - cfg.R) * (y[:, :-1] - ybar[:, :-1]) - lam * ybar[:, :-1]) / e[:, :-1]
    quad = np.concatenate([np.zeros((y.shape[0], 1)), np.cumsum(integrand * dt, axis=1)], axis=1)
    return (y - ybar) / e - quad


def euler_pair_violations(coef: dict, dW: np.ndarray, rho: float, dt: float, tol: float) -> float:
    """Fraction of paths with Y_t > Ybar_t (1 + tol) for some t under Euler-Maruyama steps of (3.42)-(3.43)."""
    n_paths, n_steps = dW.shape
    y = np.ones(n_paths)
    ybar = np.ones(n_paths)
    bad = np.zeros(n_paths, dtype=bool)
    for k in range(n_steps):
        y = y * (1.0 + (rho - cfg.R - coef["lam"][:, k]) * dt - coef["g"][:, k] * dW[:, k])
        ybar = ybar * (1.0 + (rho - cfg.R) * dt - coef["g"][:, k] * dW[:, k])
        bad |= y > ybar * (1.0 + tol)
    return float(bad.mean())


def evaluate_dual_law(law: dict, horizon: float, dt: float, window_years: float, n_paths: int, chunk: int,
                      rhos: tuple[float, ...], seed_seqs: list, oracle: bool, keep_samples: bool = False) -> dict:
    """Monte Carlo aggregates of Lemma 3.6 for one law, y* = 1 (exact lognormal pair, shared Brownian increments).

    Keys per rho: 'viol_freq' (paths with Y_t > Ybar_t (1 + tol) for some grid t), 'max_rel_excess' (max (Y-Ybar)/Ybar),
    'mean_sup_gap' = E sup_t (Ybar - Y), 'mean_rel_gap_T' = E (Ybar_T - Y_T)/Ybar_T, 'mean_gap_T' = E (Ybar_T - Y_T);
    common keys: 'lam_min', 'lam_max', 'lam_neg_frac', 'mean_Lam_T', 'mean_lam'. With keep_samples, 'YT_{rho}' and
    'Yinf_{rho}' (terminal value and running infimum) are returned.
    """
    n_steps = int(round(horizon / dt))
    t = np.arange(n_steps + 1) * dt
    acc = {rho: {"viol": 0.0, "mx": -np.inf, "sup": 0.0, "relT": 0.0, "gapT": 0.0} for rho in rhos}
    com = {"lam_min": np.inf, "lam_max": -np.inf, "neg": 0.0, "LamT": 0.0, "lam_sum": 0.0, "cnt": 0}
    samples = {f"{k}_{rho}": [] for rho in rhos for k in ("YT", "Yinf")}
    done = 0
    for seed_seq in seed_seqs:
        m = min(chunk, n_paths - done)
        if m <= 0:
            break
        done += m
        sim = simulate_paths(law, horizon, dt, m, seed_seq)
        coef = dual_coefficients(sim, dt, window_years, oracle)
        fac = log_factors(coef, sim["dW"], dt)
        lam = coef["lam"]
        com["lam_min"], com["lam_max"] = min(com["lam_min"], float(lam.min())), max(com["lam_max"], float(lam.max()))
        com["neg"] += float((lam < 0).sum())
        com["LamT"] += float(fac["Lam"][:, -1].sum())
        com["lam_sum"] += float(lam.sum())
        com["cnt"] += lam.size
        for rho in rhos:
            y, ybar, _ = pair_paths(fac, rho, t)
            a = acc[rho]
            rel = y / ybar - 1.0
            a["viol"] += float((rel.max(axis=1) > cfg.EXP3_TOL).sum())
            a["mx"] = max(a["mx"], float(rel.max()))
            a["sup"] += float((ybar - y).max(axis=1).sum())
            a["relT"] += float((1.0 - y[:, -1] / ybar[:, -1]).sum())
            a["gapT"] += float((ybar[:, -1] - y[:, -1]).sum())
            if keep_samples:
                samples[f"YT_{rho}"].append(y[:, -1].copy())
                samples[f"Yinf_{rho}"].append(np.minimum(y.min(axis=1), 1.0))
    out: dict = {"n_paths": done, "n_steps": n_steps, "lam_min": com["lam_min"], "lam_max": com["lam_max"],
                 "lam_neg_frac": com["neg"] / com["cnt"], "mean_Lam_T": com["LamT"] / done, "mean_lam": com["lam_sum"] / com["cnt"]}
    for rho, a in acc.items():
        out[rho] = {"viol_freq": a["viol"] / done, "max_rel_excess": a["mx"], "mean_sup_gap": a["sup"] / done,
                    "mean_rel_gap_T": a["relT"] / done, "mean_gap_T": a["gapT"] / done}
    if keep_samples:
        out.update({k: np.concatenate(v) for k, v in samples.items()})
    return out


def auxiliary_dual_samples(horizon: float, dt: float, n_paths: int, chunk: int, rhos: tuple[float, ...], seed_seqs: list) -> dict:
    """Independent samples (terminal value, running infimum on the grid) of the auxiliary dual Y* of eq. (4.4):
    dY* = (rho - r) Y* dt - kappa* Y* dW, Y*_0 = 1, exact lognormal steps, kappa* = (mu* - r) / sigma* in the box case."""
    n_steps = int(round(horizon / dt))
    t = np.arange(1, n_steps + 1) * dt
    out = {f"{k}_{rho}": [] for rho in rhos for k in ("YT", "Yinf")}
    done = 0
    for seed_seq in seed_seqs:
        m = min(chunk, n_paths - done)
        if m <= 0:
            break
        done += m
        w = np.cumsum(np.random.default_rng(seed_seq).standard_normal((m, n_steps)) * np.sqrt(dt), axis=1)
        for rho in rhos:
            y = np.exp((rho - cfg.R - 0.5 * cfg.KAPPA_STAR ** 2) * t - cfg.KAPPA_STAR * w)
            out[f"YT_{rho}"].append(y[:, -1].copy())
            out[f"Yinf_{rho}"].append(np.minimum(y.min(axis=1), 1.0))
    return {k: np.concatenate(v) for k, v in out.items()}
