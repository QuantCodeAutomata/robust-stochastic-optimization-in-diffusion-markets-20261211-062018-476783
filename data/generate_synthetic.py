"""Synthetic price paths for the nondominated-uncertainty experiments (d = 1).

Every law P in P_Theta is described by coefficient paths (mu_t, sigma_t) with values in Theta;
the price follows dS = S (mu dt + sigma dW), simulated by exact log-Euler steps with the
coefficients frozen at the left end of each step (exact for piecewise-constant coefficients).
"""

import numpy as np

from src import config as cfg


def constant_law(mu: float, sigma: float) -> dict:
    """Constant-coefficient law P_{(mu, sigma)}."""
    if not (cfg.MU_MIN <= mu <= cfg.MU_MAX and cfg.SIGMA_MIN <= sigma <= cfg.SIGMA_MAX):
        raise ValueError("(mu, sigma) must lie in Theta")
    return {"kind": "constant", "name": f"const(mu={mu:.3f},sigma={sigma:.2f})", "mu": mu, "sigma": sigma}


def markov_law(rate: float) -> dict:
    """Two-state Markov-modulated law switching between (mu_min, sigma_min) and (mu_max, sigma_max)."""
    return {"kind": "markov", "name": "markov-switching", "rate": rate}


def sinusoid_law(mu: float) -> dict:
    """Deterministic sinusoidal-volatility law with constant drift mu."""
    return {"kind": "sinusoid", "name": "sinusoidal-vol", "mu": mu}


def worst_case_law() -> dict:
    """Worst-case law P* = P_{(mu_min, sigma_max)}."""
    return constant_law(cfg.MU_MIN, cfg.SIGMA_MAX)


def coefficient_paths(law: dict, n_paths: int, n_steps: int, dt: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients (mu, sigma), each of shape (n_paths, n_steps), valid on step i = (t_i, t_{i+1}]."""
    kind = law["kind"]
    if kind == "constant":
        return np.full((n_paths, n_steps), law["mu"]), np.full((n_paths, n_steps), law["sigma"])
    if kind == "markov":
        flips = rng.random((n_paths, n_steps)) < -np.expm1(-law["rate"] * dt)
        init = rng.integers(0, 2, size=(n_paths, 1))
        state = (init + np.cumsum(flips, axis=1) - flips) % 2  # state on step i uses flips before step i
        mu = np.where(state == 0, cfg.MU_MIN, cfg.MU_MAX)
        sg = np.where(state == 0, cfg.SIGMA_MIN, cfg.SIGMA_MAX)
        return mu, sg
    if kind == "sinusoid":
        t = np.arange(n_steps) * dt
        sg = cfg.SIGMA_MIN + (cfg.SIGMA_MAX - cfg.SIGMA_MIN) * (1.0 + np.sin(2.0 * np.pi * t)) / 2.0
        return np.full((n_paths, n_steps), law["mu"]), np.broadcast_to(sg, (n_paths, n_steps)).copy()
    raise ValueError(f"unknown law kind {kind}")


def simulate_paths(law: dict, horizon: float, dt: float, n_paths: int, seed_seq: np.random.SeedSequence) -> dict:
    """Simulate n_paths of S on [0, horizon] with S_0 = 1.

    Returns dict with 'mu', 'sigma', 'dW' (n_paths, n_steps), 'dlogS' (n_paths, n_steps) and 'S' (n_paths, n_steps + 1).
    """
    n_steps = int(round(horizon / dt))
    if abs(n_steps * dt - horizon) > 1e-9:
        raise ValueError("horizon must be a multiple of dt")
    rng = np.random.default_rng(seed_seq)
    mu, sigma = coefficient_paths(law, n_paths, n_steps, dt, rng)
    dw = rng.standard_normal((n_paths, n_steps)) * np.sqrt(dt)
    dlogs = (mu - 0.5 * sigma ** 2) * dt + sigma * dw
    s = np.empty((n_paths, n_steps + 1))
    s[:, 0] = 1.0
    np.exp(np.cumsum(dlogs, axis=1), out=s[:, 1:])
    return {"mu": mu, "sigma": sigma, "dW": dw, "dlogS": dlogs, "S": s}


def chunk_seeds(seed: int, law_index: int, n_chunks: int) -> list[np.random.SeedSequence]:
    """Independent seed sequences, one per chunk of paths of a given law."""
    return np.random.SeedSequence([seed, law_index]).spawn(n_chunks)
