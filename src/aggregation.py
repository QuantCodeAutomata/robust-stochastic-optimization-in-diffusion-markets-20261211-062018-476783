"""Pathwise aggregation of volatility and stochastic integrals (Lemmas 3.2-3.4), d = 1.

All functionals use only the price path (through increments of log S); no law-specific
information enters, so one implementation serves every law in P_Theta.
Arrays have shape (n_paths, n_steps); index i refers to the step (t_i, t_{i+1}].
"""

import numpy as np
from numba import njit

from data.generate_synthetic import simulate_paths
from src import config as cfg


def beta_d1(a: np.ndarray | float, kappa: float = cfg.KAPPA_STAR) -> np.ndarray | float:
    """beta(a) = kappa / sqrt(a) for the d = 1 box case (Lemma 3.1, eq. (3.20))."""
    return kappa / np.sqrt(a)


def volatility_aggregator(dlogs: np.ndarray, dt: float, window_steps: int,
                          a_min: float = cfg.SIGMA_MIN ** 2, a_max: float = cfg.SIGMA_MAX ** 2) -> np.ndarray:
    """a_hat_t = n (A_t - A_{(t-1/n)^+}) clipped to C (proof of Lemma 3.2).

    A is the accumulated quadratic variation of log S; the estimate stored at index i uses
    increments 0..i-1 only (predictable), with window length window_steps * dt = 1/n.
    """
    if window_steps < 1:
        raise ValueError("window_steps must be >= 1")
    n_paths, n_steps = dlogs.shape
    qv = np.zeros((n_paths, n_steps + 1))
    np.cumsum(dlogs ** 2, axis=1, out=qv[:, 1:])
    idx = np.arange(n_steps)
    lag = np.maximum(idx - window_steps, 0)
    a_hat = (qv[:, idx] - qv[:, lag]) / (window_steps * dt)
    return np.clip(a_hat, a_min, a_max)


@njit(cache=True)
def step_process(q: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Stopping-time partition tau_{k+1} = inf{t > tau_k : |Q_t - Q_{tau_k}| > threshold} and step process q^n (Lemma 3.4).

    Returns q^n (same shape as q; value Q_{tau_k} on the steps of cell k) and the number of partition points per path.
    """
    n_paths, n_steps = q.shape
    out = np.empty_like(q)
    counts = np.zeros(n_paths, dtype=np.int64)
    for p in range(n_paths):
        ref = q[p, 0]
        cnt = 1
        for i in range(n_steps):
            if abs(q[p, i] - ref) > threshold:
                ref = q[p, i]
                cnt += 1
            out[p, i] = ref
        counts[p] = cnt
    return out, counts


def ito_reference(s: np.ndarray, q: np.ndarray, dt: float, r: float) -> np.ndarray:
    """I^P_t = int q/S dS - r int q ds by left-point Ito sums; returns cumulative sums with I_0 = 0, shape (n, k+1)."""
    inc = q * (s[:, 1:] / s[:, :-1] - 1.0 - r * dt)
    out = np.zeros((s.shape[0], s.shape[1]))
    np.cumsum(inc, axis=1, out=out[:, 1:])
    return out


def pathwise_approximant(dlogs: np.ndarray, a_hat: np.ndarray, q_step: np.ndarray, dt: float, r: float) -> np.ndarray:
    """I^n_t = sum_k Q_{tau_k} [log(S_{t^tau_{k+1}}/S_{t^tau_k}) + 1/2 int a_hat ds] - r int q^n ds (Lemma 3.4)."""
    inc = q_step * (dlogs + 0.5 * a_hat * dt - r * dt)
    out = np.zeros((dlogs.shape[0], dlogs.shape[1] + 1))
    np.cumsum(inc, axis=1, out=out[:, 1:])
    return out


def sup_sq_error(i_n: np.ndarray, i_p: np.ndarray, n_steps: int) -> np.ndarray:
    """Per-path sup_{t <= T} |I^n_t - I^P_t|^2 over the first n_steps steps."""
    return np.max((i_n[:, : n_steps + 1] - i_p[:, : n_steps + 1]) ** 2, axis=1)


def log_slope(ns: np.ndarray, errors: np.ndarray) -> tuple[float, float]:
    """Least-squares slope of log(error) on n and its standard error (theory: -log 4)."""
    x, y = np.asarray(ns, float), np.log(np.asarray(errors, float))
    xm = x - x.mean()
    slope = float((xm * (y - y.mean())).sum() / (xm ** 2).sum())
    resid = y - y.mean() - slope * xm
    se = float(np.sqrt((resid ** 2).sum() / max(len(x) - 2, 1) / (xm ** 2).sum())) if len(x) > 2 else float("nan")
    return slope, se


def evaluate_law(law: dict, horizon: float, dt: float, window_years: float, n_paths: int, chunk: int,
                 ns: tuple[int, ...], eval_horizons: tuple[float, ...], seed_seqs: list) -> dict:
    """Monte Carlo evaluation of Lemmas 3.2-3.4 and eq. (3.32) for one law (single law-agnostic pipeline).

    Returns aggregate statistics only: 'err[n][T]' = E sup_{t<=T}|I^n - I^P|^2, 'pt[T][frac]' = E (I^{n_max}_t - I^P_t)^2
    at t = frac*T, partition cardinalities, a_hat recovery error per T, lambda / q diagnostics and eq. (3.32) residuals.
    """
    kappa, r = cfg.KAPPA_STAR, cfg.R
    window_steps = max(1, int(round(window_years / dt)))
    sums: dict = {}

    def acc(key: str, value: float) -> None:
        sums[key] = sums.get(key, 0.0) + value

    done = 0
    for seed_seq in seed_seqs:
        m = min(chunk, n_paths - done)
        if m <= 0:
            break
        done += m
        sim = simulate_paths(law, horizon, dt, m, seed_seq)
        dlogs, mu, sg, s, dw = sim["dlogS"], sim["mu"], sim["sigma"], sim["S"], sim["dW"]
        a_hat = volatility_aggregator(dlogs, dt, window_steps)
        q = beta_d1(a_hat, kappa)
        i_p = ito_reference(s, q, dt, r)
        for horizon_t in eval_horizons:
            k = int(round(horizon_t / dt))
            acc(f"ahat_err[{horizon_t}]", float((np.abs(a_hat[:, :k] - sg[:, :k] ** 2).sum(axis=1) * dt).sum()))
        lam = q * (mu - r) - kappa ** 2
        acc("lambda_sum", float(lam.sum()))
        acc("count", lam.size)
        acc("lambda_neg", float((lam < 0).sum()))
        sums["lambda_max"] = max(sums.get("lambda_max", 0.0), float(lam.max()))
        acc("q2a_err_sum", float(np.abs(q ** 2 * sg ** 2 - kappa ** 2).sum()))
        lam_or = kappa * (mu - r) / sg - kappa ** 2
        acc("lambda_oracle_sum", float(lam_or.sum()))
        acc("lambda_oracle_neg", float((lam_or < -1e-15).sum()))
        # eq. (3.32): residual of the increments of I^P (Ito sums) and of the log-form with a_hat
        res = np.diff(i_p, axis=1) - (kappa ** 2 + lam) * dt - q * sg * dw
        res_log = q * (dlogs + 0.5 * a_hat * dt - r * dt) - (kappa ** 2 + lam) * dt - q * sg * dw
        acc("res_step_sq", float((res ** 2).sum()))
        acc("res_log_step_sq", float((res_log ** 2).sum()))
        acc("res_cum_sup_sq", float((np.abs(np.cumsum(res, axis=1)).max(axis=1) ** 2).sum()))
        for n in ns:
            q_n, counts = step_process(q, 2.0 ** (-n))
            i_n = pathwise_approximant(dlogs, a_hat, q_n, dt, r)
            acc(f"card_mean[{n}]", float(counts.sum()))
            sums[f"card_max[{n}]"] = max(sums.get(f"card_max[{n}]", 0), int(counts.max()))
            for horizon_t in eval_horizons:
                k = int(round(horizon_t / dt))
                acc(f"err[{n}][{horizon_t}]", float(sup_sq_error(i_n, i_p, k).sum()))
            if n == max(ns):
                for horizon_t in eval_horizons:
                    for frac in (0.25, 0.5, 1.0):
                        k = int(round(frac * horizon_t / dt))
                        acc(f"pt[{horizon_t}][{frac}]", float(((i_n[:, k] - i_p[:, k]) ** 2).sum()))
    out: dict = {"n_paths": done, "n_steps": int(round(horizon / dt)), "window_steps": window_steps}
    for key, val in sums.items():
        if key.startswith(("ahat_err", "err[", "pt[", "card_mean")):
            out[key] = val / done
        elif key.startswith("card_max"):
            out[key] = val
    cnt = sums["count"]
    out["lambda_mean"] = sums["lambda_sum"] / cnt
    out["lambda_max"] = sums["lambda_max"]
    out["lambda_neg_fraction"] = sums["lambda_neg"] / cnt
    out["lambda_oracle_mean"] = sums["lambda_oracle_sum"] / cnt
    out["lambda_oracle_neg_fraction"] = sums["lambda_oracle_neg"] / cnt
    out["q2a_minus_kappa2_mean_abs"] = sums["q2a_err_sum"] / cnt
    out["res_step_rms"] = float(np.sqrt(sums["res_step_sq"] / cnt))
    out["res_log_step_rms"] = float(np.sqrt(sums["res_log_step_sq"] / cnt))
    out["res_cum_sup_rms"] = float(np.sqrt(sums["res_cum_sup_sq"] / done))
    return out
