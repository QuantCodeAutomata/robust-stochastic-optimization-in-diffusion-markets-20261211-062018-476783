"""Experiment 1: numerical construction and verification of (mu*, sigma*) and the beta-map (Lemma 3.1).

Run: python -m exp.exp1
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as cfg
from src import robust_geometry as rg

RESULTS = Path(__file__).resolve().parent.parent / "results"


def _boot_ci(x: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """Bootstrap percentile interval of the mean."""
    idx = rng.integers(0, len(x), size=(cfg.EXP1_BOOTSTRAP, len(x)))
    means = x[idx].mean(axis=1)
    lo = (1 - cfg.EXP1_CI_LEVEL) / 2
    return float(np.quantile(means, lo)), float(np.quantile(means, 1 - lo))


def verify_grid(d: int, a: np.ndarray, lo: float, hi: float, kappa: float, a_star: np.ndarray,
                b_star: np.ndarray, sigma_star: np.ndarray, rng: np.random.Generator) -> tuple[dict, pd.DataFrame]:
    """Deterministic verifications of Lemma 3.1 on a grid of a in C."""
    p = rg.p_of_a(a, lo, hi)
    pn = np.linalg.norm(p, axis=1)
    beta = rg.beta_of_a(a, lo, hi, kappa)
    u = p / pn[:, None]
    # D(a)-membership, eq. (3.5): |u| <= 1 and u^T v >= kappa on K(a)
    ainv = rg.inv_sqrt_psd(a)
    bs = rng.uniform(lo, hi, size=(cfg.EXP1_N_SLICE_SAMPLES, d))
    v = np.einsum("nij,mj->nmi", ainv, bs)
    sampled_min = np.einsum("ni,nmi->nm", u, v).min(axis=1)
    vertex_min = rg.min_u_dot_v(a, u, lo, hi)
    qaq = np.einsum("ni,nij,nj->n", beta, a, beta)
    minb = rg.min_over_B(beta, lo, hi)
    star = int(np.argmin(np.abs(a - a_star).reshape(len(a), -1).sum(axis=1)))
    beta_star_expected = np.linalg.solve(a_star, b_star)
    p_star_expected = np.linalg.solve(sigma_star, b_star)
    equal_at = np.where(pn - kappa < 1e-10)[0]
    out = {
        f"d{d}_grid_points": len(a),
        f"d{d}_min_p_norm_minus_kappa": float((pn - kappa).min()),
        f"d{d}_n_grid_points_with_equality": int(len(equal_at)),
        f"d{d}_p_at_astar_error": float(np.linalg.norm(p[star] - p_star_expected)),
        f"d{d}_u_norm_max_minus_1": float(np.abs(np.linalg.norm(u, axis=1) - 1).max()),
        f"d{d}_min_uTv_sampled_minus_kappa": float((sampled_min - kappa).min()),
        f"d{d}_min_uTv_vertices_minus_kappa": float((vertex_min - kappa).min()),
        f"d{d}_max_abs_betaTaBeta_minus_kappa2": float(np.abs(qaq - kappa ** 2).max()),
        f"d{d}_min_minB_betaTb_minus_kappa2": float((minb - kappa ** 2).min()),
        f"d{d}_beta_at_astar_error": float(np.linalg.norm(beta[star] - beta_star_expected)),
        f"d{d}_beta_max_norm": float(np.linalg.norm(beta, axis=1).max()),
        f"d{d}_beta_min_norm": float(np.linalg.norm(beta, axis=1).min()),
    }
    table = pd.DataFrame({"a_11": a[:, 0, 0], "p_norm": pn, "beta_1": beta[:, 0], "beta_a_beta": qaq, "min_beta_b": minb})
    return out, table


def statistical_check(d: int, lo: float, hi: float, kappa: float, rng: np.random.Generator) -> tuple[dict, np.ndarray]:
    """Large Sobol sample of (mu, sigma) in Theta; q = beta(sigma sigma^T) identities of Lemmas 3.1-3.2."""
    mu, sg = rg.sample_theta(d, 2 ** cfg.EXP1_N_SOBOL_LOG2, cfg.MU_MIN, cfg.MU_MAX, cfg.SIGMA_MIN, cfg.SIGMA_MAX, cfg.SEED)
    a = np.einsum("nij,nkj->nik", sg, sg)
    q = rg.beta_of_a(a, lo, hi, kappa)
    qaq = np.einsum("ni,nij,nj->n", q, a, q)
    margin = np.einsum("ni,ni->n", q, mu - cfg.R) - kappa ** 2
    lo_ci, hi_ci = _boot_ci(margin[: 20000], rng)
    dist_worst = np.abs(mu - cfg.MU_MIN).sum(axis=1) + np.linalg.norm((a - cfg.SIGMA_MAX ** 2 * np.eye(d)).reshape(len(a), -1), axis=1)
    near = margin < 1e-10
    return {
        f"d{d}_n_draws": len(mu),
        f"d{d}_max_abs_qaq_minus_kappa2": float(np.abs(qaq - kappa ** 2).max()),
        f"d{d}_min_margin": float(margin.min()),
        f"d{d}_fraction_margin_nonnegative": float((margin >= -1e-12).mean()),
        f"d{d}_mean_margin": float(margin.mean()),
        f"d{d}_mean_margin_ci_low": lo_ci,
        f"d{d}_mean_margin_ci_high": hi_ci,
        f"d{d}_n_draws_margin_below_1e-10": int(near.sum()),
        f"d{d}_min_dist_to_worst_case_among_near_zero_margin": float(dist_worst[near].min()) if near.any() else float("nan"),
    }, margin


def run() -> dict:
    """Execute all verifications, write tables, plots and the metrics file to results/."""
    rng = np.random.default_rng(cfg.SEED)
    metrics: dict = {}
    # ---------------- d = 1
    metrics.update({"assumption_2_1_d1": rg.check_assumption_2_1(1, cfg.MU_MIN, cfg.MU_MAX, cfg.SIGMA_MIN, cfg.SIGMA_MAX, cfg.R)})
    wc1 = rg.worst_case_d1(cfg.R, cfg.MU_MIN, cfg.MU_MAX, cfg.SIGMA_MIN, cfg.SIGMA_MAX)
    metrics.update({f"d1_worst_case_{k}": v for k, v in wc1.items()})
    lo1, hi1 = rg.drift_box(1, cfg.MU_MIN, cfg.MU_MAX, cfg.R)
    kappa1 = wc1["kappa_star"]
    a1 = rg.grid_C_d1(cfg.SIGMA_MIN, cfg.SIGMA_MAX, cfg.EXP1_GRID_D1)
    out1, table1 = verify_grid(1, a1, lo1[0], hi1[0], kappa1, np.array([[wc1["sigma_star"] ** 2]]),
                               np.array([wc1["mu_star"] - cfg.R]), np.array([[wc1["sigma_star"]]]), rng)
    closed_beta = kappa1 / np.sqrt(a1[:, 0, 0])
    out1["d1_max_abs_beta_minus_closed_form"] = float(np.abs(table1["beta_1"] - closed_beta).max())
    out1["d1_beta_lipschitz_grid"] = rg.lipschitz_estimate(a1, rg.beta_of_a(a1, lo1[0], hi1[0], kappa1), [(i, i + 1) for i in range(len(a1) - 1)])
    metrics.update(out1)
    st1, margin1 = statistical_check(1, lo1[0], hi1[0], kappa1, rng)
    metrics.update(st1)
    # ---------------- d = 2
    metrics.update({"assumption_2_1_d2": rg.check_assumption_2_1(2, cfg.MU_MIN, cfg.MU_MAX, cfg.SIGMA_MIN, cfg.SIGMA_MAX, cfg.R)})
    wc2 = rg.worst_case_d2(cfg.R, cfg.MU_MIN, cfg.MU_MAX, cfg.SIGMA_MIN, cfg.SIGMA_MAX, cfg.EXP1_N_STARTS_D2, cfg.SEED)
    metrics.update({f"d2_worst_case_{k}": v for k, v in wc2.items()})
    kappa2 = wc2["kappa_star"]
    lo2, hi2 = rg.drift_box(2, cfg.MU_MIN, cfg.MU_MAX, cfg.R)
    sigma_star = cfg.SIGMA_MAX * np.eye(2)  # one of the minimisers (see d2_worst_case_n_minimisers_found)
    b_star = np.full(2, cfg.MU_MIN - cfg.R)
    a2, params = rg.grid_C_d2(cfg.SIGMA_MIN, cfg.SIGMA_MAX, cfg.EXP1_GRID_D2_EIG, cfg.EXP1_GRID_D2_ANGLE)
    out2, table2 = verify_grid(2, a2, lo2[0], hi2[0], kappa2, sigma_star @ sigma_star, b_star, sigma_star, rng)
    beta2 = rg.beta_of_a(a2, lo2[0], hi2[0], kappa2)
    out2["d2_beta_lipschitz_grid"] = rg.lipschitz_estimate(a2, beta2, rg.neighbour_pairs_d2(cfg.EXP1_GRID_D2_EIG, cfg.EXP1_GRID_D2_ANGLE))
    # cvxpy QP versus exact box-QP solution of p(a)
    sub = np.arange(0, len(a2), 3)
    b_cvx = rg.min_norm_b_cvxpy(rg.inv_sqrt_psd(a2[sub]), lo2[0], hi2[0])
    b_exact = rg.min_norm_b_exact(a2[sub], lo2[0], hi2[0])
    out2["d2_max_abs_cvxpy_minus_exact_b"] = float(np.abs(b_cvx - b_exact).max())
    metrics.update(out2)
    st2, margin2 = statistical_check(2, lo2[0], hi2[0], kappa2, rng)
    metrics.update(st2)
    # margins at the non-unique d = 2 minimisers sigma = 0.35 bhat bhat^T + s bperp bperp^T, mu = mu*
    bhat, bperp = np.ones(2) / np.sqrt(2), np.array([1.0, -1.0]) / np.sqrt(2)
    for s_perp in (cfg.SIGMA_MIN, 0.25, cfg.SIGMA_MAX):
        sg = cfg.SIGMA_MAX * np.outer(bhat, bhat) + s_perp * np.outer(bperp, bperp)
        a_m = (sg @ sg)[None]
        q = rg.beta_of_a(a_m, lo2[0], hi2[0], kappa2)[0]
        metrics[f"d2_margin_at_minimiser_sigma_perp_{s_perp:.2f}"] = float(q @ b_star - kappa2 ** 2)
    metrics["d1_margin_at_worst_case"] = float(kappa1 / cfg.SIGMA_MAX * (cfg.MU_MIN - cfg.R) - kappa1 ** 2)
    # ---------------- outputs
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "exp1_metrics.json").write_text(json.dumps(metrics, indent=2))
    table1.iloc[:: max(1, len(table1) // 21)].to_csv(RESULTS / "exp1_d1_slices.csv", index=False)
    t2 = pd.DataFrame({"lambda_1": params[:, 0], "lambda_2": params[:, 1], "phi": params[:, 2], "beta_1": beta2[:, 0], "beta_2": beta2[:, 1],
                       "p_norm": table2["p_norm"], "beta_a_beta": table2["beta_a_beta"], "min_beta_b": table2["min_beta_b"]})
    t2.to_csv(RESULTS / "exp1_d2_slices.csv", index=False)
    _plots(a1, table1, kappa1, params, beta2, margin1, margin2)
    return metrics


def _plots(a1, table1, kappa1, params, beta2, margin1, margin2) -> None:
    """Static figures: beta(a) for d = 1 and d = 2, and the histograms of the statistical margins."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(a1[:, 0, 0], table1["beta_1"], label="beta(a) numerical")
    ax[0].plot(a1[:, 0, 0], kappa1 / np.sqrt(a1[:, 0, 0]), "--", label=r"$\kappa^*/\sqrt{a}$")
    ax[0].set(xlabel="a = sigma^2", ylabel="beta(a)", title="d = 1: beta-map")
    ax[0].legend()
    eq = np.isclose(params[:, 0], params[:, 1])
    sc = ax[1].scatter(params[~eq, 0], params[~eq, 1], c=np.linalg.norm(beta2[~eq], axis=1), s=10)
    plt.colorbar(sc, ax=ax[1], label="|beta(a)|")
    ax[1].set(xlabel="eigenvalue 1 of a", ylabel="eigenvalue 2 of a", title="d = 2: |beta(a)| over eigenvalues")
    ax[2].hist(margin1, bins=60, alpha=0.6, label="d=1")
    ax[2].hist(margin2, bins=60, alpha=0.6, label="d=2")
    ax[2].set(xlabel=r"$q^T(\mu-r1)-(\kappa^*)^2$", ylabel="count", title="Statistical margins (>= 0)")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "exp1_beta_and_margins.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    out = run()
    print(json.dumps(out, indent=2))
