"""Experiment 3: pathwise comparison of the robust dual process with its unpenalised counterpart, Y <= Ybar^P (Lemma 3.6).

Run: python -m exp.exp3
"""

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from data import generate_synthetic as gen
from src import config as cfg
from src import dual

RESULTS = Path(__file__).resolve().parent.parent / "results"
RHOS = cfg.EXP3_RHOS


def theta(law: dict) -> float:
    """Market price of risk (mu - r) / sigma of a constant law."""
    return (law["mu"] - cfg.R) / law["sigma"]


def constant_grid() -> list[dict]:
    return [gen.constant_law(m, s) for m in cfg.EXP3_CONST_MU for s in cfg.EXP3_CONST_SIGMA]


def long_laws() -> list[dict]:
    return [gen.constant_law(m, s) for m, s in cfg.EXP3_LONG_LAWS] + [gen.markov_law(cfg.EXP3_SWITCH_RATE)]


def main_grid(n_paths: int, rows: list[dict], start: float) -> None:
    """Dominance test and gap statistics at T = EXP3_MAIN_HORIZON for every law, rho, y* (a_hat coefficients)."""
    laws = constant_grid() + [gen.markov_law(cfg.EXP3_SWITCH_RATE)]
    horizon, dt = cfg.EXP3_MAIN_HORIZON, cfg.EXP3_DT
    n_chunks = -(-n_paths // cfg.EXP3_CHUNK)
    for li, law in enumerate(laws):
        out = dual.evaluate_dual_law(law, horizon, dt, cfg.EXP3_VOL_WINDOW, n_paths, cfg.EXP3_CHUNK, RHOS,
                                     gen.chunk_seeds(cfg.SEED, li, n_chunks), oracle=False)
        for rho in RHOS:
            for y0 in cfg.EXP3_Y0:
                o = out[rho]
                rows.append({"law": law["name"], "theta": theta(law) if law["kind"] == "constant" else np.nan, "T": horizon, "rho": rho,
                             "y0": y0, "n_paths": out["n_paths"], "viol_freq": o["viol_freq"], "max_rel_excess": o["max_rel_excess"],
                             "mean_sup_gap": y0 * o["mean_sup_gap"], "mean_gap_T": y0 * o["mean_gap_T"],
                             "mean_rel_gap_T": o["mean_rel_gap_T"], "mean_Lam_T": out["mean_Lam_T"], "lam_min": out["lam_min"],
                             "lam_max": out["lam_max"], "lam_neg_frac": out["lam_neg_frac"]})
        print(f"main {law['name']} ({time.time() - start:.0f}s)", flush=True)


def long_horizons(n_paths: int, rows: list[dict], start: float) -> dict:
    """Dominance test at T = 5 and 10 for a subset of laws; keeps samples of Y under P* for the KS tests."""
    samples: dict = {}
    for li, law in enumerate(long_laws()):
        for horizon in cfg.EXP3_HORIZONS[1:]:
            n_chunks = -(-n_paths // cfg.EXP3_LONG_CHUNK)
            keep = law["name"] == gen.worst_case_law()["name"]
            out = dual.evaluate_dual_law(law, horizon, cfg.EXP3_DT, cfg.EXP3_VOL_WINDOW, n_paths, cfg.EXP3_LONG_CHUNK, RHOS,
                                         gen.chunk_seeds(cfg.SEED + 7, 10 * li + int(horizon), n_chunks), oracle=False, keep_samples=keep)
            if keep:
                samples[horizon] = {k: v for k, v in out.items() if isinstance(k, str) and k.startswith(("YT_", "Yinf_"))}
            for rho in RHOS:
                for y0 in cfg.EXP3_Y0:
                    o = out[rho]
                    rows.append({"law": law["name"], "theta": theta(law) if law["kind"] == "constant" else np.nan, "T": horizon, "rho": rho,
                                 "y0": y0, "n_paths": out["n_paths"], "viol_freq": o["viol_freq"], "max_rel_excess": o["max_rel_excess"],
                                 "mean_sup_gap": y0 * o["mean_sup_gap"], "mean_gap_T": y0 * o["mean_gap_T"],
                                 "mean_rel_gap_T": o["mean_rel_gap_T"], "mean_Lam_T": out["mean_Lam_T"], "lam_min": out["lam_min"],
                                 "lam_max": out["lam_max"], "lam_neg_frac": out["lam_neg_frac"]})
            print(f"long {law['name']} T={horizon} ({time.time() - start:.0f}s)", flush=True)
    return samples


def gap_vs_risk(n_paths_oracle: int, main_rows: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Closed-form lambda, gap versus market price of risk for the constant laws (Step 5), oracle and a_hat coefficients."""
    horizon, dt = cfg.EXP3_MAIN_HORIZON, cfg.EXP3_DT
    kappa = cfg.KAPPA_STAR
    n_chunks = -(-n_paths_oracle // cfg.EXP3_CHUNK)
    recs = []
    for li, law in enumerate(constant_grid()):
        out = dual.evaluate_dual_law(law, horizon, dt, cfg.EXP3_VOL_WINDOW, n_paths_oracle, cfg.EXP3_CHUNK, (0.0,),
                                     gen.chunk_seeds(cfg.SEED + 3, li, n_chunks), oracle=True)
        th = theta(law)
        lam_closed = kappa * (th - kappa)
        base = main_rows[(main_rows["law"] == law["name"]) & (main_rows["rho"] == 0.0) & (main_rows["y0"] == 1.0) & (main_rows["T"] == horizon)].iloc[0]
        recs.append({"law": law["name"], "theta": th, "lambda_closed_form": lam_closed, "lambda_oracle_mean": out["mean_lam"],
                     "lambda_oracle_min": out["lam_min"], "lambda_oracle_abs_err": abs(out["mean_lam"] - lam_closed),
                     "mean_penalty_oracle": out["mean_Lam_T"], "rel_gap_oracle": out[0.0]["mean_rel_gap_T"],
                     "rel_gap_oracle_closed_form": 1.0 - np.exp(-lam_closed * horizon), "mean_penalty_ahat": base["mean_Lam_T"],
                     "rel_gap_ahat": base["mean_rel_gap_T"]})
    tab = pd.DataFrame(recs)
    summ = {"spearman_theta_vs_rel_gap_oracle": float(stats.spearmanr(tab["theta"], tab["rel_gap_oracle"])[0]),
            "spearman_theta_vs_rel_gap_ahat": float(stats.spearmanr(tab["theta"], tab["rel_gap_ahat"])[0]),
            "spearman_theta_vs_penalty_ahat": float(stats.spearmanr(tab["theta"], tab["mean_penalty_ahat"])[0]),
            "max_abs_err_lambda_closed_form": float(tab["lambda_oracle_abs_err"].max()),
            "min_lambda_oracle": float(tab["lambda_oracle_min"].min()),
            "max_abs_err_gap_closed_form": float((tab["rel_gap_oracle"] - tab["rel_gap_oracle_closed_form"]).abs().max()),
            "rel_gap_oracle_at_Pstar": float(tab.loc[tab["law"] == gen.worst_case_law()["name"], "rel_gap_oracle"].iloc[0]),
            "rel_gap_ahat_at_Pstar": float(tab.loc[tab["law"] == gen.worst_case_law()["name"], "rel_gap_ahat"].iloc[0])}
    return tab, summ


def refinement(n_paths: int) -> pd.DataFrame:
    """dt-refinement: dominance (exact and Euler pairs), transform identity (3.44) and lambda at P* (a_hat coefficients)."""
    recs = []
    laws = [gen.worst_case_law(), gen.markov_law(cfg.EXP3_SWITCH_RATE), gen.constant_law(0.12, 0.15)]
    horizon, rho = 1.0, 0.05
    for li, law in enumerate(laws):
        for dt in cfg.EXP3_DT_REFINE:
            sim = gen.simulate_paths(law, horizon, dt, n_paths, gen.chunk_seeds(cfg.SEED + 5, li, 1)[0])
            res_all = {}
            for oracle in (False, True):
                coef = dual.dual_coefficients(sim, dt, cfg.EXP3_VOL_WINDOW, oracle)
                fac = dual.log_factors(coef, sim["dW"], dt)
                t = np.arange(int(round(horizon / dt)) + 1) * dt
                y, ybar, e = dual.pair_paths(fac, rho, t)
                resid = dual.transform_identity_residual(y, ybar, e, coef["lam"], rho, dt)
                scale = np.sqrt((((y - ybar) / e)[:, -1] ** 2).mean())
                tag = "oracle" if oracle else "ahat"
                res_all[f"identity_rms_{tag}"] = float(np.sqrt((resid[:, -1] ** 2).mean()))
                res_all[f"identity_rel_rms_{tag}"] = float(np.sqrt((resid[:, -1] ** 2).mean()) / scale) if scale > 0 else 0.0
                res_all[f"exact_viol_freq_{tag}"] = float(((y / ybar - 1.0).max(axis=1) > cfg.EXP3_TOL).mean())
                res_all[f"euler_viol_freq_{tag}"] = dual.euler_pair_violations(coef, sim["dW"], rho, dt, cfg.EXP3_TOL)
                res_all[f"mean_lam_{tag}"] = float(coef["lam"].mean())
                res_all[f"max_abs_Y_minus_Ybar_{tag}"] = float(np.abs(y - ybar).max())
            recs.append({"law": law["name"], "dt": dt, "rho": rho, "T": horizon, "n_paths": n_paths, **res_all})
    return pd.DataFrame(recs)


def ks_tests(samples: dict, n_paths: int, start: float) -> pd.DataFrame:
    """Two-sample KS tests: Y under P* (oracle and a_hat coefficients) against independent samples of the auxiliary dual Y*."""
    law = gen.worst_case_law()
    recs = []
    for horizon in cfg.EXP3_HORIZONS:
        n_ch = -(-n_paths // cfg.EXP3_LONG_CHUNK)
        aux = dual.auxiliary_dual_samples(horizon, cfg.EXP3_DT, n_paths, cfg.EXP3_LONG_CHUNK, RHOS, gen.chunk_seeds(cfg.SEED + 11, int(horizon), n_ch))
        for oracle in (True, False):
            if oracle:
                smp = dual.evaluate_dual_law(law, horizon, cfg.EXP3_DT, cfg.EXP3_VOL_WINDOW, n_paths, cfg.EXP3_LONG_CHUNK, RHOS,
                                             gen.chunk_seeds(cfg.SEED + 13, int(horizon), n_ch), oracle=True, keep_samples=True)
            elif horizon in samples:
                smp = samples[horizon]
            else:
                smp = dual.evaluate_dual_law(law, horizon, cfg.EXP3_DT, cfg.EXP3_VOL_WINDOW, n_paths, cfg.EXP3_LONG_CHUNK, RHOS,
                                             gen.chunk_seeds(cfg.SEED + 17, int(horizon), n_ch), oracle=False, keep_samples=True)
            for rho in RHOS:
                for name in ("YT", "Yinf"):
                    ks = stats.ks_2samp(smp[f"{name}_{rho}"], aux[f"{name}_{rho}"])
                    recs.append({"T": horizon, "rho": rho, "functional": name, "coefficients": "oracle" if oracle else "a_hat",
                                 "n_paths": n_paths, "ks_stat": ks.statistic, "p_value": ks.pvalue,
                                 "rejected_at_alpha": bool(ks.pvalue < cfg.EXP3_KS_ALPHA)})
        print(f"KS T={horizon} ({time.time() - start:.0f}s)", flush=True)
    return pd.DataFrame(recs)


def plot(gap: pd.DataFrame, main_rows: pd.DataFrame, ks: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].scatter(gap["theta"], gap["rel_gap_oracle"], label="exact coefficients", marker="o")
    ax[0].scatter(gap["theta"], gap["rel_gap_ahat"], label=r"aggregator $\hat a$", marker="x")
    th = np.linspace(gap["theta"].min(), gap["theta"].max(), 100)
    ax[0].plot(th, 1 - np.exp(-cfg.KAPPA_STAR * (th - cfg.KAPPA_STAR) * cfg.EXP3_MAIN_HORIZON), "k--", label=r"$1-e^{-\lambda T}$")
    ax[0].axvline(cfg.KAPPA_STAR, color="gray", lw=0.7)
    ax[0].set(xlabel=r"market price of risk $\theta=(\mu-r)/\sigma$", ylabel=r"$E[(\bar Y_T-Y_T)/\bar Y_T]$", title="Gap vs. price of risk (T=1)")
    ax[0].legend(fontsize=8)
    for coeff, g in ks[ks["functional"] == "YT"].groupby("coefficients"):
        ax[1].semilogy(g["T"] + (0.1 if coeff == "a_hat" else 0.0) + g["rho"] * 2, g["p_value"], "o", label=f"{coeff} coefficients")
    ax[1].axhline(cfg.EXP3_KS_ALPHA, color="r", ls="--", lw=0.8)
    ax[1].set(xlabel="T (offset by rho)", ylabel="KS p-value", title=r"$Y$ under $P^*$ vs. auxiliary $Y^*$, terminal value")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "exp3_gap_and_ks.png", dpi=120)
    plt.close(fig)


def run() -> dict:
    """Run all parts of the experiment and write aggregate tables to results/."""
    start = time.time()
    rows: list[dict] = []
    main_grid(cfg.EXP3_N_PATHS_RUN, rows, start)
    samples = long_horizons(cfg.EXP3_LONG_PATHS_RUN, rows, start)
    dom = pd.DataFrame(rows)
    gap, gap_summ = gap_vs_risk(cfg.EXP3_ORACLE_PATHS, dom)
    ref = refinement(cfg.EXP3_REFINE_PATHS)
    ks = ks_tests(samples, cfg.EXP3_LONG_PATHS_RUN, start)
    RESULTS.mkdir(exist_ok=True)
    dom.to_csv(RESULTS / "exp3_dominance.csv", index=False)
    gap.to_csv(RESULTS / "exp3_gap_vs_risk.csv", index=False)
    ref.to_csv(RESULTS / "exp3_refinement.csv", index=False)
    ks.to_csv(RESULTS / "exp3_ks_tests.csv", index=False)
    plot(gap, dom, ks)
    id_slope = {}
    for tag in ("ahat", "oracle"):
        sub = ref[ref["law"] == gen.markov_law(cfg.EXP3_SWITCH_RATE)["name"]]
        id_slope[f"identity_rms_loglog_slope_in_dt_markov_{tag}"] = float(np.polyfit(np.log(sub["dt"]), np.log(sub[f"identity_rms_{tag}"]), 1)[0])
    summary = {
        "configuration": {"paths_main": cfg.EXP3_N_PATHS_RUN, "paths_long": cfg.EXP3_LONG_PATHS_RUN, "dt": cfg.EXP3_DT, "rhos": list(RHOS),
                          "y0": list(cfg.EXP3_Y0), "horizons": list(cfg.EXP3_HORIZONS), "n_laws_T1": 26, "runtime_s": time.time() - start},
        "n_configurations_tested": int(len(dom)),
        "total_violations_exact_pair": float((dom["viol_freq"] * dom["n_paths"]).sum()),
        "max_rel_excess_over_all": float(dom["max_rel_excess"].max()),
        "min_lambda_over_all_laws_ahat": float(dom["lam_min"].min()),
        "max_lambda_over_all_laws_ahat": float(dom["lam_max"].max()),
        "lam_neg_frac_max": float(dom["lam_neg_frac"].max()),
        "euler_viol_freq_max_over_refinement": float(max(ref["euler_viol_freq_ahat"].max(), ref["euler_viol_freq_oracle"].max())),
        "identity_rel_rms_dt_1_over_1000_max_ahat": float(ref[ref["dt"] == cfg.EXP3_DT]["identity_rel_rms_ahat"].max()),
        "oracle_Pstar_max_abs_Y_minus_Ybar": float(ref[ref["law"] == gen.worst_case_law()["name"]]["max_abs_Y_minus_Ybar_oracle"].max()),
        "ks_oracle_rejection_rate": float(ks[ks["coefficients"] == "oracle"]["rejected_at_alpha"].mean()),
        "ks_oracle_min_p": float(ks[ks["coefficients"] == "oracle"]["p_value"].min()),
        "ks_ahat_rejection_rate": float(ks[ks["coefficients"] == "a_hat"]["rejected_at_alpha"].mean()),
        "ks_ahat_min_p": float(ks[ks["coefficients"] == "a_hat"]["p_value"].min()),
        **gap_summ, **id_slope,
    }
    (RESULTS / "exp3_metrics.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
