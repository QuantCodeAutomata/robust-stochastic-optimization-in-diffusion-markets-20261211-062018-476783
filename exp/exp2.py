"""Experiment 2: pathwise aggregation of volatility and stochastic integrals across nondominated laws (Lemmas 3.2-3.4).

Run: python -m exp.exp2 [--full]   (--full selects the paper-sized path counts)
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import generate_synthetic as gen
from src import aggregation as ag
from src import config as cfg
from src import robust_geometry as rg

RESULTS = Path(__file__).resolve().parent.parent / "results"


def test_laws() -> list[dict]:
    """Constant laws on a grid of Theta (including P*), the Markov-switching law and the sinusoidal-volatility law."""
    laws = [gen.constant_law(m, s) for m in cfg.EXP2_CONST_GRID_MU for s in cfg.EXP2_CONST_GRID_SIGMA]
    return laws + [gen.markov_law(cfg.EXP2_SWITCH_RATE), gen.sinusoid_law(cfg.EXP2_SIN_MU)]


def lemma_3_1_check_d1() -> dict:
    """Lemma 3.1 identities for beta(a) = kappa*/sqrt(a) on a grid (market layer of the experiment)."""
    a = rg.grid_C_d1(cfg.SIGMA_MIN, cfg.SIGMA_MAX, 201)
    beta = ag.beta_d1(a[:, 0, 0])
    lo, hi = cfg.MU_MIN - cfg.R, cfg.MU_MAX - cfg.R
    return {"max_abs_beta_a_beta_minus_kappa2": float(np.abs(beta ** 2 * a[:, 0, 0] - cfg.KAPPA_STAR ** 2).max()),
            "min_minB_beta_b_minus_kappa2": float((beta * lo - cfg.KAPPA_STAR ** 2).min()),
            "beta_at_astar_minus_bstar_over_astar": float(ag.beta_d1(cfg.SIGMA_MAX ** 2) - lo / cfg.SIGMA_MAX ** 2)}


def run(full: bool) -> dict:
    """Main run and discretisation study; writes tables, plots and metrics to results/."""
    n_paths = cfg.EXP2_N_PATHS_PAPER if full else cfg.EXP2_N_PATHS_RUN
    horizons, t_max = cfg.EXP2_HORIZONS_RUN, max(cfg.EXP2_HORIZONS_RUN)
    ns = cfg.EXP2_N_RANGE
    n_chunks = -(-n_paths // cfg.EXP2_CHUNK)
    start = time.time()
    rows, point_rows = [], []
    for li, law in enumerate(test_laws()):
        out = ag.evaluate_law(law, t_max, cfg.EXP2_DT_RUN, cfg.EXP2_VOL_WINDOW, n_paths, cfg.EXP2_CHUNK, ns, horizons,
                              gen.chunk_seeds(cfg.SEED, li, n_chunks))
        for T in horizons:
            errs = np.array([out[f"err[{n}][{T}]"] for n in ns])
            slope_all, se_all = ag.log_slope(np.array(ns), errs)
            slope_lo, se_lo = ag.log_slope(np.array(ns[:4]), errs[:4])
            row = {"law": law["name"], "T": T, **{f"e_hat_n{n}": e for n, e in zip(ns, errs)},
                   "slope_n2_7": slope_all, "slope_n2_7_se": se_all, "slope_n2_5": slope_lo, "slope_n2_5_se": se_lo,
                   "slope_n4_6": ag.log_slope(np.array(ns[2:5]), errs[2:5])[0],
                   "ahat_L1_error": out[f"ahat_err[{T}]"]}
            if T == t_max:
                row.update({f"card_mean_n{n}": out[f"card_mean[{n}]"] for n in ns})
                row.update({f"card_max_n{n}": out[f"card_max[{n}]"] for n in ns})
            rows.append(row)
            for frac in (0.25, 0.5, 1.0):
                point_rows.append({"law": law["name"], "T": T, "t_over_T": frac, f"E_sq_I{ns[-1]}_minus_IP": out[f"pt[{T}][{frac}]"]})
        rows[-1].update({"lambda_mean": out["lambda_mean"], "lambda_max": out["lambda_max"], "lambda_neg_fraction": out["lambda_neg_fraction"]})
        for r_ in rows[-len(horizons):]:
            r_.update({k: out[k] for k in ("lambda_mean", "lambda_max", "lambda_neg_fraction", "lambda_oracle_mean", "lambda_oracle_neg_fraction",
                                           "q2a_minus_kappa2_mean_abs", "res_step_rms", "res_log_step_rms", "res_cum_sup_rms")})
        print(f"{law['name']} done ({time.time() - start:.0f}s)", flush=True)
    main = pd.DataFrame(rows)
    pts = pd.DataFrame(point_rows)

    # linearity of e_hat in T (Step 7): ratio e_hat(T)/T at n = 5
    lin = main.pivot(index="law", columns="T", values="e_hat_n5")
    lin_ratio = {f"e_hat_n5_over_T[{T}]_mean_over_laws": float((lin[T] / T).mean()) for T in horizons}

    # Step 10: discretisation study, window scaled with sqrt(dt)
    refine_laws = [gen.worst_case_law(), gen.markov_law(cfg.EXP2_SWITCH_RATE), gen.sinusoid_law(cfg.EXP2_SIN_MU)]
    fine_rows = []
    n_ch_fine = -(-cfg.EXP2_FINE_PATHS // cfg.EXP2_CHUNK)
    for li, law in enumerate(refine_laws):
        for dt in cfg.EXP2_DT_REFINE:
            window = cfg.EXP2_VOL_WINDOW * np.sqrt(dt / cfg.EXP2_DT_RUN)
            out = ag.evaluate_law(law, cfg.EXP2_FINE_HORIZON, dt, window, cfg.EXP2_FINE_PATHS, cfg.EXP2_CHUNK, ns,
                                  (cfg.EXP2_FINE_HORIZON,), gen.chunk_seeds(cfg.SEED + 1, li, n_ch_fine))
            errs = np.array([out[f"err[{n}][{cfg.EXP2_FINE_HORIZON}]"] for n in ns])
            fine_rows.append({"law": law["name"], "dt": dt, "window_years": window, **{f"e_hat_n{n}": e for n, e in zip(ns, errs)},
                              "slope_n2_7": ag.log_slope(np.array(ns), errs)[0], "slope_n2_5": ag.log_slope(np.array(ns[:4]), errs[:4])[0],
                              "slope_n4_6": ag.log_slope(np.array(ns[2:5]), errs[2:5])[0],
                              "ahat_L1_error": out[f"ahat_err[{cfg.EXP2_FINE_HORIZON}]"], "res_step_rms": out["res_step_rms"],
                              "res_log_step_rms": out["res_log_step_rms"], "res_cum_sup_rms": out["res_cum_sup_rms"],
                              "lambda_mean": out["lambda_mean"], "lambda_oracle_mean": out["lambda_oracle_mean"]})
        print(f"refinement {law['name']} done ({time.time() - start:.0f}s)", flush=True)
    fine = pd.DataFrame(fine_rows)

    t1 = main[main["T"] == 1.0]
    summary = {
        "configuration": {"paths_per_law": n_paths, "full_paper_paths": cfg.EXP2_N_PATHS_PAPER, "dt": cfg.EXP2_DT_RUN, "horizons": list(horizons),
                          "n_range": list(ns), "vol_window_years": cfg.EXP2_VOL_WINDOW, "n_laws": len(test_laws()), "runtime_s": time.time() - start},
        "lemma_3_1_identities_d1": lemma_3_1_check_d1(),
        "slope_T1_n2_7_mean_over_laws": float(t1["slope_n2_7"].mean()),
        "slope_T1_n2_7_min": float(t1["slope_n2_7"].min()), "slope_T1_n2_7_max": float(t1["slope_n2_7"].max()),
        "slope_T1_n2_5_mean_over_laws": float(t1["slope_n2_5"].mean()),
        "slope_T1_n2_5_min": float(t1["slope_n2_5"].min()), "slope_T1_n2_5_max": float(t1["slope_n2_5"].max()),
        "slope_T1_n4_6_mean_over_laws": float(t1["slope_n4_6"].mean()),
        "slope_T1_n4_6_min": float(t1["slope_n4_6"].min()), "slope_T1_n4_6_max": float(t1["slope_n4_6"].max()),
        "theory_slope": -cfg.LOG4,
        "lambda_neg_fraction_max_over_laws": float(main["lambda_neg_fraction"].max()),
        "lambda_oracle_neg_fraction_max_over_laws": float(main["lambda_oracle_neg_fraction"].max()),
        "lambda_oracle_mean_at_Pstar": float(main[main["law"] == gen.worst_case_law()["name"]]["lambda_oracle_mean"].iloc[0]),
        "lambda_estimated_mean_at_Pstar": float(main[main["law"] == gen.worst_case_law()["name"]]["lambda_mean"].iloc[0]),
        "max_pointwise_sq_error_nmax": float(pts[f"E_sq_I{ns[-1]}_minus_IP"].max()),
        "max_card_n2_T2": float(main[main["T"] == t_max]["card_max_n2"].max()),
        "max_card_n7_T2": float(main[main["T"] == t_max][f"card_max_n{ns[-1]}"].max()),
        **lin_ratio,
    }
    RESULTS.mkdir(exist_ok=True)
    main.to_csv(RESULTS / "exp2_rate_table.csv", index=False)
    pts.to_csv(RESULTS / "exp2_aggregator_validity.csv", index=False)
    fine.to_csv(RESULTS / "exp2_discretisation_study.csv", index=False)
    (RESULTS / "exp2_metrics.json").write_text(json.dumps(summary, indent=2))
    _plot(main, fine, ns)
    return summary


def _plot(main: pd.DataFrame, fine: pd.DataFrame, ns: tuple[int, ...]) -> None:
    """Log-scale decay of E sup|I^n - I^P|^2 in n for all laws (T = 1) and for the dt-refinement study."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    xs = np.array(ns)
    for law, g in main[main["T"] == 1.0].groupby("law"):
        ax[0].semilogy(xs, [g[f"e_hat_n{n}"].iloc[0] for n in ns], marker="o", ms=3, lw=0.8, label=law if "const" not in law else None)
    ref = main[main["T"] == 1.0][f"e_hat_n{ns[2]}"].median() * 4.0 ** (-(xs - ns[2]))
    ax[0].semilogy(xs, ref, "k--", label=r"$4^{-n}$ reference")
    ax[0].set(xlabel="n (threshold $2^{-n}$)", ylabel=r"$\hat e(n)=E\sup_t|I^n-I^P|^2$", title="Rate in n, T = 1 (all laws)")
    ax[0].legend(fontsize=7)
    for (law, dt), g in fine.groupby(["law", "dt"]):
        if law.startswith("markov"):
            ax[1].semilogy(xs, [g[f"e_hat_n{n}"].iloc[0] for n in ns], marker="o", label=f"dt=1/{round(1 / dt)}")
    ax[1].semilogy(xs, ref, "k--", label=r"$4^{-n}$")
    ax[1].set(xlabel="n", ylabel=r"$\hat e(n)$", title="Markov law: dt refinement")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS / "exp2_rate.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="use the paper-sized configuration")
    print(json.dumps(run(ap.parse_args().full), indent=2))
