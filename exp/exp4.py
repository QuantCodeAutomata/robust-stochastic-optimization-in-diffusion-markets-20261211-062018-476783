"""Experiment 4: robust consumption and investment with shortfall aversion (Section 4.1, Theorem 4.2).

Run: python -m exp.exp4 [--full]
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

from src import config as cfg
from src import shortfall as sf
from src import shortfall_sim as ss

RESULTS = Path(__file__).resolve().parent.parent / "results"
REGIMES = (("discounted", cfg.EXP4_GAMMA, cfg.EXP4_RHO, cfg.EXP4_T_MAX_DISC),
           ("undiscounted", cfg.EXP4_GAMMA_UNDISC, cfg.EXP4_RHO_UNDISC, cfg.EXP4_T_MAX_UNDISC))
SLACK_TOL = -cfg.EXP4_X_FLOOR_TOL
PSTAR_NAME = "const(mu=0.060,sigma=0.35)"


def test_laws() -> list[dict]:
    """Constant laws on a grid of Theta (includes P*) and the Markov-switching law, with aggregated coefficients;
    plus exact-coefficient variants (q = beta(sigma^2)) of selected laws."""
    laws = [{"name": f"const(mu={m:.3f},sigma={s:.2f})", "kind": 0, "mu": m, "sigma": s, "oracle": False}
            for m in cfg.EXP4_CONST_MU for s in cfg.EXP4_CONST_SIGMA]
    laws.append({"name": "markov", "kind": 1, "mu": 0.0, "sigma": 0.0, "oracle": False})
    extra = [{"name": f"const(mu={m:.3f},sigma={s:.2f})", "kind": 0, "mu": m, "sigma": s, "oracle": True}
             for m, s in cfg.EXP4_ORACLE_LAWS]
    extra.append({"name": "markov", "kind": 1, "mu": 0.0, "sigma": 0.0, "oracle": True})
    return laws + extra


def deterministic_checks(name: str, dual: dict, tab: dict) -> dict:
    """Identity (4.5): v(x,h) = min_y {J(y,h) + x y} = J(y*,h) + x y*; ODE/boundary residuals; structure of z_rho."""
    s: sf.Spec = dual["spec"]
    out = {"regime": name, "gamma": s.gamma, "rho": s.rho, "eta_bar": dual["eta_bar"], "xi_bar": tab["xi_bar"],
           "n_boundary_roots": dual["n_roots"], **sf.ode_residuals(dual, cfg.EXP4_ODE_CHECK_POINTS)}
    y_grid = np.exp(np.linspace(np.log(1e-3), np.log(1e3), cfg.EXP4_Y_GRID))
    for x, h in cfg.EXP4_TEST_XH:
        key = f"x{x:g}_h{h:g}"
        vals = sf.dual_value(y_grid, h, dual) + x * y_grid
        i = int(np.argmin(vals))
        y_star = ss.initial_dual(x, h, tab)
        v_aux = float(h ** s.gamma * ss.value_w(x / h, tab)[0])
        at_ystar = float(sf.dual_value(np.array([y_star]), h, dual)[0] + x * y_star)
        out[f"{key}_v_aux"] = v_aux
        out[f"{key}_min_y_grid"] = float(vals[i])
        out[f"{key}_y_argmin_grid"] = float(y_grid[i])
        out[f"{key}_y_star"] = float(y_star)
        out[f"{key}_J_plus_xy_at_ystar"] = at_ystar
        out[f"{key}_abs_err_grid_vs_aux"] = abs(float(vals[i]) - v_aux)
        out[f"{key}_abs_err_ystar_vs_aux"] = abs(at_ystar - v_aux)
    jv = sf.dual_value(y_grid, 1.0, dual)
    slopes = np.diff(jv) / np.diff(y_grid)
    out["J_convex_on_grid"] = bool(np.all(np.diff(slopes) >= -1e-9 * np.abs(slopes).max()))
    hs = np.linspace(0.5, 5.0, 50)
    out["z_rho_strictly_decreasing"] = bool(np.all(np.diff(dual["eta_bar"] * hs ** (s.gamma - 1.0)) < 0))
    out["z_rho_value_at_h_1e6"] = float(dual["eta_bar"] * 1e6 ** (s.gamma - 1.0))
    eta = np.exp(np.linspace(np.log(dual["eta_bar"]), np.log(1e4), 2000))
    out["consumption_nonincreasing_in_eta"] = bool(np.all(np.diff(sf.consumption(eta, s)) <= 1e-15))
    out["consumption_at_eta_bar"] = float(sf.consumption(dual["eta_bar"], s))
    out["wealth_floor_xi_lo"] = s.delta / s.r
    return out


def run_law(law: dict, z: np.ndarray, u: np.ndarray, dual: dict, tab: dict, y0: float, spec: sf.Spec, dt: float) -> np.ndarray:
    """Simulate the robust strategy (4.7) under one law on the given (common) random numbers; per-path outputs."""
    nw = int(round(cfg.EXP4_VOL_WINDOW / dt))
    return ss.simulate_chunk(z, u, law["kind"], law["mu"], law["sigma"], cfg.EXP4_SWITCH_RATE, law["oracle"], nw, dt, y0,
                             cfg.EXP4_H0, cfg.EXP4_X0, tab["leta"], tab["jp"], tab["jpp"], tab["cons"], tab["xi"], tab["w"],
                             tab["xi_bar"], tab["w_bar"], dual["eta_bar"], spec.gamma, spec.rho, spec.delta, spec.r,
                             spec.kappa, cfg.MU_MIN, cfg.MU_MAX, cfg.SIGMA_MIN, cfg.SIGMA_MAX)


def summarise(regime: str, law: dict, o: np.ndarray, o_star: np.ndarray, v: float) -> dict:
    """Aggregate per-path outputs into one table row (no date-indexed quantities)."""
    total = o[:, 0] + o[:, 1]
    diff = total - (o_star[:, 0] + o_star[:, 1])
    n = len(o)
    h_final = o[:, 13]
    tol = cfg.EXP4_X_FLOOR_TOL
    return {
        "regime": regime, "law": law["name"], "coefficients": "exact" if law["oracle"] else "aggregated", "n_paths": n,
        "J_truncated": o[:, 0].mean(), "J_tail": o[:, 1].mean(), "J_total": total.mean(),
        "J_total_se": total.std(ddof=1) / np.sqrt(n), "v_aux": v, "gap_J_minus_v": total.mean() - v,
        "paired_diff_vs_Pstar": diff.mean(), "paired_diff_se": diff.std(ddof=1) / np.sqrt(n),
        "min_X": o[:, 15].min(), "frac_X_below_floor_delta_h_over_r": float(np.mean(o[:, 2] < -tol)),
        "min_X_minus_floor": o[:, 2].min(), "min_c_minus_deltaH": o[:, 4].min(), "max_c_minus_H": o[:, 5].max(),
        "max_int_c_pi2": o[:, 6].max(), "frac_viol_4_8": float(np.mean(o[:, 17] < SLACK_TOL)),
        "frac_viol_4_9": float(np.mean(o[:, 8] < SLACK_TOL)), "frac_viol_4_11": float(np.mean(o[:, 9] < SLACK_TOL)),
        "frac_viol_4_12": float(np.mean(o[:, 7] < SLACK_TOL)), "min_slack_4_8": o[:, 17].min(),
        "min_slack_4_9": o[:, 8].min(), "min_slack_4_11": o[:, 9].min(), "min_slack_4_12": o[:, 7].min(),
        "min_lambda": o[:, 12].min(), "max_lambda": o[:, 11].max(), "max_rel_dev_X_vs_Xhat": o[:, 3].max(),
        "median_rel_dev_X_vs_Xhat": float(np.median(o[:, 3])),
        "max_rel_gap_H_vs_max_c": float(np.max(np.abs(h_final - np.maximum(cfg.EXP4_H0, o[:, 16])) / h_final)),
        "J_Ybar_triple_truncated": o[:, 10].mean(),
    }


def run_regime(regime: str, gamma: float, rho: float, t_max: float, n_paths: int, deterministic: list) -> list[dict]:
    """Deterministic objects and Monte Carlo saddle-point study for one discounting regime."""
    spec = sf.Spec(gamma, rho)
    dual = sf.solve_dual(spec)
    tab = ss.build_tables(dual)
    deterministic.append(deterministic_checks(regime, dual, tab))
    y0 = ss.initial_dual(cfg.EXP4_X0, cfg.EXP4_H0, tab)
    v = float(cfg.EXP4_H0 ** gamma * ss.value_w(cfg.EXP4_X0 / cfg.EXP4_H0, tab)[0])
    dt = cfg.EXP4_DT
    n_steps = int(round(t_max / dt))
    laws = test_laws()
    store: dict = {}
    for ci, start in enumerate(range(0, n_paths, cfg.EXP4_CHUNK)):
        m = min(cfg.EXP4_CHUNK, n_paths - start)
        rng = np.random.default_rng([cfg.SEED, cfg.EXP4_AUX_SEED_OFFSET, ci])
        z, u = rng.standard_normal((m, n_steps)), rng.random((m, n_steps))
        for law in laws:
            store.setdefault((law["name"], law["oracle"]), []).append(run_law(law, z, u, dual, tab, y0, spec, dt))
        print(f"{regime}: chunk {ci} done", flush=True)
    outs = {k: np.concatenate(v_) for k, v_ in store.items()}
    rows = []
    for law in laws:
        ref = outs[(PSTAR_NAME, law["oracle"])] if (PSTAR_NAME, law["oracle"]) in outs else outs[(PSTAR_NAME, False)]
        rows.append(summarise(regime, law, outs[(law["name"], law["oracle"])], ref, v))
    rows[0]["y_star"] = y0
    return rows


def plot(table: pd.DataFrame) -> None:
    """Expected payoff of the robust strategy under each law against the robust value v^K(x,h)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (regime, *_rest) in zip(axes, REGIMES):
        t = table[(table.regime == regime) & (table.coefficients == "aggregated")].reset_index(drop=True)
        ax.errorbar(range(len(t)), t.J_total, yerr=1.96 * t.J_total_se, fmt="o", label="J(x,h; c^Y, pi^Y, P)")
        ax.axhline(t.v_aux.iloc[0], color="r", ls="--", label="v^K(x,h)")
        ax.set_xticks(range(len(t)))
        ax.set_xticklabels([n.replace("const", "c") for n in t.law], rotation=90, fontsize=6)
        ax.set_ylabel("expected payoff")
        ax.set_title(f"Saddle point, {regime}")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTS / "exp4_saddle_point.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="use the paper's number of paths per law")
    args = parser.parse_args()
    n_paths = cfg.EXP4_N_PATHS_PAPER if args.full else cfg.EXP4_N_PATHS_RUN
    start = time.time()
    det: list[dict] = []
    rows: list[dict] = []
    for regime, gamma, rho, t_max in REGIMES:
        rows += run_regime(regime, gamma, rho, t_max, n_paths, det)
        print(f"{regime} finished after {time.time() - start:.0f}s", flush=True)
    table = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "exp4_saddle_point.csv", index=False)
    pd.DataFrame(det).to_csv(RESULTS / "exp4_deterministic.csv", index=False)
    plot(table)
    (RESULTS / "exp4_metrics.json").write_text(json.dumps({
        "n_paths": n_paths, "dt": cfg.EXP4_DT, "vol_window": cfg.EXP4_VOL_WINDOW, "runtime_s": time.time() - start,
        "deterministic": det}, indent=2, default=float))


if __name__ == "__main__":
    main()
