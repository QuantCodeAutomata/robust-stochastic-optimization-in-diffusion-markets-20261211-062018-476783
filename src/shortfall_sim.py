"""Monte Carlo of the robust strategy (4.7) for the shortfall-aversion problem under a law P in P_Theta (d = 1).

Dual Y: dY = (rho - r - lambda_t) Y dt - Y q_t sigma_t dW (exact lognormal steps), q_t = beta(a_t) = kappa / sqrt(a_t),
lambda_t = q_t (mu_t - r) - kappa^2, H_t = h v (Y_inf / eta_bar)^(-1/(1-gamma)) (= z^{-1}(z(h) ^ inf Y)),
c = H ctilde(eta), pi = q eta H Jt''(eta) (eq. (4.7)), eta = Y H^(1-gamma); wealth dX = (rX - c + pi (mu - r)) dt + pi sigma dW.
The Ybar triple (eq. (3.43), no penalty) is simulated on the same Brownian path for the orderings (4.8)-(4.12).
"""

import numpy as np
from numba import njit, prange

from src import config as cfg
from src import shortfall as sf


def build_tables(dual: dict, eta_top: float = 1e6, n: int = 8000) -> dict:
    """Tabulate eta -> (Jt', Jt'', c) on a log grid [eta_bar, eta_top] and the value w(xi) (ascending in xi, power extension)."""
    s: sf.Spec = dual["spec"]
    eta = np.exp(np.linspace(np.log(dual["eta_bar"]), np.log(eta_top), n))
    jt, jp, jpp = dual["jt"](eta, 0), dual["jt"](eta, 1), dual["jt"](eta, 2)
    xi = -jp
    w = jt + xi * eta
    order = np.argsort(xi)
    assert np.all(np.diff(xi[order]) > 0) and np.all(jpp > 0), "Jt must be strictly convex on the table"
    return {"leta": np.log(eta), "jp": jp, "jpp": jpp, "cons": sf.consumption(eta, s), "xi": xi[order], "w": w[order],
            "xi_bar": float(xi[0]), "w_bar": float(w[0]), "eta_bar": dual["eta_bar"], "gamma": s.gamma, "rho": s.rho, "delta": s.delta}


def value_w(xi: np.ndarray | float, tab: dict) -> np.ndarray:
    """w(xi): interpolated on the table for xi <= xi_bar, w(xi_bar) (xi / xi_bar)^gamma beyond (habit ratchets immediately)."""
    xi = np.atleast_1d(np.asarray(xi, dtype=float))
    inside = np.interp(xi, tab["xi"], tab["w"])
    return np.where(xi > tab["xi_bar"], tab["w_bar"] * (xi / tab["xi_bar"]) ** tab["gamma"], inside)


def initial_dual(x: float, h: float, tab: dict) -> float:
    """y* = eta* h^(g-1) solving x = -J_y(y*, h) = -h Jt'(eta*) (the minimiser of J(y, h) + x y, eq. (4.5))."""
    xi = x / h
    if xi >= tab["xi_bar"]:
        raise ValueError("initial wealth lies in the ratchet region")
    leta_sorted = tab["leta"][::-1]  # xi is decreasing in eta, so xi ascending <-> leta reversed
    return float(np.exp(np.interp(xi, tab["xi"], leta_sorted)) * h ** (tab["gamma"] - 1.0))


@njit(cache=True, fastmath=False)
def _c_u(w: float, gamma: float) -> float:
    return w ** gamma / gamma


@njit(parallel=True, cache=True)
def simulate_chunk(z, u, kind, mu0, sig0, rate, oracle, nw, dt, y0, h0, x0, leta, jp, jpp, cons, xi_tab, w_tab, xi_bar, w_bar,
                   eta_bar, gamma, rho, delta, r, kappa, mu_min, mu_max, sig_min, sig_max):
    """Per-path outputs (columns): 0 truncated payoff, 1 tail e^{-rho T} v(X_T, H_T), 2 min X - delta H / r, 3 max rel |X - X_hat|,
    4 min (c - delta H), 5 max (c - H), 6 int (c + pi^2) dt, 7 min slack (4.12), 8 min slack (4.9) (H - Hbar),
    9 min slack Ybar - Y, 10 payoff of the Ybar triple, 11 sup lambda, 12 min lambda, 13 final H, 14 final X, 15 min X, 16 max c over the path, 17 min (Y - e^{-int lambda} Ybar)."""
    n_paths, n_steps = z.shape
    out = np.empty((n_paths, 18))
    a_min, a_max = sig_min ** 2, sig_max ** 2
    for p in prange(n_paths):
        qv = np.zeros(n_steps + 1)
        y = y0
        ybar = y0
        ymin = y0
        ybmin = y0
        x = x0
        state = 0 if u[p, 0] < 0.5 else 1
        pay = 0.0
        payb = 0.0
        mincx = 1e300
        minx = 1e300
        maxc = 0.0
        intlam = 0.0
        sl48 = 1e300
        maxrelx = 0.0
        minw = 1e300
        maxch = -1e300
        ints = 0.0
        sl412 = 1e300
        sl49 = 1e300
        sly = 1e300
        suplam = -1e300
        minlam = 1e300
        hcur = h0
        for k in range(n_steps):
            if kind == 0:
                mu, sg = mu0, sig0
            else:
                if k > 0 and u[p, k] < 1.0 - np.exp(-rate * dt):
                    state = 1 - state
                mu = mu_min if state == 0 else mu_max
                sg = sig_min if state == 0 else sig_max
            if oracle:
                a = sg * sg
            elif k == 0:
                a = a_max
            else:
                lag = max(k - nw, 0)
                a = (qv[k] - qv[lag]) / ((k - lag) * dt)
                a = min(max(a, a_min), a_max)
            q = kappa / np.sqrt(a)
            g = q * sg
            lam = q * (mu - r) - kappa * kappa
            suplam = max(suplam, lam)
            minlam = min(minlam, lam)
            hcur = max(h0, (ymin / eta_bar) ** (-1.0 / (1.0 - gamma)))
            eta = y * hcur ** (1.0 - gamma)
            le = np.log(max(eta, eta_bar))
            ct = np.interp(le, leta, cons)
            c = hcur * ct
            pi = q * eta * hcur * np.interp(le, leta, jpp)
            xhat = -hcur * np.interp(le, leta, jp)
            hb = max(h0, (ybmin / eta_bar) ** (-1.0 / (1.0 - gamma)))
            etab = ybar * hb ** (1.0 - gamma)
            cb = hb * np.interp(np.log(max(etab, eta_bar)), leta, cons)
            disc = np.exp(-rho * k * dt)
            pay += disc * _c_u(c - delta * hcur, gamma) * dt
            payb += disc * _c_u(cb - delta * hb, gamma) * dt
            mincx = min(mincx, x - delta * hcur / r)
            minx = min(minx, x)
            maxc = max(maxc, c)
            maxrelx = max(maxrelx, abs(x - xhat) / xhat)
            minw = min(minw, c - delta * hcur)
            maxch = max(maxch, c - hcur)
            ints += (c + pi * pi) * dt
            sl412 = min(sl412, (c - delta * hcur) - (cb - delta * hb))
            sl49 = min(sl49, hcur - hb)
            sly = min(sly, ybar - y)
            dw = z[p, k] * np.sqrt(dt)
            y *= np.exp((rho - r - lam - 0.5 * g * g) * dt - g * dw)
            ybar *= np.exp((rho - r - 0.5 * g * g) * dt - g * dw)
            intlam += lam * dt
            sl48 = min(sl48, y - np.exp(-intlam) * ybar)
            ymin = min(ymin, y)
            ybmin = min(ybmin, ybar)
            x = x + (r * x - c + pi * (mu - r)) * dt + pi * sg * dw
            qv[k + 1] = qv[k] + ((mu - 0.5 * sg * sg) * dt + sg * dw) ** 2
        hcur = max(h0, (ymin / eta_bar) ** (-1.0 / (1.0 - gamma)))
        xi = x / hcur
        if xi > xi_bar:
            wv = w_bar * (xi / xi_bar) ** gamma
        else:
            wv = np.interp(xi, xi_tab, w_tab)
        out[p, 0] = pay
        out[p, 1] = np.exp(-rho * n_steps * dt) * hcur ** gamma * wv
        out[p, 2] = min(mincx, x - delta * hcur / r)
        out[p, 3] = maxrelx
        out[p, 4] = minw
        out[p, 5] = maxch
        out[p, 6] = ints
        out[p, 7] = sl412
        out[p, 8] = sl49
        out[p, 9] = sly
        out[p, 10] = payb
        out[p, 11] = suplam
        out[p, 12] = minlam
        out[p, 13] = hcur
        out[p, 14] = x
        out[p, 15] = min(minx, x)
        out[p, 16] = maxc
        out[p, 17] = sl48
    return out
