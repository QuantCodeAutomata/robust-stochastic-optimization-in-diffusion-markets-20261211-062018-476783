"""Worst-case model (mu*, sigma*) and the beta-map of Lemma 3.1.

Uncertainty set (Assumption 2.1): a product of a drift box and a volatility
set (d = 1: interval; d = 2: symmetric matrices with sigma_min I <= sigma <= sigma_max I).
For a product set the slice B(a) = {b : (r 1 + b, a^{1/2}) in Theta} is the
drift box minus r for every a in C = {sigma^2 : sigma in volatility set}.
"""

from itertools import product

import cvxpy as cp
import numpy as np
from scipy.optimize import Bounds, minimize
from scipy.stats import qmc


# ------------------------------------------------------------------ Theta
def drift_box(d: int, mu_min: float, mu_max: float, r: float) -> tuple[np.ndarray, np.ndarray]:
    """Bounds (lo, hi) of B(a) = [mu_min - r, mu_max - r]^d (product structure of Theta)."""
    if d not in (1, 2):
        raise ValueError("d must be 1 or 2")
    if not mu_min > r:
        raise ValueError("Assumption 2.1 requires mu_min > r")
    return np.full(d, mu_min - r), np.full(d, mu_max - r)


def check_assumption_2_1(d: int, mu_min: float, mu_max: float, s_min: float, s_max: float, r: float) -> dict:
    """Numerical check of Assumption 2.1 (nonempty, compact, convex, mu_i > r, sigma > 0)."""
    ok = (mu_min <= mu_max) and (0 < s_min <= s_max) and (mu_min > r)
    return {"d": d, "nonempty_compact": bool(mu_min <= mu_max and s_min <= s_max),
            "convex_by_construction": True, "mu_min_gt_r": bool(mu_min > r),
            "sigma_positive_definite": bool(s_min > 0), "assumption_2_1_holds": bool(ok)}


def sym_from_params(s11: float, s12: float, s22: float) -> np.ndarray:
    """Symmetric 2x2 matrix from its three free entries."""
    return np.array([[s11, s12], [s12, s22]])


def sym_eigs_2x2(s11, s12, s22):
    """Eigenvalues (ascending) of [[s11, s12], [s12, s22]] (vectorised)."""
    mean = 0.5 * (s11 + s22)
    rad = np.sqrt((0.5 * (s11 - s22)) ** 2 + s12 ** 2)
    return mean - rad, mean + rad


def sample_theta(d: int, n_target: int, mu_min: float, mu_max: float, s_min: float,
                 s_max: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Scrambled Sobol draws of (mu, sigma) in Theta; returns mu (n,d) and sigma (n,d,d).

    d = 2 uses rejection from a Sobol cube on (mu1, mu2, s11, s22, s12) onto the matrix interval.
    """
    if d == 1:
        m = int(np.ceil(np.log2(n_target)))
        u = qmc.Sobol(2, scramble=True, seed=seed).random_base2(m)
        mu = mu_min + (mu_max - mu_min) * u[:, :1]
        sg = s_min + (s_max - s_min) * u[:, 1:2]
        return mu, sg.reshape(-1, 1, 1)
    mus, sgs, have, batch = [], [], 0, 0
    while have < n_target:
        u = qmc.Sobol(5, scramble=True, seed=seed + batch).random_base2(18)
        mu = mu_min + (mu_max - mu_min) * u[:, :2]
        s11 = s_min + (s_max - s_min) * u[:, 2]
        s22 = s_min + (s_max - s_min) * u[:, 3]
        s12 = (-(s_max - s_min) + 2 * (s_max - s_min) * u[:, 4])
        lo, hi = sym_eigs_2x2(s11, s12, s22)
        keep = (lo >= s_min) & (hi <= s_max)
        sg = np.zeros((keep.sum(), 2, 2))
        sg[:, 0, 0], sg[:, 1, 1], sg[:, 0, 1], sg[:, 1, 0] = s11[keep], s22[keep], s12[keep], s12[keep]
        mus.append(mu[keep])
        sgs.append(sg)
        have += int(keep.sum())
        batch += 1
    return np.concatenate(mus), np.concatenate(sgs)


# ------------------------------------------------------------------ eq. (2.1)
def worst_case_d1(r: float, mu_min: float, mu_max: float, s_min: float, s_max: float) -> dict:
    """Minimise |(mu - r)/sigma| over the box with brute force + bounded L-BFGS-B; compare with closed form."""
    f = lambda x: abs((x[0] - r) / x[1])
    grid = np.array(list(product(np.linspace(mu_min, mu_max, 61), np.linspace(s_min, s_max, 61))))
    x0 = grid[np.argmin([f(g) for g in grid])]
    res = minimize(f, x0, method="L-BFGS-B", bounds=Bounds([mu_min, s_min], [mu_max, s_max]))
    closed = np.array([mu_min, s_max])
    return {"mu_star": float(res.x[0]), "sigma_star": float(res.x[1]), "kappa_star": float(res.fun),
            "closed_form_mu": float(closed[0]), "closed_form_sigma": float(closed[1]),
            "closed_form_kappa": float((mu_min - r) / s_max),
            "abs_error_kappa": float(abs(res.fun - (mu_min - r) / s_max))}


def worst_case_d2(r: float, mu_min: float, mu_max: float, s_min: float, s_max: float,
                  n_starts: int, seed: int) -> dict:
    """Multi-start SLSQP for min |sigma^{-1}(mu - r 1)| over Theta (d = 2); returns all distinct minimisers."""
    rng = np.random.default_rng(seed)

    def sigma_of(x):
        c, sn = np.cos(x[4]), np.sin(x[4])
        rot = np.array([[c, -sn], [sn, c]])
        return rot @ np.diag([x[2], x[3]]) @ rot.T

    def obj(x):
        return float(np.linalg.norm(np.linalg.solve(sigma_of(x), x[:2] - r)))

    # sigma = R(phi) diag(l1, l2) R(phi)^T: the matrix interval becomes a box on (l1, l2)
    bounds = Bounds([mu_min, mu_min, s_min, s_min, 0.0], [mu_max, mu_max, s_max, s_max, np.pi])
    sols = []
    for _ in range(n_starts):
        x0 = np.array([rng.uniform(mu_min, mu_max), rng.uniform(mu_min, mu_max), rng.uniform(s_min, s_max),
                       rng.uniform(s_min, s_max), rng.uniform(0, np.pi)])
        res = minimize(obj, x0, method="SLSQP", bounds=bounds, options={"ftol": 1e-14, "maxiter": 500})
        if res.success:
            sols.append((res.fun, np.concatenate([res.x[:2], sigma_of(res.x)[np.triu_indices(2)]])))
    sols.sort(key=lambda t: t[0])
    best = sols[0][0]
    minimisers = [x for f, x in sols if f <= best + 1e-7]
    # global cross-check on a dense parametrisation: sigma = R(phi) diag(l1, l2) R(phi)^T
    gbest = np.inf
    for mu1, mu2 in product(np.linspace(mu_min, mu_max, 7), repeat=2):
        for l1, l2 in product(np.linspace(s_min, s_max, 9), repeat=2):
            for phi in np.linspace(0, np.pi / 2, 13):
                c, s = np.cos(phi), np.sin(phi)
                rot = np.array([[c, -s], [s, c]])
                sg = rot @ np.diag([l1, l2]) @ rot.T
                gbest = min(gbest, float(np.linalg.norm(np.linalg.solve(sg, np.array([mu1, mu2]) - r))))
    spread = np.ptp(np.array([x[2:] for x in minimisers]), axis=0) if len(minimisers) > 1 else np.zeros(3)
    return {"kappa_star": float(best), "closed_form_kappa": float(np.linalg.norm([mu_min - r] * 2) / s_max),
            "global_grid_kappa": float(gbest), "n_minimisers_found": len(minimisers),
            "minimiser_sigma_spread": [float(v) for v in spread],
            "mu_star": [float(v) for v in minimisers[0][:2]],
            "sigma_star_found": [float(v) for v in minimisers[0][2:]]}


# ------------------------------------------------------------------ p(a), beta(a)
def inv_sqrt_psd(a: np.ndarray) -> np.ndarray:
    """a^{-1/2} for symmetric positive definite a, shape (..., d, d)."""
    w, v = np.linalg.eigh(a)
    return np.einsum("...ij,...j,...kj->...ik", v, w ** -0.5, v)


def sqrt_psd(a: np.ndarray) -> np.ndarray:
    """a^{1/2} for symmetric positive definite a, shape (..., d, d)."""
    w, v = np.linalg.eigh(a)
    return np.einsum("...ij,...j,...kj->...ik", v, w ** 0.5, v)


def min_norm_b_exact(a: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """argmin_{b in [lo,hi]^d} b^T a^{-1} b, exact for d <= 2; a has shape (n, d, d)."""
    n, d, _ = a.shape
    if d == 1:
        return np.full((n, 1), lo)
    m = np.linalg.inv(a)
    best = np.full(n, np.inf)
    arg = np.zeros((n, 2))
    cands = [np.broadcast_to(np.array(v, dtype=float), (n, 2)) for v in product([lo, hi], repeat=2)]
    for b1 in (lo, hi):  # edges with b1 fixed
        b2 = np.clip(-m[:, 0, 1] * b1 / m[:, 1, 1], lo, hi)
        cands.append(np.stack([np.full(n, b1), b2], axis=1))
    for b2 in (lo, hi):  # edges with b2 fixed
        b1 = np.clip(-m[:, 0, 1] * b2 / m[:, 0, 0], lo, hi)
        cands.append(np.stack([b1, np.full(n, b2)], axis=1))
    for c in cands:
        val = np.einsum("ni,nij,nj->n", c, m, c)
        better = val < best
        best = np.where(better, val, best)
        arg[better] = c[better]
    return arg


def min_norm_b_cvxpy(a_inv_sqrt: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """p(a) via the convex QP min |a^{-1/2} b|^2 over the drift box, solved with cvxpy (one problem per a)."""
    d = a_inv_sqrt.shape[-1]
    mat = cp.Parameter((d, d))
    b = cp.Variable(d)
    prob = cp.Problem(cp.Minimize(cp.sum_squares(mat @ b)), [b >= lo, b <= hi])
    out = np.zeros((a_inv_sqrt.shape[0], d))
    for i, mi in enumerate(a_inv_sqrt):
        mat.value = mi
        prob.solve(solver=cp.CLARABEL)
        out[i] = b.value
    return out


def p_of_a(a: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Minimal-norm point p(a) = a^{-1/2} b_min of K(a) = a^{-1/2} B(a); shape (n, d)."""
    b = min_norm_b_exact(a, lo, hi)
    return np.einsum("nij,nj->ni", inv_sqrt_psd(a), b)


def beta_of_a(a: np.ndarray, lo: float, hi: float, kappa: float) -> np.ndarray:
    """beta(a) = kappa a^{-1/2} u(a)/|u(a)|, u(a) = p(a)/|p(a)| (paper eq. (3.20)); shape (n, d)."""
    p = p_of_a(a, lo, hi)
    u = p / np.linalg.norm(p, axis=1, keepdims=True)
    return kappa * np.einsum("nij,nj->ni", inv_sqrt_psd(a), u / np.linalg.norm(u, axis=1, keepdims=True))


def min_over_B(beta: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """min_{b in B(a)} beta^T b over the drift box (attained at a vertex); beta has shape (n, d)."""
    d = beta.shape[1]
    verts = np.array(list(product([lo, hi], repeat=d)))
    return (beta @ verts.T).min(axis=1)


def min_u_dot_v(a: np.ndarray, u: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """min_{v in K(a)} u^T v = min over box vertices b of u^T a^{-1/2} b."""
    d = a.shape[1]
    verts = np.array(list(product([lo, hi], repeat=d)))
    w = np.einsum("nij,nj->ni", inv_sqrt_psd(a), u)
    return (w @ verts.T).min(axis=1)


# ------------------------------------------------------------------ grids over C
def grid_C_d1(s_min: float, s_max: float, n: int) -> np.ndarray:
    """Grid of a in C = [s_min^2, s_max^2], shape (n, 1, 1)."""
    return np.linspace(s_min ** 2, s_max ** 2, n).reshape(-1, 1, 1)


def grid_C_d2(s_min: float, s_max: float, n_eig: int, n_ang: int) -> tuple[np.ndarray, np.ndarray]:
    """Grid of a = R(phi) diag(l1, l2) R(phi)^T on C (matrix interval of sigma^2); returns a and (l1, l2, phi)."""
    lam = np.linspace(s_min ** 2, s_max ** 2, n_eig)
    phi = np.linspace(0.0, np.pi / 2, n_ang, endpoint=False)
    params = np.array(list(product(lam, lam, phi)))
    c, s = np.cos(params[:, 2]), np.sin(params[:, 2])
    rot = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)
    diag = np.zeros((len(params), 2, 2))
    diag[:, 0, 0], diag[:, 1, 1] = params[:, 0], params[:, 1]
    return rot @ diag @ np.swapaxes(rot, 1, 2), params


def lipschitz_estimate(a: np.ndarray, beta: np.ndarray, neighbour_pairs: list[tuple[int, int]]) -> float:
    """Max of |beta(a_i) - beta(a_j)| / |a_i - a_j|_F over neighbouring grid pairs."""
    ratios = []
    for i, j in neighbour_pairs:
        da = np.linalg.norm(a[i] - a[j])
        if da > 1e-14:
            ratios.append(np.linalg.norm(beta[i] - beta[j]) / da)
    return float(max(ratios))


def neighbour_pairs_d2(n_eig: int, n_ang: int) -> list[tuple[int, int]]:
    """Index pairs adjacent along each axis of the (l1, l2, phi) grid of grid_C_d2 (angle wraps)."""
    idx = lambda i, j, k: (i * n_eig + j) * n_ang + k
    pairs = []
    for i, j, k in product(range(n_eig), range(n_eig), range(n_ang)):
        if i + 1 < n_eig:
            pairs.append((idx(i, j, k), idx(i + 1, j, k)))
        if j + 1 < n_eig:
            pairs.append((idx(i, j, k), idx(i, j + 1, k)))
        pairs.append((idx(i, j, k), idx(i, j, (k + 1) % n_ang)))
    return pairs
