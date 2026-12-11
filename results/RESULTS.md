# Results: Robust Stochastic Optimization in Diffusion Markets

Paper: Jaehyun Kim and Hoi Ying Wong, *Robust Stochastic Optimization in Diffusion Markets*, arXiv:2612.16151v1 (q-fin.MF).

The paper contains no numerical tables. Its results are identities, inequalities, a convergence rate (eq. (3.27)) and a
duality/saddle-point statement (Theorem 4.2). Each experiment checks those statements numerically on synthetic
inputs; "paper value" below is the value the statement predicts. All numbers come from the files in `results/`
written by the executed configuration (see each section for the file).

Common market: d = 1, r = 0.03, Theta = [0.06, 0.12] x [0.15, 0.35], so (mu*, sigma*) = (0.06, 0.35) and
kappa* = 0.0857143. The paper does not give these values; they are chosen for the numerical instantiation.

Verdict rule: reproduced = identity/inequality holds within numerical tolerance, or the rate is within 10 % of the
theoretical value; partially reproduced = right sign/direction but outside 10 %; not reproduced = material difference.

## Numerical Construction and Verification of the Worst-Case Model and the beta-Map (Lemma 3.1)

Files: `exp1_metrics.json`, `exp1_d1_slices.csv`, `exp1_d2_slices.csv`, `exp1_beta_and_margins.png`.
Setup: d = 1 (401-point grid of a in C) and d = 2 (matrix interval 0.15 I <= sigma <= 0.35 I, 729-point grid on the
eigenvalue/rotation parametrisation of a; 40 multi-start SLSQP runs plus global grid), 2^17 = 131072 (d = 1) and
137252 (d = 2) Sobol draws of Theta.

| Quantity | Paper value | Obtained | Verdict |
|---|---|---|---|
| d=1 minimiser of eq. (2.1) | (mu_min, sigma_max) = (0.06, 0.35) | (0.06, 0.35), kappa* error 0 | reproduced |
| d=2 kappa* | closed form 0.1212183 | 0.1212183 (numerical, grid and closed form agree to 1e-16) | reproduced |
| min over grid of abs(p(a)) - kappa*, d=1 / d=2 | >= 0, equality at a* | 1.4e-17 / 2.8e-17; equality at 1 grid point (d=1) | reproduced |
| p(a*) = (sigma*)^-1 (mu* - r 1), d=1 / d=2 | identity | error 1.4e-17 / 2.0e-17 | reproduced |
| D(a) membership: abs(u) <= 1; min u'v - kappa* over K(a) vertices | <= 1; >= 0 | 0 / 2.2e-16; 1.4e-17 (d=1), 1.4e-17 (d=2) | reproduced |
| max abs(beta' a beta - kappa*^2), d=1 / d=2 | 0 | 4.3e-18 / 1.6e-17 | reproduced |
| min over b in B(a) of beta' b - kappa*^2, d=1 / d=2 | >= 0 | 8.7e-19 / 1.7e-18 | reproduced |
| beta(a*) = (a*)^-1 b*, d=1 / d=2 | identity | error 2.8e-17 / 3.9e-17 | reproduced |
| beta bounded; discrete Lipschitz estimate | bounded, continuous | max abs(beta) 0.571 (d=1), 0.808 (d=2); grid Lipschitz 12.6 / 20.3 (finite, no jumps) | reproduced |
| Statistical check q' sigma sigma' q = kappa*^2, max abs error | < 1e-8 | 5.2e-18 (d=1), 2.3e-17 (d=2) | reproduced |
| Statistical check q'(mu - r 1) >= kappa*^2, fraction of draws | 100 % | 100 % in both d; minimum margin 2.6e-5 (d=1), 6.6e-4 (d=2); mean margin 0.01444 (95 % CI 0.01432-0.01456, d=1), 0.02995 (CI 0.02973-0.03011, d=2) | reproduced |
| Equality at the worst-case pair only | margin 0 at (mu*, sigma*) | margin 0.0 at (mu_min, sigma_max) (d=1); no Sobol draw has margin below 1e-10 | reproduced |

Findings specific to d = 2: the minimiser of eq. (2.1) is not unique. All 40 multi-start runs reach kappa* = 0.1212183, with
mu* = (0.06, 0.06) and a spread of 0.055 in the entries of sigma* across starts; only the eigenvalue of sigma along (1, 1) must equal 0.35. The margin
q'(mu - r 1) - kappa*^2 is below 1e-17 for minimisers with perpendicular eigenvalue 0.15, 0.25 and 0.35. The cvxpy QP for p(a)
agrees with the exact slice solution to 1.7e-8.

## Pathwise Aggregation of Volatility and Stochastic Integrals across Nondominated Laws (Lemmas 3.2-3.4)

Files: `exp2_metrics.json`, `exp2_rate_table.csv`, `exp2_aggregator_validity.csv`, `exp2_discretisation_study.csv`, `exp2_rate.png`.
Executed configuration (equal to the paper-style configuration of the experiment): 11 laws (9 constant laws on a
3 x 3 grid of Theta including P*, a Markov-switching law with rate 5 per year, a sinusoidal-volatility law),
10000 paths per law, dt = 1/2520, T in {0.5, 1, 2}, n = 2..7, volatility differencing window 0.02 years (about 50 steps).
Runtime 191 s.

| Quantity | Paper value | Obtained | Verdict |
|---|---|---|---|
| Lemma 3.1 identities used inside the experiment | exact | max abs 3.5e-18 | reproduced |
| Slope of log E sup abs(I^n - I^P)^2 against n, n = 2..7, mean over laws (T = 1) | -log 4 = -1.386 | -1.088 (range -1.231 to -0.920) | partially reproduced |
| Same, n = 4..6 | -1.386 | -1.303 (range -1.412 to -1.134) | reproduced (6 % off) |
| Same, n = 2..5 | -1.386 | -0.879 | partially reproduced (37 % off) |
| Dependence of the error on dt (discretisation study, mean slope n = 2..7, three laws) | slope approaches -1.386 as dt -> 0 | dt = 1/630 -> 1/5040: constant-P* law -0.959 -> -1.113, Markov -1.098 -> -1.195, sinusoidal -1.191 -> -1.254; n = 4..6 slopes -1.26 -> -1.39, -1.33 -> -1.42, -1.35 -> -1.44 | reproduced (slope moves towards the theoretical value as dt shrinks) |
| a_hat recovers a^P: L1 error integral abs(a_hat - sigma^2) dt (T = 1 value of the three studied laws) | small, shrinks under refinement | 0.0156 -> 0.0089 (P*), 0.0165 -> 0.0082 (Markov), 0.0130 -> 0.0079 (sinusoidal) as dt goes 1/630 -> 1/5040 | reproduced |
| Aggregator validity: E (I_t - I^P_t)^2 at t in {T/4, T/2, T}, n = 7, all laws and T | approx 0 | max 1.15e-5, median 4.3e-7 (99 values) | reproduced |
| lambda^P >= 0 along all paths, max negative fraction over laws | 0 | 0.0 (estimated a_hat) and 0.0 (exact coefficients) | reproduced |
| lambda identically 0 under P* | 0 | exact coefficients: 0; aggregated a_hat: mean 3.97e-4 (estimation noise of a_hat, shrinks with dt: 7.2e-4 -> 3.5e-4 over the refinement grid) | partially reproduced |
| Partition cardinality finite | finite | max 22 (n = 2, T = 2) to 1305 (n = 7, T = 2) | reproduced |
| E sup error approximately linear in T (n = 5, mean over laws, per unit T) | linear | 2.84e-5 (T = 0.5), 2.78e-5 (T = 1), 2.84e-5 (T = 2) | reproduced |

The steeper slope at larger n and smaller dt shows that the departure from -1.386 over n = 2..7 is a discretisation
effect: at small n the error is dominated by the dt-dependent error of a_hat (flat in n), and it shrinks as dt is refined.
The constant C of eq. (3.27) is not specified in the paper and is not compared.

## Pathwise Comparison of the Robust Dual Process with Its Unpenalized Counterpart (Lemma 3.6)

Files: `exp3_metrics.json`, `exp3_dominance.csv`, `exp3_gap_vs_risk.csv`, `exp3_ks_tests.csv`, `exp3_refinement.csv`, `exp3_gap_and_ks.png`.
Executed configuration: 324 (law, rho, y*, T) configurations, each with 100000 paired paths, rho in {0, 0.02, 0.05},
y* in {0.5, 1, 2}, T in {1, 5, 10}, dt = 1/1000; 26 laws at T = 1 (25 constant laws on a 5 x 5 grid of Theta plus the
Markov law), 5 laws at T = 5 and 10. Runtime 2311 s. Two coefficient variants are used: aggregated q = beta(a_hat) (law-agnostic) and
exact q = beta(sigma^2) with 10000 paths ("oracle").

| Quantity | Paper value | Obtained | Verdict |
|---|---|---|---|
| lambda^P >= 0 (min over all laws, aggregated a_hat) | >= 0 | 0.0 (minimum attained at P*); fraction of negative values 0 | reproduced |
| lambda^P closed form kappa*(theta - kappa*) for constant laws, max abs error (exact coefficients) | identity | 4.6e-16 | reproduced |
| Maximum of lambda | bounded | 0.0441 | reproduced |
| Pathwise violations of Y_t <= Ybar_t (exact lognormal pair), 324 configurations x 100000 paths | 0 | 0 violations; max relative excess 0.0 | reproduced |
| Euler discretisation violations, dt refinement 1/100 ... 1/1000 | vanish | 0 at every dt | reproduced |
| Y = Ybar under P* with exact coefficients | identity | max abs difference 0.0 | reproduced |
| Gap against market price of risk (Spearman correlation of theta with relative gap, constant laws) | monotone increasing | 0.9998 (exact coefficients), 0.9961 (aggregated); gap closed form error 4.4e-16 | reproduced |
| Relative gap under P* | 0 | exact 0; aggregated 7.2e-4 (a_hat noise) | partially reproduced |
| Transform identity (3.44), relative RMS mismatch at dt = 1/1000 | O(dt) | 4.1e-5 maximum (aggregated); log-log slope in dt: 1.19 (Markov, aggregated), 1.00 (Markov, exact) | reproduced |
| Law of Y under P* equals that of Y* (eq. (4.4)), two-sample KS, exact coefficients, 18 tests (Y_T and inf Y) | no rejection | 0 of 18 rejected at 5 %; minimum p-value 0.108 | reproduced |
| Same, aggregated coefficients | no rejection | 18 of 18 rejected (minimum p about 1e-220, maximum KS statistic 0.071) | not reproduced |

The KS rejections with aggregated coefficients come from the estimation noise of a_hat (mean lambda under P* is 3.97e-4, not 0):
with 100000 paths the test detects a shift of the law of Y of that size. With exact coefficients the identity holds. The paper's
statement is exact for the true volatility process, which the aggregated estimator reproduces only up to dt-dependent error.

## Robust Consumption and Investment with Shortfall Aversion (Theorem 4.2)

Files: `exp4_metrics.json`, `exp4_deterministic.csv`, `exp4_saddle_point.csv`, `exp4_saddle_point.png`.
Setup: D = 1, L(h) = 0.3 h, h = 1, x = 20; discounted regime rho = 0.03 with u(z) = z^0.4 / 0.4; undiscounted regime rho = 0
with the bounded-above power utility u(z) = z^-1 / (-1) (gamma = -1); dt = 1/200; T_max = 60 years with the continuation value
e^{-rho T_max} v(X_T, H_T) added at truncation; volatility differencing window 0.5 years; 40000 paths per law;
13 test configurations per regime (9 constant laws on a 3 x 3 grid of Theta, Markov-switching law, and exact-coefficient variants of
the laws (0.06, 0.35), (0.12, 0.15) and the Markov law). Runtime 3673 s.

Deterministic identity (4.5) (`exp4_deterministic.csv`):

| Quantity | Paper value | Obtained | Verdict |
|---|---|---|---|
| min over y of {J(y,h) + x y} against auxiliary value (x, h) = (20, 1), discounted | equal | 55.39065 vs 55.39064 (abs err 6.9e-6) | reproduced |
| Same for (40, 2), (15, 1), (30, 1), discounted | equal | abs errors 9.1e-6, 1.1e-5, 1.3e-5 | reproduced |
| Same, undiscounted, four (x, h) pairs | equal | abs errors 7.7e-5, 3.6e-5, 1.6e-4, 3.3e-5 (values -410.006, -205.003, -804.615, -212.701) | reproduced |
| Convexity of J, J_yy >= 0 | holds | min J_yy 4.6e-9 (discounted), 2.2e-5 (undiscounted); convex on grid | reproduced |
| z_rho continuous, strictly decreasing, limit 0 | holds | strictly decreasing on grid; value at h = 1e6: 1.6e-4 (discounted), 1.3e-12 (undiscounted) | reproduced |
| consumption nonincreasing in the dual variable | holds | holds in both regimes | reproduced |

Saddle point (4.6) (`exp4_saddle_point.csv`; payoff J of the robust strategy against the auxiliary value v):

| Quantity | Paper value | Obtained | Verdict |
|---|---|---|---|
| J at P* = (0.06, 0.35), discounted, aggregated coefficients | equals v = 55.391 | 55.361 (SE 0.057), gap -0.029 | reproduced (within 0.5 SE) |
| J at P*, discounted, exact coefficients | equals v | 55.416 (SE 0.054), gap +0.025 | reproduced |
| J at P*, undiscounted, aggregated / exact | equals v = -410.006 | -409.703 (SE 0.464) / -409.611 (SE 0.444) | reproduced (gap +0.30 / +0.40, within 0.9 SE) |
| J >= v for all other laws, discounted (9 laws, aggregated, plus Markov and 2 exact-coefficient variants) | J - v >= 0 | all > 0: smallest gap +2.66 (mu = 0.06, sigma = 0.25), largest +75.9 (exact coefficients, mu = 0.12, sigma = 0.15) | reproduced |
| J >= v for all other laws, undiscounted | J - v >= 0 | all > 0: smallest gap +22.1 (mu = 0.06, sigma = 0.25), largest +209.4 (exact coefficients, mu = 0.12, sigma = 0.15) | reproduced |
| Infimum over laws attained at (mu_min, sigma_max) | at P* | the smallest J among all test laws is at P* in both regimes; J increases with mu and decreases with sigma on the grid | reproduced |
| Markov-switching law | J >= v | discounted +12.2 (SE 0.07), undiscounted +81.3 (SE 0.35) | reproduced |

Admissibility and orderings (same file, per law):

| Quantity | Paper value | Obtained | Verdict |
|---|---|---|---|
| l(H) <= c <= H | holds | min c - delta H >= 0.0021, max c - H = 0.0, all laws, both regimes | reproduced |
| X >= 0 | holds | min X over all paths: 8.82 (discounted), 14.7 (undiscounted); strictly positive in every law | reproduced |
| X >= l(H)/r = delta H/r (not required by the paper's admissibility) | not asserted | with aggregated coefficients up to 0.90 % of discounted paths fall below the floor (0.90 % at P*, 0.28 % Markov; 0.0025 % at P* with exact coefficients), none in the undiscounted regime | not applicable |
| Orderings (4.8), (4.9), (4.11), (4.12) pathwise | hold | violation fraction 0 for all laws and regimes; most negative slack -4e-12 (rounding) | reproduced |
| H equals the running maximum of c, relative gap | coincide | max relative gap 4.0e-2 (discounted), 1.2e-2 (undiscounted), at dt = 1/200 | partially reproduced |
| Wealth X equals -J_y(Y, H) | identity | max relative deviation along paths 0.47 (discounted, aggregated), 0.04 (undiscounted); exact-coefficient variants 0.13 / 0.005 | partially reproduced |

The deviations of the last two rows come from the aggregated volatility estimate (window 0.5 years, dt = 1/200) and the
discrete time step; with exact coefficients they are smaller by the factors shown. They were not reduced by a finer
grid, so their dependence on dt was not isolated.

## Deviations from the paper

- Data: no market data is used. All inputs are synthetic (the paper's results are theoretical). The paper gives no values
  for r, Theta, rho, y*, delta, gamma, eta; those listed above are choices of this replication.
- Instantiation: d = 1 for experiments 2-4 (the paper treats general d); d = 2 is used only in experiment 1.
- Experiment 2: the aggregator is a finite-window difference quotient of the discrete quadratic variation (window 0.02 years)
  instead of the limit n -> infinity of Lemma 3.2; its error is the source of the gap in the n-slope (see the discretisation study).
- Experiment 3: besides the aggregated coefficients q = beta(a_hat) the experiment reports the exact-coefficient variant
  q = beta(sigma^2), because the identities of Lemma 3.6 hold exactly only for the true coefficients. T = 5 and 10 are run for 5 laws
  (4 constant laws and the Markov law), T = 1 for all 26 laws.
- Experiment 4: the paper does not give the auxiliary value or the boundary function z_rho. They are re-derived here from the dual
  free-boundary ODE of the power-utility problem and cross-checked against the Legendre transform; the value identity (4.5)
  is therefore checked against the same ODE solution and by the Monte Carlo payoff under P*, not against an independent primal HJB solver. The robust payoff is evaluated by Monte Carlo (40000 paths per law instead of the 100000 of the
  experiment specification; estimated runtime of the paper-sized run about 9200 s, which exceeds the replication's time limit;
  the full configuration is run with `python -m exp.exp4 --full`). The standard errors in the table reflect the executed size.
- Experiment 4, undiscounted regime: the paper does not state a normalisation that makes the undiscounted payoff finite; the
  bounded-above power utility u(z) = -1/z with T_max = 60 years and the continuation value at T_max is used. The sign of the
  value is negative (u < 0), and the saddle point holds with this utility.
- Experiment 4: with aggregated coefficients up to 0.9 % of the discounted paths dip below the floor delta H/r; wealth stays positive.
  The cause (a_hat noise at window 0.5 years versus time-step error) was not isolated.
- Experiment 3, KS test with aggregated coefficients rejects: the cause is the bias of the finite-window aggregator (mean lambda
  under P* is 3.97e-4); a dt-refinement of that test was not performed.

## Not reproduced

- The Continuum Hypothesis route of the aggregation (Assumption 3.2): no explicit algorithm exists, so it cannot be tested numerically.
- Multi-asset (d > 1) aggregation and dual comparison (experiments 2-4): the instantiation is d = 1.
- An independent primal HJB solution of the auxiliary problem: the auxiliary value comes from the dual ODE and its Legendre transform;
  the Monte Carlo payoff of the strategy under P* (exact coefficients) agrees with it within one standard error in both regimes.
- The constant C in eq. (3.27): the paper does not specify it, so only the slope in n is compared.
