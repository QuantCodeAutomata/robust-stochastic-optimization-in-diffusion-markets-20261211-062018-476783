"""Experiment parameters (module-level constants), grouped by experiment.

Every value is either taken from the paper or is a numerical choice that the
paper does not specify (marked "not specified in the paper").
"""

import math

# ---------------------------------------------------------------- Common market
R = 0.03  # risk-free rate r (per year); paper Sec. 2 leaves it free, value chosen
MU_MIN = 0.06  # lower drift bound of Theta (per year); not specified in the paper
MU_MAX = 0.12  # upper drift bound of Theta (per year); not specified in the paper
SIGMA_MIN = 0.15  # lower volatility bound of Theta (per year); not specified in the paper
SIGMA_MAX = 0.35  # upper volatility bound of Theta (per year); not specified in the paper
KAPPA_STAR = (MU_MIN - R) / SIGMA_MAX  # kappa*, d=1 box case, eq. (2.1) and Sec. 3
SEED = 20261211  # master random seed; not specified in the paper

# ---------------------------------------------------------------- Experiment 1
EXP1_N_SOBOL_LOG2 = 17  # 2^17 = 131072 Sobol draws (>= 1e5) from Theta; Sec. 3 statistical check
EXP1_GRID_D1 = 401  # grid points of a in C for d = 1; numerical choice
EXP1_GRID_D2_EIG = 9  # grid points per eigenvalue of a in C (d = 2); numerical choice
EXP1_GRID_D2_ANGLE = 9  # grid points of the eigenvector rotation angle in [0, pi/2); numerical choice
EXP1_N_SLICE_SAMPLES = 400  # samples v in K(a) for the D(a)-membership check, eq. (3.5)
EXP1_TOL_IDENTITY = 1e-8  # tolerance for algebraic identities; Sec. 3 verification target
EXP1_N_STARTS_D2 = 40  # multi-start local optimisations for eq. (2.1) with d = 2
EXP1_BOOTSTRAP = 2000  # bootstrap replications for the confidence interval of margins
EXP1_CI_LEVEL = 0.95  # confidence level of the margin intervals

# ---------------------------------------------------------------- Experiment 2
EXP2_DT_RUN = 1.0 / 2520.0  # time step (years) of the main run; not specified in the paper
EXP2_DT_FINE = 1.0 / 5040.0  # finer step for the discretisation study
EXP2_HORIZONS_RUN = (0.5, 1.0, 2.0)  # horizons T (years)
EXP2_N_PATHS_PAPER = 10000  # paths per law
EXP2_N_PATHS_RUN = 10000  # executed paths per law
EXP2_N_RANGE = (2, 3, 4, 5, 6, 7)  # partition resolutions n, thresholds 2^-n (Lemma 3.4)
EXP2_VOL_WINDOW = 0.02  # differencing window (years) of the volatility aggregator, Lemma 3.2; not specified
EXP2_SWITCH_RATE = 5.0  # switching rate (per year) of the Markov-modulated law
EXP2_SIN_MU = 0.09  # constant drift of the sinusoidal-volatility law
EXP2_CONST_GRID_MU = (0.06, 0.09, 0.12)  # drifts of the constant laws
EXP2_CONST_GRID_SIGMA = (0.15, 0.25, 0.35)  # volatilities of the constant laws
EXP2_CHUNK = 500  # paths simulated per chunk (memory control)
EXP2_DT_REFINE = (1.0 / 630.0, 1.0 / 1260.0, 1.0 / 2520.0, 1.0 / 5040.0)  # steps of the discretisation study (Step 10); window scales with sqrt(dt)
EXP2_FINE_PATHS = 2000  # paths per law for the dt-refinement study
EXP2_FINE_HORIZON = 1.0  # horizon of the dt-refinement study

# ---------------------------------------------------------------- Experiment 3
EXP3_DT = 1.0 / 1000.0  # time step (years); spec: dt <= 1/1000
EXP3_DT_REFINE = (1.0 / 100.0, 1.0 / 250.0, 1.0 / 500.0, 1.0 / 1000.0)  # dt-refinement table
EXP3_N_PATHS_PAPER = 100000  # paired paths per configuration
EXP3_N_PATHS_RUN = 100000  # executed paired paths per configuration
EXP3_HORIZONS = (1.0, 5.0, 10.0)  # horizons T (years)
EXP3_RHOS = (0.0, 0.02, 0.05)  # discount rates rho in f(t,y) = (rho - r) y
EXP3_Y0 = (0.5, 1.0, 2.0)  # initial dual values y*
EXP3_CHUNK = 5000  # paths per chunk
EXP3_VOL_WINDOW = 0.02  # differencing window (years) of the aggregator
EXP3_TOL = 1e-12  # tolerance in the dominance test Y_t <= Ybar_t + tol (relative)
EXP3_KS_ALPHA = 0.05  # significance level of the two-sample KS tests
EXP3_SWITCH_RATE = 5.0  # switching rate of the Markov law (per year)
EXP3_MAIN_HORIZON = 1.0  # horizon of the full 10^5-path configuration grid
EXP3_IDENTITY_PATHS = 2000  # paths used for the transform-identity check
EXP3_CONST_MU = (0.06, 0.075, 0.09, 0.105, 0.12)  # drift grid of constant laws
EXP3_CONST_SIGMA = (0.15, 0.20, 0.25, 0.30, 0.35)  # volatility grid of constant laws

EXP3_ORACLE_PATHS = 10000  # paths for the oracle-coefficient (q = beta(sigma^2)) runs; not specified in the paper
EXP3_LONG_LAWS = ((0.06, 0.35), (0.12, 0.15), (0.09, 0.25), (0.12, 0.35))  # constant laws run at T = 5, 10 (plus Markov law)
EXP3_LONG_PATHS_RUN = 100000  # paths per law at T = 5, 10
EXP3_LONG_CHUNK = 500  # paths per chunk at T = 5, 10 (memory control)
EXP3_REFINE_PATHS = 2000  # paths per law in the dt-refinement and transform-identity tables

# ---------------------------------------------------------------- Experiment 4
EXP4_DELTA = 0.3  # shortfall fraction delta, L(h) = delta h, D = 1 (Sec. 4.1)
EXP4_GAMMA = 0.4  # power-utility exponent of the discounted regime
EXP4_RHO = 0.03  # discount rate of the discounted regime
EXP4_GAMMA_UNDISC = -1.0  # exponent of the bounded-above power utility for rho = 0
EXP4_RHO_UNDISC = 0.0  # no discounting
EXP4_H0 = 1.0  # initial habit h
EXP4_X0 = 20.0  # initial wealth x > l(h)/r = 10
EXP4_DT = 1.0 / 200.0  # time step (years) of the strategy simulation; not specified in the paper
EXP4_T_MAX_DISC = 60.0  # truncation horizon (years), rho = 0.03
EXP4_T_MAX_UNDISC = 60.0  # truncation horizon (years), rho = 0
EXP4_N_PATHS_PAPER = 100000  # paths per law
EXP4_N_PATHS_RUN = 40000  # executed paths per law
EXP4_CHUNK = 1000  # paths per chunk
EXP4_VOL_WINDOW = 0.5  # differencing window (years) of the volatility aggregator, Lemma 3.2; not specified in the paper
EXP4_ETA_MIN = 1e-3  # lower end of the eta = y h^(1-gamma) grid for the dual value
EXP4_ETA_MAX = 1e3  # upper end of the eta grid
EXP4_N_ETA = 4001  # eta grid points of the finite-difference check
EXP4_SWITCH_RATE = 5.0  # switching rate of the Markov law
EXP4_CONST_MU = (0.06, 0.09, 0.12)  # drifts of the constant test laws
EXP4_CONST_SIGMA = (0.15, 0.25, 0.35)  # volatilities of the constant test laws
EXP4_ORDERING_TOL = 1e-9  # relative tolerance in the pathwise ordering checks

LOG4 = math.log(4.0)  # theoretical decay rate of the L2 error in n, eq. (3.27)
EXP4_ORACLE_LAWS = ((0.06, 0.35), (0.12, 0.15))  # constant laws also run with exact coefficients q = beta(sigma^2) (plus the Markov law)
EXP4_AUX_SEED_OFFSET = 4000  # seed offset of the experiment-4 random streams; not specified in the paper
EXP4_X_FLOOR_TOL = 1e-9  # tolerance of the pathwise ordering and admissibility checks
EXP4_ODE_CHECK_POINTS = 400  # points at which the dual ODE and boundary residuals are evaluated
EXP4_Y_GRID = 20001  # points of the log-spaced y grid for the Legendre minimisation of eq. (4.5)
EXP4_TEST_XH = ((20.0, 1.0), (40.0, 2.0), (15.0, 1.0), (30.0, 1.0))  # (x, h) pairs of the deterministic identity (4.5)
