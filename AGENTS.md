# Guide for coding agents

Implements numerical checks of Kim & Wong, "Robust Stochastic Optimization in Diffusion Markets"
(arXiv:2612.16151v1): Lemma 3.1 (beta-map), Lemmas 3.2-3.4 (pathwise aggregation), Lemma 3.6
(dual comparison) and Theorem 4.2 (shortfall-aversion application). Synthetic data only.

## Layout
- `src/` flat library modules: `robust_geometry.py` (Theta, worst case, beta), `aggregation.py`
  (volatility aggregator, partitions, approximants), `dual.py` (Y, Ybar, E processes),
  `shortfall.py` (preferences, dual ODE/Legendre values), `shortfall_sim.py` (strategy simulation),
  `config.py` (all parameters, module-level).
- `data/generate_synthetic.py` synthetic price paths. No market data, no API keys.
- `exp/exp1..exp4.py` experiments, run from the repository root as `python -m exp.<name>`.
- `tests/` pytest tests. `results/` aggregate tables, metrics and static plots only, plus `RESULTS.md`.

## Commands
- Setup: `pip install -r requirements.txt`
- Tests: `python -m pytest` (`python -m pytest -m "not market_data"` is equivalent; no market-data tests exist)
- Experiments: `python -m exp.exp1`, `exp2`, `exp3`, `exp4`; paper-sized path counts: `python -m exp.exp4 --full`
- Everything: `bash reproduce.sh`

## Conventions
- Parameters only in `src/config.py` (paper value and executed value as adjacent variables where reduced).
- Data only through `data/`; never commit time series (date/bar-indexed), caches or `.html`.
- Experiment commands overwrite files in `results/`; after a rerun, check and update the numbers and
  verdicts in `results/RESULTS.md` by hand.
