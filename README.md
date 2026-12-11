# Robust Stochastic Optimization in Diffusion Markets

Replication of numerical checks for **"Robust Stochastic Optimization in Diffusion Markets"**
by Jaehyun Kim and Hoi Ying Wong (arXiv:2612.16151v1, q-fin.MF).

The paper treats robust utility maximisation under joint drift-and-volatility uncertainty
`Theta` (a non-dominated family of laws). It identifies the worst-case constant-coefficient model
`(mu*, sigma*)` (eq. (2.1)), builds a continuous map `beta` (Lemma 3.1), aggregates volatility and
stochastic integrals pathwise (Lemmas 3.2-3.4), compares the robust dual process with its
unpenalised counterpart (Lemma 3.6) and applies the theory to consumption-investment with
shortfall aversion (Theorem 4.2, Sec. 4.1). The paper reports no numerical tables; the experiments
verify its identities, inequalities and rates on synthetic inputs (no market data is used).

## Experiments

| Module | Content | Paper reference |
|---|---|---|
| `exp/exp1.py` | Worst-case model, sets `C, B(a), K(a)`, minimal-norm point `p(a)`, map `beta` (d=1, d=2) | Sec. 2, Lemma 3.1 |
| `exp/exp2.py` | Pathwise aggregator of volatility and integrals, 4^-n rate | Lemmas 3.2-3.4, eq. (3.27) |
| `exp/exp3.py` | Pathwise dominance `Y <= Ybar^P`, transform identity, auxiliary-law check | Lemma 3.6, eqs. (3.42)-(3.44), (4.4) |
| `exp/exp4.py` | Robust value equality, saddle point, proof orderings, two discounting regimes | Theorem 4.2, eqs. (4.5)-(4.12) |

Parameters live in `src/config.py`; synthetic path generation in `data/generate_synthetic.py`.

## Usage

```bash
pip install -r requirements.txt
python -m pytest -q
python -m exp.exp1
python -m exp.exp2            # paper-sized configuration
python -m exp.exp3            # paper-sized configuration
python -m exp.exp4            # reduced path count (see results/RESULTS.md)
python -m exp.exp4 --full     # paper path count per law
bash reproduce.sh             # tests and all experiments
```

Outputs (aggregate tables, metrics, static plots) are written to `results/`; findings, deviations and
verdicts are in `results/RESULTS.md`.
