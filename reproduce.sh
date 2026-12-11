#!/usr/bin/env bash
# Runs the tests and all four experiments in the executed configuration.
# Paper-sized exp4 path counts: python -m exp.exp4 --full
set -e
python -m pytest -q
python -m exp.exp1
python -m exp.exp2
python -m exp.exp3
python -m exp.exp4
