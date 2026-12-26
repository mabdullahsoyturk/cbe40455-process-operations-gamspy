"""Trade-off between return and risk of long-only portfolios (07.05-Portfolio-Optimization).

Every twelfth point of the notebook's scan over the return is solved: without and
with a risk-free asset, and with at most 20% in one asset (second exercise). A
point without a feasible portfolio is None. Synthetic prices replace the
downloaded ones.
"""

import gamspy as gp
import numpy as np
from _markowitz import DAYS, Markowitz

RISK_FREE = 0.01 / DAYS


def scan(targets, risk_free=None, largest=None):
    model = Markowitz(largest=largest)
    target = gp.Parameter(model.m, "target")
    earned = gp.Sum(model.n, model.rate[model.n] * model.w[model.n])
    if risk_free is not None:
        model.cash.lo[...] = -gp.SpecialValues.POSINF
        model.cash.up[...] = gp.SpecialValues.POSINF
        earned = earned + risk_free * model.cash
    reward = gp.Equation(model.m, "reward", definition=1000 * earned == 1000 * target)
    stdev = []
    for value in targets:
        target[...] = value
        portfolio = model.solve([reward])
        stdev.append(portfolio and portfolio["stdev"])
    return stdev


def solve():
    mean = Markowitz().mean
    every = slice(None, None, 12)
    targets = np.linspace(mean.min(), 3 * mean.max(), 100)[every]
    with_cash = np.linspace(min(RISK_FREE, mean.min()), 1.5 * mean.max(), 100)[every]
    return {
        "targets": targets.tolist(),
        "stdev": scan(targets),
        "targets_risk_free": with_cash.tolist(),
        "stdev_risk_free": scan(with_cash, risk_free=RISK_FREE),
        "stdev_20_percent": scan(targets, largest=0.2),
    }


if __name__ == "__main__":
    print(solve())
