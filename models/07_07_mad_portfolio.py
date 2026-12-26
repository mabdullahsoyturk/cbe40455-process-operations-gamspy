"""MAD portfolio, and the MAD portfolio with the largest return (07.07-MAD-Portfolio-Optimization).

The first model minimises the mean absolute deviation of the daily log returns with
a non-negative mean return. The second one (Problem 1 of the notebook) maximises
the return among the portfolios with the smallest deviation of all. Synthetic
prices replace the downloaded ones.
"""

import gamspy as gp
import numpy as np
from _mad import Mad
from _prices import load


def solve():
    names, prices = load()
    returns = np.diff(np.log(prices), axis=0)
    model = Mad(names, returns, returns.mean(axis=0))
    m = model.m
    enough = gp.Equation(m, "enough", definition=model.reward >= 0)
    mad = model.solve(enough, "min", model.mad)
    w = model.w.toDict()

    unlimited = gp.Equation(m, "unlimited", definition=model.reward >= -1)
    smallest = model.solve(unlimited, "min", model.mad)
    fixed = gp.Equation(m, "fixed", definition=1000 * model.mad == 1000 * smallest)
    dominating = model.solve(fixed, "max", 1 * model.reward)
    return {"objective": mad, "w": w, "smallest_mad": smallest, "dominating_return": dominating}


if __name__ == "__main__":
    print(solve())
