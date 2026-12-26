"""Long-only portfolio with the largest expected log return (07.05-Portfolio-Optimization).

The log return is approximated by mean - variance / 2, and the variance has an
upper bound. Synthetic prices replace the downloaded ones.
"""

import gamspy as gp
from _markowitz import DAYS, SCALE, Markowitz

LARGEST_VARIANCE = 0.0005 / DAYS**0.5


def solve():
    model = Markowitz()
    n = model.n
    limit = gp.Equation(model.m, "limit", definition=model.risk <= SCALE * LARGEST_VARIANCE)
    log_return = SCALE * gp.Sum(n, model.rate[n] * model.w[n]) - 0.5 * model.risk
    portfolio = model.solve([limit], sense="max", objective=log_return)
    return {
        "objective": portfolio["return"] - 0.5 * portfolio["stdev"] ** 2,
        "return": portfolio["return"],
        "stdev": portfolio["stdev"],
        "w": portfolio["w"].tolist(),
    }


if __name__ == "__main__":
    print(solve())
