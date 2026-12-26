"""Share of the wealth to bet for the fastest growth (07.08-Log-Optimal-Growth-and-the-Kelly-Criterion).

A bet pays b times the stake with probability p and is lost otherwise. The first
result is the even bet (b = 1) for the 50 probabilities of the notebook, solved as
one separable model; the second one is a bet with other odds.
"""

import gamspy as gp
import gamspy.math as gpm
import numpy as np


def bet(probabilities, odds):
    """Optimal shares and growth rates per round."""
    m = gp.Container()
    i = gp.Set(m, "i", records=range(len(probabilities)))
    p = gp.Parameter(m, "p", domain=i, records=np.array(probabilities))
    alpha = gp.Variable(m, "alpha", type="positive", domain=i, description="share of the wealth")
    alpha.up[i] = 0.9999
    growth = p[i] * gpm.log(1 + odds * alpha[i]) + (1 - p[i]) * gpm.log(1 - alpha[i])
    model = gp.Model(m, "kelly", problem="NLP", sense="max", objective=gp.Sum(i, growth))
    model.solve(solver="conopt")
    assert model.status == gp.ModelStatus.OptimalLocal
    share = alpha.toDense()
    rate = [q * np.log1p(odds * a) + (1 - q) * np.log1p(-a) for q, a in zip(probabilities, share)]
    return share.tolist(), [float(r) for r in rate]


def solve():
    alpha, growth = bet(np.linspace(0.001, 0.999), odds=1)
    other_alpha, _ = bet([0.4], odds=2)
    return {"alpha": alpha, "growth": growth, "alpha_odds_2": other_alpha[0]}


if __name__ == "__main__":
    print(solve())
