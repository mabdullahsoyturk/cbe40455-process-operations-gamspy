"""Exercise: stake with a limited risk of losing half of the capital (07.08-Log-Optimal-Growth-and-the-Kelly-Criterion).

40 rounds of an even bet that is won with probability 0.6. The stake maximises the
growth rate, but at most 5% of the games may end with less than half of the
capital. More wins are always better, so this is a condition on the 5% quantile of
the number of wins.
"""

import math

import gamspy as gp
import gamspy.math as gpm

ROUNDS, P, RISK = 40, 0.6, 0.05


def quantile():
    """Smallest number of wins whose cumulative probability reaches RISK."""
    total = 0
    for wins in range(ROUNDS + 1):
        total += math.comb(ROUNDS, wins) * P**wins * (1 - P) ** (ROUNDS - wins)
        if total >= RISK:
            return wins


def solve():
    wins = quantile()
    m = gp.Container()
    alpha = gp.Variable(m, "alpha", type="positive", description="share of the capital")
    alpha.up[...] = 0.99
    alpha.l[...] = 0.05
    floor = gp.Equation(m, "floor", description="wealth at the quantile")
    floor[...] = wins * gpm.log(1 + alpha) + (ROUNDS - wins) * gpm.log(1 - alpha) >= math.log(0.5)
    growth = P * gpm.log(1 + alpha) + (1 - P) * gpm.log(1 - alpha)
    model = gp.Model(m, "stake", equations=[floor], problem="NLP", sense="max", objective=growth)
    model.solve(solver="conopt")
    assert model.status == gp.ModelStatus.OptimalLocal
    return {"alpha": float(alpha.toValue()), "growth": model.objective_value}


if __name__ == "__main__":
    print(solve())
