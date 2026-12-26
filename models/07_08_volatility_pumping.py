"""Rebalancing between a volatile asset and cash (07.08-Log-Optimal-Growth-and-the-Kelly-Criterion; also in 07.09)."""

import math

import gamspy as gp
import gamspy.math as gpm

UP, DOWN = 1.059, 1 / 1.059  # payoffs of the asset
P = 0.54  # probability of the up state
CASH = math.exp(0.004)


def solve():
    m = gp.Container()
    alpha = gp.Variable(m, "alpha", type="positive", description="share of the asset")
    alpha.up[...] = 1
    growth = P * gpm.log(alpha * UP + (1 - alpha) * CASH) + (1 - P) * gpm.log(alpha * DOWN + (1 - alpha) * CASH)
    model = gp.Model(m, "pumping", problem="NLP", sense="max", objective=1000 * growth)
    model.solve(solver="conopt")
    assert model.status == gp.ModelStatus.OptimalLocal
    return {"objective": model.objective_value / 1000, "alpha": float(alpha.toValue())}


if __name__ == "__main__":
    print(solve())
