"""Log-optimal portfolios for three examples (07.09-Log-Optimal-Portfolios).

A favourable even bet; a betting wheel with three sectors (bets on all sectors,
and on the first sector only, as plotted in the notebook); and a stock with a
risk-free bond in continuous time.
"""

import gamspy as gp
import gamspy.math as gpm

SECTORS = {"one": (1 / 2, 3), "two": (1 / 3, 2), "three": (1 / 6, 6)}  # probability, payoff per unit bet
RISK_FREE, DRIFT, SIGMA = 0.04, 0.08, 0.3


def game(outcomes, only=None):
    """Growth rate and stakes when every outcome pays a multiple of the stake on it."""
    m = gp.Container()
    i = gp.Set(m, "i", records=list(outcomes), description="outcomes")
    k = gp.Alias(m, "k", i)
    p = gp.Parameter(m, "p", domain=i, records=[(name, v[0]) for name, v in outcomes.items()])
    payoff = gp.Parameter(m, "payoff", domain=i, records=[(name, v[1]) for name, v in outcomes.items()])
    w = gp.Variable(m, "w", type="positive", domain=i, description="share of the wealth")
    w.up[i] = 1 if only is None else 0
    if only is not None:
        w.up[only] = 1
    wealth = gp.Variable(m, "wealth", type="positive", domain=i)
    wealth.lo[i] = 1e-6
    wealth.l[i] = 1
    result = gp.Equation(m, "result", domain=i)
    result[i] = wealth[i] == 1 - gp.Sum(k, w[k]) + payoff[i] * w[i]
    model = gp.Model(
        m, "game", equations=[result], problem="NLP", sense="max", objective=gp.Sum(i, p[i] * gpm.log(wealth[i]))
    )
    model.solve(solver="conopt")
    assert model.status == gp.ModelStatus.OptimalLocal
    return model.objective_value, w.toDict()


def stock_and_bond():
    m = gp.Container()
    w = gp.Variable(m, "w", description="share of the stock")
    growth = RISK_FREE + w * (DRIFT - RISK_FREE) - gpm.sqr(w * SIGMA) / 2
    model = gp.Model(m, "stock_and_bond", problem="QCP", sense="max", objective=growth)
    model.solve(solver="conopt")
    assert model.status == gp.ModelStatus.OptimalLocal
    return model.objective_value, float(w.toValue())


def solve():
    even_growth, even = game({"win": (0.5075, 2), "lose": (0.4925, 0)})
    wheel_growth, _ = game(SECTORS)
    first_growth, first = game(SECTORS, only="one")
    stock_growth, stock = stock_and_bond()
    return {
        "even_bet": {"growth": even_growth, "w": even["win"]},
        "wheel": {"growth": wheel_growth, "growth_first_sector": first_growth, "w_first_sector": first["one"]},
        "stock_and_bond": {"growth": stock_growth, "w": stock, "sigma": stock * SIGMA},
    }


if __name__ == "__main__":
    print(solve())
