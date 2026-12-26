"""European call, European put and American put on a binomial tree (07.03-Binomial-Model-for-Pricing-Options).

The price of each option is the cost of the cheapest self-financing portfolio of
stock and bonds that covers the payoff. The drift and volatility are the values
that the notebook estimates from 18 months of prices of the stock T.
"""

import math

import gamspy as gp
from _binomial import cheapest, portfolio, tree

NU, SIGMA = -0.00010959, 0.01012156  # daily log returns
START = 36.0  # stock price; the notebook does not print the price it downloaded
STRIKE = 36
RATE = 0.030 / 12  # per period
DAYS, PERIODS = 21, 5


def solve():
    m = gp.Container()
    jump = math.sqrt(DAYS * SIGMA**2 + (NU * DAYS) ** 2)
    t = tree(m, START, math.exp(jump), math.exp(-jump), PERIODS)
    value, equations = portfolio(m, t, RATE)
    k, s = t.k, t.s
    payoff = gp.Parameter(m, "payoff", domain=[k, s])
    due = gp.Set(m, "due", domain=[k, s], description="nodes where the option can be exercised")
    cover = gp.Equation(m, "cover", domain=[k, s])
    cover[due[k, s]] = value[k, s] >= payoff[k, s]
    results = {}
    call = gp.math.Max(0, t.price[k, s] - STRIKE)
    put = gp.math.Max(0, STRIKE - t.price[k, s])
    for name, exercise, first_period in (
        ("european_call", call, PERIODS),
        ("european_put", put, PERIODS),
        ("american_put", put, 0),
    ):
        payoff[t.node[k, s]] = exercise
        due[k, s] = t.node[k, s] & (gp.Ord(k) > first_period)
        results[name] = cheapest(m, value, [*equations, cover])
    return results


if __name__ == "__main__":
    print(solve())
