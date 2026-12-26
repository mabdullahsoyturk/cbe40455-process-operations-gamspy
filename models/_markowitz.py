"""Mean-variance portfolio model used by the files 07_05_*."""

import gamspy as gp
import numpy as np
from _prices import load

DAYS = 252  # trading days per year
SCALE = 1e4  # daily variances are of the order of 1e-4


class Markowitz:
    """Weights `w` (and `cash` at the risk-free rate) with daily means and covariances of the synthetic prices."""

    def __init__(self, long_only=True, largest=None):
        names, prices = load()
        returns = prices[1:] / prices[:-1] - 1
        self.mean, self.cov = returns.mean(axis=0), np.cov(returns.T)
        m = self.m = gp.Container()
        n = self.n = gp.Set(m, "n", records=names, description="assets")
        k = gp.Alias(m, "k", n)
        self.rate = gp.Parameter(m, "rate", domain=n, records=self.mean)
        cov = gp.Parameter(m, "cov", domain=[n, k], records=SCALE * self.cov)
        self.w = gp.Variable(m, "w", type="positive" if long_only else "free", domain=n, description="weights")
        self.cash = gp.Variable(m, "cash", description="weight of the risk-free asset")
        if largest is not None:
            self.w.up[n] = largest
        self.cash.fx[...] = 0
        self.budget = gp.Equation(m, "budget", definition=gp.Sum(n, self.w[n]) + self.cash == 1)
        self.risk = gp.Sum([n, k], self.w[n] * cov[n, k] * self.w[k])

    def solve(self, equations=(), sense="min", objective=None, problem="QCP"):
        """Optimal portfolio, or None if there is no feasible one."""
        model = gp.Model(
            self.m,
            "markowitz",
            equations=[self.budget, *equations],
            problem=problem,
            sense=sense,
            objective=self.risk if objective is None else objective,
        )
        model.solve(solver="cplex", solver_options={"barqcpepcomp": 1e-11, "barepcomp": 1e-12})
        if model.status.name.startswith("Infeasible"):
            return None
        assert model.status == gp.ModelStatus.OptimalGlobal, model.status
        w = self.w.toDense()
        return {
            "return": float(self.mean @ w),
            "stdev": float(np.sqrt(w @ self.cov @ w)),
            "cash": float(self.cash.toValue()),
            "w": w,
        }
