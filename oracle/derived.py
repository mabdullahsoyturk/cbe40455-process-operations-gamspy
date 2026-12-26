"""Reference values that no notebook computes, obtained without GAMSPy.

The first two functions add the exercises to entries that run_reference.py
records from the notebook; the others return complete entries.
"""

import json
from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares, linprog, minimize
from scipy.stats import binom

DATA = Path(__file__).resolve().parent.parent / "data"
PRECISE = {"solver": "CLARABEL", "tol_gap_abs": 1e-14, "tol_gap_rel": 1e-12, "tol_feas": 1e-12}


TIGHT = [("atol=1e-6, rtol=1e-9", "atol=1e-14, rtol=1e-11, method='LSODA'")]


def entry(source, note, expected, **more):
    return {"source": f"notebooks/{source}.ipynb", "kind": "derived", "note": note, **more, "expected": expected}


def market():
    returns = pd.read_csv(DATA / "synthetic_prices.csv", index_col=0).pct_change().dropna()
    return returns.mean().to_numpy(), returns.cov().to_numpy()


def capped_minimum_variance(_):
    mean, cov = market()
    w = cp.Variable(len(mean))
    cp.Problem(cp.Minimize(1e4 * cp.quad_form(w, cov)), [cp.sum(w) == 1, w >= 0, w <= 0.2]).solve(**PRECISE)
    w = w.value
    result = {"return": float(252 * mean @ w), "stdev": float(np.sqrt(252 * w @ cov @ w)), "w": w.tolist()}
    return {"long_only_20_percent": result}


def capped_markowitz(_):
    mean, cov = market()
    stdev = []
    for target in np.linspace(mean.min(), 3 * mean.max(), 100)[::12]:
        w = cp.Variable(len(mean))
        limits = [cp.sum(w) == 1, 1e3 * mean @ w == 1e3 * target, w >= 0, w <= 0.2]
        problem = cp.Problem(cp.Minimize(1e4 * cp.quad_form(w, cov)), limits)
        problem.solve(**PRECISE)
        stdev.append(float(np.sqrt(w.value @ cov @ w.value)) if problem.status == "optimal" else None)
    return {"stdev_20_percent": stdev}


def seir(notebooks):
    from _notebook import run

    source = "02.02-Campus-SEIR-modeling"
    out = run(notebooks / f"{source}.ipynb", [2, (4, {"solve": "solve_model", "df": "df"})], TIGHT)
    expected = {}
    for lag, start in ((0, (7, 1e-6)), (1, (0.6, 3)), (2, (0.6, 3)), (3, (0.6, 3))):
        cases = out["df"]["new cases"].to_numpy()[: 15 - lag]

        def residuals(p, cases=cases):
            return out["solve"](np.arange(len(cases)), [p[0], np.exp(p[1])])[-1] - cases

        fit = least_squares(residuals, [start[0], np.log(start[1])], xtol=1e-13, ftol=1e-13, gtol=1e-13)
        beta, initial = float(fit.x[0]), float(np.exp(fit.x[1]))
        expected[f"lag_{lag}"] = {"sum_of_squares": 2 * fit.cost, "beta": beta, "I0": initial, "R0": beta * 8}
    return entry(
        source,
        "The simplex search of the notebook stops at beta = 5.28, before the minimum, and its absolute integration "
        "tolerance of 1e-6 is larger than the optimal I0. The reference minimises the residuals of the notebook's "
        "model with scipy.optimize.least_squares over beta and log(I0), with tighter integration tolerances.",
        expected,
        rtol=1e-4,
        atol=1e-9,
    )


def mad_program(mean, returns, floor=None, fixed_mad=None):
    """The linear program of 07.06 and 07.07 with columns w, y, z; returns MAD, return and weights.

    Minimises the MAD, or maximises the return if `fixed_mad` is given.
    """
    n, s = returns.shape
    mad, reward = np.r_[np.zeros(s), np.ones(2 * n) / n], np.r_[mean, np.zeros(2 * n)]
    a_eq = [np.block([mean - returns, np.eye(n), -np.eye(n)]), [np.r_[np.ones(s), np.zeros(2 * n)]]]
    b_eq = np.r_[np.zeros(n), 1]
    if fixed_mad is not None:
        a_eq, b_eq = [*a_eq, [1e3 * mad]], np.r_[b_eq, 1e3 * fixed_mad]
    bound = {} if floor is None else {"A_ub": [-reward], "b_ub": [-floor]}
    c = mad if fixed_mad is None else -reward
    x = linprog(c, A_eq=np.vstack(a_eq), b_eq=b_eq, method="highs", **bound).x
    return float(mad @ x), float(reward @ x), x[:s]


def mad_simulated(_):
    data = json.loads((DATA / "monthly_returns.json").read_text())
    mad, _, w = mad_program(np.array(data["mean"]), np.array(data["returns"]), floor=0.01)
    return entry(
        "07.06-Portfolio-Optimization-using-Mean-Absolute-Deviation",
        "The MathProg model draws random returns in every run and needs glpsol, which was not available. One draw is "
        "stored in data/; the same linear program was solved with scipy.optimize.linprog.",
        {
            "objective": mad,
            "w": dict(zip(data["stocks"], w.tolist())),
            "variance": float(w @ np.array(data["cov"]) @ w),
        },
    )


def mad_daily(_):
    prices = pd.read_csv(DATA / "synthetic_prices.csv", index_col=0)
    returns = np.log(prices).diff().dropna().to_numpy()
    mean = returns.mean(axis=0)
    mad, _, w = mad_program(mean, returns, floor=0)
    smallest, _, _ = mad_program(mean, returns)
    _, dominating, _ = mad_program(mean, returns, fixed_mad=smallest)
    return entry(
        "07.07-MAD-Portfolio-Optimization",
        "The notebook downloads stock prices and needs an old PuLP interface, and the cells of Problem 1 use names "
        "that "
        "are not defined (symbols, tmap, tsec). The same linear programs were solved with scipy.optimize.linprog on "
        "the synthetic prices in data/.",
        {
            "objective": mad,
            "w": dict(zip(prices.columns, w.tolist())),
            "smallest_mad": smallest,
            "dominating_return": dominating,
        },
        rtol=1e-5,
    )


def limited_loss(_):
    wins = int(binom.ppf(0.05, 40, 0.6))
    # beyond the Kelly stake 0.2 the growth falls, below it the smaller stake is safer
    alpha = min(
        0.2, brentq(lambda a: wins * np.log1p(a) + (40 - wins) * np.log1p(-a) - np.log(0.5), 0.05, 0.9, xtol=1e-14)
    )
    growth = 0.6 * np.log1p(alpha) + 0.4 * np.log1p(-alpha)
    return entry(
        "07.08-Log-Optimal-Growth-and-the-Kelly-Criterion",
        "Exercise without a published solution. Root of the condition on the 5% quantile with scipy.",
        {"alpha": float(alpha), "growth": float(growth)},
    )


def log_optimal(_):
    p, payoff = np.array([1 / 2, 1 / 3, 1 / 6]), np.array([3, 2, 6])

    def loss(w):
        return -float(p @ np.log(1 - w.sum() + payoff * w))

    wheel = minimize(loss, [0.2, 0.2, 0.1], bounds=[(0, 0.99)] * 3, method="SLSQP", options={"ftol": 1e-15})
    first = (0.5 * 3 - 1) / 2
    w = 0.5075 * 2 - 1
    return entry(
        "07.09-Log-Optimal-Portfolios",
        "Closed forms of the notebook for the even bet and the stock (its value 0.667 for the volatility of the "
        "portfolio is sqrt(mu - rf) / sigma, but it should be (mu - rf) / sigma = 0.133). The wheel is only "
        "plotted in the notebook; solved with scipy (SLSQP) and in closed form for the first sector.",
        {
            "even_bet": {"growth": 0.5075 * np.log1p(w) + 0.4925 * np.log1p(-w), "w": w},
            "wheel": {
                "growth": -wheel.fun,
                "growth_first_sector": 0.5 * np.log(1 + 2 * first) + 0.5 * np.log(1 - first),
                "w_first_sector": first,
            },
            "stock_and_bond": {"growth": 0.04 + 0.04**2 / 2 / 0.09, "w": 0.04 / 0.09, "sigma": 0.04 / 0.3},
        },
    )


DERIVED = {
    "02_02_campus_seir": seir,
    "07_05_minimum_variance": capped_minimum_variance,
    "07_05_markowitz": capped_markowitz,
    "07_06_mad_simulated_returns": mad_simulated,
    "07_07_mad_portfolio": mad_daily,
    "07_08_exercise_limited_loss": limited_loss,
    "07_09_log_optimal_portfolios": log_optimal,
}
