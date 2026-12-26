"""Run the original notebooks and record their results in oracle/expected.json.

    python oracle/run_reference.py <checkout of CBE40455-2020> [name ...]

The cells listed in CASES are executed from the checkout. Changes for current
Python and package versions are listed as patches. cbc must be on the PATH.
Entries of kind "derived" come from oracle/derived.py.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from _notebook import run
from derived import DERIVED

ROOT = Path(__file__).resolve().parent.parent
PRICES = pd.read_csv(ROOT / "data" / "synthetic_prices.csv", index_col=0)
NOTEBOOKS = Path(sys.argv[1]).resolve() / "notebooks"
EXPECTED = ROOT / "oracle" / "expected.json"

GLPK = ("'glpk'", "'cbc'")
SYNTHETIC = "The notebook downloads stock prices; its cells were run on the synthetic prices in data/ instead."
SEARCH = (
    'method="Nelder-Mead")',
    'method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 5000, "maxfev": 9000})',
)
FIT = """
def fit(lag):
    part = df[:-lag] if lag else df
    beta, initial = fit_model(part)
    return {'sum_of_squares': float(residuals(part, [beta, initial])**2), 'beta': float(beta),
            'I0': float(initial), 'R0': float(beta/gamma)}
"""
CVXPY = [
    ("cvx.sum_entries(", "cvx.sum("),
    (".T*w", "@w"),
    ("[u[0,0] for u in w.value]", "[float(u) for u in w.value]"),
    ("prob.solve()", "prob.solve(solver=cvx.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-10, tol_feas=1e-10)"),
    ("np.min(rf,rlin.min())", "min(rf,rlin.min())"),
    ("print 252.0*rmax", ""),
    ("print 252.0*rf", ""),
    ("print np.sqrt(252.0)*smax", ""),
    ("print prob.status", ""),
    ("np.array(w.value)[:,0].T", "np.array(w.value)"),
]
SCALED = [  # the same problem with numbers near one
    ("cvx.Maximize(np.array(rlin)@w-0.5*risk)", "cvx.Maximize(1e4*np.array(rlin)@w-0.5e4*risk)"),
    ("risk <= 0.0005/np.sqrt(252.0)", "1e4*risk <= 5/np.sqrt(252.0)"),
]
MARKET = """
import matplotlib.pyplot as plt
import pandas as pd
Prices = PRICES
syms = list(Prices.columns)
Returns = (Prices.diff()/Prices.shift(1)).dropna()
rlin, stdev, sigma, N = Returns.mean(), Returns.std(), Returns.cov(), len(syms)
from pyomo.environ import *
import cvxpy as cvx
stdevMinVar = rlinMinVar = 0  # only plotted
plt.hold = lambda *args: None
"""
TARGETS = "[float(v) for v in np.linspace(%s,100)[::12]]"
ON_GRID = "[next((float(s) for r, s in zip(%s, %s) if r == v), None) for v in np.linspace(%s,100)[::12]]"


def annual(name):
    """Annualised figures of the weights in the series `name`."""
    return {
        name: "dict(w=[float(v) for v in w], "
        "**{'return': 252*float(w @ rlin), 'stdev': float(np.sqrt(252*(w @ sigma @ w)))})"
    }


CASES = {
    "02_01_campus_sir": {
        "source": "02.01-Campus-SIR-modeling",
        "patches": [SEARCH],
        "steps": [2, 4, (FIT, {f"lag_{n}": f"fit({n})" for n in range(4)})],
        "rtol": 1e-5,
        "note": "The search of the notebook was run with tighter stopping tolerances.",
    },
    "07_03_option_pricing": {
        "source": "07.03-Binomial-Model-for-Pricing-Options",
        "patches": [GLPK],
        "steps": [
            "import numpy as np; import matplotlib.pyplot as plt; from pyomo.environ import *",
            "nu, sigma, S = -0.00010959, 0.01012156, [36.0]",
            8,
            10,
            12,
            14,
            16,
            (18, {"european_call": "m.OBJ()"}),
            (20, {"european_put": "m.OBJ()"}),
            (26, {"american_put": "m.OBJ()"}),
        ],
        "note": "Drift and volatility are the numbers printed in the notebook. The stock price is not printed; it was "
        "set to the strike price on both sides.",
    },
    "07_04_fixed_cash_flow": {
        "source": "07.04-Real-Options",
        "patches": [GLPK],
        "steps": [(5, {"objective": "m.OBJ()"})],
    },
    "07_04_simplico_gold_mine": {
        "source": "07.04-Real-Options",
        "patches": [GLPK],
        "steps": [
            5,
            8,
            (10, {"lease": "W[0, 0]"}),
            (13, {"enhanced": "Woption[0, 0]"}),
            (17, {"with_option": "W[0, 0]"}),
        ],
    },
    "07_04_tree_farm": {
        "source": "07.04-Real-Options",
        "patches": [GLPK, ("for k in Periods:", "for k in Q:")],
        "steps": [5, 21, 23, (24, {"objective": "m.OBJ()"})],
    },
    "07_05_minimum_variance": {
        "source": "07.05-Portfolio-Optimization",
        "patches": [("'gurobi'", "'ipopt', options={'tol': 1e-12}"), ("expr=portfolio_var", "expr=1e4*portfolio_var")],
        "steps": [MARKET, (31, annual("minimum_variance"))],
        "rtol": 1e-5,
        "atol": 1e-5,
        "note": SYNTHETIC + " ipopt with a scaled objective replaces Gurobi. The exercise has no published solution; "
        "it "
        "was solved with cvxpy, see oracle/derived.py.",
    },
    "07_05_markowitz": {
        "source": "07.05-Portfolio-Optimization",
        "patches": CVXPY,
        "steps": [
            MARKET,
            (
                38,
                {
                    "targets": TARGETS % "rlin.min(),3.0*rlin.max()",
                    "stdev": ON_GRID % ("r_data", "stdev_data", "rlin.min(),3.0*rlin.max()"),
                },
            ),
            (
                45,
                {
                    "targets_risk_free": TARGETS % "min(rf,rlin.min()),1.5*rlin.max()",
                    "stdev_risk_free": ON_GRID % ("r_data_rf", "stdev_data_rf", "min(rf,rlin.min()),1.5*rlin.max()"),
                },
            ),
        ],
        "rtol": 1e-5,
        "note": SYNTHETIC + " The cells were adapted to the current cvxpy interface. The exercise has no published "
        "solution; it was solved with cvxpy, see oracle/derived.py.",
    },
    "07_05_maximum_log_return": {
        "source": "07.05-Portfolio-Optimization",
        "patches": [*CVXPY, *SCALED],
        "steps": [
            MARKET,
            (
                50,
                {
                    "objective": "float(rlog - stdevlog**2/2)",
                    "return": "float(rlog)",
                    "stdev": "float(stdevlog)",
                    "w": "[float(v) for v in wval]",
                },
            ),
        ],
        "rtol": 1e-5,
        "atol": 1e-5,
        "note": SYNTHETIC + " With the prices of the notebook the problem was infeasible; here it has a solution.",
    },
    "07_08_kelly_criterion": {
        "source": "07.08-Log-Optimal-Growth-and-the-Kelly-Criterion",
        "steps": [
            "import numpy as np; import matplotlib.pyplot as plt",
            (28, {"alpha": "[float(v) for v in alpha]", "growth": "[float(v) for v in m]"}),
            ("b, q = 2, 0.4", {"alpha_odds_2": "(q*(b+1)-1)/b"}),
        ],
        "note": "The notebook evaluates the closed-form solution. The bet with other odds uses its formula "
        "(p(b+1)-1)/b with values chosen for this port.",
    },
    "07_08_volatility_pumping": {
        "source": "07.08-Log-Optimal-Growth-and-the-Kelly-Criterion",
        "patches": [
            ('print "Expected return = {:0.5}".format(ElnR)', ""),
            ("print alpha", ""),
            ("map(ElnR,a)", "ElnR(a)"),
            ("fminbound(lambda(alpha): -ElnR(alpha),0,1)", "fminbound(lambda alpha: -ElnR(alpha),0,1,xtol=1e-10)"),
        ],
        "steps": [
            "import numpy as np, random; import matplotlib.pyplot as plt; from scipy.optimize import fminbound",
            34,
            (35, {"alpha": "float(alpha)", "objective": "float(ElnR(alpha))"}),
        ],
        "rtol": 1e-5,
        "note": "The output stored in the notebook is 0.5, but its code gives 0.68.",
    },
}


def main(names):
    expected = json.loads(EXPECTED.read_text()) if EXPECTED.exists() else {}
    for name, case in CASES.items():
        if names and name not in names:
            continue
        namespace = {"PRICES": PRICES, "np": np}
        values = run(NOTEBOOKS / (case["source"] + ".ipynb"), case["steps"], case.get("patches", []), namespace)
        entry = {"source": f"notebooks/{case['source']}.ipynb", "kind": "executed"}
        entry |= {k: case[k] for k in ("note", "rtol", "atol") if k in case}
        expected[f"models/{name}.py"] = entry | {"expected": values}
        print(name, {k: v for k, v in values.items() if not isinstance(v, (list, dict))}, flush=True)
    for name, function in DERIVED.items():
        if names and name not in names:
            continue
        result = function(NOTEBOOKS)
        if name in CASES:  # exercises that belong to an executed model
            expected[f"models/{name}.py"]["expected"] |= result
        else:
            expected[f"models/{name}.py"] = result
        print(name, "derived", flush=True)
    EXPECTED.write_text(json.dumps(dict(sorted(expected.items())), indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[2:])
