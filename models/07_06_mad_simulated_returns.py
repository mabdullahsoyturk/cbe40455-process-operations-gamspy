"""MAD portfolio of four stocks with simulated monthly returns (notebook 07.06).

The MathProg model of the notebook draws new returns in every run. One draw of
200 months is stored in data/monthly_returns.json.
"""

import json
from pathlib import Path

import gamspy as gp
import numpy as np
from _mad import Mad

DATA = Path(__file__).resolve().parent.parent / "data" / "monthly_returns.json"
TARGET = 0.01  # monthly return


def solve():
    data = json.loads(DATA.read_text())
    model = Mad(data["stocks"], np.array(data["returns"]), np.array(data["mean"]))
    enough = gp.Equation(model.m, "enough", definition=model.reward >= TARGET)
    mad = model.solve(enough, "min", model.mad)
    w = model.w.toDense()
    return {
        "objective": mad,
        "w": dict(zip(data["stocks"], w.tolist())),
        "variance": float(w @ np.array(data["cov"]) @ w),
    }


if __name__ == "__main__":
    print(solve())
