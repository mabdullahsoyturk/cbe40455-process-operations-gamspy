"""SIR model of an outbreak on a campus, fitted to daily cases (02.01-Campus-SIR-modeling).

The notebook minimises the norm of the residuals with Nelder-Mead around an
integrator. Here the differential equations are constraints (Radau collocation).
The fit is repeated without the last one, two and three days.
"""

from _epidemic import fit

CASES = [0, 0, 0, 0, 0, 1, 2, 6, 5, 9, 14, 14, 4, 16, 99, 84, 85, 24, 26, 19]


def solve():
    return {f"lag_{lag}": fit(CASES[: len(CASES) - lag], latent=False, start=(0.25, 25)) for lag in range(4)}


if __name__ == "__main__":
    print(solve())
