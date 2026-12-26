"""SEIR model of an outbreak on a campus, fitted to daily cases (02.02-Campus-SEIR-modeling).

As in the SIR model, the differential equations are constraints of a
least-squares problem. The fit is repeated without the last days. The epidemic
is so young that very different parameters fit almost equally well: the notebook's
search stops at beta = 5.28, but the minimum is at beta = 9.46.
"""

from _epidemic import fit

CASES = [0, 0, 0, 1, 0, 1, 2, 4, 4, 7, 10, 14, 3, 15, 80]


def solve():
    results = {"lag_0": fit(CASES, latent=True, start=(5, 1e-4))}
    for lag in (1, 2, 3):
        results[f"lag_{lag}"] = fit(CASES[: len(CASES) - lag], latent=True, start=(0.6, 3))
    return results


if __name__ == "__main__":
    print(solve())
