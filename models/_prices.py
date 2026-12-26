"""Synthetic daily prices that replace the downloads of the notebooks."""

from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data" / "synthetic_prices.csv"


def load():
    """Names of the assets and an array prices[day, asset]."""
    names = DATA.read_text().split("\n", 1)[0].split(",")[1:]
    return names, np.loadtxt(DATA, delimiter=",", skiprows=1, usecols=range(1, len(names) + 1))
