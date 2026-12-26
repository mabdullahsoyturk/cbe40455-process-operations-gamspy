"""Portfolio with minimum variance (07.05-Portfolio-Optimization).

Short positions are allowed, as in the notebook. `long_only_20_percent` is the
first exercise: no short positions and at most 20% in one asset. Return and
standard deviation are annualised. Synthetic prices replace the downloaded ones.
"""

from _markowitz import DAYS, Markowitz


def summary(portfolio):
    return {
        "return": DAYS * portfolio["return"],
        "stdev": DAYS**0.5 * portfolio["stdev"],
        "w": portfolio["w"].tolist(),
    }


def solve():
    return {
        "minimum_variance": summary(Markowitz(long_only=False).solve()),
        "long_only_20_percent": summary(Markowitz(largest=0.2).solve()),
    }


if __name__ == "__main__":
    print(solve())
