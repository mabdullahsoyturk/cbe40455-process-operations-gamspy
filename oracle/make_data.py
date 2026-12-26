"""Create the synthetic data in data/: python oracle/make_data.py

The notebooks download stock prices or draw returns without a seed. Here
data/synthetic_prices.csv has invented daily prices of twelve assets (a one-factor
model with normal log returns), and data/monthly_returns.json has 200 draws of the
monthly returns of 07.06, with its means, covariances and sampling formula.
"""

import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
rng = np.random.default_rng(0)

days, assets = 505, 12
drift, beta = rng.uniform(-2e-4, 1e-3, assets), rng.uniform(0.3, 1.9, assets)
noise = rng.uniform(0.006, 0.014, assets) * rng.standard_normal((days - 1, assets))
log_returns = drift + beta * 0.005 * rng.standard_normal((days - 1, 1)) + noise
prices = 100 * np.exp(np.vstack([np.zeros(assets), log_returns.cumsum(axis=0)]))
header = ",".join(["day", *(f"S{n:02d}" for n in range(1, assets + 1))])
rows = [",".join([str(n), *(f"{v:.4f}" for v in row)]) for n, row in enumerate(prices)]
(DATA / "synthetic_prices.csv").write_text("\n".join([header, *rows]) + "\n")

mean = np.array([0.0308, -0.0120, 0.0027, 0.0018])
cov = np.array(
    [
        [0.0158, 0.0062, 0.0088, 0.0022],
        [0.0062, 0.0136, 0.0064, 0.0011],
        [0.0088, 0.0064, 0.0135, 0.0008],
        [0.0022, 0.0011, 0.0008, 0.0022],
    ]
)
returns = mean + rng.standard_normal((200, 4)) @ np.linalg.cholesky(cov).T
content = {"stocks": ["AAPL", "GE", "GS", "XOM"], "mean": mean.tolist(), "cov": cov.tolist()}
content["returns"] = returns.round(6).tolist()
(DATA / "monthly_returns.json").write_text(json.dumps(content).replace("], [", "],\n[") + "\n")
