# CBE 40455 Process Operations in GAMSPy

GAMSPy translations of the optimization models in the notebooks of
[CBE 40455/60455 Process Operations](https://github.com/jckantor/CBE40455-2020)
(2020) by Jeffrey C. Kantor: epidemic models fitted to data, options, real options,
mean-variance and MAD portfolios, and log-optimal growth.

Translated from `jckantor/CBE40455-2020` at commit
`318bd71b7259c6f2f810cc55f268e2477c6b8cfd`. Only the code was translated, not the
text and figures. This is an independent adaptation, not affiliated with the author
of the course.

## Usage

```sh
uv sync
uv run python models/07_05_markowitz.py   # run one model
uv run pytest -n 4                        # compare every model with its reference value
```

The solvers bundled with GAMSPy are enough (CPLEX, CONOPT). Some models need a full
or academic GAMSPy license because of their size.

## How the translations are checked

Each model defines `solve()`, which returns its results. The test suite compares
them with `oracle/expected.json`. Entries of kind `executed` were recorded by
running the cells of the original notebooks:

```sh
uv run --group oracle python oracle/run_reference.py <checkout of CBE40455-2020>
```

Entries of kind `derived` were computed without GAMSPy with scipy or a closed form,
see `oracle/derived.py`. This was done for exercises, and for notebooks that need
software that was not available. The `note` of an entry gives the details.

## Data

The notebooks download stock prices from a service that no longer exists. All
portfolio models use `data/synthetic_prices.csv` instead, which holds invented
prices of twelve assets, so their results differ from those printed in the
notebooks. `data/monthly_returns.json` is one random draw from the distribution in
07.06. Both files were made with `oracle/make_data.py`.

## Differences found in the notebooks

- 02.02: the search stops at an infection rate of 5.28, but the least-squares
  minimum is at 9.46.
- 07.07: two cells use names that the notebook does not define.
- 07.08: the stored output for the rebalanced share is 0.5, but the code gives 0.68.
- 07.09: the volatility of the log-optimal portfolio is computed as
  sqrt(mu - rf) / sigma; it should be (mu - rf) / sigma.

## Models

| Model | Description | Translated from | Reference value |
|---|---|---|---|
| [02_01_campus_sir](models/02_01_campus_sir.py) | SIR model of an outbreak on a campus, fitted to daily cases (02.01-Campus-SIR-modeling). | `notebooks/02.01-Campus-SIR-modeling.ipynb` | executed |
| [02_02_campus_seir](models/02_02_campus_seir.py) | SEIR model of an outbreak on a campus, fitted to daily cases (02.02-Campus-SEIR-modeling). | `notebooks/02.02-Campus-SEIR-modeling.ipynb` | derived |
| [07_03_option_pricing](models/07_03_option_pricing.py) | European call, European put and American put on a binomial tree (07.03-Binomial-Model-for-Pricing-Options). | `notebooks/07.03-Binomial-Model-for-Pricing-Options.ipynb` | executed |
| [07_04_fixed_cash_flow](models/07_04_fixed_cash_flow.py) | Smallest investment that pays a fixed amount every year (07.04-Real-Options, first model). | `notebooks/07.04-Real-Options.ipynb` | executed |
| [07_04_simplico_gold_mine](models/07_04_simplico_gold_mine.py) | Lease of the Simplico gold mine (07.04-Real-Options, three lease models). | `notebooks/07.04-Real-Options.ipynb` | executed |
| [07_04_tree_farm](models/07_04_tree_farm.py) | When to cut a growing forest with an uncertain lumber price (07.04-Real-Options, last model). | `notebooks/07.04-Real-Options.ipynb` | executed |
| [07_05_markowitz](models/07_05_markowitz.py) | Trade-off between return and risk of long-only portfolios (07.05-Portfolio-Optimization). | `notebooks/07.05-Portfolio-Optimization.ipynb` | executed |
| [07_05_maximum_log_return](models/07_05_maximum_log_return.py) | Long-only portfolio with the largest expected log return (07.05-Portfolio-Optimization). | `notebooks/07.05-Portfolio-Optimization.ipynb` | executed |
| [07_05_minimum_variance](models/07_05_minimum_variance.py) | Portfolio with minimum variance (07.05-Portfolio-Optimization). | `notebooks/07.05-Portfolio-Optimization.ipynb` | executed |
| [07_06_mad_simulated_returns](models/07_06_mad_simulated_returns.py) | MAD portfolio of four stocks with simulated monthly returns (notebook 07.06). | `notebooks/07.06-Portfolio-Optimization-using-Mean-Absolute-Deviation.ipynb` | derived |
| [07_07_mad_portfolio](models/07_07_mad_portfolio.py) | MAD portfolio, and the MAD portfolio with the largest return (07.07-MAD-Portfolio-Optimization). | `notebooks/07.07-MAD-Portfolio-Optimization.ipynb` | derived |
| [07_08_exercise_limited_loss](models/07_08_exercise_limited_loss.py) | Exercise: stake with a limited risk of losing half of the capital (07.08-Log-Optimal-Growth-and-the-Kelly-Criterion). | `notebooks/07.08-Log-Optimal-Growth-and-the-Kelly-Criterion.ipynb` | derived |
| [07_08_kelly_criterion](models/07_08_kelly_criterion.py) | Share of the wealth to bet for the fastest growth (07.08-Log-Optimal-Growth-and-the-Kelly-Criterion). | `notebooks/07.08-Log-Optimal-Growth-and-the-Kelly-Criterion.ipynb` | executed |
| [07_08_volatility_pumping](models/07_08_volatility_pumping.py) | Rebalancing between a volatile asset and cash (07.08-Log-Optimal-Growth-and-the-Kelly-Criterion; also in 07.09). | `notebooks/07.08-Log-Optimal-Growth-and-the-Kelly-Criterion.ipynb` | executed |
| [07_09_log_optimal_portfolios](models/07_09_log_optimal_portfolios.py) | Log-optimal portfolios for three examples (07.09-Log-Optimal-Portfolios). | `notebooks/07.09-Log-Optimal-Portfolios.ipynb` | derived |

Files that start with `_` hold data and equations shared by several models. The
models of 07.03 and 07.04 also appear in the ND Pyomo Cookbook by the same author,
07.03 with other data.

## Not translated

- 01.00: syllabus.
- 02.00, 02.03, 02.04: modelling introduction, simulation and linear analysis of
  the campus epidemic, no optimization. In 02.01, the straight-line fit to the
  logarithm of the cases (`polyfit`).
- 03.00 to 03.12: discrete-event simulation with SimPy, including the assignment
  and the batch process project, no optimization.
- 07.00, 07.01, 07.02: risk, returns and geometric Brownian motion, no optimization.
- In translated notebooks: random simulations and plots.

## License

The code is under the MIT license, as the code of the original. The copyright
notice is kept in [LICENSE](LICENSE). The text of the notebooks has its own license
(CC BY-NC-ND) and is not part of this repository.
