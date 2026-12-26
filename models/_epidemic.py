"""Least-squares fits of compartment models to the daily number of new cases."""

import gamspy as gp
import gamspy.math as gpm
import numpy as np
from _collocation import collocation, continuity

POPULATION = 15000
RECOVERY = 1 / 8  # 1 / recovery time in days
INCUBATION = 1 / 3  # 1 / latency in days, SEIR only


def fit(cases, latent, start, ncp=5):
    """Infection rate beta and number of initial cases that fit `cases`, one value per day.

    One finite element per day. All compartments are fractions of the initial
    number of cases `start`, because this number can be very small.
    """
    m = gp.Container()
    grid = collocation(m, len(cases) - 1, ncp)
    e, j, k, a, end = grid.e, grid.j, grid.k, grid.a, grid.end
    new_cases = gp.Parameter(
        m, "new_cases", domain=e, records=np.array(cases[1:]), description="reported at the end of a day"
    )
    beta = gp.Variable(m, "beta", type="positive", description="infection rate [1/day]")
    initial = gp.Variable(m, "initial", type="positive", description="initial cases")
    s = gp.Variable(m, "s", type="positive", domain=[e, k], description="susceptible, share of the population")
    x = gp.Variable(m, "x", type="positive", domain=[e, k], description="latent cases")
    i = gp.Variable(m, "i", type="positive", domain=[e, k], description="infectious cases")
    equations = continuity(m, grid, s, i)

    def differential(name, state, rhs):
        ode = gp.Equation(m, name, domain=[e, k])
        ode[e, j] = gp.Sum(k, a[k, j] * state[e, k]) == rhs
        equations.append(ode)

    infections = beta * s[e, j] * i[e, j]
    differential("ode_s", s, -infections / POPULATION)
    start_s = gp.Equation(m, "start_s", definition=s["e1", "0"] == 1 - initial / POPULATION)
    if latent:
        differential("ode_x", x, infections - INCUBATION * x[e, j])
        differential("ode_i", i, INCUBATION * x[e, j] - RECOVERY * i[e, j])
        equations += continuity(m, grid, x)
        start_i = gp.Equation(m, "start_i", definition=x["e1", "0"] == initial)
        i.fx["e1", "0"] = 0
    else:
        differential("ode_i", i, infections - RECOVERY * i[e, j])
        start_i = gp.Equation(m, "start_i", definition=i["e1", "0"] == initial)
    equations += [start_s, start_i]

    first_day = beta * s["e1", "0"] * i["e1", "0"] - cases[0]
    model = gp.Model(
        m,
        "fit",
        equations=equations,
        problem="NLP",
        sense="min",
        objective=gpm.sqr(first_day) + gp.Sum([e, end[k]], gpm.sqr(beta * s[e, k] * i[e, k] - new_cases[e])),
    )
    beta.l[...], initial.l[...] = start
    s.up[e, k] = 1
    s.l[e, k] = 1
    growth = 0.12
    i.l[e, k] = start[1] * gpm.exp(growth * grid.time[e, k])
    x.l[e, k] = i.l[e, k]
    model.solve(solver="conopt")
    assert model.status == gp.ModelStatus.OptimalLocal, model.status
    rate = float(beta.toValue())
    return {
        "sum_of_squares": model.objective_value,
        "beta": rate,
        "I0": float(initial.toValue()),
        "R0": rate / RECOVERY,
    }
