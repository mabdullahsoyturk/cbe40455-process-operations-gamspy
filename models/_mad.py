"""Mean absolute deviation (MAD) portfolio model of 07.06 and 07.07."""

import gamspy as gp


class Mad:
    """Long-only weights `w`; the deviation of period t is up[t] - down[t]."""

    def __init__(self, names, returns, mean):
        m = self.m = gp.Container()
        s = gp.Set(m, "s", records=names, description="assets")
        t = gp.Set(m, "t", records=range(len(returns)), description="periods")
        rate = gp.Parameter(m, "rate", domain=s, records=mean)
        a = gp.Parameter(m, "a", domain=[t, s], records=returns - mean, description="deviation of the returns")
        w = self.w = gp.Variable(m, "w", type="positive", domain=s, description="weights")
        up = gp.Variable(m, "up", type="positive", domain=t)
        down = gp.Variable(m, "down", type="positive", domain=t)
        deviation = gp.Equation(m, "deviation", domain=t)
        deviation[t] = up[t] - down[t] == gp.Sum(s, a[t, s] * w[s])
        budget = gp.Equation(m, "budget", definition=gp.Sum(s, w[s]) == 1)
        self.equations = [deviation, budget]
        self.mad = gp.Sum(t, up[t] + down[t]) / gp.Card(t)
        self.reward = gp.Sum(s, rate[s] * w[s])

    def solve(self, equation, sense, objective):
        model = gp.Model(
            self.m, "mad", equations=[*self.equations, equation], problem="LP", sense=sense, objective=objective
        )
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
        return model.objective_value
