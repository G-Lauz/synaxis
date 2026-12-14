from __future__ import annotations

from synaxis.core import Clock, Input, Output, Param, State, System


class Gain(System):
    default_name = "gain"

    u = Input()
    k = Param()

    @Output
    def y(self):
        return self.k * self.u


class Sum(System):
    default_name = "sum"

    a = Input()
    b = Input()

    @Output
    def y(self):
        return self.a + self.b


class Integrator(System):
    default_name = "integrator"

    u = Input()
    x = State()

    @x.derivative
    def dx(self):
        return self.u

    @Output
    def y(self):
        return self.x


class DiscreteIntegrator(System):
    default_name = "discrete_integrator"

    ts = Param()
    clock = Clock(ts)

    u = Input()
    x = State()

    @x.update(on=clock)
    def x_next(self):
        return self.x + self.ts * self.u

    @Output
    def y(self):
        return self.x


class UnitDelay(System):
    default_name = "unit_delay"

    ts = Param()
    clock = Clock(ts)

    u = Input()
    x = State()

    @x.update(on=clock)
    def x_next(self):
        return self.u

    @Output
    def y(self):
        return self.x


class ZeroOrderHold(System):
    default_name = "zero_order_hold"

    ts = Param()
    clock = Clock(ts)

    u = Input()
    x = State()

    @x.update(on=clock)
    def x_next(self):
        return self.u

    @Output
    def y(self):
        # we use this arithmetic trick to avoid `if` branches which would break with JAX tracing
        return self.clock * self.u + (1 - self.clock) * self.x
