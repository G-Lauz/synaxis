import jax
import matplotlib.pyplot as plt
import numpy

from synaxis.blocks import UnitDelay, ZeroOrderHold
from synaxis.controller import ProportionalController
from synaxis.core import Input, System
from synaxis.dynamics import LTISystem
from synaxis.solvers import Euler


class SampledLoopModel(System):
    default_name = "sampled_loop_model"
    plant = LTISystem(name="plant", direct_feedthrough=False)
    controller = ProportionalController()

    # the measurement and the command are sampled at their own rate, both slower than the solver
    sensor = ZeroOrderHold(name="sensor")
    actuator = UnitDelay(name="actuator")

    reference = Input()

    def __init__(self, name=None) -> None:
        super().__init__(name=name)

        self.connect(self.reference, self.controller.reference)
        self.connect(self.plant.y, self.sensor.u)
        self.connect(self.sensor.y, self.controller.observation)
        self.connect(self.controller.u, self.actuator.u)
        self.connect(self.actuator.y, self.plant.u)


def main():
    model = SampledLoopModel()
    compiled_model = model.compile()

    duration = 10.0
    dt = 0.001
    n_steps = int(duration / dt)
    time = numpy.linspace(0, duration, n_steps + 1)

    solver = Euler(dt=dt)

    compiled_model[model.plant.x] = jax.numpy.array([0.0])  # initial state

    compiled_model[model.plant.A] = -1.0
    compiled_model[model.plant.B] = 1.0
    compiled_model[model.plant.C] = 1.0
    compiled_model[model.plant.D] = 0.0

    compiled_model[model.controller.kp] = 2.0

    # sample periods, each one is a multiple of the solver step
    compiled_model[model.sensor.ts] = 0.1
    compiled_model[model.actuator.ts] = 0.02

    # values held before the first tick, with the shape of the signals they sample
    compiled_model[model.sensor.x] = jax.numpy.zeros(1)
    compiled_model[model.actuator.x] = jax.numpy.zeros(1)

    reference = 5.0
    compiled_model[model.reference] = reference

    trajectory = solver.rollout(compiled_model, n_steps=n_steps)

    print("Final state:", trajectory[model.plant.x][-1])
    print("Sensor ticks:", int(trajectory[model.sensor.clock].sum()))
    print("Actuator ticks:", int(trajectory[model.actuator.clock].sum()))

    # vmap over the sensor sample period
    # a period traced by JAX cannot be checked against the solver step, it is rounded to it
    @compiled_model.vary
    def rollout_given_period(ts):
        compiled_model[model.sensor.ts] = ts
        return solver.rollout(compiled_model, n_steps=n_steps)

    vmapped_rollout = jax.jit(jax.vmap(rollout_given_period))

    periods = jax.numpy.array([0.02, 0.1, 0.5, 1.0])
    vmap_trajectories = vmapped_rollout(periods)

    print(vmap_trajectories[model.plant.x].shape)
    print("Sensor ticks per period:", vmap_trajectories[model.sensor.clock].sum(axis=1))

    _, (state_axis, command_axis) = plt.subplots(2, 1, sharex=True)
    state_axis.plot(time, trajectory[model.plant.x], label="plant.x")
    state_axis.plot(time, trajectory[model.sensor.y], label="sensor.y (0.1 s)")
    state_axis.set_ylabel("State value")
    state_axis.set_title("Continuous plant in a sampled control loop")
    state_axis.legend()
    state_axis.grid()
    command_axis.plot(time, trajectory[model.actuator.y], label="actuator.y (0.02 s)")
    command_axis.set_xlabel("Time [s]")
    command_axis.set_ylabel("Command value")
    command_axis.legend()
    command_axis.grid()

    plt.figure()
    for period, traj in zip(periods, vmap_trajectories[model.plant.x], strict=True):
        plt.plot(time, traj, label=f"sensor period={period:.2f} s")
    plt.xlabel("Time [s]")
    plt.ylabel("State value")
    plt.title("Closed-loop state trajectory for several sensor sample periods")
    plt.legend()
    plt.grid()
    plt.show()


if __name__ == "__main__":
    main()
