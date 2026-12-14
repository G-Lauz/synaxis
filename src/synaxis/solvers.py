"""JAX-backed simulation solvers."""

import dataclasses
import functools
import math
import uuid
from collections.abc import Mapping
from typing import Any

import jax
import jax.core

from .core import ClockSchedule, CompiledSystem, Derivative, Noise, Signal, Time, Update

# gap accepted between a duration and a whole number of solver steps, it absorbs the rounding of
# the division between two floats
_GRID_TOLERANCE = 1e-6


# TODO: refactor this in cleaner pattern
@dataclasses.dataclass(frozen=True)
class ResultWrapper:
    """Signal-indexed trajectories returned by a solver."""

    trajectories: dict[uuid.UUID, Any]

    def __getitem__(self, signal: Signal):
        if signal.id not in self.trajectories:
            raise KeyError(f"signal {signal.name} not found in trajectory")
        return self.trajectories[signal.id]


jax.tree_util.register_dataclass(ResultWrapper)


@dataclasses.dataclass(frozen=True)
class Euler:
    """Explicit Euler integration backed by JAX."""

    dt: float

    def rollout(
        self,
        system: CompiledSystem,
        *,
        t0: float = 0.0,
        n_steps: int,
        rng_key: jax.Array | None = None,
    ) -> ResultWrapper:
        """Return final states and a trajectory that includes the initial states.

        The compiled system provides the derivatives, the updates and the clocks driving them.

        Every signal is evaluated once per step from the current states. A continuous state then
        advances by ``dt`` times its derivative, and a discrete state takes the value of its update
        when its clock ticks at that step, otherwise it keeps its value. An update therefore reads
        the states as they were before the tick, and shows in the trajectory one step later.

        Raises:
            NotImplementedError: If a state has more than one derivative or update; combining
                laws on a state is not supported yet.
            ValueError: If the period or the offset of a clock does not fit the grid of solver
                steps. Such a value is rounded to the nearest step instead when it is traced by
                JAX, since it cannot be checked.
        """
        initial_values = system.initial_values()

        derivatives = system.derivatives
        updates = system.updates

        paths = {node.id: node.path for node in system.graph.signal_nodes}
        _check_single_law(derivatives, updates, paths)

        derivative_states = {derivative.state for derivative in derivatives}
        updated_states = {update.state for update in updates}
        state_ids = derivative_states | updated_states
        noise_ids = system.signal_ids(Noise)
        time_ids = system.signal_ids(Time)
        clock_ids = {schedule.clock for schedule in system.clocks}

        solver_driven = state_ids | set(noise_ids) | set(time_ids) | clock_ids

        x0 = {state_id: initial_values[state_id] for state_id in state_ids}
        fixed_values = {
            signal_id: value
            for signal_id, value in initial_values.items()
            if signal_id not in solver_driven
        }

        if rng_key is None:
            rng_key = jax.random.PRNGKey(0)

        # one step more than the scan runs, the last one belongs to the final evaluation
        ticks = {
            schedule.clock: _tick_mask(
                schedule,
                initial_values,
                label=f"clock {paths[schedule.clock]}",
                t0=t0,
                dt=self.dt,
                n_steps=n_steps + 1,
            )
            for schedule in system.clocks
        }
        scan_ticks = {clock_id: mask[:-1] for clock_id, mask in ticks.items()}
        final_ticks = {clock_id: mask[-1] for clock_id, mask in ticks.items()}

        def time_values(time: jax.Array | float) -> dict[uuid.UUID, jax.Array | float]:
            return dict.fromkeys(time_ids, time)

        def sample_noise(key: jax.Array) -> tuple[jax.Array, dict[uuid.UUID, jax.Array]]:
            keys = jax.random.split(key, len(noise_ids) + 1)
            noise_values = {
                signal_id: jax.random.normal(
                    sample_key,
                    shape=jax.numpy.shape(initial_values[signal_id]),
                )
                for signal_id, sample_key in zip(noise_ids, keys[1:], strict=True)
            }
            return keys[0], noise_values

        def advance(
            carry: tuple[dict[uuid.UUID, Any], jax.Array],
            step: tuple[jax.Array, dict[uuid.UUID, jax.Array]],
        ) -> tuple[tuple[dict[uuid.UUID, Any], jax.Array], Mapping[uuid.UUID, Any]]:
            states, key = carry
            time, tick_values = step

            key, noise_values = sample_noise(key)

            results_by_id = system.evaluate(
                {**fixed_values, **noise_values, **time_values(time), **tick_values, **states}
            )

            next_states = {
                derivative.state: jax.tree.map(
                    lambda state, rate: state + self.dt * rate,
                    states[derivative.state],
                    results_by_id[derivative.signal],
                )
                for derivative in derivatives
            }

            for update in updates:
                on_trigger = functools.partial(jax.numpy.where, tick_values[update.trigger])
                next_states[update.state] = jax.tree.map(
                    on_trigger,
                    results_by_id[update.signal],
                    states[update.state],
                )

            return (next_states, key), results_by_id

        times = t0 + self.dt * jax.numpy.arange(n_steps)

        (final_states, rng_key), trajectory = jax.lax.scan(
            advance,
            (x0, rng_key),
            xs=(times, scan_ticks),
            length=n_steps,
        )

        _, noise_values = sample_noise(rng_key)

        final_result = system.evaluate(
            {
                **fixed_values,
                **noise_values,
                **time_values(t0 + self.dt * n_steps),
                **final_ticks,
                **final_states,
            }
        )

        trajectories = jax.tree.map(
            lambda history, final_value: jax.numpy.concatenate(
                (history, jax.numpy.expand_dims(final_value, axis=0)), axis=0
            ),
            trajectory,
            final_result,
        )
        return ResultWrapper(trajectories=trajectories)


def _check_single_law(
    derivatives: tuple[Derivative, ...], updates: tuple[Update, ...], paths: Mapping[uuid.UUID, str]
) -> None:
    """Reject a state defined by more than one signal, which this solver cannot combine yet."""
    law_states = [derivative.state for derivative in derivatives]
    law_states += [update.state for update in updates]

    combined = sorted({paths[state] for state in law_states if law_states.count(state) > 1})
    if combined:
        raise NotImplementedError(
            f"states with more than one derivative or update are not supported yet: {combined}"
        )


def _tick_mask(
    schedule: ClockSchedule,
    values: Mapping[uuid.UUID, Any],
    *,
    label: str,
    t0: float,
    dt: float,
    n_steps: int,
) -> jax.Array:
    """Return, for each solver step, whether the clock ticks at that step.

    The clock ticks at ``offset + n * period`` for ``n >= 0``, whatever the initial time is.
    """
    period = _timing_value(schedule.period, values)
    offset = _timing_value(schedule.offset, values)

    steps_per_period = _step_count(period, dt, label=f"period of {label}")
    steps_since_first_tick = _step_count(t0 - offset, dt, label=f"offset of {label} from t0")

    is_concrete = not isinstance(steps_per_period, jax.core.Tracer)
    if is_concrete and steps_per_period < 1:
        raise ValueError(
            f"period of {label} must be positive, got {period}; "
            "a period given as a Param has to be set on the compiled system"
        )

    steps = jax.numpy.arange(n_steps) + steps_since_first_tick
    # a traced period skipped the check above, the floor keeps the modulo defined
    return (steps >= 0) & (steps % jax.numpy.maximum(steps_per_period, 1) == 0)


def _timing_value(timing: uuid.UUID | float, values: Mapping[uuid.UUID, Any]) -> Any:
    return values[timing] if isinstance(timing, uuid.UUID) else timing


def _step_count(duration: Any, dt: float, *, label: str) -> jax.Array:
    """Convert a duration into a whole number of solver steps.

    A duration known when the rollout is called has to be a multiple of the step. A duration
    traced by JAX, as when the rollout is vectorized over it, cannot be checked: it is rounded to
    the nearest step.
    """
    ratio = duration / dt

    if jax.numpy.ndim(ratio) != 0:
        raise ValueError(f"{label} must be a scalar, got shape {jax.numpy.shape(ratio)}")

    is_concrete = not isinstance(ratio, jax.core.Tracer)
    if is_concrete:
        is_on_grid = math.isclose(
            ratio, round(float(ratio)), rel_tol=_GRID_TOLERANCE, abs_tol=_GRID_TOLERANCE
        )
        if not is_on_grid:
            raise ValueError(f"{label} ({duration}) is not a multiple of the solver step ({dt})")

    return jax.numpy.rint(ratio).astype(int)
