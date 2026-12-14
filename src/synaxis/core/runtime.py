from __future__ import annotations

import dataclasses
import functools
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar

from .graph import ComputationGraph, ConstraintNode

if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable, Mapping

    from .signals import Signal

P = ParamSpec("P")
R = TypeVar("R")


@dataclasses.dataclass(frozen=True)
class Derivative:
    state: uuid.UUID
    signal: uuid.UUID


@dataclasses.dataclass(frozen=True)
class Update:
    state: uuid.UUID
    signal: uuid.UUID
    trigger: uuid.UUID


@dataclasses.dataclass(frozen=True)
class ClockSchedule:
    clock: uuid.UUID
    period: uuid.UUID | float
    offset: uuid.UUID | float


class CompiledSystem:
    def __init__(
        self,
        graph: ComputationGraph,
        sources: Mapping[uuid.UUID, Any],
        derivatives: tuple[Derivative, ...],
        updates: tuple[Update, ...],
        clocks: tuple[ClockSchedule, ...],
    ) -> None:
        self.graph = graph
        self._sources = dict(sources)
        self._derivatives = derivatives
        self._updates = updates
        self._clocks = clocks

    def __setitem__(self, signal: Signal[Any], value: Any) -> None:
        """Allow to set s source signal value like a dictionary.

        Example: `compiled_system[system.signal] = value`.
        """
        is_clock = any(signal.id == schedule.clock for schedule in self._clocks)
        if is_clock:
            raise KeyError(
                f"clock {signal.name} (id={signal.id.hex[:5]}) is driven by the solver and cannot "
                "be set; set the Param given as its period or offset instead."
            )

        if signal.id not in self._sources:
            signal_nodes = {node.id: node for node in self.graph.signal_nodes}
            available_signals = [signal_nodes[sid].path for sid in self._sources]
            raise KeyError(
                f"signal {signal.name} (id={signal.id.hex[:5]}) is not a configurable source; "
                f"available sources: {available_signals}."
            )

        self._sources[signal.id] = value

    @property
    def derivatives(self) -> tuple[Derivative, ...]:
        """Return the continuous states with the signal computing their derivative."""
        return self._derivatives

    @property
    def updates(self) -> tuple[Update, ...]:
        """Return the states set by an update, with the update signal and its trigger."""
        return self._updates

    @property
    def clocks(self) -> tuple[ClockSchedule, ...]:
        """Return the schedule of every clock in the system, which a solver has to drive."""
        return self._clocks

    def initial_values(self) -> dict[uuid.UUID, Any]:
        """Return a new source mapping while preserving backend value references."""
        return self._sources.copy()

    def signal_ids(self, stype: type[Signal[Any]]) -> tuple[uuid.UUID, ...]:
        return tuple(node.id for node in self.graph.signal_nodes if node.stype is stype)

    def vary(self, func: Callable[P, R]) -> Callable[P, R]:
        """Restore whole-value source assignments after each invocation of ``func``."""

        @functools.wraps(func)
        def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
            values = self._sources.copy()
            try:
                return func(*args, **kwargs)
            finally:
                self._sources = values

        return wrapped

    def evaluate(self, sources: Mapping[uuid.UUID, Any]) -> Mapping[uuid.UUID, Any]:
        """Evaluate one graph pass and return values for all signals in the system."""
        expected = set(self._sources)
        supplied = set(sources)
        if expected != supplied:
            missing = expected - supplied
            unexpected = supplied - expected

            signal_nodes = {node.id: node for node in self.graph.signal_nodes}
            missing = [signal_nodes[sid].path for sid in missing]
            unexpected = [signal_nodes[sid].path for sid in unexpected]

            raise ValueError(
                "supplied sources do not match expected sources; "
                f"missing: {missing}, unexpected: {unexpected}"
            )

        values = dict(sources)
        for node in self.graph.topological_order:
            if not isinstance(node, ConstraintNode):
                continue

            new_signals = node.fn(values)
            values.update(new_signals)
        return values
