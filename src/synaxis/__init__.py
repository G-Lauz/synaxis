import importlib
import types
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

from .core import (
    Clock,
    CompiledSystem,
    Input,
    Internal,
    Noise,
    Output,
    Param,
    Signal,
    State,
    StateDerivative,
    StateUpdate,
    System,
    Time,
)

try:
    __version__ = version("synaxis")
except PackageNotFoundError:  # running from a source tree without an install
    __version__ = "0.0.0+unknown"

_SUBMODULES = frozenset({"blocks", "controller", "core", "diagram", "dynamics", "solvers"})

if TYPE_CHECKING:
    from . import blocks, controller, core, diagram, dynamics, solvers


def __getattr__(name: str) -> types.ModuleType:
    if name in _SUBMODULES:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _SUBMODULES)


__all__ = [
    "Clock",
    "CompiledSystem",
    "Input",
    "Internal",
    "Noise",
    "Output",
    "Param",
    "Signal",
    "State",
    "StateDerivative",
    "StateUpdate",
    "System",
    "Time",
    "__version__",
    "blocks",
    "controller",
    "core",
    "diagram",
    "dynamics",
    "solvers",
]
