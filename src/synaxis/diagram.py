"""Graphviz rendering for compiled computation graphs."""

from .core.graph import (
    ComputationGraph,
    ConnectionNode,
    Node,
    SignalNode,
)
from .core.signals import (
    Clock,
    Input,
    Internal,
    Noise,
    Output,
    Param,
    State,
    StateDerivative,
    StateUpdate,
    Time,
)


def to_dot(graph: ComputationGraph, explicit_connection: bool = True) -> str:
    """Return a Graphviz DOT representation of a computation graph."""
    predecessors = graph.predecessors
    connection_nodes = {node for node in graph.successors if isinstance(node, ConnectionNode)}
    node_ids: dict[Node, str] = {
        node: f"node_{index}"
        for index, node in enumerate(graph.successors)
        if explicit_connection or node not in connection_nodes
    }
    lines = [
        "digraph computation_graph {",
        "  rankdir=LR;",
        '  node [fontname="Helvetica"];',
    ]

    for node, node_id in node_ids.items():
        label = node.path
        shape = "box"
        color = "#ffffff"
        style = "filled"

        if isinstance(node, SignalNode):
            label = f"({node.stype.__name__})\n{node.path}"
            shape = "ellipse"
            style = "filled"
            color = "#ffffff"
            if node.stype is Input:
                color = "#d9ead3"
            elif node.stype is Param:
                color = "#e6e6e6"
            elif node.stype is State:
                color = "#fff2cc"
            elif node.stype is Time:
                shape = "diamond"
                color = "#fce5cd"
            elif node.stype is Clock:
                shape = "diamond"
                color = "#d9d2e9"
            elif node.stype is Noise:
                color = "#f4cccc"
            elif node.stype is Output:
                color = "#cfe2f3"
            elif node.stype is Internal:
                color = "#ead1dc"
                style = style + ", dashed"
            elif node.stype in (StateDerivative, StateUpdate):
                shape = "box"
                style = style + ", rounded"

        lines.append(
            f"  {node_id} [label={_quote(label)}, shape={shape}, "
            f"style={_quote(style)}, fillcolor={_quote(color)}];"
        )

    for source, successors in graph.successors.items():
        for target in successors:
            hidden_connection = source in connection_nodes or target in connection_nodes
            if not explicit_connection and hidden_connection:
                continue
            lines.append(f"  {node_ids[source]} -> {node_ids[target]};")

    if not explicit_connection:
        for connection in connection_nodes:
            for source in predecessors[connection]:
                for target in graph.successors[connection]:
                    lines.append(f"  {node_ids[source]} -> {node_ids[target]} [style=dotted];")

    lines.append("}")
    return "\n".join(lines)


def _quote(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{escaped}"'
