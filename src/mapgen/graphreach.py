"""The one reachability walk over a nav graph."""

from __future__ import annotations

from collections.abc import Collection, Iterable

import networkx as nx


def reachable_from(graph: nx.DiGraph[int], starts: Iterable[int], blocked: Collection[int] = ()) -> set[int]:
    """The nodes a walk from any of `starts` reaches without entering a blocked node: one multi-source
    breadth-first search. A start that is blocked or not in the graph reaches nothing."""
    gone = blocked if isinstance(blocked, (set, frozenset)) else set(blocked)
    view: nx.DiGraph[int] = nx.subgraph_view(graph, filter_node=lambda n: n not in gone)
    sources = sorted({s for s in starts if s in view})
    return {node for layer in nx.bfs_layers(view, sources) for node in layer} if sources else set()
