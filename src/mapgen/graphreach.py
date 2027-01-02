"""The one reachability walk over a nav graph."""

from __future__ import annotations

from collections.abc import Collection, Iterable

import networkx as nx


def reachable_from(graph: nx.DiGraph[int], starts: Iterable[int], blocked: Collection[int] = ()) -> set[int]:
    """The nodes a walk from any of `starts` reaches without entering a blocked node: one multi-source
    breadth-first search. A start that is blocked or not in the graph reaches nothing."""
    gone = blocked if isinstance(blocked, (set, frozenset)) else set(blocked)
    adj = graph.succ
    visited: set[int] = set()
    queue: list[int] = []
    for source in starts:
        if source in adj and source not in gone and source not in visited:
            visited.add(source)
            queue.append(source)
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        for v in adj[u]:
            if v not in visited and v not in gone:
                visited.add(v)
                queue.append(v)
    return visited
