from __future__ import annotations

import hashlib
from collections.abc import Collection
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from mapgen.graphreach import reachable_from
from mapgen.hashing import file_sha256
from mapgen.stats import median, quantile


def test_file_sha256_matches_hashlib_over_chunk_boundaries(tmp_path: Path) -> None:
    for size in (0, 1, (1 << 20) - 1, 1 << 20, (1 << 20) + 1):
        path = tmp_path / f"f{size}"
        data = bytes(range(256)) * (size // 256) + bytes(size % 256)
        path.write_bytes(data)
        assert file_sha256(path) == hashlib.sha256(data).hexdigest()


def test_median_of_odd_even_and_empty() -> None:
    assert median([3.0, 1.0, 2.0]) == 2.0
    assert median([4.0, 1.0, 2.0, 3.0]) == 2.5
    assert median(x for x in [5.0]) == 5.0
    assert median([]) is None


def test_quantile_interpolates_and_is_none_for_empty() -> None:
    assert quantile([0.0, 10.0], 0.25) == 2.5
    assert quantile([1.0, 2.0, 3.0], 1.0) == 3.0
    assert quantile([], 0.5) is None
    assert quantile([1.0, 5.0, 9.0], 0.5) == float(np.quantile([1.0, 5.0, 9.0], 0.5))


def _graph() -> nx.DiGraph[int]:
    graph: nx.DiGraph[int] = nx.DiGraph()
    graph.add_edges_from([(1, 2), (2, 3), (3, 4), (5, 3), (6, 7)])
    return graph


@pytest.mark.parametrize(
    ("starts", "blocked", "expected"),
    [
        ([1], (), {1, 2, 3, 4}),
        ([1, 5], (), {1, 2, 3, 4, 5}),
        ([1], (3,), {1, 2}),
        ([1, 6], {2}, {1, 6, 7}),
        ([2], (2,), set()),
        ([99], (), set()),
        ([], (), set()),
    ],
)
def test_reachable_from_is_a_directed_multi_source_walk(
    starts: list[int], blocked: Collection[int], expected: set[int]
) -> None:
    assert reachable_from(_graph(), starts, blocked) == expected
