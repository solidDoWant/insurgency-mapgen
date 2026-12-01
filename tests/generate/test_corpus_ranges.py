"""Reducing corpus metrics to the committed ranges keeps only numbers, metric keys and map names."""

from mapgen.generate.corpus_ranges import reduce_metrics, render

METRICS = {
    "schema": {"name": "corpus-metrics", "version": 1},
    "maps": ["b_coop", "a_coop"],
    "metrics": [
        {
            "name": "routes.count",
            "scope": "map",
            "count": 2,
            "min": 1,
            "q1": 1.25,
            "median": 1.5,
            "q3": 1.75,
            "max": 2,
            "min_at": {"map": "a_coop", "stage": None},
            "max_at": {"map": "b_coop", "stage": None},
            "values": [1, 2],
        },
        {
            "name": "routes.stages.length",
            "scope": "stage",
            "count": 1,
            "min": 3.0,
            "q1": 3.0,
            "median": 3.0,
            "q3": 3.0,
            "max": 3.0,
            "min_at": {"map": "a_coop", "stage": "1"},
            "max_at": {"map": "a_coop", "stage": "1"},
            "values": [3.0],
        },
    ],
}


def test_reduce_keeps_only_the_statistics_by_scope_and_key() -> None:
    assert reduce_metrics(METRICS, "ab" * 32) == {
        "schema": {"name": "corpus-ranges", "version": 1},
        "manifest_sha256": "ab" * 32,
        "maps": ["a_coop", "b_coop"],
        "metrics": {
            "map": {"routes.count": {"count": 2, "min": 1, "q1": 1.25, "median": 1.5, "q3": 1.75, "max": 2}},
            "stage": {
                "routes.stages.length": {"count": 1, "min": 3.0, "q1": 3.0, "median": 3.0, "q3": 3.0, "max": 3.0}
            },
        },
    }


def test_reduce_is_byte_identical_across_runs() -> None:
    assert render(reduce_metrics(METRICS, "ab" * 32)) == render(reduce_metrics(METRICS, "ab" * 32))
