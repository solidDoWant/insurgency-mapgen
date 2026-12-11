from __future__ import annotations

from mapgen.sim.examcache import ScriptedReference


def test_scripted_scores_are_computed_once_per_split() -> None:
    calls: list[str] = []
    cache = ScriptedReference()

    def compute(split: str) -> dict[str, float]:
        calls.append(split)
        return {"return": float(len(calls))}

    first = cache.get("holdout", compute, "holdout")
    again = cache.get("holdout", compute, "holdout")
    other = cache.get("training", compute, "training")
    assert calls == ["holdout", "training"]
    assert first == again == {"return": 1.0}
    assert other == {"return": 2.0}


def test_a_caller_changing_the_scores_does_not_change_the_cache() -> None:
    cache = ScriptedReference()
    scores = cache.get("holdout", lambda: {"return": 1.0})
    scores["return"] = 99.0
    assert cache.get("holdout", lambda: {"return": 5.0}) == {"return": 1.0}


def test_each_cache_computes_its_own_scores() -> None:
    assert ScriptedReference().get("holdout", lambda: {"a": 1}) == {"a": 1}
    assert ScriptedReference().get("holdout", lambda: {"a": 2}) == {"a": 2}
