"""Which trial a sweep chooses: the smallest model within the exam noise band of the top score.

A larger network wins only when it beats the smaller one by more than the exam noise band; on a tie the smaller
one wins, because it is cheaper to run. The noise band of a trial is half its seed spread (`seed_spread` is the
lowest and highest seed score), the same band the sweep dashboard shows as `±`. The band that counts between two
trials is the one of the higher-scoring trial.

"Smaller" orders by the size settings the sweep space has, `SIZE_ORDER`: a trial is smaller than another when no
size setting is larger and one is smaller. Two trials where one is wider and the other deeper have no order. When
the trials in the band have no single smallest size, no order picks one, and the top-score trial is chosen with
that said in the reason.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from typing import Any, Final

# Each size setting, smallest value first. A numeric setting is ordered by value; the encoder by this list.
SIZE_ORDER: Final[dict[str, tuple[Any, ...] | None]] = {
    "hidden": None,
    "depth": None,
    "ring_encoder": ("concat", "conv"),
}


def noise(trial: Mapping[str, Any]) -> float:
    """Half the spread of the trial's seed scores; 0 without a spread."""
    spread = trial.get("seed_spread")
    if isinstance(spread, list) and len(spread) == 2:
        return (float(spread[1]) - float(spread[0])) / 2
    return 0.0


def _done(trials: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    out = [t for t in trials if t.get("status") == "done" and isinstance(t.get("score"), (int, float))]
    return sorted(out, key=lambda t: int(t["number"]))


def _top(trials: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    return max(trials, key=lambda t: (float(t["score"]), -int(t["number"])), default=None)


def _rank(name: str, value: Any) -> float | None:
    order = SIZE_ORDER[name]
    if order is None:
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
    return float(order.index(value)) if value in order else None


def _compare(a: Mapping[str, Any], b: Mapping[str, Any]) -> int | None:
    """-1 when `a` is smaller than `b`, 1 when larger, 0 when the same size, None with no order."""
    less = more = False
    for name in SIZE_ORDER:
        left, right = a["settings"].get(name), b["settings"].get(name)
        if left is None or right is None:
            continue
        x, y = _rank(name, left), _rank(name, right)
        if x is None or y is None:
            continue
        less |= x < y
        more |= x > y
    if less and more:
        return None
    return -1 if less else 1 if more else 0


def _size(trial: Mapping[str, Any]) -> tuple[tuple[str, Any], ...]:
    return tuple((n, trial["settings"][n]) for n in SIZE_ORDER if n in trial["settings"])


def _size_text(trial: Mapping[str, Any]) -> str:
    return ", ".join(f"{n}={v}" for n, v in _size(trial)) or "no size setting"


def choose(trials: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """`{"top", "chosen", "reason"}`: trial numbers (None without a finished trial) and why `chosen` was picked."""
    done = _done(trials)
    top = _top(done)
    if top is None:
        return {"top": None, "chosen": None, "reason": "no finished trial"}
    band = noise(top)
    floor = float(top["score"]) - band
    inside = [t for t in done if float(t["score"]) >= floor]
    minimal = [t for t in inside if not any(_compare(o, t) == -1 for o in inside)]
    sizes = {_size(t) for t in minimal}
    if len(sizes) > 1:
        return {
            "top": top["number"],
            "chosen": top["number"],
            "reason": (
                f"trials {', '.join(str(t['number']) for t in minimal)} are within the noise band of the top score "
                "but have no single smallest size (one is wider, another deeper), so the top-score trial is chosen"
            ),
        }
    pick = _top(minimal)
    assert pick is not None
    if pick["number"] == top["number"]:
        why = (
            f"trial {top['number']} ({_size_text(top)}) has the top score and no smaller trial is within its "
            f"noise band of {band:.4g}"
        )
    else:
        why = (
            f"trial {pick['number']} ({_size_text(pick)}) is within the noise band of {band:.4g} of the top score "
            f"of trial {top['number']} ({_size_text(top)}), and it is the smaller model"
        )
    return {"top": top["number"], "chosen": pick["number"], "reason": why}


def comparisons(trials: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """For each size setting, each larger value against the next smaller one among the finished trials.

    A value is represented by its top-score trial. `outcome` is `larger won` when the larger value scores higher
    by more than the noise band of the higher-scoring trial, `smaller won` for the reverse, else `tie`.
    """
    done = _done(trials)
    out: list[dict[str, Any]] = []
    for name in SIZE_ORDER:
        by_value: dict[float, tuple[Any, Mapping[str, Any]]] = {}
        for t in done:
            value = t["settings"].get(name)
            rank = None if value is None else _rank(name, value)
            if rank is None:
                continue
            held = by_value.get(rank)
            if held is None or (float(t["score"]), -int(t["number"])) > (
                float(held[1]["score"]),
                -int(held[1]["number"]),
            ):
                by_value[rank] = (value, t)
        ranks = sorted(by_value)
        for small, large in itertools.pairwise(ranks):
            (sv, st), (lv, lt) = by_value[small], by_value[large]
            diff = float(lt["score"]) - float(st["score"])
            higher = lt if diff >= 0 else st
            outcome = "tie" if abs(diff) <= noise(higher) else "larger won" if diff > 0 else "smaller won"
            out.append(
                {
                    "setting": name,
                    "smaller": {"value": sv, "trial": st["number"], "score": float(st["score"]), "noise": noise(st)},
                    "larger": {"value": lv, "trial": lt["number"], "score": float(lt["score"]), "noise": noise(lt)},
                    "outcome": outcome,
                }
            )
    return out
