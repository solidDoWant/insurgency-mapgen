"""Environments that play side by side in one compiled loop.

A `Playing` is the play of one environment, written as a generator: it asks for the ticks it wants, reads what the
device played, and returns its result. `play_alone` runs one. `play_side_by_side` runs many, and plays those with equal
programs on one map together (`mapgen.sim.jaxbatch.FramesTogether`): on a GPU most of the time of a tick is spent on
starting its work, whatever the number of rounds. Each environment keeps its own seed, settings, clock and orders, and
its result does not depend on the group it plays in.

A play can also ask for a `Whole` play, one call that the device plays to its end (`mapgen.sim.level2commanders`):
`play_wholes_side_by_side` runs those."""

from __future__ import annotations

from collections.abc import Callable, Generator, Hashable, Sequence
from typing import Any, Protocol

from mapgen.sim.jaxbatch import FramesTogether, JaxBatch, play_together


class Whole(Protocol):
    """A play in one call, ready to start."""

    @property
    def batch(self) -> JaxBatch: ...

    def alone(self) -> Any:
        """Play it by itself and give what it brought."""

    @staticmethod
    def together(wholes: Sequence[Any], most: int) -> list[Any]:
        """Play those of one program in one loop of `most` places and give what each brought."""


# Yields the batch that is to play and the most ticks of it, gets what `JaxBatch.frames` gives, and may get fewer ticks
# than it asked for. It keeps one batch for its whole life. Or it yields `Whole` plays and gets what each brought.
type Playing[Result] = Generator[Any, Any, Result]


def play_alone[Result](playing: Playing[Result]) -> Result:
    """Run one play by itself."""
    try:
        asked = next(playing)
        while True:
            asked = playing.send(asked[0].frames(asked[1]) if isinstance(asked, tuple) else asked.alone())
    except StopIteration as end:
        result: Result = end.value
        return result


def play_side_by_side[Result](
    plays: Sequence[Playing[Result]], most: int, ended: Callable[[int], object] = lambda count: None
) -> list[Result]:
    """Run all `plays` and give their results in order. Those that can share a loop play in groups of at most `most`,
    a group filled up to a power of two, so that few programs are compiled. A group plays as many ticks at a time as
    all its members want. `ended` is told how many have ended, each time that one does."""
    results: list[Any] = [None] * len(plays)
    wants: dict[int, tuple[JaxBatch, int]] = {}

    def go_on(k: int, start: Callable[[], tuple[JaxBatch, int]]) -> None:
        try:
            wants[k] = start()
        except StopIteration as end:
            wants.pop(k, None)
            results[k] = end.value
            ended(len(plays) - len(waiting) - len(wants))

    waiting = set(range(len(plays)))
    for k, playing in enumerate(plays):
        waiting.discard(k)
        go_on(k, lambda playing=playing: next(playing))
    groups = [(members, _group([wants[k][0] for k in members])) for members in _groups(wants, most)]
    while wants:
        for members, group in groups:
            going = [k in wants for k in members]
            if not any(going):
                continue
            count = min(wants[k][1] for k in members if k in wants)
            for k, frames in zip(members, group.frames(count, going), strict=True):
                if k in wants:
                    go_on(k, lambda k=k, frames=frames: plays[k].send(frames))
    return results


def play_wholes_side_by_side[Result](
    plays: Sequence[Playing[Result]], most: int, ended: Callable[[int], object] = lambda count: None
) -> list[Result]:
    """`play_side_by_side` of plays that ask for `Whole` plays. A group is made anew for each of them, since a play can
    ask for plays of different programs, one after the other. With `most` over 1 every group has `most` places, also a
    group of one, so that the number of plays is no part of a program."""
    results: list[Any] = [None] * len(plays)
    wants: dict[int, Any] = {}
    over = 0

    def go_on(k: int, start: Callable[[], Any]) -> None:
        nonlocal over
        try:
            wants[k] = start()
        except StopIteration as end:
            results[k] = end.value
            over += 1
            ended(over)

    for k, playing in enumerate(plays):
        go_on(k, lambda playing=playing: next(playing))
    while wants:
        alike: dict[Hashable, list[int]] = {}
        for k, whole in wants.items():
            shape = play_together(whole.batch) if most > 1 and whole.joins else None
            alike.setdefault(("alone", k) if shape is None else (shape,), []).append(k)
        asked, wants = wants, {}
        for same in alike.values():
            for i in range(0, len(same), max(most, 1)):
                members = same[i : i + max(most, 1)]
                wholes = [asked[k] for k in members]
                shared = most > 1 and wholes[0].joins and play_together(wholes[0].batch) is not None
                logs = type(wholes[0]).together(wholes, most) if shared else [wholes[0].alone()]
                for k, log in zip(members, logs, strict=True):
                    go_on(k, lambda k=k, log=log: plays[k].send(log))
    return results


def _groups(wants: dict[int, tuple[JaxBatch, int]], most: int) -> list[list[int]]:
    """The plays that go together, by the map and the program of their batches."""
    if most <= 1:
        return [[k] for k in wants]
    alike: dict[Hashable, list[int]] = {}
    for k, (batch, _) in wants.items():
        shape = play_together(batch)
        alike.setdefault(("alone", k) if shape is None else (shape,), []).append(k)
    return [members[i : i + most] for members in alike.values() for i in range(0, len(members), most)]


def _group(batches: Sequence[JaxBatch]) -> FramesTogether:
    return FramesTogether(batches, 1 << (len(batches) - 1).bit_length())


__all__ = ["Playing", "Whole", "play_alone", "play_side_by_side", "play_wholes_side_by_side"]
