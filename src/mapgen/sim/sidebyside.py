"""Environments that play side by side in one compiled loop.

A `Playing` is the play of one environment, written as a generator: it asks for the ticks it wants, reads what the
device played, and returns its result. `play_alone` runs one. `play_side_by_side` runs many, and plays those with equal
programs on one map together (`mapgen.sim.jaxbatch.FramesTogether`): on a GPU most of the time of a tick is spent on
starting its work, whatever the number of rounds. Each environment keeps its own seed, settings, clock and orders, and
its result does not depend on the group it plays in."""

from __future__ import annotations

from collections.abc import Callable, Generator, Hashable, Iterator, Sequence
from typing import Any

from mapgen.sim.jaxbatch import FramesTogether, JaxBatch, play_together

# Yields the batch that is to play and the most ticks of it, gets what `JaxBatch.frames` gives, and may get fewer ticks
# than it asked for. It keeps one batch for its whole life.
type Playing[Result] = Generator[tuple[JaxBatch, int], Iterator[int], Result]


def play_alone[Result](playing: Playing[Result]) -> Result:
    """Run one play by itself."""
    try:
        batch, count = next(playing)
        while True:
            batch, count = playing.send(batch.frames(count))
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


__all__ = ["Playing", "play_alone", "play_side_by_side"]
