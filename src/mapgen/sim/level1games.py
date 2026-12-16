"""Many level-1 games stepped together: the device tick of every game in one call.

`step_games` plays one decision step of many `Level1Env`s. Each env's host parts of `Level1Env.step` (the orders,
the event trackers, the kill credit, the observation records) still run per env, in NumPy, as they do alone; the
device tick of all envs runs as one `vmap`ped call per program (`mapgen.sim.jaxbatch.step_together`), and so does
the teammate sight the step's info reads. Each env gets the bytes it gets from `Level1Env.step`.

The envs must have the same config, so their hooks name the same trace, and maps whose area and edge counts fall
in the same buckets (`mapgen.sim.jaxbatch.next_power_of_two`). A plugged level 0 is part of the trace: envs with a
level 0 step together only when they share its objects.
"""

from __future__ import annotations

from collections.abc import Sequence

from mapgen.sim.jaxbatch import step_together, teammate_sight_together
from mapgen.sim.level1env import Action, Level1Env, StepInfo, StepStart, TickStart
from mapgen.sim.simdevice import sim_device


def step_games(
    envs: Sequence[Level1Env],
    actions: Sequence[Action | None],
    opponent_actions: Sequence[Action | None],
    reports: Sequence[int],
) -> list[StepInfo]:
    """One decision step of each env, as `env.step(action, opponent_action, report)` gives it, with the device ticks
    of all envs played together. An env that is done still rides in the device calls, unchanged, so the calls keep
    their shapes while the other envs play on."""
    if not (len(envs) == len(actions) == len(opponent_actions) == len(reports)):
        raise ValueError("step_games needs one action, opponent action and report for each env")
    if not envs:
        return []
    ticks = {env.ticks_per_step for env in envs}
    if len(ticks) != 1:
        raise ValueError("envs stepped together need the same ticks per decision step")
    batches = [env.batch for env in envs]
    with sim_device():
        starts: list[StepStart] = [
            env.start_step(action, opponent)
            for env, action, opponent in zip(envs, actions, opponent_actions, strict=True)
        ]
        for _ in range(ticks.pop()):
            live = [k for k, env in enumerate(envs) if not env.done]
            if not live:
                break
            tick: dict[int, TickStart] = {k: envs[k].tick_start() for k in live}
            step_together(batches)
            for k in live:
                envs[k].tick_end(starts[k], tick[k])
        sights = teammate_sight_together(batches)
        return [
            env.end_step(start, report, sight)
            for env, start, report, sight in zip(envs, starts, reports, sights, strict=True)
        ]


__all__ = ["step_games"]
