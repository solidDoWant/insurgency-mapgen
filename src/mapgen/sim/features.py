"""The curriculum feature switches of a scenario, and the curriculum stages and exams that set them.

Each curriculum stage turns on only what it teaches. A switch that is off means the
run has none of that feature:

- `respawns`: off, nobody respawns. On, the game settings decide: the dead of both teams respawn at a capture.
- `training_waves`: on, dead agents come back in reinforcement waves (`mapgen.sim.settings.TrainingWaves`). The game
  has none in this mode; they keep a fight going on a region with nothing to capture. It needs `respawns`, and it is
  not part of the scenario: the level-1 environment reads the switch.
- `counterattacks`: off, a capture never starts a counterattack, whatever the game
  settings say. On, the game settings decide, as before.
- `objectives`: `all` plays the map's stages as they are. `none` keeps the stages and
  their spawn zones but takes away every objective, so nothing can be captured or
  destroyed. `capture` or `cache` keeps only the stages whose objective is of that
  kind, in their order and numbered again from 0.
- `stages`: keep only the first this many stages (after `objectives` has chosen them); None keeps all.
- `teammates`: off, each team keeps only its first agent.
- `explosives`: the kinds of explosive in play (`ExplosiveFeatures`: `frag`, `smoke`, `launcher`, `flash`, `fire`), all
  off by default. They are not part of the scenario: the environment that plays it adds the explosives hook with
  these kinds, and a commander can order a throw only of a kind that is on.
- `flash`: the switch of flashbangs. The level-1 and level-2 environments set `ExplosiveFeatures.flash` from it,
  so an agent that carries a flashbang can throw one, and a flash blinds the agents that see it
  (`mapgen.sim.explosive_use`).
- `loadout_variety`: off, played rounds give every agent the fixed kit of the engine baselines. On, the
  rounds that `mapgen.sim.jaxplay.prepare` plays with it give each agent a class kit sampled from its team's
  classes (`mapgen.sim.jaxplay.sampled_loadouts`), and the engagement model takes that kit's weapon.
- `drops`: off, a dead agent's weapon and grenades vanish. On, they become world items that an agent can pick
  up with the pickup intent (`mapgen.sim.jaxdrops`). Like `explosives`, it is not part of the scenario: the
  engagement hook that plays it reads the switch.
- `armour`: off, the engagement model ignores armour. On, the rounds that `mapgen.sim.jaxplay.prepare` plays with it
  scale the kill rate of shots at each agent by the damage factor of the armour in its kit (`mapgen.sim.armour`).
  Like `drops`, it is not part of the scenario: the engagement hook reads the switch.
- `aimed_zoom`: off, only a magnified optic in an agent's kit lengthens its half distance, by the zoom of its
  scope. On, the rounds that `mapgen.sim.jaxplay.prepare` plays with it also lengthen every other agent's half
  distance by the zoom of its weapon's sights (`mapgen.sim.aimed_zoom`). Like `drops`, it is not part of the
  scenario: the engagement hook reads the switch.
- `slide`: off, a level-0 bot cannot slide (neither a chosen slide nor a crouch from a sprint). On, the
  level-0 environment lets the policy choose a slide, which a
  bot that has sprinted long enough starts with the measured profile (`mapgen.sim.jaxmotor`). Like `drops`,
  it is not part of the scenario: the environment reads the switch.
- `doors` and `climbs`: the door and glass switches of `mapgen.sim.doors` and the
  ladder and surface switches of `mapgen.sim.climbs`, applied to the map as
  `apply_doors` and `apply_climbs` do (the human-like map, the one a batch plays).

The defaults are the run as it was before the switches: every feature the map and
the settings have, and no doors or climbs. With the defaults, `Features.apply` gives
back the scenario itself.

An `Exam` is built from its `CurriculumStage` and has no switches of its own, so a
stage's exam always runs with the same switches as the stage's training.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Final

from mapgen.sim.breakage import BY_OBJECTIVE
from mapgen.sim.climbs import ClimbFeatures, apply_climbs
from mapgen.sim.doors import DoorFeatures, apply_doors
from mapgen.sim.explosive_use import ExplosiveFeatures
from mapgen.sim.map import SimMap
from mapgen.sim.reach import stages_without_route
from mapgen.sim.settings import GameSettings
from mapgen.sim.workload import Scenario

# The values of the `objectives` switch, and the objective kind each keeps (None: every kind, or none at all).
OBJECTIVES: Final[dict[str, str | None]] = {"all": None, "none": None, "capture": "capture_zone", "cache": "cache"}


class FeaturesError(ValueError):
    """A switch has an unknown value, or the map has nothing the switches keep."""


def _without_door(sim: SimMap, entity: int) -> SimMap:
    return replace(sim, doors=tuple(d for d in sim.doors if d.entity != entity))


@dataclass(frozen=True)
class Features:
    """The feature switches of one scenario."""

    respawns: bool = True
    training_waves: bool = False
    counterattacks: bool = True
    objectives: str = "all"
    stages: int | None = None
    teammates: bool = True
    explosives: ExplosiveFeatures = field(default_factory=ExplosiveFeatures)
    flash: bool = False
    loadout_variety: bool = False
    drops: bool = False
    armour: bool = False
    aimed_zoom: bool = False
    slide: bool = False
    doors: DoorFeatures = field(default_factory=DoorFeatures)
    climbs: ClimbFeatures = field(default_factory=ClimbFeatures)

    def __post_init__(self) -> None:
        if self.objectives not in OBJECTIVES:
            raise FeaturesError(f"objectives must be one of {list(OBJECTIVES)}, not {self.objectives!r}")
        if self.stages is not None and self.stages < 1:
            raise FeaturesError(f"stages must be at least 1 or None, not {self.stages!r}")
        if self.training_waves and not self.respawns:
            raise FeaturesError("training_waves needs respawns")

    def game_settings(self, settings: GameSettings) -> GameSettings:
        """The game settings with the switched-off respawns and counterattacks taken out."""
        if not self.respawns:
            settings = replace(settings, capture_respawns=False, respawn_mode="game")
        if not self.counterattacks:
            settings = replace(settings, counterattack_disable=True)
        return settings

    def play_map(self, sim: SimMap) -> SimMap:
        """The map with the objectives the switch keeps, and the switched-on doors and climbs."""
        sim = apply_climbs(self._with_doors(sim), self.climbs)
        if self.objectives == "none":
            stages = tuple(replace(s, objective=None, stand_in_area=None, unreachable=False) for s in sim.stages)
            sim = replace(sim, stages=stages)
        elif self.objectives != "all":
            kind = OBJECTIVES[self.objectives]
            kept = [s for s in sim.stages if s.objective is not None and s.objective.kind == kind]
            if not kept:
                raise FeaturesError(f"map {sim.map_name!r} has no {self.objectives} objective")
            sim = replace(sim, stages=tuple(replace(s, index=i) for i, s in enumerate(kept)))
        if self.stages is not None and self.stages < len(sim.stages):
            sim = replace(sim, stages=sim.stages[: self.stages])
        return sim

    def _with_doors(self, sim: SimMap) -> SimMap:
        """`apply_doors`. The links across a wall that an objective takes away (`BY_OBJECTIVE`) are blocked, and only the
        stages after it have them (`SimStage.opened_links`). Where an objective has no route without such a link, the
        link is open for the whole round."""
        waiting = [d for d in sim.doors if d.opening_mode == BY_OBJECTIVE]
        shut = apply_doors(sim, self.doors)
        if not waiting:
            return shut
        cut = set(stages_without_route(shut))
        needed = {
            wall.entity
            for wall in waiting
            if cut - set(stages_without_route(apply_doors(_without_door(sim, wall.entity), self.doors)))
        }
        blocking = tuple(d for d in sim.doors if d.entity not in needed)
        played = apply_doors(replace(sim, doors=blocking), self.doors)
        # The links stay in the map, so that the later stages can take them.
        waits = {d.entity for d in waiting}
        edges = apply_doors(replace(sim, doors=tuple(d for d in sim.doors if d.entity not in waits)), self.doors).edges
        links = {(e.source, e.target) for e in edges} - {(e.source, e.target) for e in played.edges}
        return replace(played, doors=sim.doors, edges=edges, blocked_links=sim.blocked_links | links)

    def apply(self, scenario: Scenario) -> Scenario:
        """The scenario as the switches play it."""
        if (
            replace(
                self,
                training_waves=False,
                explosives=ExplosiveFeatures(),
                flash=False,
                loadout_variety=False,
                drops=False,
                armour=False,
                aimed_zoom=False,
                slide=False,
            )
            == Features()
        ):
            return scenario
        keep = list(range(len(scenario.teams)))
        if not self.teammates:
            keep = [i for i, team in enumerate(scenario.teams) if team not in scenario.teams[:i]]
        return replace(
            scenario,
            sim_map=self.play_map(scenario.sim_map),
            teams=tuple(scenario.teams[i] for i in keep),
            spawns=tuple(scenario.spawns[i] for i in keep),
            weapons=tuple(scenario.weapons[i] for i in keep),
            settings=self.game_settings(scenario.settings),
            level0=tuple(scenario.level0[i] for i in keep) if scenario.level0 else (),
        )


@dataclass(frozen=True)
class CurriculumStage:
    """A curriculum stage: its name and the switches its training and its exam run with."""

    name: str
    features: Features = field(default_factory=Features)

    def scenario(self, scenario: Scenario) -> Scenario:
        """A training scenario of the stage."""
        return self.features.apply(scenario)


@dataclass(frozen=True)
class Exam:
    """The exam of a curriculum stage. It takes the stage's switches; it has none of its own."""

    stage: CurriculumStage

    @property
    def features(self) -> Features:
        return self.stage.features

    def scenario(self, scenario: Scenario) -> Scenario:
        """An exam scenario, played with the stage's switches."""
        return self.stage.scenario(scenario)
