"""The level-1 training environment: bots play goals on a region of a stock map, level 0 plays the motion.

`Level1Env` is a batch of rounds of one region of a stock map (`mapgen.sim.regionmap.region_sim_map`) on the JAX
core (`mapgen.sim.jaxbatch.JaxBatch`). The learner is team 2: `Level1Config.learners` bots, each given one
goal per decision. A goal is a `mapgen.sim.jaxskills.Goals` row in its small form (`Action`): a kind (move to an
area, hold an angle, clear a room, follow a route; `NO_GOAL` keeps the bot standing), an area, the point a hold
watches and up to `ROUTE_WIDTH` areas. The goals and the spawns are nav areas of the region. One decision runs
the level-1 skills (`mapgen.sim.jaxskills`) and level 0 (`mapgen.sim.jaxmotor`) for the ticks of one decision
step (`mapgen.sim.policy.DECISION_STEP`, 10 Hz). Opponents (team 3) are passive: they stand still, and with
`Level1Config.opponents == "shooting"` they shoot what they see.

Level 0 is frozen. By default the learners' intents pass to the batch as they are (the scripted level 0 on the
batch's own walk). A `Level0Plug` (a level 0 of `mapgen.sim.level0hook`: `scripted_level0`, or `learned_level0`
with its parameters) plays the learners, and opponents that take goals, through the motor instead
(`mapgen.sim.level0hook.Level0Hook`): level 0 gets each learner's order `Level1Config.order_latency` late, resolved by
the conflict rules (`mapgen.sim.level0hook.under_order_rules`), and moves, turns and fires the bot. Its parameters are
held fixed (`frozen_level0`), so no gradient reaches them.

The observation and the action are the two small named tuples `Observation` and `Action`; nothing else of the
environment depends on their layout. The environment gives no reward: it gives what happened in a step
(`StepInfo`) for a reward to be made from.

What a stage switches on (`Level1Config.stage`): `teammates` off keeps one bot in each team; the doors, climbs,
explosives and flash switches are those of `mapgen.sim.features`. `level1_envs` plays the regions of the sampler,
never a held-out map unless asked.

Combat (`Level1Config.combat`) gives every bot the gun of its class kit (`mapgen.sim.kits`): fire cycles,
magazines and reloads come from `mapgen.sim.jaxguns` through the engagement hook, with no combat rules of this
module's own. Each episode samples, from the seed, the level-0 skill knobs of every bot
(`mapgen.sim.settings.Level0Knobs`, inside `KNOB_RANGES`) and the server settings (`sample_settings`). Both are in
the observation (`Observation.knobs`, `Observation.settings`), so a policy can adapt to them. The reaction time
changes the engagement; the other knobs are inputs for the learned level 0. With the stage's `respawns` switch on,
the region gets one synthetic stage whose spawn zones are the nav areas the bots spawn in. Nothing is captured there,
so the game's rules bring nobody back; the stage's `training_waves` switch adds reinforcement waves
(`mapgen.sim.settings.TrainingWaves`, with sampled counts and ratios) that do. With `respawns` off nobody respawns.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import (
    _level1env_orders,
    _level1env_senses,
    habits,
    kit_table,
    level1areas,
    level1device,
    level1guns,
    level1hearing,
    level1held,
    level1hints,
    level1items,
    level1memory,
    level1own,
    level1recall,
    level1reports,
    level1senses,
    level1sight,
    level1watch,
)
from mapgen.sim._level1env_types import (
    _CHARGE_ASKS,
    _HABIT_STREAM,  # noqa: F401
    _OPPONENT_POLICIES,
    ARMOUR_FACTORS,
    CACHE_KIT,
    CLOCK_STREAM,  # noqa: F401
    CORE_READS,  # noqa: F401
    CUT_COLUMNS,  # noqa: F401
    DEFAULT_KIT,  # noqa: F401
    EVENT_FIELDS,  # noqa: F401
    FEED_TICKS,  # noqa: F401
    FIRE_SLOTS,  # noqa: F401
    GRENADE_READS,  # noqa: F401
    GUN_READS,  # noqa: F401
    HIT_QUARTER,  # noqa: F401
    ITEM_LOOK_STREAM,  # noqa: F401
    KNOB_NAMES,
    KNOB_RANGES,
    LEARNER_TEAM,
    LOW_AMMO_SHARE,
    LOW_START_STREAM,
    MARK_SECONDS,  # noqa: F401
    OPPONENT_TEAM,
    ROUTE_WIDTH,
    SCRIPTED_FIRE,
    SCRIPTED_LAUNCH,
    SCRIPTED_URGENCY,
    SIGHTS_BY_RULE,  # noqa: F401
    TEAM_READS,  # noqa: F401
    TEAM_TRUTH_COLUMNS,  # noqa: F401
    TEAMMATE_FIELDS,  # noqa: F401
    Action,
    CacheHealth,
    GoalState,
    HeadOrders,
    Knowledge,
    LearnerState,
    Level0Plug,
    Level1Config,
    Level1EnvError,
    Level1Episode,
    MapKnowledge,
    Memory,
    Observation,
    Opponents,  # noqa: F401
    OuterRounds,
    OwnState,
    Perception,
    StepInfo,
    StepStart,
    TeamChannels,
    TeamTruth,
    TickStart,
    _area_center,  # noqa: F401
    _BoundJit,
    _call_draws,  # noqa: F401
    _check_plugged_level0,
    _check_secondary_damage,
    _class_index,
    _jit_mate_sight,
    _learner_policy,
    _learners,  # noqa: F401
    _opponents,  # noqa: F401
    _peek_or,  # noqa: F401
    _round_spares,  # noqa: F401
    _slow_errors,  # noqa: F401
    _with_orders,  # noqa: F401
    carry_out_throw,
    draw_knobs,
    drawn_clocks,
    gun_names,
    knobs_at,
    learned_hook,
    left_to_level0,  # noqa: F401
    no_action,
    no_orders,
    observe,
    scripted_commands,
)
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.areafeatures import (
    FEATURES,  # noqa: F401
    AreaFeatures,
)
from mapgen.sim.bullet_damage import FULL_HEALTH  # noqa: F401
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import (
    BUNDLE,  # noqa: F401
    C4,  # noqa: F401
    FIRE,  # noqa: F401
    FIRE_KINDS,  # noqa: F401
    INCENDIARY,  # noqa: F401
    NEAREST_ENEMY,
    ExplosiveCommand,
    ticks,
)
from mapgen.sim.explosive_use import KINDS as EXPLOSIVE_KINDS  # noqa: F401
from mapgen.sim.explosives import ExplosiveTables, build_tables
from mapgen.sim.fireperception import SEEN_KINDS  # noqa: F401
from mapgen.sim.guns import BURST, SEMI  # noqa: F401
from mapgen.sim.hullfield import HullField
from mapgen.sim.jaxbatch import (
    JaxBatch,
    JaxCheckpointRules,
    JaxEngagement,
    JaxPolicies,
    JaxTeam,
    as_held,
    next_power_of_two,
    peek,
    round_keys,
)
from mapgen.sim.jaxdrops import ITEM  # noqa: F401
from mapgen.sim.jaxexplosives import CACHE_MIDDLE, LYING, JaxExplosives  # noqa: F401
from mapgen.sim.jaxguns import MODE_FEATURES  # noqa: F401
from mapgen.sim.jaxkits import JaxKits
from mapgen.sim.jaxmotor import FIRE_WEAPON, PEEK_HOLD, IntentArrays
from mapgen.sim.jaxprotection import JaxSpawnProtection
from mapgen.sim.jaxresupply import JaxResupply
from mapgen.sim.jaxsightmemory import NEVER, JaxSightMemory
from mapgen.sim.jaxskills import (
    SkillState,
    idle_skill_intents,
    jax_skill_params,
    skill_state,
)
from mapgen.sim.jumplinks import without_jumps
from mapgen.sim.kit_draw import Pool
from mapgen.sim.kit_table import KitTable
from mapgen.sim.kits import SECURITY_VEST, attacker_weapons, kit_guns, secondary_guns, secondary_of
from mapgen.sim.launcher_flight import INTERIM_LAUNCHER_SPREAD
from mapgen.sim.level0env import MIN_START_SEPARATION
from mapgen.sim.level0hook import (  # noqa: F401
    PICKUP_HAS,
    PICKUP_KIND,
    PICKUP_POINT,
    Level0,
    Level0Hook,
    frozen_level0,
    latency_steps,
    learned_level0,
    scripted_level0,
)
from mapgen.sim.level0loadout import ARMOUR_CLASSES
from mapgen.sim.level0tables import region_world
from mapgen.sim.level1charges import CHARGE_KIT, charges_only, is_charge_stage
from mapgen.sim.level1contract import AREA_COLUMNS, OWN_RESERVED, TEAM_RESERVED  # noqa: F401
from mapgen.sim.level1order import (
    WAYPOINTS,
    GoalOrder,
    HeldOrder,
)
from mapgen.sim.level1own import (
    LEVEL0_OWN_FIELDS,  # noqa: F401
    OwnLevel0,
)
from mapgen.sim.level1watch import UTILITY_LATE, UTILITY_NO_KIT, UTILITY_NOT_FAILED
from mapgen.sim.limits import (
    AIM_ERROR_DEG,
    SHARE_DELAY,  # noqa: F401
)
from mapgen.sim.map import SimMap, SimStage, SimZone
from mapgen.sim.ordercontract import URGENCIES
from mapgen.sim.policy import DECISION_STEP, TeamOrders
from mapgen.sim.regions import Region, RegionSource, sample_regions
from mapgen.sim.settings import (
    SETTING_NAMES,
    Darkness,  # noqa: F401
    sample_settings,
    sample_training_waves,
    setting_inputs,
    setting_values,
)
from mapgen.sim.sight import (
    LOOK_TICKS,  # noqa: F401
    region_table,
)
from mapgen.sim.simdevice import on_sim_device, to_device
from mapgen.sim.skill_params import SkillParams


def sample_episode(config: Level1Config, seed: int, bots: int) -> Level1Episode:
    """The knobs of `bots` bots and the server settings of an episode: the same for the same seed."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    knobs = draw_knobs(rng, seed, bots)
    settings = sample_settings(int(rng.integers(2**31 - 1)), config.settings)
    return Level1Episode(knobs, settings, sample_training_waves(int(rng.integers(2**31 - 1))), low_light=None)


@on_sim_device
class Level1Env:
    """A batch of level-1 rounds on one region: build one, then `step` it with goals."""

    _report_rules: dict[int, level1reports.Rules]

    def __init__(  # noqa: PLR0912, PLR0915
        self,
        sim_map: SimMap,
        config: Level1Config,
        seed: int,
        *,
        first_round: int = 0,
        explosive_tables: ExplosiveTables | None = None,
        level0: Level0Plug | None = None,
        commands: Callable[[IntentArrays], TeamOrders] | None = None,
        episode: Level1Episode | None = None,
        play_seed: int | None = None,
        record_blast_damage: bool = False,
        hull_field: HullField | None = None,
        rays: int = 0,
        region: Region | None = None,
        outer: OuterRounds | None = None,
    ) -> None:
        """`level0` plays the learners, and opponents that take goals, through the motor (see the module); without it
        `commands` (by default `scripted_commands`) turns their intents into the batch's orders. `play_seed` replaces
        the seed of what happens during the rounds (the round keys of the level-1 and level-0 skills, the enemy-event
        draws), while `seed` still decides the starts. Two envs with the same `seed` and `episode` and different
        `play_seed` begin from the same starts. `record_blast_damage` makes the explosives hook keep the damage of
        each blast, for the exam's blast tally (`mapgen.sim.level1blast`). `rays` is the size of the ray ring a level
        0 reads, cast on `hull_field` (without one the ring reads open space). Sight is level 0's
        (`mapgen.sim.sight`): the coarse table of `region`, and the eye line in `hull_field`. Both default to those
        `sim_map` carries."""
        features = config.stage.features
        if not sim_map.areas:
            raise Level1EnvError(f"map {sim_map.map_name!r} has no areas")
        hull_field = sim_map.hull_field if hull_field is None else hull_field
        region = sim_map.region if region is None else region
        if level0 is not None:
            _check_plugged_level0(config, hull_field)
        self.config, self.seed = config, seed
        self._outer = outer
        self.sim_map = (
            features.play_map(sim_map if config.jumping else without_jumps(sim_map)) if outer is None else outer.sim_map
        )
        self.learners, opponents = config.team_sizes()
        ids = [a.id for a in self.sim_map.areas]
        # A round of level 1's own about a cache.
        cache_round = features.objectives == "cache" and outer is None
        # Whether the map's stages hold real spawn zones. Else a stage with respawns makes every area one.
        zones_kept = cache_round or config.supply or outer is not None
        starts = {LEARNER_TEAM: ids, OPPONENT_TEAM: ids}
        if cache_round:
            # Each side starts in its spawn zone, where it also gets its new kits.
            zones = (self.sim_map.stages[0].attacker_spawn, self.sim_map.stages[0].defender_spawn)
            starts |= {zone.team: list(zone.nav_areas) for zone in zones if zone is not None}
        agents = [AgentSpec(LEARNER_TEAM, tuple((i,) for i in starts[LEARNER_TEAM])) for _ in range(self.learners)] + [
            AgentSpec(OPPONENT_TEAM, tuple((i,) for i in starts[OPPONENT_TEAM])) for _ in range(opponents)
        ]
        # The teams a level-1 policy commands.
        commanded = (LEARNER_TEAM, OPPONENT_TEAM) if config.opponents == "goals" else (LEARNER_TEAM,)
        weapons = attacker_weapons(len(agents))
        # Both sides carry the security kits' guns, so they wear the security vest. A drawn kit has the vest it bought.
        vests = [SECURITY_VEST] * len(weapons)
        if outer is not None:
            agents, commanded = list(outer.agents), outer.commanded
            weapons, vests = list(outer.weapons), list(outer.vests)
            self.learners = sum(a.team == LEARNER_TEAM for a in agents)
        self.explosives = replace(features.explosives, flash=features.flash)
        throws = any(self.explosives.enabled())
        if throws and explosive_tables is None:
            raise Level1EnvError("a stage with explosives on needs the explosive tables of the map")
        if config.live_grenades and not (throws and explosive_tables is not None):
            raise Level1EnvError("live grenades need a stage with explosives on")
        if config.voice_lines and not config.live_grenades:
            raise Level1EnvError("voice lines need live grenades, whose heard rows carry them")
        self._policy_hook = self._policies(len(agents), None if level0 is not None else commands or scripted_commands)
        # An exam passes the episode it wants; training lets the seed draw one.
        self.episode = episode or sample_episode(config, seed, len(agents))
        # Every bot moves through the motor: a commanded team under the level 0 when one is plugged in, every other
        # bot under the scripted level 0 along the walk its policy chose.
        self._weapons = weapons
        # The kits of every life, dealt by the seed alone, so two exams of one seed play the same ones. A level above
        # deals its own.
        self.kits: KitTable | None = None if outer is None else outer.kits
        if config.drawn_kits and outer is None:
            self.kits = kit_table.plan(
                Pool.live(),
                seed,
                config.rounds,
                [int(a.team == OPPONENT_TEAM) for a in agents],
                budget=config.kit_budget,
                stock_sides=[i for i, team in enumerate((LEARNER_TEAM, OPPONENT_TEAM)) if team == config.stock_team],
                least=config.kit_rows,
            )
            if is_charge_stage(config.stage):
                self.kits = charges_only(self.kits)
        if self.kits is not None:
            self._kit_armour = kit_table.armour_classes(self.kits)
        seconds = [secondary_of(w) for w in weapons] if config.secondary_gun and self.kits is None else None
        _check_secondary_damage(seconds)
        # Opponents that take goals are a level-1 policy too, so they play over the same level 0.
        self._level0_hook: Level0Hook | None = None
        motor_knobs = self.episode.knobs[: len(agents)]
        if outer is not None and outer.motor_knobs is not None:
            motor_knobs = outer.motor_knobs
        if level0 is not None:
            self._level0_hook = learned_hook(
                level0,
                self._policy_hook,
                commanded,
                gun_catalogue=gun_names(weapons, self.kits, seconds or ()),
                latency=config.order_latency,
                knobs=motor_knobs,
                rays=rays,
                field=hull_field,
                slides=features.slide,
                jumps=config.jumping,
                pickups=config.contract,
                launcher=features.explosives.launcher,
                sights=config.sights,
            )
            self._motor_hook = self._level0_hook
        else:
            self._motor_hook = Level0Hook(
                self._policy_hook,
                LEARNER_TEAM,
                None,
                (),
                scripted_teams=(LEARNER_TEAM, OPPONENT_TEAM),
                # Under a level above, the bots' intents reach their motor as late as in its scripted rounds, and so do
                # the pickup orders.
                latency=0 if outer is None else latency_steps(config.order_latency, TICK),
                knobs=motor_knobs,
                field=hull_field,
                pickups=outer is not None and features.drops,
                sights=config.sights,
                jumps=config.jumping,
            )
        hooks: list[Any] = [self._motor_hook]
        if self.kits is not None:
            # The explosives and the engagement read the kit of the life that begins in this tick, so it comes before
            # them. Level 0's hook stays the first one.
            hooks.append(JaxKits(self.kits))
        self._explosives: JaxExplosives | None = None
        # The explosives keep what the exam's blast tally counts.
        self.records_blasts = False
        # Only a round with a weapon cache or with a supply place has it.
        self._resupply: JaxResupply | None = None
        if throws and explosive_tables is not None:
            charges = is_charge_stage(config.stage)
            kit = dict(CHARGE_KIT if charges else config.kit)
            fire_commands: list[ExplosiveCommand] = []
            scripted = SCRIPTED_FIRE if config.scripted_fire and not charges else ()
            # A fixed kit holds a launcher only when the config gives it one.
            if (
                self.explosives.launcher
                and config.scripted_launcher
                and not charges
                and (self.kits is not None or "launcher" in kit)
            ):
                scripted = (*scripted, *SCRIPTED_LAUNCH)
            if self.explosives.fire and not charges:
                for _, name in scripted:
                    kit.setdefault(name, 1)
                opponents = range(self.learners, len(agents))
                fire_commands = [
                    ExplosiveCommand(r, ticks(seconds), thrower, name, NEAREST_ENEMY)
                    for seconds, name in scripted
                    for r, thrower in enumerate(
                        [self.learners] * config.rounds
                        if self.kits is None
                        else kit_table.holders(self.kits, name, opponents)
                    )
                ]
            self.records_blasts = record_blast_damage and config.live_grenades
            self._explosives = JaxExplosives(
                explosive_tables,
                [
                    dict(CACHE_KIT) | kit
                    if cache_round and not charges and a.team == self.sim_map.attacking_team
                    else kit
                    for a in agents
                ],
                fire_commands,
                features=self.explosives,
                policy_throws=True,
                charge_hold=config.charge_hold,
                record_victims=True,
                record_damage=record_blast_damage,
                view_turns=config.position_noise is not None,
                launcher_spread=INTERIM_LAUNCHER_SPREAD if self.explosives.launcher else None,
                # A level above gives every launcher the default aim error, as over its scripted levels.
                aim_spread=[k.aim_spread for k in self.episode.knobs[: len(agents)]]
                if outer is None
                else AIM_ERROR_DEG,
                game_settings=self.episode.settings,
                # The respawn stage makes every area a spawn zone, only to say where the bots may appear.
                spawn_areas=zones_kept or not features.respawns,
                uncooked=None if outer is None else outer.server_bots,
                bots_flee=outer is not None and any(outer.server_bots or ()),
            )
            hooks.append(self._explosives)
        if zones_kept:
            self._resupply = JaxResupply(self.episode.settings, who=None if outer is None else outer.resupplied)
            hooks.append(self._resupply)
        plays_guns, drawn = config.combat, self.kits is not None
        guns = kit_guns(weapons, vests=vests) if plays_guns and not drawn else None
        # The stage tables turn drops on; only the contract plays them, and only with combat: a dropped item is a gun of
        # the catalogue.
        drops = features.drops and config.contract and plays_guns
        # The weapon and the played stats of each row of the gun catalogue.
        self._gun_weapons = [*weapons, *(w for w in seconds or () if w is not None)]
        self._gun_stats: np.ndarray[Any, Any] | None = None
        if self.kits is not None:
            self._gun_weapons = [gun.weapon for gun in self.kits.names]
            self._gun_stats = kit_table.gun_stats(self.kits)
        elif config.sees_guns:
            assert guns is not None
            others = [g for g in secondary_guns(weapons) if g is not None] if config.secondary_gun else []
            self._gun_stats = level1guns.vectors(self._gun_weapons, [*guns, *others])
        self._gun_order = level1guns.row_order(seed, config.rounds, len(agents))
        # A x `habits.HABITS`: how each agent perceives, remembers and tells. The server's own bots play with 1.
        stock = [a.team == config.stock_team for a in agents]
        if outer is not None and outer.server_bots is not None:
            stock = [s or b for s, b in zip(stock, outer.server_bots, strict=True)]
        self._habits = habits.matrix(self.episode.knobs, len(agents), stock)
        # R x A: the armour class (an index into `ARMOUR_CLASSES`) each agent wears in each episode.
        self.armour_class: np.ndarray[Any, Any] | None = (
            np.random.default_rng(np.random.SeedSequence([seed, 6])).integers(
                0, len(ARMOUR_CLASSES), (config.rounds, len(agents))
            )
            if config.armour_classes
            else None
        )
        self._gun_classes = np.asarray([_class_index(w) for w in self._gun_weapons], np.int64)
        if outer is not None:
            bare = np.full((config.rounds, len(agents)), ARMOUR_CLASSES.index("none"))
            self.armour_class = (
                outer.armour_class if outer.armour_class is not None or not config.armour_classes else bare
            )
        reactions = [k.reaction_time for k in self.episode.knobs[: self.learners]]
        reactions += [k.reaction_time for k in self.episode.knobs[self.learners : len(agents)]]
        self._engagement = JaxEngagement(
            ["rifle"] * len(agents),
            reactions=reactions,
            guns=guns,
            held_weapons=weapons,
            secondaries=secondary_guns(weapons, vests) if seconds is not None else None,
            health_noise=config.health_noise,
            bullet_weapons=weapons if guns is not None else None,
            secondary_weapons=seconds,
            team_kill_credit=config.combat,
            aim_punch=None if outer is None else outer.server_bots,
            count_rounds=level0 is not None,
            drops=drops,
            # The respawn stage makes every area a spawn zone, only to say where the bots may appear.
            spawn_drops=features.respawns and not zones_kept,
            armour_rounds=None if self.armour_class is None or drawn else np.asarray(ARMOUR_FACTORS)[self.armour_class],
            kit_table=self.kits,
            game_settings=self.episode.settings,
            # The respawn stage makes every area a spawn zone, only to say where the bots may appear.
            spawn_areas=zones_kept or not features.respawns,
            suppression=config.combat,
            # These rounds start at a spawn, which the game's freeze follows; the others start in the middle of a life,
            # with every gun long drawn.
            waited=self.episode.settings.preround_time if outer is not None or cache_round else math.inf,
        )
        hooks.append(self._engagement)
        self._areas: AreaFeatures | None = None
        if config.area_rows > 0 or config.contract:
            _, self._areas, self._area_tables_of_map = level1areas.map_areas(self.sim_map, config.area_rows, WAYPOINTS)
        self.explosive_tables = explosive_tables
        self._throw_tables = explosive_tables if throws and config.heads else None
        self._area_row = {int(a.id): k for k, a in enumerate(self.sim_map.areas)}
        # With the contract on: each team's held orders, R x L (None: no order yet).
        self._held: dict[int, list[list[HeldOrder | None]]] = {}
        # Each team's orders as they were given: (game second, held orders), oldest first. A teammate's plan shows
        # in the ally rows `SHARE_DELAY` after the order was given.
        self._order_log: dict[int, list[tuple[float, level1held.HeldRows]]] = {}
        # With the contract on, `remembers` holds the dropped items each bot saw (`level1items`), fed each tick when
        # the drops switch plays drops (`_feed_items`), and the pickup orders. These teams have given one.
        self._pickups: set[int] = set()
        self._feeds_items = drops
        self._memory = JaxSightMemory(publish_view=config.position_noise is not None)
        hooks.append(self._memory)
        plays_lives = config.respawn_lives and features.respawns
        if outer is not None:
            self.rules: JaxCheckpointRules | None = outer.rules
            hooks += [outer.rules, *outer.hooks]
        elif features.respawns or cache_round:
            if not zones_kept:
                self.sim_map = self._with_spawn_zones(self.sim_map)
            rule_settings = features.game_settings(self.episode.settings)
            if plays_lives:
                rule_settings = replace(rule_settings, respawn_mode="lives")
            waves = self.episode.waves if features.training_waves else None
            self.rules = JaxCheckpointRules(self.sim_map, rule_settings, waves=waves)
            hooks.append(self.rules)
        else:
            self.rules = None
        self._shows_hints = config.respawn_lives and config.team_counts
        self._utility_given = False
        # Whether the learners get the plugin's hints (`level1hints`).
        self._hints = self._shows_hints and plays_lives
        objective = self.sim_map.stages[0].objective if self.sim_map.stages else None
        self._cache = objective if objective is not None and objective.kind == "cache" else None
        # Only explosives damage it. The hook reads the loss of the tick, so it comes after the explosives. The rules of
        # a level above keep the health themselves and go on to the next stage when a cache is destroyed.
        self._cache_health = CacheHealth() if self._cache is not None and throws and outer is None else None
        if self._cache_health is not None:
            hooks.append(self._cache_health)
        if cache_round:
            # The attackers start in a real spawn zone, where nobody can hurt them at first, as at level 2.
            hooks.append(JaxSpawnProtection(self.episode.settings))
        self.batch = JaxBatch(
            self.sim_map,
            agents,
            seed=seed,
            rounds=config.rounds,
            first_round=first_round,
            time_limit=config.episode_seconds if outer is None else outer.time_limit,
            hooks=tuple(hooks),
            ends_on_arrival=False,
            start_separation=MIN_START_SEPARATION if outer is None else 0.0,
            pair_sight=outer is not None,
            # Maps of other sizes in the same buckets share the compiled ticks and can be stepped together.
            bucket=next_power_of_two,
            sight_table=None if region is None else region_table(region, [a.id for a in self.sim_map.areas]),
            hull_field=hull_field,
            # With a hull field the eye line decides alone, never a table.
            coarse_sight=hull_field is None,
            low_light=config.low_light,
            low_light_strength=self.episode.low_light,
            play_settings=self.episode.settings,
        )
        self.batch.state[habits.STATE] = np.broadcast_to(self._habits, (config.rounds, *self._habits.shape)).copy()
        # The row in the area cache of each area as the batch numbers them (-1: none), and the other way round.
        self._cache_row = np.full(len(self.batch.geometry.ids), NEVER, np.int32)
        self._cache_number: Any = None
        if self._areas is not None:
            self._cache_row = self._cache_rows_of(self.batch.geometry.ids)
            number = np.zeros(len(self._areas.ids), np.int32)
            number[self._cache_row[self._cache_row >= 0]] = np.flatnonzero(self._cache_row >= 0)
            self._cache_number = jnp.asarray(number)
        if "blast_hit_tick" not in self.batch.state:
            # A stage without explosives has the hit marks of gunfire all the same.
            shape = peek(self.batch.state, "alive").shape
            self.batch.state["blast_from"] = np.full((*shape, 3), np.nan, np.float32)
            self.batch.state["blast_hit_tick"] = np.full(shape, -1, np.int32)
        if config.supply:
            self._start_low(np.random.default_rng(np.random.SeedSequence([seed, LOW_START_STREAM])))
        if play_seed is not None:
            self.batch.rekey(round_keys(play_seed, first_round, config.rounds))
            self.seed = play_seed
        if self._feeds_items:
            # Who sees whom, teammates too, for the shots each bot saw (`_feed_items`).
            self.batch.state["pair_sight"] = np.zeros((*peek(self.batch.state, "alive").shape, len(agents)), bool)
        self.clock = drawn_clocks(self.seed, first_round, config.rounds, config.episode_seconds)
        self._ticks = max(1, round(DECISION_STEP / TICK))
        # Teammate sight per round, compiled once: built fresh each step it costs about as much as the step itself.
        self.mate_sight = _BoundJit(_jit_mate_sight, self.batch)
        self._players = np.flatnonzero(self.batch.team == LEARNER_TEAM)
        # Each team that a level-1 policy commands: its own level-0 state, and the orders it plays (the last the host
        # set, none before the first).
        teams = (LEARNER_TEAM, OPPONENT_TEAM) if config.opponents == "goals" else (LEARNER_TEAM,)
        sizes = {team: len(self._team_players(team)) for team in teams}
        # The teams whose own level-0 state is tracked (`level1own`, in `remembers`).
        self._tracks = tuple(sizes)
        self._orders = {
            team: HeadOrders(
                *(np.broadcast_to(np.asarray(x)[None], (config.rounds, *np.shape(x))) for x in no_orders(size))
            )
            for team, size in sizes.items()
        }
        # R x P: how often each player has died since the env began, also when a respawn followed.
        self.death_counts = np.zeros(peek(self.batch.state, "alive").shape, np.int32)
        # R x P: who killed each player that died in the last step, -1 for none (set by `step`).
        self.killers = np.full(self.death_counts.shape, -1, np.int32)
        # What the players remember of each other and of the enemies (`level1memory`), on the device from the first
        # record on.
        size = self.death_counts.shape[1]
        teams = np.asarray(self.batch.team)
        self.remembers: dict[str, Any] = level1memory.setup(
            config.rounds, size, skills=config.team_skills, seed=self.seed, step=self._ticks, habits=self._habits
        )
        self._step_zero = level1device.step_setup(config.rounds, size)
        self.remembers.update(self._step_zero)
        for team in self._tracks:
            self.remembers.update(level1own.setup(config.rounds, team, len(self._team_players(team))))
        for team in (LEARNER_TEAM, OPPONENT_TEAM):
            mine = int((teams == team).sum())
            self.remembers.update(level1memory.events_setup(config.rounds, team, mine, size - mine))
        if config.contract:
            seats = {t: int((teams == t).sum()) for t in (LEARNER_TEAM, OPPONENT_TEAM) if (teams == t).any()}
            self.remembers.update(level1items.setup(config.rounds, seats, size))
            self._setup_reports(config.episode_seconds if outer is None else outer.time_limit)
        for team in (LEARNER_TEAM, OPPONENT_TEAM):
            mine = int((teams == team).sum())
            self.remembers.update(level1watch.setup(config.rounds, team, mine))
        if self._hints:
            self.remembers.update(level1hints.setup(config.rounds, self.learners))
        burns = self._explosives is not None and bool(self._explosives.fire_values)
        self.remembers.update(
            level1senses.setup(
                config.rounds,
                size,
                teams={t: int((teams == t).sum()) for t in (LEARNER_TEAM, OPPONENT_TEAM)},
                fires=int(np.prod(self.batch.state["fire_start"].shape[1:])) if burns else 0,
                seed=self.seed,
            )
        )
        if config.live_grenades:
            windows = self.batch.breaking
            self.remembers.update(
                level1hearing.setup(
                    config.rounds,
                    size,
                    commands=self._grenade_hook()[1]["command_kind"].shape[1],
                    windows=0 if windows is None else windows.centre[0].shape[0],
                    voice=config.voice_lines,
                    seed=self.seed,
                )
            )
        if burns:
            _ = self._sense_tables  # before the play, which copies nothing of it
        # R x P: the respawns at the last record.
        self._before: Any = None
        self._record()
        # A tick is one program and one transfer: it plays every hook and gives all that the host reads after it.
        self.batch.one_program = True
        self.batch.read_each_tick(*self.tick_reads(), mates=True, most=1)

    def _start_low(self, rng: np.random.Generator) -> None:
        """Some bots of a supply round start with the rounds in their guns only: no spare magazine and no explosive."""
        low = rng.random(peek(self.batch.state, "alive").shape) < LOW_AMMO_SHARE
        guns = self.batch.hook_state[self.batch.hooks.index(self._engagement)]
        for name in ("gun_mags", "gun_list_mags"):
            if name in guns:
                held = np.array(guns[name])
                held[low] = 0
                guns[name] = held
        if self._explosives is not None:
            own = self.batch.hook_state[self.batch.hooks.index(self._explosives)]
            for state, name in ((own, "count"), (self.batch.state, "explosive_count")):
                held = np.array(state[name])
                held[low] = 0
                state[name] = held

    @staticmethod
    def _with_spawn_zones(sim: SimMap) -> SimMap:
        """The map with one stage, no objective, whose spawn zones are every area the bots may spawn in."""
        areas = tuple(sorted(a.id for a in sim.areas))
        stage = SimStage(
            0,
            None,
            SimZone("spawn", LEARNER_TEAM, (), areas),
            SimZone("spawn", OPPONENT_TEAM, (), areas),
        )
        return replace(sim, attacking_team=LEARNER_TEAM, stages=(stage,))

    def _policies(self, agents: int, level0: Callable[[IntentArrays], TeamOrders] | None) -> JaxPolicies:
        sim = self.sim_map
        ordered = sorted(sim.areas, key=lambda a: a.id)
        # Padded to the batch's area bucket with ids past every real one (the sorted lookup never lands on them), so
        # envs on regions of other sizes in the same bucket bind tables of one shape.
        size = next_power_of_two(len(ordered))
        lookup = np.full(size, np.iinfo(np.int32).max, np.int32)
        lookup[: len(ordered)] = [a.id for a in ordered]
        where = np.zeros((size, 3), np.float32)
        where[: len(ordered)] = [a.center for a in ordered]
        ids, centers = jnp.asarray(lookup), jnp.asarray(where)
        shoot = self.config.opponents == "shooting"

        def learner_init(players: int) -> LearnerState:
            action = no_action(players, self.config.urgency, self.config.heads)
            order = idle_skill_intents(players) if level0 is None else None
            if order is not None and self.config.heads:
                # The heads' orders carry a weapon switch, a bipod order, a prone order, the asks for a charge, a fire
                # mode, a hold and a sights order (`_with_orders`): the held intents do from the start.
                off = jnp.zeros(players, jnp.bool_)
                hold = jnp.full(players, PEEK_HOLD, jnp.float32)
                mode = jnp.full(players, FIRE_WEAPON, jnp.int32)
                flags = dict.fromkeys(("bipod", "prone", "sights", *_CHARGE_ASKS), off)
                keep = jnp.full(players, -1, jnp.int32)
                order = order._replace(switch_to=keep, primitive_hold=hold, fire_mode=mode, **flags)
            return LearnerState(GoalState(*action), skill_state(players, agents, ROUTE_WIDTH), order)

        def opponent_init(players: int) -> SkillState:
            return skill_state(players, agents, 1)

        params = jax_skill_params(SkillParams())
        teams = {
            LEARNER_TEAM: JaxTeam(functools.partial(_learner_policy(level0), (ids, centers)), learner_init, params),
            OPPONENT_TEAM: JaxTeam(_OPPONENT_POLICIES[shoot], opponent_init, params),
        }
        if self.config.opponents == "goals":
            # The opponents are given goals like the learners, by `set_opponent_action`.
            teams[OPPONENT_TEAM] = JaxTeam(
                functools.partial(_learner_policy(level0), (ids, centers)),
                learner_init,
                params,
            )
        outer = self._outer
        if outer is not None:
            policy = functools.partial(_learner_policy(level0), (ids, centers))
            teams = {t: JaxTeam(policy, learner_init, params) for t in outer.commanded} | dict(outer.others)
        return JaxPolicies(
            sim,
            teams,
            [int(a.id) for a in ordered],
            fire_perception=True,
            recent_fire=outer is not None and outer.recent_fire,
            position_noise=self.config.position_noise,
            footsteps=self.config.footsteps or (outer is not None and outer.recent_fire),
        )

    @property
    def policies(self) -> JaxPolicies:
        """The policies of both teams, whose goals `set_action` gives."""
        return self._policy_hook

    @property
    def time(self) -> float:
        return float(self.batch.time)

    @property
    def done(self) -> bool:
        return bool(self.batch.finished)

    def settings_vector(self) -> np.ndarray[Any, Any]:
        """The played server settings as the policies read them (`mapgen.sim.settings.SETTING_TABLE`). The rounds of a
        level above come with the settings they play."""
        played = self.episode.settings
        if self._outer is None:
            played = self.config.stage.features.game_settings(played)
        return np.array(setting_inputs(setting_values(played)), np.float32)

    def observation(self, team: int = LEARNER_TEAM) -> Observation:
        """What the learner sees now (with `team` the opponents' team, what the opponents see)."""
        seen = observe(self.knowledge(team))
        slots = self.config.player_slots
        if not slots:
            return seen
        return seen._replace(player_slots=jnp.zeros((*seen.alive.shape, slots), jnp.bool_))

    def _area_offset(self, players: Any, rows: dict[str, Any], position: np.ndarray[Any, Any]) -> Any:
        """R x L x 3: the bot's position minus the centre of its own area, 0 where it has none."""
        if self._areas is None or rows["area_ids"].shape[-1] == 0:
            return to_device(np.zeros(position.shape, np.float32))
        area = self._cache_row[peek(self.batch.state, "area_index")[:, players]]
        offset = position - np.asarray(self._areas.centers, np.float32)[area]
        return to_device(np.where(np.asarray(rows["area_mask"])[..., :1], offset, np.float32(0.0)))

    def _skill_reading(self, team: int, order: Any) -> dict[str, Any]:
        """The skills' last intent of each player of `team` and the enemy slot it aims at."""
        own = self.batch.hook_state[0]
        tree = self._policy_hook._tree[team]
        state = jax.tree_util.tree_unflatten(tree, [peek(own, f"state.{team}.{k}") for k in range(tree.num_leaves)])
        # The next area is level 0's lookahead, not a choice of level 1's heads: the label leaves it out.
        last = jax.tree_util.tree_map(jnp.asarray, state.skills.last._replace(move_next=None))
        opponents = self.batch.team == (OPPONENT_TEAM if team == LEARNER_TEAM else LEARNER_TEAM)
        agents = jnp.asarray(np.flatnonzero(opponents))[order]  # R x L x E
        aim = last.aim_at
        hit = agents == aim[..., None]
        slot = jnp.where(hit.any(axis=-1) & (aim >= 0), hit.argmax(axis=-1), -1).astype(jnp.int32)
        return {"skill_intent": last, "skill_aim_slot": slot}

    def _own_level0(self, team: int) -> OwnLevel0:
        """The own level-0 state of `team`'s bots now: from the plugged level 0 and its motor, else the timers of the
        track (`level1own`); and the reload under way."""
        guns = None
        if self.config.combat:
            gun = self.batch.hook_state[self.batch.hooks.index(self._engagement)]
            tables = self._engagement._guns
            assert tables is not None
            held = (as_held(gun, name) for name in ("gun_kind", "gun_reload", "gun_kit"))
            guns = (*held, jnp.asarray(tables.by_round))
        state, players = self.batch.state, jnp.asarray(self._team_players(team))
        if self._level0_hook is not None:
            learners, rows = self._level0_hook.learners_held(self.batch.hook_state[0], team)
            core = {n: as_held(state, n) for n in ("round_over", "crouched", "prone", "respawns", "lives")}
            return level1own.read_level0(
                learners, rows=jnp.asarray(rows), players=players, core=core, guns=guns, now=self.time
            )
        return level1own.read(
            self.remembers,
            team=team,
            now=self.time,
            position=as_held(state, "positions"),
            players=players,
            core={"round_over": as_held(state, "round_over")},
            guns=guns,
        )

    def knowledge(self, team: int = LEARNER_TEAM) -> Knowledge:
        return _level1env_senses.env_knowledge(self, team)

    def _heads_reading(
        self, team: int, players: np.ndarray[Any, Any], rows: dict[str, Any], position: np.ndarray[Any, Any]
    ) -> dict[str, Any]:
        return _level1env_senses.env__heads_reading(self, team, players, rows, position)

    def _stage_cache(self) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        return _level1env_senses.env__stage_cache(self)

    def cache_stands(self) -> np.ndarray[Any, Any]:
        return _level1env_senses.env_cache_stands(self)

    def _cache_reading(self, players: np.ndarray[Any, Any], position: np.ndarray[Any, Any]) -> dict[str, Any]:
        return _level1env_senses.env__cache_reading(self, players, position)

    def _team_truth(self, players: np.ndarray[Any, Any], opponents: np.ndarray[Any, Any]) -> TeamTruth:
        return _level1env_senses.env__team_truth(self, players, opponents)

    def _setup_reports(self, limit: float) -> None:
        _level1env_senses.env__setup_reports(self, limit)

    def _send_kit_reports(self) -> None:
        _level1env_senses.env__send_kit_reports(self)

    def _held_now(self, team: int) -> level1held.HeldRows:
        return _level1env_senses.env__held_now(self, team)

    def _told_orders(self, team: int) -> level1held.HeldRows | None:
        return _level1env_senses.env__told_orders(self, team)

    def _ally_goals(self, team: int, players: np.ndarray[Any, Any]) -> Any:
        return _level1env_senses.env__ally_goals(self, team, players)

    def _ally_plan_reading(
        self, team: int, position: np.ndarray[Any, Any], remembered: Mapping[str, Any]
    ) -> dict[str, Any]:
        return _level1env_senses.env__ally_plan_reading(self, team, position, remembered)

    def _ally_report_reading(self, team: int) -> dict[str, Any]:
        return _level1env_senses.env__ally_report_reading(self, team)

    def _record(self, sees_mate: np.ndarray[Any, Any] | None = None) -> None:
        _level1env_senses.env__record(self, sees_mate)

    def _remember(self, tick: int, sees_mate: Any, sees_grenade: Any) -> None:
        _level1env_senses.env__remember(self, tick, sees_mate, sees_grenade)

    def _last_seen(self) -> Any:
        return _level1env_senses.env__last_seen(self)

    @functools.cached_property
    def _record_seats(self) -> tuple[Any, Any, Any]:
        return _level1env_senses.env__record_seats(self)

    def _feed_deaths(self, tick: int) -> Any:
        return _level1env_senses.env__feed_deaths(self, tick)

    @functools.cached_property
    def _enemy_mask(self) -> Any:
        return _level1env_senses.env__enemy_mask(self)

    def _take_hints(self, tick: int) -> None:
        _level1env_senses.env__take_hints(self, tick)

    @functools.cached_property
    def _player_rows(self) -> Any:
        return _level1env_senses.env__player_rows(self)

    def _throws_hook(self) -> bool:
        return _level1env_senses.env__throws_hook(self)

    def _grenade_hook(self) -> tuple[JaxExplosives, Any]:
        return _level1env_senses.env__grenade_hook(self)

    def _own_explosives(self) -> dict[str, Any]:
        return _level1env_senses.env__own_explosives(self)

    def _core_heard(self) -> dict[str, Any]:
        return _level1env_senses.env__core_heard(self)

    @functools.cached_property
    def _hearing_rules(self) -> level1hearing.Rules:
        return _level1env_senses.env__hearing_rules(self)

    def _hearing_tables(self) -> level1hearing.Tables:
        return _level1env_senses.env__hearing_tables(self)

    @functools.cached_property
    def _hearing_map(self) -> level1hearing.Tables:
        return _level1env_senses.env__hearing_map(self)

    def _hear(self) -> Any:
        return _level1env_senses.env__hear(self)

    def charges_used(self, team: int) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        return _level1env_senses.env_charges_used(self, team)

    def _onlookers(self) -> level1sight.Onlookers:
        return _level1env_senses.env__onlookers(self)

    @functools.cached_property
    def _miss_dark(self) -> np.ndarray[Any, Any] | None:
        return _level1env_senses.env__miss_dark(self)

    @functools.cached_property
    def _look_rules(self) -> level1sight.Looks:
        return _level1env_senses.env__look_rules(self)

    @functools.cached_property
    def _area_light(self) -> np.ndarray[Any, Any]:
        return _level1env_senses.env__area_light(self)

    def _grenade_reading(self, players: np.ndarray[Any, Any]) -> dict[str, Any]:
        return _level1env_senses.env__grenade_reading(self, players)

    def _count_reading(self, team: int, alive: np.ndarray[Any, Any], fed_alive: Any) -> dict[str, Any]:
        return _level1env_senses.env__count_reading(self, team, alive, fed_alive)

    def _fire_reading(self, team: int) -> dict[str, Any]:
        return _level1env_senses.env__fire_reading(self, team)

    def _core_sensed(self) -> dict[str, Any]:
        return _level1env_senses.env__core_sensed(self)

    def _view_yaw(self) -> Any:
        return _level1env_senses.env__view_yaw(self)

    @functools.cached_property
    def _sense_rules(self) -> level1senses.Rules:
        return _level1env_senses.env__sense_rules(self)

    def _fire_ranges(self) -> tuple[float, ...]:
        return _level1env_senses.env__fire_ranges(self)

    @functools.cached_property
    def _sense_tables(self) -> level1senses.Tables:
        return _level1env_senses.env__sense_tables(self)

    def _note_marks(self) -> None:
        _level1env_senses.env__note_marks(self)

    def _body_reading(self, team: int) -> dict[str, Any]:
        return _level1env_senses.env__body_reading(self, team)

    def _heard_fire(self, team: int) -> dict[str, Any]:
        return _level1env_senses.env__heard_fire(self, team)

    def _heard_steps(self, team: int, players: np.ndarray[Any, Any]) -> dict[str, Any]:
        return _level1env_senses.env__heard_steps(self, team, players)

    def _seen_fire(self, team: int, position: np.ndarray[Any, Any]) -> dict[str, Any]:
        return _level1env_senses.env__seen_fire(self, team, position)

    def _area_rows(
        self,
        players: np.ndarray[Any, Any],
        alive: np.ndarray[Any, Any],
        remembered: dict[str, Any],
        orders: level1held.HeldRows | None,
        ahead: Any,
    ) -> dict[str, Any]:
        return _level1env_senses.env__area_rows(self, players, alive, remembered, orders, ahead)

    def _cache_rows_of(self, ids: np.ndarray[Any, Any]) -> np.ndarray[Any, np.dtype[np.int32]]:
        return _level1env_senses.env__cache_rows_of(self, ids)

    def _throws_reach(self) -> tuple[Any, ...] | None:
        return _level1env_senses.env__throws_reach(self)

    def _resupply_zones(self, team: int) -> list[tuple[int, ...]]:
        return _level1env_senses.env__resupply_zones(self, team)

    def _resupply_reading(self, players: np.ndarray[Any, Any]) -> dict[str, Any]:
        return _level1env_senses.env__resupply_reading(self, players)

    def _team_of(self, players: np.ndarray[Any, Any]) -> int:
        return _level1env_senses.env__team_of(self, players)

    @functools.cached_property
    def _recall_rules(self) -> level1recall.Rules:
        return _level1env_senses.env__recall_rules(self)

    @functools.cached_property
    def _recall_tables(self) -> level1recall.Tables:
        return _level1env_senses.env__recall_tables(self)

    @functools.cached_property
    def _recall_seats(self) -> dict[int, level1recall.Seats]:
        return _level1env_senses.env__recall_seats(self)

    def _core_held(self) -> dict[str, Any]:
        return _level1env_senses.env__core_held(self)

    def _remembered(self, team: int) -> dict[str, Any]:
        return _level1env_senses.env__remembered(self, team)

    def _habit(self, name: str) -> np.ndarray[Any, Any]:
        return _level1env_senses.env__habit(self, name)

    def _gun_state(self) -> Mapping[str, Any]:
        return _level1env_senses.env__gun_state(self)

    def _guns_in_hand(self) -> np.ndarray[Any, Any]:
        return _level1env_senses.env__guns_in_hand(self)

    def worn_armour(self) -> np.ndarray[Any, Any] | None:
        return _level1env_senses.env_worn_armour(self)

    def _own_guns(self, players: np.ndarray[Any, Any]) -> dict[str, Any]:
        return _level1env_senses.env__own_guns(self, players)

    def _own_armour(self, players: np.ndarray[Any, Any]) -> dict[str, Any]:
        return _level1env_senses.env__own_armour(self, players)

    def _before_tick(self) -> tuple[Any, Any, Any, Any]:
        return _level1env_orders.env__before_tick(self)

    @functools.cached_property
    def _watchers(self) -> dict[int, level1recall.Watchers]:
        return _level1env_orders.env__watchers(self)

    def _notice(self, before: tuple[Any, Any, Any, Any]) -> Any:
        return _level1env_orders.env__notice(self, before)

    def set_action(self, action: Action, team: int = LEARNER_TEAM) -> None:
        _level1env_orders.env_set_action(self, action, team)

    def _switch_lights(self, orders: HeadOrders, team: int) -> None:
        _level1env_orders.env__switch_lights(self, orders, team)

    def _hold_pickups(self, team: int, slot: Any, has_pickup: Any, point: Any) -> None:
        _level1env_orders.env__hold_pickups(self, team, slot, has_pickup, point)

    def _pickup_rows(self) -> dict[int, Any]:
        return _level1env_orders.env__pickup_rows(self)

    def _write_pickups(self, team: int) -> None:
        _level1env_orders.env__write_pickups(self, team)

    def pickup_orders(self, team: int = LEARNER_TEAM) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        return _level1env_orders.env_pickup_orders(self, team)

    @property
    def repeated_pickups(self) -> tuple[int, int]:
        return _level1env_orders.env_repeated_pickups(self)

    def report_pickup_status(self, status: Any, team: int = LEARNER_TEAM) -> None:
        _level1env_orders.env_report_pickup_status(self, status, team)

    def _resolve_slots(self, orders: HeadOrders, team: int) -> HeadOrders:
        return _level1env_orders.env__resolve_slots(self, orders, team)

    def set_order(
        self,
        order: GoalOrder | Sequence[GoalOrder] | Sequence[Sequence[GoalOrder | None]],
        team: int = LEARNER_TEAM,
    ) -> None:
        _level1env_orders.env_set_order(self, order, team)

    def _hold_utility(self, grid: list[list[GoalOrder | None]], team: int, shape: tuple[int, ...]) -> None:
        _level1env_orders.env__hold_utility(self, grid, team, shape)

    @staticmethod
    def _order_grid(order: Any, rounds: int, count: int) -> list[list[GoalOrder | None]]:
        return _level1env_orders.env__order_grid(order, rounds, count)

    def utility_done_seconds(self, team: int = LEARNER_TEAM) -> np.ndarray[Any, Any]:
        return _level1env_orders.env_utility_done_seconds(self, team)

    def utility_failed(self, team: int = LEARNER_TEAM) -> np.ndarray[Any, Any]:
        return _level1env_orders.env_utility_failed(self, team)

    def has_utility_order(self, team: int = LEARNER_TEAM) -> np.ndarray[Any, Any]:
        return _level1env_orders.env_has_utility_order(self, team)

    def _watch_utility(self) -> None:
        _level1env_orders.env__watch_utility(self)

    @functools.cached_property
    def _watch_seats(self) -> tuple[Any, tuple[tuple[int, Any], ...]]:
        return _level1env_orders.env__watch_seats(self)

    def order_urgency(self, team: int = LEARNER_TEAM) -> np.ndarray[Any, Any]:
        return _level1env_orders.env_order_urgency(self, team)

    @functools.cached_property
    def _nav_graph(self) -> Any:
        return _level1env_orders.env__nav_graph(self)

    @functools.cached_property
    def _item_tables(self) -> tuple[Any, Any, Any]:
        return _level1env_orders.env__item_tables(self)

    @functools.cached_property
    def _item_rules(self) -> level1items.Rules:
        return _level1env_orders.env__item_rules(self)

    def _world_items(self) -> dict[str, Any]:
        return _level1env_orders.env__world_items(self)

    def _item_map(self) -> level1items.Tables:
        return _level1env_orders.env__item_map(self)

    def _item_core(self) -> dict[str, Any]:
        return _level1env_orders.env__item_core(self)

    def _feed_items(self, before: Mapping[str, Any]) -> None:
        _level1env_orders.env__feed_items(self, before)

    def _item_reading(self, team: int, position: Any) -> dict[str, Any]:
        return _level1env_orders.env__item_reading(self, team, position)

    def _team_players(self, team: int) -> np.ndarray[Any, Any]:
        return _level1env_orders.env__team_players(self, team)

    def held_explosives(self, team: int = LEARNER_TEAM) -> np.ndarray[Any, Any]:
        return _level1env_orders.env_held_explosives(self, team)

    def _held_input(self, team: int) -> np.ndarray[Any, Any]:
        return _level1env_orders.env__held_input(self, team)

    def spare_loads(self, team: int = LEARNER_TEAM) -> np.ndarray[Any, Any]:
        return _level1env_orders.env_spare_loads(self, team)

    def magazine_capacity(self, team: int = LEARNER_TEAM) -> np.ndarray[Any, Any]:
        return _level1env_orders.env_magazine_capacity(self, team)

    def gun_choices(self, team: int = LEARNER_TEAM) -> dict[str, Any]:
        return _level1env_orders.env_gun_choices(self, team)

    def _own_lights(self) -> np.ndarray[Any, Any]:
        return _level1env_orders.env__own_lights(self)

    @property
    def charge_blast(self) -> tuple[float, float]:
        return _level1env_orders.env_charge_blast(self)

    def charge_choices(self, team: int, area_ids: np.ndarray[Any, Any]) -> dict[str, Any]:
        return _level1env_orders.env_charge_choices(self, team, area_ids)

    def _reaches(self, team: int, area_ids: np.ndarray[Any, Any], kind: int) -> Any:
        return _level1env_orders.env__reaches(self, team, area_ids, kind)

    def step(
        self, action: Action | None = None, opponent_action: Action | None = None, report: int = LEARNER_TEAM
    ) -> StepInfo:
        return _level1env_orders.env_step(self, action, opponent_action, report)

    def _teammates_seen(self) -> np.ndarray[Any, Any]:
        return _level1env_orders.env__teammates_seen(self)

    @property
    def ticks_per_step(self) -> int:
        return _level1env_orders.env_ticks_per_step(self)

    def tick_reads(self) -> tuple[tuple[str, ...], dict[int, tuple[str, ...]]]:
        return _level1env_orders.env_tick_reads(self)

    def start_step(self, action: Action | None, opponent_action: Action | None) -> StepStart:
        return _level1env_orders.env_start_step(self, action, opponent_action)

    def tick_start(self) -> TickStart:
        return _level1env_orders.env_tick_start(self)

    def tick_end(self, start: StepStart, tick: TickStart) -> None:
        _level1env_orders.env_tick_end(self, start, tick)

    def end_step(self, start: StepStart, report: int, mate_sight: np.ndarray[Any, Any]) -> StepInfo:
        return _level1env_orders.env_end_step(self, start, report, mate_sight)

    def _credit_counts(self) -> tuple[Any, Any]:
        return _level1env_orders.env__credit_counts(self)

    def _command_state(self) -> tuple[Any, Any]:
        return _level1env_orders.env__command_state(self)

    def _credit_tick(self, kills: Any, mates: Any, died: Any) -> None:
        _level1env_orders.env__credit_tick(self, kills, mates, died)

    def step_record(self) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        return _level1env_orders.env_step_record(self)

    def play(self, policy: Callable[[Observation], Action] | None, seconds: float | None = None) -> None:
        _level1env_orders.env_play(self, policy, seconds)


def level1_envs(
    sources: Mapping[str, RegionSource],
    config: Level1Config,
    seed: int,
    *,
    count: int,
    holdout: bool = False,
    held_out: tuple[str, ...] | None = None,
    min_height_span: float = 0.0,
    level0: Level0Plug | None = None,
    rays: int = 0,
) -> list[Level1Env]:
    """One environment for each of `count` sampled regions. Regions of the held-out maps are played only when
    `holdout` is set, and then only those. A `level0` plays the commanded teams through the motor, with a ray ring of
    `rays` cast on the region's hull field (`mapgen.sim.level0tables.region_world`)."""
    regions: tuple[Region, ...] = sample_regions(
        sources, count, seed, holdout=holdout, held_out=held_out, min_height_span=min_height_span
    )
    features = config.stage.features
    throws = any(replace(features.explosives, flash=features.flash).enabled())
    envs = []
    for i, r in enumerate(regions):
        source = sources[r.map_name]
        sim = region_world(r, source)
        mesh = source.mesh or CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
        envs.append(
            Level1Env(
                sim,
                config,
                seed + i,
                explosive_tables=build_tables(sim, mesh) if throws else None,
                level0=level0,
                rays=rays,
            )
        )
    return envs


__all__ = [
    "KNOB_NAMES",
    "KNOB_RANGES",
    "LEARNER_TEAM",
    "OPPONENT_TEAM",
    "ROUTE_WIDTH",
    "SCRIPTED_URGENCY",
    "SETTING_NAMES",
    "URGENCIES",
    "UTILITY_LATE",
    "UTILITY_NOT_FAILED",
    "UTILITY_NO_KIT",
    "Action",
    "HeadOrders",
    "Knowledge",
    "Level0",
    "Level0Plug",
    "Level1Config",
    "Level1Env",
    "Level1EnvError",
    "Level1Episode",
    "MapKnowledge",
    "Memory",
    "Observation",
    "OwnState",
    "Perception",
    "StepInfo",
    "StepStart",
    "TeamChannels",
    "TickStart",
    "carry_out_throw",
    "draw_knobs",
    "frozen_level0",
    "knobs_at",
    "learned_level0",
    "level1_envs",
    "no_action",
    "no_orders",
    "observe",
    "sample_episode",
    "scripted_commands",
    "scripted_level0",
]
