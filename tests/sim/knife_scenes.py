"""Scenes with a knife in hand: one episode of level 0, and two bots of levels 1 and 2 with drawn kits."""

from __future__ import annotations

from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import level0env, weapon_slots
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.bullet_damage import FULL_HEALTH
from mapgen.sim.constants import TICK
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement, JaxPolicies
from mapgen.sim.jaxkits import JaxKits
from mapgen.sim.jaxmotor import idle_intents
from mapgen.sim.jaxstock import stock_policies
from mapgen.sim.kit_draw import DrawnGun, DrawnKit, Pool
from mapgen.sim.kit_table import KitTable, table
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

# Steps of 0.1 s in which the bot of level 0 turns to the target before it attacks, then the steps of the attack (fewer
# than one swing lasts).
AIM_STEPS: Final = 10
STEPS: Final = 8

POOL = Pool.live()
RIFLEMAN = "template_rifleman_security_coop"
KNIFE = weapon_slots.MELEE_PLACE
SWITCH_TICKS = 100  # enough for the switch and one swing


def drawn_kit(*weapons: str, knife: bool = True, gear: tuple[str, ...] = ()) -> DrawnKit:
    tools = ("weapon_kabar",) if knife else ()
    return DrawnKit(RIFLEMAN, "security", guns=tuple(DrawnGun(w) for w in weapons), class_tools=tools, gear=gear)


def kits_of(*kits: DrawnKit) -> KitTable:
    return table(POOL, kits, np.arange(len(kits)).reshape(1, len(kits), 1), np.zeros((1, len(kits))))


class Placed:
    """A hook that holds bot 1 `units` along the x axis from bot 0 and turns both views (pitch and yaw 0 apart from
    `yaws`; None: no motor turns a view). The batch puts each bot back in its area every tick."""

    def __init__(self, units: float, yaws: tuple[float, float] | None = None) -> None:
        self.units, self.yaws = units, yaws

    def setup(self, batch: JaxBatch) -> dict[str, Any]:
        rounds = np.asarray(batch.state["positions"]).shape[0]
        own = {"beside": np.full(rounds, self.units, np.float32)}
        if self.yaws is not None:
            view = np.asarray([[yaw, 0.0] for yaw in self.yaws], np.float32)
            own["view"] = np.broadcast_to(view, (rounds, 2, 2)).copy()
            batch.state["view"] = own["view"].copy()
        return own

    def tick(self, batch: JaxBatch, core: Any, own: Any, *, sight: Any, key: Any, tick: Any) -> tuple[Any, Any]:
        del batch, sight, key, tick
        at = core["positions"]
        core = {**core, "positions": at.at[1].set(at[0] + jnp.asarray([1.0, 0.0, 0.0]) * own["beside"])}
        return (core if self.yaws is None else {**core, "view": own["view"]}), own

    def trace_key(self) -> Any:
        return ("placed", self.yaws is None)


def duel(kits: KitTable, *hooks: Any, areas: tuple[int, int] = (3, 3), slow: int = 1) -> JaxBatch:
    """An attacker and a defender; the bot `slow` sees nothing in time to shoot."""
    agents = [AgentSpec(ATTACK, ((areas[0],),)), AgentSpec(DEFEND, ((areas[1],),))]
    reactions = [99.0 if i == slow else 0.1 for i in range(2)]
    engage = JaxEngagement(["rifle"] * 2, reactions=reactions, kit_table=kits)
    batch = JaxBatch(
        corridor_map(),
        agents,
        seed=3,
        rounds=1,
        time_limit=60.0,
        hooks=(JaxKits(kits), *hooks, engage),
        ends_on_arrival=False,
    )
    batch.state.setdefault("switch_to", np.full((1, 2), -1, np.int32))
    return batch


def gun_state(batch: JaxBatch, name: str) -> Any:
    return np.asarray(batch.hook_state[-1][f"gun_{name}"])[0]


def cut(batch: JaxBatch, ticks: int) -> list[float]:
    """The health of bot 1 after each tick, with the knife of bot 0 ordered in the first one."""
    health = []
    for tick in range(ticks):
        batch.state["switch_to"] = np.full((1, 2), KNIFE if tick == 0 else -1, np.int32)
        batch.step()
        health.append(float(np.asarray(batch.state["health"])[0, 1]))
    return health


def level0_attack(distance: float, steps: int = STEPS, *, turned: float = 180.0) -> tuple[float, int]:
    """The target's health lost and the swings made by a level-0 knife bot that attacks a target put `distance`
    ahead of it, over `steps` steps. The target looks `turned` degrees off the bot's own view (180: at the bot)."""
    config = level0env.Level0Config(
        batch=1, episode_seconds=6.0, map_seeds=1, weapon="weapon_kabar", guns="full", target_health=True
    )
    state, _ = level0env.reset(jax.random.key(3), config)
    motors = state.motors
    learner = motors.position[:, level0env.LEARNER]
    # Along the line to the drawn target, which is open ground: a point off the map would be moved back onto it.
    way = motors.position[:, level0env.TARGET] - learner
    way = way / jnp.linalg.norm(way, axis=-1, keepdims=True)
    target = learner + distance * way
    heading = jnp.degrees(jnp.arctan2(way[:, 1], way[:, 0]))
    motors = motors._replace(
        yaw=jnp.stack([heading, heading + turned], axis=1),
        pitch=jnp.zeros_like(motors.pitch),
        reaction_time=jnp.zeros_like(motors.reaction_time),
        aim_spread=jnp.zeros_like(motors.aim_spread),
        tracking_lag=jnp.zeros_like(motors.tracking_lag),
    )
    state = state._replace(motors=motors, has_target=jnp.ones(1, jnp.bool_))
    aim = idle_intents(1)._replace(aim_at=jnp.full(1, level0env.TARGET, jnp.int32))
    swings = 0
    for step in range(AIM_STEPS + steps):
        # The target stays put: it would otherwise walk its route out of the test's distance.
        state = state._replace(
            motors=state.motors._replace(
                position=state.motors.position.at[:, level0env.TARGET].set(target),
                yaw=state.motors.yaw.at[:, level0env.TARGET].set(heading + turned),
            )
        )
        state = level0env.step(state, aim._replace(fire=jnp.full(1, step >= AIM_STEPS))).state
        swings += int(state.motors.fired[0, level0env.LEARNER])
    # The target holds still within one step's walk of where it was put.
    apart = float(jnp.linalg.norm(state.motors.position[0, level0env.TARGET] - learner[0]))
    assert abs(apart - distance) < 20.0
    return float(FULL_HEALTH - state.target_health[0]), swings


def swing_damage_level0() -> float:
    """The health that one swing takes from a target that looks at the bot, plus that from one that looks away: at most
    all that it has. Level 0 lets the health of a target fall below 0."""
    return sum(min(level0_attack(40.0, turned=turned)[0], FULL_HEALTH) for turned in (180.0, 0.0))


def swing_damage_level1() -> float:
    """The same from two bots of the shared engagement of levels 1 and 2."""
    kits, taken = kits_of(drawn_kit("weapon_m4a1"), drawn_kit("weapon_m4a1")), 0.0
    for yaw in (180.0, 0.0):
        batch = duel(kits, Placed(40.0, (0.0, yaw)))
        taken += FULL_HEALTH - next(h for h in cut(batch, SWITCH_TICKS) if h < FULL_HEALTH)
    return taken


def charge(side: str) -> tuple[bool, list[float], list[float]]:
    """A bot with no round left in its gun and an enemy that never fires: whether it has its knife in hand after 12 s,
    how far apart the two are and the health of the enemy, both at the start and after each tick. `side`: a "scripted"
    bot, or a "stock" one, a bot of the server."""
    kits = kits_of(drawn_kit("weapon_m4a1"), drawn_kit("weapon_m4a1"))
    sim = corridor_map()
    # The attackers are scripted here and the defenders are bots of the server.
    who = 0 if side == "scripted" else 1
    both = stock_policies(sim, attackers=ATTACK, defenders=DEFEND)
    team = (ATTACK, DEFEND)[who]
    policies = JaxPolicies(sim, {team: both.teams[team]}, range(1, 11))
    batch = duel(kits, policies, areas=(2, 4), slow=1 - who)
    state = batch.hook_state[-1]
    for name in ("gun_clip", "gun_mags", "gun_estimate", "gun_list_clip", "gun_list_mags"):
        rows = np.array(state[name])
        rows[0, who] = 0
        state[name] = rows
    apart, health = [], []
    for tick in range(1 + int(12.0 / TICK)):
        if tick:
            batch.step()
        at = np.asarray(batch.state["positions"])[0]
        apart.append(float(np.linalg.norm(at[0] - at[1])))
        health.append(float(np.asarray(batch.state["health"])[0, 1 - who]))
    return int(gun_state(batch, "hand")[who]) == KNIFE, apart, health


def first_cut(side: str) -> float:
    """The health that the first swing of a bot takes that starts with an empty gun, out of the reach of its knife."""
    drawn, apart, health = charge(side)
    lost = [FULL_HEALTH - h for h in health if h < FULL_HEALTH]
    return lost[0] if drawn and lost and apart[0] > 2 * min(apart) else 0.0
