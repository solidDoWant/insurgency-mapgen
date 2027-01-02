"""Rounds of the real game with a model of the simulator's core, beside rounds of the same model in the simulator.

    python -m mapgen.sim.livematch simulate MAP.simmap.json OUT.json --model FOLDER --attackers 4 --defenders 4
    python -m mapgen.sim.livematch table --game RUN_FOLDER... --sim model=OUT.json scripted=OTHER.json

Both sides are reduced to the same `METRICS` of one round, from its start to its end. A run folder is one of the build
service (`summary.json`, `server-logs.log`, ...). A server log can hold several rounds, and only the first full one of
each log counts. `UNEQUAL` names what only one side measures, or measures in another way.

A few rounds of the game stand against hundreds of simulated ones. So the table asks: in which `band` does the mean of
that many simulated rounds lie, if nothing but chance differs? A mean of the game outside of it is a difference.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.build.core_policy import (
    CoreModel,
    _model_obs_layout_version,
    is_legacy_v5_model,
    load_core_model,
    model_action_layout_version,
    takes_directive,
)
from mapgen.build.playtest import round_file
from mapgen.build.telemetry import parse_round
from mapgen.sim.core.adapters import (
    FLAT_ACTION_DIM,
    LEGACY_V2_ACTION_LAYOUT_VERSION,
    LEGACY_V3_ACTION_LAYOUT_VERSION,
    decode_flat_action_for_layout,
)
from mapgen.sim.core.explosives import (
    ORD_DETONATE_C4,
    l1_utility_action_mask,
    latch_ordered_utility_kind,
    ordnance_action_mask,
)
from mapgen.sim.core.hierarchy import (
    L1_ACTION_DIM,
    L1Directive,
    decode_l1_directive,
    empty_l1_directive,
    project_l1_directive_obs,
    project_l1_directive_obs_v5,
)
from mapgen.sim.core.map_bridge import MapSpec, map_spec_from_simmap
from mapgen.sim.core.scripted_policy import scripted_sim_action, server_bot_scripted_params
from mapgen.sim.core.state import DEFAULT_RAYS, SimState
from mapgen.sim.core.step import SimAction, build_obs, sim_reset, sim_step, slice_l0_obs
from mapgen.sim.core.step_obs import LEGACY_V6_OBS_LAYOUT_VERSION
from mapgen.sim.map import read_sim_map
from mapgen.sim.settings import GameSettings
from mapgen_trace.record import SAMPLE_SECONDS

SCHEMA: Final = "mapgen-live-match"
VERSION: Final = 1
ATTACK: Final = 2
DEFEND: Final = 3
ATTACK_WIN: Final = 1
# The players stand still for this time after the round's first line. The simulator's rounds start after it.
PREROUND: Final = GameSettings().preround_time

METRICS: Final = {
    "seconds": "game seconds of the round",
    "attackers_won": "1 when the attackers won",
    "objectives": "share of the objectives done",
    "defender_deaths": "deaths of defenders by any cause",
    "attacker_deaths": "deaths of attackers by any cause",
    "attackers_alive": "share of the attackers alive at the end",
    "first_death": "seconds until the first death",
    "rounds_fired": "rounds the attackers fired, for each minute that one of them lived",
}
UNEQUAL: Final = {
    "kills": "the simulator credits a killer for bullets only, the game for blasts too. So the table counts deaths",
    "throws": "a puppet drops the model's order to throw, so the game's number is always 0",
    "light, laser, night vision": "the models have no such output, and the log has no line for it",
    "weapon change, pickup": "the models have no such output",
    "weapons": "the simulator gives each player the weapon of its table, the game the kit of its class",
    "defenders": "stock bots in the game, core's scripted policy in the simulator",
}

CHANCE: Final = 0.05  # that a table without any real difference shows one, over all its metrics
DRAWS: Final = 20_000
POWER: Final = 0.8
CHUNK: Final = 200

Round = dict[str, float | None]


class LiveMatchError(ValueError):
    """The rounds can't be compared."""


class Rounds(NamedTuple):
    map_name: str
    attackers: int
    defenders: int
    rounds: list[Round]


# -- the game ------------------------------------------------------------------------

_SHOT = re.compile(r"mapgen_puppet shot uid=\d+ .*?clip_before=(\d+) clip_after=(\d+)\b")
_TIME = re.compile(r": mapgen_\w+ .* t=(\d+(?:\.\d+)?)$")


def game_round(lines: Sequence[str], stages: int) -> tuple[Round, int, int] | None:
    """The numbers of the first full round of a server log, and its attackers and defenders. None when the log has no
    full round: one that starts at the first objective and ends with a win."""
    for span in parse_round(lines).game_rounds:
        if span.ended != "round_win" or "stage_start i=0" not in lines[span.start]:
            continue
        own = lines[span.start : span.end]
        told = parse_round(own)
        if not told.samples:
            return None
        # The plugins write a line each second. The positions come only every `SAMPLE_SECONDS`.
        seconds = max(float(m[1]) for line in own if (m := _TIME.search(line)) is not None)
        teams = {s.uid: s.team for s in told.samples}
        attackers = sum(1 for t in teams.values() if t == ATTACK)
        defenders = sum(1 for t in teams.values() if t == DEFEND)
        deaths = [d for d in told.deaths if d.team in {ATTACK, DEFEND}]
        fallen = [d.t for d in deaths if d.team == ATTACK]
        won = span.winner == "security"
        # The dead attackers come back with each objective but the one that wins, so only the deaths since then count.
        back = sorted(c.t for c in span.captures)[: -1 if won else None]
        last = back[-1] if back else -1.0
        alive = attackers - sum(1 for t in fallen if t > last)
        lived = sum(1 for s in told.samples if s.team == ATTACK and s.t > PREROUND) * SAMPLE_SECONDS / 60.0
        fired = sum(max(1, int(m[1]) - int(m[2])) for line in own if (m := _SHOT.search(line)) is not None)
        return (
            {
                "seconds": seconds - PREROUND,
                "attackers_won": float(won),
                "objectives": min(1.0, span.stages_reached / stages),
                "defender_deaths": float(len(deaths) - len(fallen)),
                "attacker_deaths": float(len(fallen)),
                "attackers_alive": max(0, alive) / attackers if attackers else None,
                "first_death": min((d.t - PREROUND for d in deaths), default=None),
                "rounds_fired": fired / lived if lived else None,
            },
            attackers,
            defenders,
        )
    return None


def game_rounds(folders: Sequence[Path], map_name: str, stages: int) -> Rounds:
    """The first full round of each server log of the run folders."""
    found, sizes = [], set()
    for folder in folders:
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        played = summary.get("map_name", map_name)
        if played != map_name:
            raise LiveMatchError(f"{folder} is a run of {played}, the simulator played {map_name}")
        for number in range(1, len(summary["rounds"]) + 1):
            log = folder / round_file("server-logs.log", number)
            read = game_round(log.read_text(encoding="utf-8", errors="replace").splitlines(), stages)
            if read is None:
                print(f"{log}: no full round, left out", file=sys.stderr)
                continue
            found.append(read[0])
            sizes.add(read[1:])
    if not found:
        raise LiveMatchError("no full round of the game in these folders")
    if len(sizes) != 1:
        raise LiveMatchError(f"the rounds have different numbers of attackers and defenders: {sorted(sizes)}")
    attackers, defenders = sizes.pop()
    return Rounds(map_name, attackers, defenders, found)


# -- the simulator -------------------------------------------------------------------


class _Tally(NamedTuple):
    deaths: jax.Array  # int32[B, 2]: attackers, defenders
    first: jax.Array  # int32[B]: the tick of the first death, -1 without one
    fired: jax.Array  # int32[B]
    lived: jax.Array  # int32[B]: ticks, summed over the attackers


class _Carry(NamedTuple):
    key: jax.Array
    state: SimState
    hidden: jax.Array
    lower: jax.Array
    held: jax.Array
    directive: L1Directive
    tally: _Tally


def _model_action(model: CoreModel, spec: MapSpec, c: _Carry) -> tuple[SimAction, _Carry]:
    """Every player acts as the model would in its place. The caller keeps the actions of the attackers."""
    batch, agents = c.state.agents.alive.shape
    seen = build_obs(c.state, spec.config, max_ticks=_max_ticks(model, spec), tables=spec.tables)
    seen_flat = seen.reshape(batch * agents, -1)
    top_is_v6_l0 = model.level == "level0" and _model_obs_layout_version(model) == LEGACY_V6_OBS_LAYOUT_VERSION
    top_in = slice_l0_obs(seen_flat, spec.config.caps) if (model.level == "level0" and not top_is_v6_l0) else seen_flat
    tick = jnp.repeat(c.state.tick, agents)
    fresh = tick == 0
    ord_mask_flat = ordnance_action_mask(c.state.agents, c.state.pickups, c.state.world).reshape(batch * agents, -1)
    top_act_ver = model_action_layout_version(model)
    if int(model.policy.meta.get("action_dim", 0)) == L1_ACTION_DIM:
        top_cat_masks: tuple[jax.Array, ...] = (
            l1_utility_action_mask(c.state.agents, c.state.pickups, c.state.world).reshape(batch * agents, -1),
        )
    elif top_act_ver == LEGACY_V2_ACTION_LAYOUT_VERSION:
        top_cat_masks = (ord_mask_flat,)
    else:
        top_cat_masks = ()
    wanted, after, _ = model.policy.act_fn(top_in, c.hidden, prev_done=fresh, categorical_masks=top_cat_masks)
    due = (tick % model.stride == 0)[:, None]
    held, hidden, lower = jnp.where(due, wanted, c.held), jnp.where(due, after, c.hidden), c.lower
    directive = c.directive
    leaf_model = model.lower if model.lower is not None else model
    act_ver = model_action_layout_version(leaf_model)
    if model.lower is not None:
        l1_dim = min(int(wanted.shape[-1]), L1_ACTION_DIM)
        cand_dir = decode_l1_directive(wanted[:, :l1_dim].reshape(batch, agents, l1_dim), c.state.agents)
        due_b = (c.state.tick % model.stride) == 0
        directive = jax.tree.map(
            lambda a, b: jnp.where(due_b.reshape((batch,) + (1,) * (a.ndim - 1)), a, b),
            cand_dir,
            c.directive,
        )
        low_is_v6 = _model_obs_layout_version(model.lower) == LEGACY_V6_OBS_LAYOUT_VERSION
        lower_seen = seen_flat if low_is_v6 else slice_l0_obs(seen_flat, spec.config.caps)
        if takes_directive(model.lower, int(lower_seen.shape[-1])):
            proj_fn = project_l1_directive_obs_v5 if is_legacy_v5_model(model.lower) else project_l1_directive_obs
            dir_obs = proj_fn(directive, c.state.agents, tables=spec.tables)
            dir_obs_flat = dir_obs.reshape(batch * agents, int(dir_obs.shape[-1]))
            l0_in = jnp.concatenate([lower_seen, dir_obs_flat], axis=-1)
        else:
            l0_in = lower_seen
        low_cat_masks: tuple[jax.Array, ...] = (ord_mask_flat,) if act_ver == LEGACY_V2_ACTION_LAYOUT_VERSION else ()
        flat, lower, _ = model.lower.policy.act_fn(l0_in, c.lower, prev_done=fresh, categorical_masks=low_cat_masks)
        use_l1_util = act_ver >= LEGACY_V3_ACTION_LAYOUT_VERSION
        each = decode_flat_action_for_layout(
            flat,
            batch * agents,
            1,
            action_layout_version=act_ver,
            ordered_utility_kind=(
                latch_ordered_utility_kind(directive.utility_kind, c.state.agents.cooking_kind).reshape(batch * agents)
                if use_l1_util
                else None
            ),
            detonate_c4=(
                (directive.utility_kind == jnp.int8(ORD_DETONATE_C4)).reshape(batch * agents) if use_l1_util else None
            ),
        )
    else:
        flat = held
        each = decode_flat_action_for_layout(flat, batch * agents, 1, action_layout_version=act_ver)
    action = jax.tree.map(lambda x: x.reshape((batch, agents, *x.shape[2:])), each)
    return action, c._replace(hidden=hidden, lower=lower, held=held, directive=directive)


def _max_ticks(model: CoreModel | None, spec: MapSpec) -> int:
    if model is not None and model.max_ticks is not None:
        return model.max_ticks
    return spec.rules.round_time_ticks * spec.rules.num_stages


@dataclass(frozen=True, eq=False)
class _Game:
    """What stays the same in all ticks. Compared by identity, so that it can be a static argument."""

    model: CoreModel | None
    spec: MapSpec


def _tick(game: _Game, c: _Carry, _: None) -> tuple[_Carry, None]:
    model, spec = game.model, game.spec
    key, k_bots, k_step = jax.random.split(c.key, 3)
    before = c.state
    params = server_bot_scripted_params(spec.tables, spec.rules)
    action = scripted_sim_action(k_bots, before, spec.tables, spec.config, rules=spec.rules, params=params)
    attack = before.agents.active_mask & (before.agents.team == spec.rules.attacking_team)
    if model is not None:
        own, c = _model_action(model, spec, c)
        # The models give no order for the light, so the scripted one would stay: nobody uses it.
        action = SimAction(
            *jax.tree.map(
                lambda a, b: jnp.where(attack.reshape(attack.shape + (1,) * (a.ndim - 2)), a, b),
                (own.move, own.combat, own.ordnance),
                (action.move, action.combat, action.ordnance),
            )
        )
    after, _out = sim_step(
        k_step, before, action, spec.tables, spec.config, rules=spec.rules, max_ticks=_max_ticks(model, spec)
    )
    going = before.objectives.outcome == 0
    died = before.agents.alive & ~after.agents.alive & before.agents.active_mask & going[:, None]
    defend = before.agents.active_mask & ~attack
    same_gun = before.agents.weapon.weapon_id == after.agents.weapon.weapon_id
    spent = before.agents.weapon.ammo_in_clip.astype(jnp.int32) - after.agents.weapon.ammo_in_clip.astype(jnp.int32)
    # A player that comes back has another magazine, which is no shot.
    shot = jnp.where(attack & same_gun & before.agents.alive & after.agents.alive, jnp.maximum(spent, 0), 0)
    t = c.tally
    tally = _Tally(
        t.deaths + jnp.stack([(died & attack).sum(1), (died & defend).sum(1)], axis=1).astype(jnp.int32),
        jnp.where((t.first < 0) & died.any(1), after.tick, t.first),
        t.fired + jnp.where(going, shot.sum(1), 0).astype(jnp.int32),
        t.lived + jnp.where(going, (before.agents.alive & attack).sum(1), 0).astype(jnp.int32),
    )
    return c._replace(key=key, state=after, tally=tally), None


@partial(jax.jit, static_argnums=0)
def _chunk(game: _Game, c: _Carry) -> _Carry:
    return jax.lax.scan(partial(_tick, game), c, None, length=CHUNK)[0]


def _team_sizes(state: SimState, spec: MapSpec, attackers: int, defenders: int) -> SimState:
    agents = state.agents
    attack = agents.team == spec.rules.attacking_team
    order = jnp.where(attack, jnp.cumsum(attack, axis=1), jnp.cumsum(~attack, axis=1))
    wanted = agents.active_mask & (order <= jnp.where(attack, attackers, defenders))
    for name, team, size in (("attackers", attack, attackers), ("defenders", ~attack, defenders)):
        if int((wanted & team).sum(1).min()) != size:
            raise LiveMatchError(f"the simulator has no room for {size} {name}")
    return state._replace(agents=agents._replace(active_mask=wanted, alive=agents.alive & wanted))


def simulate(
    spec: MapSpec, model: CoreModel | None, *, attackers: int, defenders: int, rounds: int, seed: int = 1
) -> Rounds:
    """Rounds of the map in the simulator. The model plays every attacker, as in the game. Without a model core's
    scripted policy does. It always plays the defenders."""
    k_reset, key = jax.random.split(jax.random.key(seed))
    num_agents = spec.config.caps.agents
    scripted_mask = (
        jnp.ones((rounds, num_agents), dtype=jnp.bool_)
        if model is None
        else jnp.broadcast_to(
            (jnp.arange(num_agents, dtype=jnp.int32) >= jnp.int32(num_agents // 2))[None, :],
            (rounds, num_agents),
        )
    )
    state, _ = sim_reset(
        k_reset, spec.tables, spec.config, batch_size=rounds, rules=spec.rules, scripted_viewer_mask=scripted_mask
    )
    state = _team_sizes(state, spec, attackers, defenders)
    rows = rounds * int(state.agents.alive.shape[1])

    def memory(of: CoreModel | None) -> jax.Array:
        return jnp.zeros((rows, 0 if of is None else int(of.policy.params.enc_b1.shape[0])), jnp.float32)

    zero = jnp.zeros((rounds,), jnp.int32)
    tally = _Tally(jnp.zeros((rounds, 2), jnp.int32), zero - 1, zero, zero)
    act_dim = FLAT_ACTION_DIM if model is None else int(model.policy.meta["action_dim"])
    actions = jnp.zeros((rows, act_dim), jnp.float32)
    directive = empty_l1_directive(rounds, int(state.agents.alive.shape[1]))
    carry = _Carry(
        key,
        state,
        memory(model),
        memory(None if model is None else model.lower),
        actions,
        directive,
        tally,
    )
    game = _Game(model, spec)
    # Each objective has its own clock, so every round ends within this.
    for _ in range(math.ceil(spec.rules.round_time_ticks * spec.rules.num_stages / CHUNK) + 1):
        carry = _chunk(game, carry)
        if bool((carry.state.objectives.outcome != 0).all()):
            break
    else:
        raise LiveMatchError("a simulated round doesn't end")
    end, t = jax.device_get((carry.state, carry.tally))
    dt, attack = spec.config.dt, end.agents.active_mask & (end.agents.team == spec.rules.attacking_team)
    won = end.objectives.outcome == ATTACK_WIN
    done = np.where(won, spec.rules.num_stages, end.objectives.stage)
    return Rounds(
        spec.map_name,
        attackers,
        defenders,
        [
            {
                "seconds": float(end.tick[r] * dt),
                "attackers_won": float(won[r]),
                "objectives": float(done[r] / spec.rules.num_stages),
                "defender_deaths": float(t.deaths[r, 1]),
                "attacker_deaths": float(t.deaths[r, 0]),
                "attackers_alive": float((end.agents.alive & attack)[r].sum() / attackers),
                "first_death": None if t.first[r] < 0 else float(t.first[r] * dt),
                "rounds_fired": float(t.fired[r] / (t.lived[r] * dt / 60.0)) if t.lived[r] else None,
            }
            for r in range(rounds)
        ],
    )


# -- the table -----------------------------------------------------------------------


def _values(rounds: Sequence[Round], metric: str) -> list[float]:
    return [v for r in rounds if (v := r[metric]) is not None]


def compare(game: Sequence[Round], sim: Sequence[Round], seed: int = 1) -> dict[str, dict[str, Any]]:
    """For each metric: number, mean and spread of both sides, the `band` of the mean of as many simulated rounds, and
    whether the game lies outside of it. `rounds_needed` is how many rounds of the game show a difference of a quarter
    of the simulator's mean in 4 of 5 tries."""
    rng = np.random.default_rng(seed)
    tail = CHANCE / len(METRICS) / 2
    normal = statistics.NormalDist()
    reach = normal.inv_cdf(1 - tail) + normal.inv_cdf(POWER)
    table: dict[str, dict[str, Any]] = {}
    for metric in METRICS:
        real, simulated = _values(game, metric), _values(sim, metric)
        row: dict[str, Any] = {"game_rounds": len(real), "sim_rounds": len(simulated)}
        row["game_values"] = real
        mean = statistics.fmean(real) if real else None
        expected = statistics.fmean(simulated) if simulated else None
        spread = statistics.pstdev(simulated) if simulated else None
        row.update(game_mean=mean, sim_mean=expected, sim_spread=spread)
        row.update(band=None, outside=None, rounds_needed=None)
        if mean is not None and expected is not None and spread is not None:
            means = rng.choice(np.asarray(simulated), size=(DRAWS, len(real))).mean(axis=1)
            low, high = (float(v) for v in np.quantile(means, [tail, 1 - tail]))
            slack = 1e-6 * max(1.0, abs(low), abs(high))
            row["band"] = [low, high]
            row["outside"] = not low - slack <= mean <= high + slack
            if expected > 0:
                row["rounds_needed"] = max(1, math.ceil((reach * spread / (0.25 * expected)) ** 2))
        table[metric] = row
    return table


def _number(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def table_text(tables: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> str:
    lines = ["| Metric | Player | Game (rounds) | Simulator | Spread | Band of chance | Outside | Rounds for 25% |"]
    lines.append("|---|---|---|---|---|---|---|---|")
    for metric in METRICS:
        for name, table in tables.items():
            row = table[metric]
            band = "-" if row["band"] is None else f"{row['band'][0]:.2f} to {row['band'][1]:.2f}"
            outside = {None: "-", True: "yes", False: "no"}[row["outside"]]
            lines.append(
                f"| {metric} | {name} | {_number(row['game_mean'])} ({row['game_rounds']}) | "
                f"{_number(row['sim_mean'])} | {_number(row['sim_spread'])} | {band} | {outside} | "
                f"{row['rounds_needed'] or '-'} |"
            )
    lines += ["", "Not compared, or different by definition:"]
    return "\n".join([*lines, *(f"- {name}: {why}." for name, why in UNEQUAL.items())]) + "\n"


def _read_sim(path: Path) -> tuple[Rounds, int]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema") != SCHEMA or doc.get("version") != VERSION:
        raise LiveMatchError(f"{path} is no file of `simulate`")
    return Rounds(doc["map"], doc["attackers"], doc["defenders"], doc["rounds"]), doc["stages"]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mapgen.sim.livematch")
    commands = parser.add_subparsers(dest="command", required=True)
    play = commands.add_parser("simulate")
    play.add_argument("map", type=Path)
    play.add_argument("out", type=Path)
    play.add_argument("--model", type=Path, help="folder of a model; without it the scripted policy attacks")
    play.add_argument("--attackers", type=int, required=True)
    play.add_argument("--defenders", type=int, required=True)
    play.add_argument("--rounds", type=int, default=64)
    play.add_argument("--seed", type=int, default=1)
    show = commands.add_parser("table")
    show.add_argument("--game", type=Path, nargs="+", required=True)
    show.add_argument("--sim", nargs="+", required=True, metavar="NAME=FILE")
    show.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    if args.command == "simulate":
        model = None if args.model is None else load_core_model(args.model)
        rays = DEFAULT_RAYS if model is None else model.rays
        size = 2 * max(args.attackers, args.defenders)
        spec = map_spec_from_simmap(read_sim_map(args.map), num_agents=size, num_rays=rays, sim_cache=args.map.parent)
        played = simulate(
            spec, model, attackers=args.attackers, defenders=args.defenders, rounds=args.rounds, seed=args.seed
        )
        doc: dict[str, object] = {
            "schema": SCHEMA,
            "version": VERSION,
            "map": played.map_name,
            "stages": spec.rules.num_stages,
        }
        doc |= {"attackers": args.attackers, "defenders": args.defenders, "seed": args.seed}
        doc |= {"model": None if model is None else model.digest, "rounds": played.rounds}
        args.out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        return 0
    tables = {}
    for item in args.sim:
        name, _, file = item.partition("=")
        sim, stages = _read_sim(Path(file))
        game = game_rounds(args.game, sim.map_name, stages)
        if (game.attackers, game.defenders) != (sim.attackers, sim.defenders):
            raise LiveMatchError(
                f"the game had {game.attackers} attackers and {game.defenders} defenders, {file} has "
                f"{sim.attackers} and {sim.defenders}"
            )
        tables[name] = compare(game.rounds, sim.rounds)
    print(table_text(tables), end="")
    if args.json is not None:
        args.json.write_text(json.dumps(tables, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
