"""Engine puppet rounds and simulator rounds, reduced to the same numbers.

Run `python -m mapgen.sim.compare ENGINE_DIR CORPUS_DIR [--rounds N] [--seed S]` for a JSON table of every map.
`ENGINE_DIR` has the layout `mapgen sim calibrate` documents.

Both sides are reduced to a `RoundTrace` (a position sample of every living player every `SAMPLE_SECONDS`, the
kills with their game time, the round length and the objective that was active), and one function turns traces into
the numbers. The engine's server log stamps kills in wall-clock seconds, so their game time is interpolated from the
`mapgen_telemetry pos` lines of the same log. The server log of a round holds later rounds too; only its first
round (up to the first `Round_Win`) is read.
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Final

import numpy as np

from mapgen.analyze.output import dumps
from mapgen.build.playtest import round_file
from mapgen.model.botlog import parse_log
from mapgen.sim.calibrate import (
    ATTACK,
    DEFEND,
    DEFENDER_POLICY,
    PARAMETERS,
    CalibrationError,
    MapInput,
    _read_samples,
    load_inputs,
    unpack,
)
from mapgen.sim.core import TICK
from mapgen.sim.jaxplay import MAX_KILLS, KillLog, SampleLog, play, ray_map
from mapgen.sim.jaxstock import stock_policies
from mapgen_trace.record import SAMPLE_SECONDS

SCHEMA_NAME: Final = "sim-engine-comparison"
SCHEMA_VERSION: Final = 1
NEAR_OBJECTIVE: Final = 800.0
# An attacker that moved less than this between two samples (5 s apart) counts as standing still.
STILL_UNITS: Final = 25.0
DEFAULT_ROUNDS: Final = 40
# Midpoint of the fitted parameter bounds: the calibration's neutral start.
DEFAULT_VECTOR: Final = tuple((low + high) / 2 for _, low, high in PARAMETERS)

_POS = re.compile(r"^L (\d\d)/(\d\d)/(\d{4}) - (\d\d):(\d\d):(\d\d): mapgen_telemetry pos .* t=(?P<t>[\d.]+)\s*$")
_WIN = re.compile(r'triggered "Round_Win"')
_STAMP_TIME = re.compile(r"^L \d\d/\d\d/\d{4} - (\d\d):(\d\d):(\d\d): ")


@dataclass(frozen=True)
class Sample:
    t: float
    uid: int
    team: int
    x: float
    y: float
    objective: tuple[float, float] | None  # the active objective at that time


@dataclass(frozen=True)
class KillEvent:
    t: float
    killer_team: int
    victim_team: int
    # The victim's position; ``None`` when the source has none.
    x: float | None = None
    y: float | None = None


@dataclass(frozen=True)
class RoundTrace:
    samples: tuple[Sample, ...]
    kills: tuple[KillEvent, ...]
    seconds: float
    objectives: int
    stuck_episodes: int | None = None
    # Game seconds each objective was taken, in order, and how the round ended: ``attackers_win``,
    # ``defenders_win`` or ``time`` (``None`` when the source does not say).
    captures: tuple[float, ...] = ()
    result: str | None = None


def _quantile(values: Sequence[float], q: float) -> float | None:
    return float(np.quantile(np.asarray(values, dtype=np.float64), q)) if values else None


def _ratio(num: float, den: float) -> float | None:
    return num / den if den > 0 else None


def trace_metrics(traces: Sequence[RoundTrace]) -> dict[str, float | None]:
    """The comparison numbers of a set of rounds of one map. A number with nothing to measure is `None`."""
    first = [min(k.t for k in tr.kills) for tr in traces if tr.kills]
    minutes = sum(tr.seconds for tr in traces) / 60.0
    deaths = {team: sum(1 for tr in traces for k in tr.kills if k.victim_team == team) for team in (ATTACK, DEFEND)}
    attacker_kills = sum(1 for tr in traces for k in tr.kills if k.killer_team == ATTACK and k.victim_team == DEFEND)
    team_kills = sum(1 for tr in traces for k in tr.kills if k.killer_team == k.victim_team)
    moved = 0.0
    walked = 0.0
    still = 0
    steps = 0
    near: list[float] = []
    for tr in traces:
        by_uid: dict[int, list[Sample]] = {}
        for s in tr.samples:
            by_uid.setdefault(s.uid, []).append(s)
        for rows in by_uid.values():
            rows.sort(key=lambda s: s.t)
            if rows[0].team == ATTACK:
                for a, b in pairwise(rows):
                    if b.t - a.t > 1.5 * SAMPLE_SECONDS:
                        continue
                    step = math.hypot(b.x - a.x, b.y - a.y)
                    moved += step
                    walked += b.t - a.t
                    steps += 1
                    still += step < STILL_UNITS
            else:
                near.extend(
                    math.hypot(s.x - s.objective[0], s.y - s.objective[1]) for s in rows if s.objective is not None
                )
    stuck = [tr.stuck_episodes for tr in traces if tr.stuck_episodes is not None]
    rounds = len(traces)
    return {
        "rounds": float(rounds),
        "first_contact_seconds_median": _quantile(first, 0.5),
        "rounds_without_a_kill": float(rounds - len(first)),
        "attacker_deaths_per_minute": _ratio(deaths[ATTACK], minutes),
        "defender_deaths_per_minute": _ratio(deaths[DEFEND], minutes),
        "attacker_kills_per_attacker_death": _ratio(attacker_kills, deaths[ATTACK]),
        "attacker_team_kills_share_of_deaths": _ratio(
            sum(1 for tr in traces for k in tr.kills if k.killer_team == ATTACK == k.victim_team), deaths[ATTACK]
        ),
        "team_kills_per_round": _ratio(team_kills, rounds),
        "attacker_units_moved_per_minute": _ratio(moved, walked / 60.0),
        "attacker_still_share": _ratio(still, steps),
        "stuck_episodes_per_round": sum(stuck) / len(stuck) if stuck else None,
        "defender_objective_distance_median": _quantile(near, 0.5),
        "defender_objective_distance_p90": _quantile(near, 0.9),
        "defender_share_within_800": _ratio(sum(1 for d in near if d <= NEAR_OBJECTIVE), len(near)),
        "round_seconds_mean": _ratio(sum(tr.seconds for tr in traces), rounds),
        "objectives_per_round": _ratio(sum(tr.objectives for tr in traces), rounds),
    }


# -- engine side ---------------------------------------------------------------------


def _first_round(text: str) -> str:
    """The lines of the log up to the first `Round_Win` (all of them when there is none)."""
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if _WIN.search(line):
            return "\n".join(lines[: index + 1])
    return text


def _wall(line: str) -> int | None:
    match = _STAMP_TIME.match(line)
    return None if match is None else int(match[1]) * 3600 + int(match[2]) * 60 + int(match[3])


def engine_kills(log: Path, teams: dict[str, int]) -> list[KillEvent]:
    """Kills of the first round of a server log, with game time interpolated from its position lines."""
    try:
        text = _first_round(log.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return []
    stamps = []
    for line in text.splitlines():
        match = _POS.match(line)
        if match is not None:
            wall = _wall(line)
            if wall is not None:
                stamps.append((wall, float(match["t"])))
    if not stamps:
        return []
    stamps.sort()
    walls = [s[0] for s in stamps]
    games = [s[1] for s in stamps]
    kills = parse_log(text, {})["kills"]
    out = []
    for k in kills:
        t = float(np.interp(k["second"], walls, games))
        x, y = k["victim_position"][:2]
        out.append(
            KillEvent(t, teams.get(str(k["killer_team"]), 0), teams.get(str(k["victim_team"]), 0), float(x), float(y))
        )
    return out


TEAM_NAMES: Final = {"security": ATTACK, "insurgent": DEFEND}


def engine_traces(run: Path, objectives: Sequence[tuple[float, float]]) -> list[RoundTrace]:
    """The rounds of one engine run folder. `objectives` are the stage objective positions, in order."""
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    out = []
    for index, entry in enumerate(summary["rounds"], 1):
        rows, teams = _read_samples(run / f"telemetry-{index}.jsonl")
        captures = sorted(float(c["t"]) for c in entry.get("captures") or [] if isinstance(c, dict))
        samples = []
        for uid, x, y, t in rows:
            stage = min(sum(1 for c in captures if c <= t), len(objectives) - 1)
            samples.append(Sample(t, uid, teams[uid], x, y, objectives[stage] if objectives else None))
        end = max(s.t for s in samples) + SAMPLE_SECONDS
        stuck = entry.get("stuck_episodes")
        kills = engine_kills(run / round_file("server-logs.log", index), TEAM_NAMES)
        out.append(
            RoundTrace(
                tuple(samples),
                tuple(kills),
                end,
                len(captures),
                stuck if isinstance(stuck, int) else None,
                tuple(captures),
                _engine_result(entry),
            )
        )
    return out


def _engine_result(entry: dict[str, object]) -> str | None:
    """How a summary round ended, in the simulator's words: the team of its `Round_Win` line, else the time cut."""
    winner, reason = entry.get("winner"), entry.get("end_reason")
    if winner == "security":
        return "attackers_win"
    if winner == "insurgent":
        return "defenders_win"
    return "time" if reason == "time" else None


def engine_input_stats(run: Path) -> dict[str, float | None]:
    """Shares of the puppets' `input` log lines that fire, aim, and read back a velocity or a view angle."""
    total = fire = aim = vel = angle = 0
    for log in sorted(run.glob("server-logs*.log")):
        for line in _first_round(log.read_text(encoding="utf-8", errors="replace")).splitlines():
            if "mapgen_puppet input" not in line:
                continue
            total += 1
            fire += " fire=0 " not in line
            aim += " aim=none " not in line
            vel += " read_vel=0.0,0.0,0.0 " not in line
            angle += " read_angles=0.0,90.0 " not in line
    return {
        "input_lines": float(total),
        "fire_share": _ratio(fire, total),
        "aim_set_share": _ratio(aim, total),
        "read_velocity_nonzero_share": _ratio(vel, total),
        "read_angles_changed_share": _ratio(angle, total),
    }


# -- simulator side ------------------------------------------------------------------


def sim_traces(
    item: MapInput, vector: Sequence[float] = DEFAULT_VECTOR, *, rounds: int = DEFAULT_ROUNDS, seed: int = 1
) -> list[RoundTrace]:
    """Simulated rounds of the map, in the engine's team sizes: the scripted attackers against the stock
    defenders (the engine's defenders are stock bots), with a fitted vector in `PARAMETERS` order."""
    inputs = unpack(vector)
    sim = ray_map(item.sim_map, item.mesh)
    samples, kill_log = SampleLog(SAMPLE_SECONDS), KillLog()
    played = play(
        sim,
        lambda agents: stock_policies(
            sim, attackers=ATTACK, defenders=DEFEND, attack=inputs.attack, defend=inputs.defend
        ),
        attackers=item.attackers,
        defenders=item.defenders,
        seed=seed,
        rounds=rounds,
        engagement=inputs.engagement,
        probes=(samples, kill_log),
        reactions={ATTACK: inputs.attacker_reaction, DEFEND: inputs.defender_reaction},
        rate_scales={DEFEND: inputs.defender_rate_scale},
    )
    teams = [ATTACK] * item.attackers + [DEFEND] * item.defenders
    objectives = objective_positions(item)
    own, killed = played.own(samples), played.own(kill_log)
    out = []
    for r in range(rounds):
        trace = []
        for s in np.flatnonzero(own["live"][r]):
            stage = min(int(own["stage"][r, s]), len(objectives) - 1)
            where = objectives[stage] if objectives else None
            for a in np.flatnonzero(own["alive"][r, s]):
                x, y = own["xy"][r, s, a]
                trace.append(Sample(float(s) * SAMPLE_SECONDS, int(a), teams[a], float(x), float(y), where))
        kills = []
        # Sight pairs enemies only, so the killer is always on the victim's opposing team.
        for k in range(min(int(killed["count"][r]), MAX_KILLS)):
            victim = teams[int(killed["victim"][r, k])]
            killer = DEFEND if victim == ATTACK else ATTACK
            x, y = killed["xy"][r, k]
            kills.append(KillEvent(float(killed["tick"][r, k]) * TICK, killer, victim, float(x), float(y)))
        captures = tuple(played.stages_done(r))
        result = {"attackers_win": "attackers_win", "defenders_win": "defenders_win"}.get(
            str(played.rounds[r]["outcome"]), "time"
        )
        out.append(RoundTrace(tuple(trace), tuple(kills), played.ended(r), len(captures), None, captures, result))
    return out


def objective_positions(item: MapInput) -> list[tuple[float, float]]:
    return [
        (float(s.objective.position[0]), float(s.objective.position[1]))
        for s in item.sim_map.stages
        if s.objective is not None
    ]


def compare(
    items: Iterable[MapInput],
    engine_dir: Path,
    *,
    vector: Sequence[float] = DEFAULT_VECTOR,
    rounds: int = DEFAULT_ROUNDS,
    seed: int = 1,
) -> dict[str, object]:
    """The table: for each map, the numbers of the pooled engine rounds and of the simulated rounds."""
    unpack(vector)
    maps = []
    for item in sorted(items, key=lambda i: i.name):
        positions = objective_positions(item)
        engine: list[RoundTrace] = []
        stats: list[dict[str, float | None]] = []
        for run in sorted(p for p in (engine_dir / item.name).iterdir() if (p / "summary.json").is_file()):
            engine += engine_traces(run, positions)
            stats.append(engine_input_stats(run))
        maps.append(
            {
                "name": item.name,
                "engine": trace_metrics(engine),
                "simulator": trace_metrics(sim_traces(item, vector, rounds=rounds, seed=seed)),
                "engine_puppet_input": _merge(stats),
            }
        )
    return {
        "schema": SCHEMA_NAME,
        "version": SCHEMA_VERSION,
        "defender_policy": DEFENDER_POLICY,
        "parameters": [float(v) for v in vector],
        "rounds": rounds,
        "seed": seed,
        "maps": maps,
    }


def _merge(stats: Sequence[dict[str, float | None]]) -> dict[str, float | None]:
    keys = sorted({k for s in stats for k in s})
    return {k: (sum(v for s in stats if (v := s.get(k)) is not None) / len(stats) if stats else None) for k in keys}


def main(argv: Sequence[str]) -> int:
    import argparse  # noqa: PLC0415

    parser = argparse.ArgumentParser(prog="python -m mapgen.sim.compare")
    parser.add_argument("engine_dir", type=Path)
    parser.add_argument("corpus_dir", type=Path)
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--vector", type=float, nargs="+", default=None, help="the fitted parameters, in calibration order"
    )
    parser.add_argument("--maps", nargs="*", default=None, help="only these maps (default: every map)")
    args = parser.parse_args(argv)
    items = [i for i in load_inputs(args.engine_dir, args.corpus_dir) if args.maps is None or i.name in args.maps]
    vector = DEFAULT_VECTOR if args.vector is None else tuple(args.vector)
    try:
        document = compare(items, args.engine_dir, vector=vector, rounds=args.rounds, seed=args.seed)
    except CalibrationError as error:
        parser.error(str(error))
    sys.stdout.buffer.write(dumps(document))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
