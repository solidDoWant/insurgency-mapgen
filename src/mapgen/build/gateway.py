"""The build gateway: the agents' HTTP interface to the build service.

The agents' VM has no Temporal identity and build artifacts are larger than
Temporal payloads, so this small aiohttp app stores uploads on the artifacts
volume, starts ``BuildMap`` and serves what the build produced.

- ``POST /builds``: a tar (gzip allowed) of ``<map>.vmf``, ``<map>.txt`` and
  ``options.json``; returns the new build id.
- ``POST /baselines``: JSON ``{map, rounds, round_minutes, bots_per_team, insurgent_bots, timescale, tickrate, mode}``;
  plays a stock map with its shipped nav and returns the new build id.
- ``POST /engine-checks``: a tar of ``<map>.vmf``, ``<map>.txt`` and ``options.json``
  (``{map_name, weapons}``) of the measurement fixture, and optionally the puppet plugin's source
  under ``plugin/`` (``mapgen.build.plugin_source``); runs the engine check
  (``mapgen.build.engine_check``) and returns the new build id. Its ``measure.json`` and
  ``aim.json`` are served like any artifact.
- ``GET /builds/<id>``: the build's state and summary.
- ``POST /builds/<id>/gate-timeout``: record that the pull request gate stopped waiting for this engine check.
- ``GET /gate-timeouts``: those records of every stored build.
- ``GET /builds/<id>/<file>``: one artifact.
- ``GET /healthz``: 200 when Temporal answers, with the gateway's builder image tag; the only call
  without a token.

Uploads are untrusted: only plain files with fixed names (and, for an engine
check, plugin source files with checked plain names) are read from the tar,
nothing is extracted by path, and every size is bounded.
"""

from __future__ import annotations

import asyncio
import bz2
import contextlib
import gzip
import hashlib
import hmac
import io
import json
import lzma
import os
import re
import secrets
import shutil
import tarfile
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import IO, Annotated, Any, cast

import pydantic
from aiohttp import web
from temporalio.api.enums.v1 import EventType, PendingActivityState
from temporalio.client import Client, WorkflowExecutionStatus
from temporalio.common import MetricMeter
from temporalio.service import RPCError, RPCStatusCode
from ulid import ULID

from mapgen.build import engine_check as ec
from mapgen.build import plugin_source as ps
from mapgen.build import puppet_loadout as pl
from mapgen.build.metrics import request_metrics, trace_metrics
from mapgen.build.models import (
    ARTIFACTS_ROOT,
    CORE_MODELS_DIR,
    DIRECTOR_CACHE_RANGE,
    DIRECTOR_CACHE_RANGE_MAX,
    DIRECTOR_CACHE_RANGE_MIN,
    DIRECTOR_CACHE_SECONDS,
    DIRECTOR_CACHE_SECONDS_MAX,
    DIRECTOR_CACHE_SECONDS_MIN,
    DIRECTOR_SECURITY_BOTS,
    DIRECTOR_SECURITY_BOTS_MAX,
    DIRECTOR_SECURITY_BOTS_MIN,
    DIRECTOR_WAVE_SECONDS,
    DIRECTOR_WAVE_SECONDS_MAX,
    DIRECTOR_WAVE_SECONDS_MIN,
    ENGINE_CHECK_OPTION_KEYS,
    PUPPETS_MAX,
    BuildInput,
    BuildKind,
    BuildSummary,
    EngineCheckInput,
    RoundMode,
    builder_tag,
    task_queue_for,
)
from mapgen.build.playtest import (
    NAV_SERVER_LOG,
    NAV_SERVER_OUTPUT_LOG,
    ROUND_FILE_NAMES,
    ROUND_RECORDINGS,
    ROUND_TELEMETRY,
    XVFB_OUTPUT_LOG,
    check_stock_map_name,
)
from mapgen.build.summary import summary_json
from mapgen.sim.genome import ATTACK, EvolveError, genome_vector

GATEWAY_SCHEMA_VERSION = 1
PORT = 8080
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
# The map's .vmf and .txt and options.json: any further member is refused at once.
MAX_UPLOAD_MEMBERS = 3
# An engine-check upload may add the fixture's nav mesh and the hash of the VMF it was made from, which
# runs with stock bots need.
NAV_SUFFIXES = (".nav", ec.NAV_SOURCE_SUFFIX)
# The options of an engine check that shape its damage lane; each needs ``damage``.
DAMAGE_OPTIONS = ("damage_armour", "damage_weapons", "damage_distances", "damage_shots", "damage_walls")
RETENTION = timedelta(days=14)
PRUNE_INTERVAL = timedelta(hours=1)
# One copy of each file that many builds upload, named by its SHA-256; a build's folder holds a hard link to
# it. Build ids never start with a dot.
SHARED_DIR = ".shared"

BUILD_ID = re.compile(r"build-[0-9A-HJKMNP-TV-Z]{26}")
MAP_NAME = re.compile(r"[a-z0-9_]{1,64}")
OPTIONS_FILE = "options.json"
# The fixed names of what a build produces; everything else in the folder is never served.
ARTIFACT_SUFFIXES = (".bsp", ".nav", ".lin")
ROUND_LOG_NAMES = (*ROUND_FILE_NAMES, *ROUND_TELEMETRY, *ROUND_RECORDINGS)
ARTIFACT_NAMES = (
    "compile.log",
    *ROUND_LOG_NAMES,
    NAV_SERVER_LOG,
    NAV_SERVER_OUTPUT_LOG,
    XVFB_OUTPUT_LOG,
    "summary.json",
)
# A baseline plays a stock map: only its log and summary are ours to serve, never the map or its nav.
BASELINE_ARTIFACT_NAMES = (*ROUND_LOG_NAMES, "summary.json")
# An engine check serves its runs' logs and its results; the fixture's BSP is ours too, but nobody needs it.
ENGINE_CHECK_ARTIFACT_NAMES = (
    "compile.log",
    ps.PLUGIN_COMPILE_LOG,
    *(name for run in ec.RUN_NAMES for name in ec.run_files(run)),
    ec.MEASURE_FILE,
    ec.AIM_FILE,
    ec.AIM_RANGE_FILE,
    ec.AIM_BURST_FILE,
    ec.VIEW_KICK_FILE,
    ec.ROUND_RULES_FILE,
    ec.COUNTERATTACK_FILE,
    ec.THEATER_COMPARE_FILE,
    "summary.json",
)
REQUEST_FILE = "request.json"
# Written into the build's folder when the pull request gate stopped waiting for the build, so its result can
# still be read later. It goes with the folder when the build is pruned.
GATE_TIMEOUT_FILE = "gate_timeout.json"

_CLIENT: web.AppKey[Client] = web.AppKey("client", Client)
_ROOT: web.AppKey[Path] = web.AppKey("root", Path)


class _TokenBox:
    """The token, filled in after start; an app's own state is frozen once it runs."""

    def __init__(self, value: str | None) -> None:
        self.value = value


_TOKEN: web.AppKey[_TokenBox] = web.AppKey("token", _TokenBox)
_STARTED_ACTIVITY = EventType.EVENT_TYPE_ACTIVITY_TASK_STARTED
_STARTED_PENDING = PendingActivityState.PENDING_ACTIVITY_STATE_STARTED


# The folder of a saved model. It starts with a letter or a digit, so it is never a path out of the models' folder.
CORE_MODEL_NAME = r"^[a-z0-9][a-z0-9._-]{0,63}$"
PUPPET_AIM_SPREAD_MAX = 10.0


def _checked_strategy(value: dict[str, float] | None) -> dict[str, float] | None:
    """A strategy must be a full attackers' genome inside the parameter bounds."""
    if value is not None:
        try:
            genome_vector(ATTACK, value)
        except EvolveError as error:
            raise ValueError(f"puppet_strategy: {error}") from error
    return value


def _merged_puppet_counts(options: BuildOptions | BaselineRequest) -> None:
    """Fold ``puppets_security`` into ``puppets`` and check the Insurgent count leaves a bot place."""
    if options.puppets_security is not None:
        if options.puppets and options.puppets != options.puppets_security:
            raise ValueError("puppets and puppets_security give different counts; send only puppets_security")
        options.puppets = options.puppets_security
    insurgents = options.bots_per_team if options.insurgent_bots is None else options.insurgent_bots
    if options.puppets_insurgent >= insurgents:
        raise ValueError(
            "puppets_insurgent must be less than the Insurgent count (insurgent_bots, else bots_per_team):"
            " the bots fill the other places"
        )
    pl.check_slots(options.puppet_loadout)
    if options.puppet_loadout is not None and not options.puppets:
        raise ValueError("puppet_loadout gives Security puppets their items: it needs puppets_security")
    if options.puppet_model is None:
        if options.puppet_model_aim_spread:
            raise ValueError("puppet_model_aim_spread needs puppet_model")
        if options.puppet_model_exam_order:
            raise ValueError("puppet_model_exam_order needs puppet_model")
    elif not options.puppets or options.puppets_insurgent:
        raise ValueError("puppet_model plays Security puppets only: it needs puppets_security and no puppets_insurgent")
    elif options.puppet_intents or options.puppet_strategy is not None:
        raise ValueError("puppet_model, puppet_intents and puppet_strategy each choose who plays: send one of them")


def check_core_model(root: Path, name: str | None) -> None:
    """Raises `UploadError` when the artifacts volume holds no saved model of this name."""
    if name is not None and not (root / CORE_MODELS_DIR / name / "meta.json").is_file():
        raise UploadError(f"puppet_model: there is no model {name!r} in the folder {CORE_MODELS_DIR}")


class BuildOptions(pydantic.BaseModel):
    """``options.json`` in an upload."""

    model_config = pydantic.ConfigDict(extra="forbid", strict=True)

    map_name: str
    rounds: int = pydantic.Field(default=3, ge=0, le=3)
    round_minutes: int = pydantic.Field(default=15, ge=5, le=30)
    bots_per_team: int = pydantic.Field(default=6, ge=1, le=16)
    insurgent_bots: int | None = pydantic.Field(default=None, ge=1, le=16)
    timescale: int = pydantic.Field(default=4, ge=1, le=16)
    tickrate: int | None = pydantic.Field(default=None, ge=16, le=66)
    objective_check: bool = False
    # The caller's hash of what the build compiles; ``from_build`` needs it, and refuses a build with another.
    spec_sha256: str | None = pydantic.Field(default=None, pattern=r"^[0-9a-f]{64}$")
    # A compile-only build of the same spec whose BSP and nav this build plays instead of making them again.
    from_build: str | None = pydantic.Field(default=None, pattern=r"^build-[0-9A-HJKMNP-TV-Z]{26}$")
    director: bool = False
    director_wave_seconds: int = pydantic.Field(
        default=DIRECTOR_WAVE_SECONDS, ge=DIRECTOR_WAVE_SECONDS_MIN, le=DIRECTOR_WAVE_SECONDS_MAX
    )
    director_cache_range: int = pydantic.Field(
        default=DIRECTOR_CACHE_RANGE, ge=DIRECTOR_CACHE_RANGE_MIN, le=DIRECTOR_CACHE_RANGE_MAX
    )
    director_cache_seconds: int = pydantic.Field(
        default=DIRECTOR_CACHE_SECONDS, ge=DIRECTOR_CACHE_SECONDS_MIN, le=DIRECTOR_CACHE_SECONDS_MAX
    )
    director_security_bots: int = pydantic.Field(
        default=DIRECTOR_SECURITY_BOTS, ge=DIRECTOR_SECURITY_BOTS_MIN, le=DIRECTOR_SECURITY_BOTS_MAX
    )
    puppets: int = pydantic.Field(default=0, ge=0, le=PUPPETS_MAX)
    # ``puppets`` is the older name of ``puppets_security``; both give the Security puppet count.
    puppets_security: int | None = pydantic.Field(default=None, ge=0, le=PUPPETS_MAX, exclude=True)
    puppets_insurgent: int = pydantic.Field(default=0, ge=0, le=PUPPETS_MAX)
    puppet_fire: bool = True
    puppet_hold: bool = False
    puppet_rack: bool = True
    puppet_charges: bool = True
    puppet_intents: bool = False
    puppet_strategy: dict[str, float] | None = None
    puppet_model: str | None = pydantic.Field(default=None, pattern=CORE_MODEL_NAME)
    puppet_model_aim_spread: float = pydantic.Field(default=0.0, ge=0.0, le=PUPPET_AIM_SPREAD_MAX)
    puppet_model_exam_order: bool = False
    puppet_loadout: dict[str, pl.SlotLoadoutOptions] | None = None

    @pydantic.field_validator("puppet_strategy")
    @classmethod
    def _known_strategy(cls, value: dict[str, float] | None) -> dict[str, float] | None:
        return _checked_strategy(value)

    @pydantic.model_validator(mode="after")
    def _consistent_puppets(self) -> BuildOptions:
        _merged_puppet_counts(self)
        return self

    @pydantic.model_validator(mode="after")
    def _consistent_rounds(self) -> BuildOptions:
        if self.rounds == 0 and (self.objective_check or self.from_build is not None):
            raise ValueError("rounds 0 is a compile-only build: it has no objective check and no from_build")
        if self.from_build is not None and self.spec_sha256 is None:
            raise ValueError("from_build needs spec_sha256")
        return self

    @pydantic.field_validator("map_name")
    @classmethod
    def _plain_map_name(cls, value: str) -> str:
        # A full match: the name becomes file names in the build folder, so a path must never get through.
        if not MAP_NAME.fullmatch(value):
            raise ValueError(f"map_name must be 1 to 64 of a-z, 0-9 and _, got {value!r}")
        return value


class BaselineRequest(pydantic.BaseModel):
    """The JSON body of ``POST /baselines``, with the limits of a build's options."""

    model_config = pydantic.ConfigDict(extra="forbid", strict=True)

    map: str
    rounds: int = pydantic.Field(default=3, ge=1, le=3)
    round_minutes: int = pydantic.Field(default=15, ge=5, le=30)
    bots_per_team: int = pydantic.Field(default=6, ge=1, le=16)
    insurgent_bots: int | None = pydantic.Field(default=None, ge=1, le=16)
    timescale: int = pydantic.Field(default=4, ge=1, le=16)
    tickrate: int | None = pydantic.Field(default=None, ge=16, le=66)
    mode: RoundMode = "checkpoint"
    director: bool = False
    director_wave_seconds: int = pydantic.Field(
        default=DIRECTOR_WAVE_SECONDS, ge=DIRECTOR_WAVE_SECONDS_MIN, le=DIRECTOR_WAVE_SECONDS_MAX
    )
    director_cache_range: int = pydantic.Field(
        default=DIRECTOR_CACHE_RANGE, ge=DIRECTOR_CACHE_RANGE_MIN, le=DIRECTOR_CACHE_RANGE_MAX
    )
    director_cache_seconds: int = pydantic.Field(
        default=DIRECTOR_CACHE_SECONDS, ge=DIRECTOR_CACHE_SECONDS_MIN, le=DIRECTOR_CACHE_SECONDS_MAX
    )
    director_security_bots: int = pydantic.Field(
        default=DIRECTOR_SECURITY_BOTS, ge=DIRECTOR_SECURITY_BOTS_MIN, le=DIRECTOR_SECURITY_BOTS_MAX
    )
    puppets: int = pydantic.Field(default=0, ge=0, le=PUPPETS_MAX)
    # ``puppets`` is the older name of ``puppets_security``; both give the Security puppet count.
    puppets_security: int | None = pydantic.Field(default=None, ge=0, le=PUPPETS_MAX, exclude=True)
    puppets_insurgent: int = pydantic.Field(default=0, ge=0, le=PUPPETS_MAX)
    puppet_fire: bool = True
    puppet_hold: bool = False
    puppet_rack: bool = True
    puppet_charges: bool = True
    puppet_intents: bool = False
    puppet_strategy: dict[str, float] | None = None
    puppet_model: str | None = pydantic.Field(default=None, pattern=CORE_MODEL_NAME)
    puppet_model_aim_spread: float = pydantic.Field(default=0.0, ge=0.0, le=PUPPET_AIM_SPREAD_MAX)
    puppet_model_exam_order: bool = False
    puppet_loadout: dict[str, pl.SlotLoadoutOptions] | None = None

    @pydantic.field_validator("puppet_strategy")
    @classmethod
    def _known_strategy(cls, value: dict[str, float] | None) -> dict[str, float] | None:
        return _checked_strategy(value)

    @pydantic.model_validator(mode="after")
    def _consistent_puppets(self) -> BaselineRequest:
        _merged_puppet_counts(self)
        return self

    @pydantic.field_validator("map")
    @classmethod
    def _stock_map_name(cls, value: str) -> str:
        check_stock_map_name(value)
        return value


class MagazineSequenceOptions(pydantic.BaseModel):
    """The ``magazine_sequence`` of an engine-check upload: the magazine run (``ec.MagazineSequence``)."""

    model_config = pydantic.ConfigDict(extra="forbid", strict=True)

    weapon: str
    upgrades: list[str] = pydantic.Field(default_factory=list, max_length=ec.MAX_SEQUENCE_UPGRADES)
    pattern: list[str] = pydantic.Field(default_factory=lambda: list(ec.DEFAULT_PATTERN), max_length=ec.MAX_PATTERN)

    @pydantic.model_validator(mode="after")
    def _valid_sequence(self) -> MagazineSequenceOptions:
        try:
            self.sequence()
        except ec.EngineCheckError as error:
            raise ValueError(f"magazine_sequence: {error}") from error
        return self

    def sequence(self) -> ec.MagazineSequence:
        return ec.MagazineSequence(self.weapon, tuple(self.upgrades), tuple(self.pattern))


class EngineCheckOptions(pydantic.BaseModel):
    """``options.json`` in an engine-check upload."""

    model_config = pydantic.ConfigDict(extra="forbid", strict=True)

    map_name: str
    # Weapon classname to weapon class: the ``weapons`` table of the golden file.
    weapons: dict[str, str]
    # The theater the server plays instead of the stock one; none keeps the stock theater.
    theater: str | None = None
    # Plan the damage lane; ``damage_armour`` names the armour items instead of the theater's ``player_gear``.
    damage: bool = False
    damage_armour: list[str] = pydantic.Field(default_factory=list, max_length=ec.MAX_DAMAGE_ARMOUR)
    # ``weapon=ammo`` pairs to measure instead of the theater's, the distances of the tries in units and the
    # shots at the chest of each try.
    damage_weapons: list[str] = pydantic.Field(default_factory=list, max_length=ec.MAX_DAMAGE_PAIRS)
    damage_distances: list[Annotated[int, pydantic.Field(ge=1, le=ec.MAX_DAMAGE_DISTANCE)]] = pydantic.Field(
        default_factory=list, max_length=ec.MAX_DAMAGE_DISTANCES
    )
    damage_shots: int | None = pydantic.Field(default=None, ge=1, le=ec.MAX_DAMAGE_SHOTS)
    # Fire at the wood wall stations of the fixture in place of the tries at the distances.
    damage_walls: bool = False
    # Add the magazine run: a weapon's pattern of shots and reloads, with and without upgrades.
    magazine_sequence: MagazineSequenceOptions | None = None
    # The rounds of light tries; none keeps the plugin's default, which the gate runs.
    light_rounds: int | None = pydantic.Field(default=None, ge=1, le=ec.MAX_LIGHT_ROUNDS)
    # Add the cache runs: the damage a weapon cache takes from each team's explosives, fire and bullets.
    cache: bool = False
    # Add the burst run: the spread of the rounds of a held trigger at each wall of the aim-distance test, and
    # the view-kick run: how far the rounds of a burst turn a view that the plugin leaves alone.
    burst: bool = False
    # Add the runs of these measurement steps (``ec.MEASURE_STEPS``), with the throwables of the
    # sprint_release_throw step, the rifles of the underbarrel_reload step and the armour item of the
    # hit_slow step.
    measure_steps: list[str] = pydantic.Field(default_factory=list)
    measure_grenades: list[str] = pydantic.Field(default_factory=list)
    measure_weapons: list[str] = pydantic.Field(default_factory=list)
    measure_armour: str | None = None
    # Add the ammunition run (``ec.ammo_run``), whose weapons and vest are fixed.
    ammo: bool = False
    # Add the stock-fire run (``ec.stock_fire_run``): how a stock bot aims and fires after it sees a player.
    stock_fire: bool = False
    # Add the movement run (``ec.movement_run``), whose weapons are fixed.
    movement: bool = False
    # Add the bot-fire run (``ec.bot_fire_run``), whose gun and difficulty are fixed.
    bot_fire: bool = False
    # Play only the round-rules run (``ec.round_rules_run``); the upload holds the map fixture_checkpoint.
    round_rules: bool = False

    @pydantic.field_validator("damage_armour")
    @classmethod
    def _armour_names(cls, value: list[str]) -> list[str]:
        for name in value:
            try:
                ec.check_theater_name(name)
            except ec.EngineCheckError as error:
                raise ValueError(f"armour item: {error}") from error
        return value

    @pydantic.field_validator("damage_weapons")
    @classmethod
    def _weapon_ammo_names(cls, value: list[str]) -> list[str]:
        for entry in value:
            weapon, separator, ammo = entry.partition("=")
            if not separator:
                raise ValueError(f"damage weapon must be weapon=ammo: {entry!r}")
            try:
                ec.check_theater_name(weapon)
                ec.check_theater_name(ammo)
            except ec.EngineCheckError as error:
                raise ValueError(f"damage weapon: {error}") from error
        return value

    @pydantic.model_validator(mode="after")
    def _damage_options_need_damage(self) -> EngineCheckOptions:
        for name in DAMAGE_OPTIONS:
            if getattr(self, name) and not self.damage:
                raise ValueError(f"{name} needs damage")
        if self.damage_walls and (self.damage_armour or self.damage_distances):
            raise ValueError("damage_walls takes no damage_armour and no damage_distances")
        return self

    @pydantic.model_validator(mode="after")
    def _round_rules_play_alone(self) -> EngineCheckOptions:
        others = sorted(self.model_fields_set - {"map_name", "weapons", "theater", "round_rules"})
        if self.round_rules and others:
            raise ValueError(f"round_rules plays on a map without the other stations: leave out {', '.join(others)}")
        return self

    @pydantic.model_validator(mode="after")
    def _valid_measure_steps(self) -> EngineCheckOptions:
        try:
            ec.measure_step_work(self.measure_steps, self.measure_grenades, self.measure_weapons, self.measure_armour)
        except ec.EngineCheckError as error:
            raise ValueError(f"measure_steps: {error}") from error
        return self

    @pydantic.field_validator("theater")
    @classmethod
    def _theater_name(cls, value: str | None) -> str | None:
        if value is not None:
            try:
                ec.check_theater_name(value)
            except ec.EngineCheckError as error:
                raise ValueError(str(error)) from error
        return value

    @pydantic.field_validator("map_name")
    @classmethod
    def _measurement_map(cls, value: str) -> str:
        # The plugin's stations are in this one map.
        if value != ec.MAP_NAME:
            raise ValueError(f"map_name must be {ec.MAP_NAME}, got {value!r}")
        return value

    @pydantic.field_validator("weapons")
    @classmethod
    def _plannable(cls, value: dict[str, str]) -> dict[str, str]:
        try:
            ec.check_weapons(value)
        except ec.EngineCheckError as error:
            raise ValueError(f"weapons: {error}") from error
        return value


# The worker refuses keys outside this list, so the model and the list must not drift apart.
if frozenset(EngineCheckOptions.model_fields) != ENGINE_CHECK_OPTION_KEYS:
    raise RuntimeError("EngineCheckOptions fields differ from ENGINE_CHECK_OPTION_KEYS")


class GateTimeout(pydantic.BaseModel):
    """The JSON body of ``POST /builds/<id>/gate-timeout``: what the gate was testing."""

    model_config = pydantic.ConfigDict(extra="forbid", strict=True)

    pull_request: int = pydantic.Field(ge=1, le=10**9)
    commit: str = pydantic.Field(pattern=r"^[0-9a-f]{40}$")


class UploadError(ValueError):
    """The upload is not a valid build request."""


def new_build_id() -> str:
    return f"build-{ULID()}"


def build_created(build_id: str) -> datetime:
    """When the build was made, from the time part of its ULID."""
    return ULID.from_str(build_id.removeprefix("build-")).datetime


def artifact_names(map_name: str, kind: BuildKind = "build") -> list[str]:
    if kind == "baseline":
        return sorted(BASELINE_ARTIFACT_NAMES)
    if kind == "engine_check":
        return sorted(ENGINE_CHECK_ARTIFACT_NAMES)
    return sorted([*(map_name + s for s in ARTIFACT_SUFFIXES), *ARTIFACT_NAMES])


def read_baseline_request(data: bytes) -> BaselineRequest:
    """The body of a baseline request; raises ``UploadError``."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise UploadError(f"request is larger than {MAX_UPLOAD_BYTES} bytes")
    try:
        return BaselineRequest.model_validate_json(data)
    except pydantic.ValidationError as exc:
        raise UploadError(f"baseline request: {exc.errors(include_url=False)}") from exc


# Tar headers and padding allowed on top of the member bytes.
TAR_OVERHEAD_BYTES = 1024 * 1024


class _BoundedReader(io.RawIOBase):
    """Reads a stream and fails once more than the upload limit plus tar overhead came out of it.

    tarfile reads whole pax and long-name headers into memory before any member
    size check, and a gzip stream of zeros grows about 1000 times; the limit
    stops that at the source.
    """

    def __init__(self, stream: IO[bytes]) -> None:
        self._stream = stream
        self._left = MAX_UPLOAD_BYTES + TAR_OVERHEAD_BYTES

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        chunk = self._stream.read(min(len(buffer), self._left + 1))
        if len(chunk) > self._left:
            raise UploadError(f"upload is larger than {MAX_UPLOAD_BYTES} bytes when unpacked")
        self._left -= len(chunk)
        buffer[: len(chunk)] = chunk
        return len(chunk)


def _decompressor(data: bytes) -> IO[bytes]:
    raw = io.BytesIO(data)
    if data[:2] == b"\x1f\x8b":
        return cast(IO[bytes], gzip.GzipFile(fileobj=raw))
    if data[:3] == b"BZh":
        return cast(IO[bytes], bz2.BZ2File(raw))
    if data[:6] == b"\xfd7zXZ\x00":
        return cast(IO[bytes], lzma.LZMAFile(raw))
    return raw


def read_upload(data: bytes) -> tuple[BuildOptions, dict[str, bytes]]:
    """The options and the files of a build upload; raises ``UploadError``.

    Every member must be a regular file named exactly ``<map>.vmf``,
    ``<map>.txt`` or ``options.json`` (no folders, links or paths), and their
    total size must stay within ``MAX_UPLOAD_BYTES``. Reading stops at the
    fourth member, so the cost does not grow with the member count.
    """
    members = _read_members(data)
    try:
        options = BuildOptions.model_validate_json(members.pop(OPTIONS_FILE))
    except pydantic.ValidationError as exc:
        raise UploadError(f"{OPTIONS_FILE}: {exc.errors(include_url=False)}") from exc
    _check_map_files(members, options.map_name)
    return options, members


def read_engine_check_upload(data: bytes) -> tuple[EngineCheckOptions, dict[str, bytes], dict[str, bytes]]:
    """The options, the map files and the plugin source of an engine-check upload.

    The map files follow the rules of ``read_upload``. The plugin source (``mapgen.build.plugin_source``)
    is keyed by plain file name, and is empty when the upload carries none.
    """
    members = _read_members(data, MAX_UPLOAD_MEMBERS + len(NAV_SUFFIXES) + ps.MAX_PLUGIN_FILES)
    try:
        options = EngineCheckOptions.model_validate_json(members.pop(OPTIONS_FILE))
    except pydantic.ValidationError as exc:
        raise UploadError(f"{OPTIONS_FILE}: {exc.errors(include_url=False)}") from exc
    plugin = {name: members.pop(name) for name in sorted(members) if ps.is_plugin_member(name)}
    if len(plugin) > ps.MAX_PLUGIN_FILES:
        raise UploadError(f"upload holds more than {ps.MAX_PLUGIN_FILES} plugin files")
    nav = {name: members.pop(name) for name in [f"{options.map_name}{s}" for s in NAV_SUFFIXES] if name in members}
    _check_map_files(members, options.map_name)
    if nav:
        _check_nav(nav, members[f"{options.map_name}.vmf"], options.map_name)
    members.update(nav)
    try:
        source = ps.check_plugin_files(plugin)
    except ps.PluginSourceError as exc:
        raise UploadError(str(exc)) from exc
    return options, members, source


def _check_nav(nav: dict[str, bytes], vmf: bytes, map_name: str) -> None:
    """Refuse a nav mesh without the hash of its VMF, or one made from another VMF (naming both hashes)."""
    if len(nav) != len(NAV_SUFFIXES):
        raise UploadError(f"the nav mesh and the hash of its VMF go together, got only {sorted(nav)}")
    error = ec.nav_source_error(vmf, nav[f"{map_name}{ec.NAV_SOURCE_SUFFIX}"])
    if error is not None:
        raise UploadError(error)


def _check_map_files(members: dict[str, bytes], map_name: str) -> None:
    expected = {f"{map_name}.vmf", f"{map_name}.txt"}
    if set(members) != expected:
        raise UploadError(f"expected exactly {sorted(expected)} and {OPTIONS_FILE}, got {sorted(members)}")


def _read_members(data: bytes, max_members: int = MAX_UPLOAD_MEMBERS) -> dict[str, bytes]:
    """The plain files of an upload tar, ``options.json`` among them; raises ``UploadError``."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise UploadError(f"upload is larger than {MAX_UPLOAD_BYTES} bytes")
    members: dict[str, bytes] = {}
    total = 0
    try:
        with tarfile.open(fileobj=_BoundedReader(_decompressor(data)), mode="r|") as tar:
            for member in tar:
                if len(members) >= max_members:
                    raise UploadError(f"upload holds more than {max_members} files")
                if not member.isreg():
                    raise UploadError(f"{member.name!r} is not a regular file")
                if member.name in members:
                    raise UploadError(f"{member.name!r} appears twice")
                total += member.size
                if total > MAX_UPLOAD_BYTES:
                    raise UploadError(f"files are larger than {MAX_UPLOAD_BYTES} bytes")
                handle = tar.extractfile(member)
                if handle is None:
                    raise UploadError(f"{member.name!r} has no contents")
                members[member.name] = handle.read(member.size)
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise UploadError(f"not a tar archive: {exc}") from exc

    if OPTIONS_FILE not in members:
        raise UploadError(f"{OPTIONS_FILE} is missing")
    return members


def check_reusable(root: Path, options: BuildOptions) -> None:
    """Refuse a ``from_build`` whose build is unknown, has another spec hash or lacks its BSP or nav."""
    assert options.from_build is not None
    folder = root / options.from_build
    try:
        recorded = json.loads((folder / REQUEST_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise UploadError(f"from_build {options.from_build} is not a known build") from exc
    if not isinstance(recorded, dict) or recorded.get("kind", "build") != "build":
        raise UploadError(f"from_build {options.from_build} is not a build")
    if recorded.get("map_name") != options.map_name:
        raise UploadError(f"from_build {options.from_build} built the map {recorded.get('map_name')!r}")
    if recorded.get("spec_sha256") != options.spec_sha256:
        raise UploadError(
            f"from_build {options.from_build} has spec hash {recorded.get('spec_sha256')}, "
            f"this build has spec hash {options.spec_sha256}"
        )
    for suffix in (".bsp", ".nav"):
        file = folder / f"{options.map_name}{suffix}"
        if file.is_symlink() or not file.is_file():
            raise UploadError(f"from_build {options.from_build} has no {file.name}")


def store_upload(folder: Path, files: dict[str, bytes]) -> None:
    """Create ``folder`` and write each file into it; raises ``UploadError`` before writing anything
    when a name would land anywhere but directly inside ``folder``."""
    resolved = folder.resolve()
    targets: list[tuple[Path, bytes]] = []
    for name, content in sorted(files.items()):
        target = (resolved / name).resolve()
        if target.parent != resolved or target.name != name:
            raise UploadError(f"{name!r} is not a plain file name")
        targets.append((target, content))
    folder.mkdir(parents=True)
    for target, content in targets:
        target.write_bytes(content)


def store_shared(root: Path, target: Path, content: bytes) -> None:
    """Create ``target`` with ``content``, as a hard link to the one copy of these bytes under ``SHARED_DIR``.

    The build keeps its own name for the file, so it can read it for as long as its folder exists. The file
    is shared: nothing may write into it. Writes a plain copy when no link can be made.
    """
    shared = root / SHARED_DIR / hashlib.sha256(content).hexdigest()
    partial = shared.with_name(f"{shared.name}.{secrets.token_hex(4)}")
    try:
        shared.parent.mkdir(exist_ok=True)
        if not shared.is_file() or shared.stat().st_size != len(content):
            partial.write_bytes(content)
            partial.replace(shared)
        os.link(shared, target)
    except OSError:
        with contextlib.suppress(OSError):
            partial.unlink(missing_ok=True)
        target.write_bytes(content)


def _prune_shared(root: Path) -> None:
    """Delete the shared copies that no build folder links to any more."""
    folder = root / SHARED_DIR
    if not folder.is_dir():
        return
    for entry in folder.iterdir():
        # An upload may remove or link the entry meanwhile; it writes a plain copy if the entry is gone.
        with contextlib.suppress(FileNotFoundError):
            if entry.stat().st_nlink == 1:
                entry.unlink()


def prune_builds(root: Path, now: datetime) -> list[str]:
    """Delete build folders older than ``RETENTION``; return their ids, sorted."""
    removed: list[str] = []
    if not root.is_dir():
        return removed
    for entry in sorted(root.iterdir()):
        if not BUILD_ID.fullmatch(entry.name) or entry.is_symlink() or not entry.is_dir():
            continue
        if now - build_created(entry.name) > RETENTION:
            shutil.rmtree(entry)
            removed.append(entry.name)
    _prune_shared(root)
    return removed


def _json(body: dict[str, Any], status: int = 200) -> web.Response:
    payload = {"schema_version": GATEWAY_SCHEMA_VERSION, **body}
    return web.Response(
        status=status,
        text=json.dumps(payload, indent=2, sort_keys=True) + "\n",
        content_type="application/json",
    )


def _error(status: int, message: str) -> web.Response:
    return _json({"error": message}, status)


def _build_folder(request: web.Request) -> tuple[str, Path]:
    build_id = request.match_info["build_id"]
    if not BUILD_ID.fullmatch(build_id):
        raise web.HTTPNotFound(text="no such build\n")
    return build_id, request.app[_ROOT] / build_id


def _stored_request(folder: Path) -> tuple[str, BuildKind] | None:
    """The map name and kind from the build's ``request.json``; ``None`` when unreadable."""
    try:
        stored = json.loads((folder / REQUEST_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(stored, dict):
        return None
    name = stored.get("map_name")
    found = stored.get("kind")
    kind: BuildKind = found if found in {"baseline", "engine_check"} else "build"
    return (name, kind) if isinstance(name, str) and MAP_NAME.fullmatch(name) else None


def _present_artifacts(folder: Path, map_name: str, kind: BuildKind) -> list[str]:
    return [n for n in artifact_names(map_name, kind) if (folder / n).is_file() and not (folder / n).is_symlink()]


def _summary_on_disk(folder: Path) -> dict[str, Any] | None:
    path = folder / "summary.json"
    if path.is_symlink() or not path.is_file():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return loaded if isinstance(loaded, dict) else None


@web.middleware
async def _require_token(
    request: web.Request, handler: Callable[[web.Request], Awaitable[web.StreamResponse]]
) -> web.StreamResponse:
    if request.path != "/healthz":
        token = request.app[_TOKEN].value
        if token is None:
            # Still starting: no valid token can be told from a wrong one yet.
            return _error(503, "the gateway has not loaded its token yet")
        expected = f"Bearer {token}".encode()
        given = request.headers.get("Authorization", "").encode()
        if not hmac.compare_digest(given, expected):
            return _error(401, "missing or wrong bearer token")
    return await handler(request)


async def _healthz(request: web.Request) -> web.Response:
    try:
        up = await request.app[_CLIENT].service_client.check_health(timeout=timedelta(seconds=5))
    except Exception:  # any failure to reach Temporal means unhealthy
        up = False
    loaded = request.app[_TOKEN].value is not None
    status = "ok" if up and loaded else "temporal unreachable" if loaded else "token not loaded"
    body = {"status": status, "builder_tag": builder_tag(os.environ)}
    return _json(body, 200 if up and loaded else 503)


def _build_fields(options: BuildOptions) -> dict[str, Any]:
    """The fields of ``BuildInput`` that an upload's options give."""
    return options.model_dump() | {"puppet_loadout": pl.loadout_input(options.puppet_loadout)}


async def _post_build(request: web.Request) -> web.Response:
    try:
        data = await request.read()
    except web.HTTPRequestEntityTooLarge:
        return _error(413, f"upload is larger than {MAX_UPLOAD_BYTES} bytes")
    try:
        options, files = await asyncio.to_thread(read_upload, data)
    except UploadError as exc:
        return _error(400, str(exc))

    try:
        check_core_model(request.app[_ROOT], options.puppet_model)
        if options.from_build is not None:
            check_reusable(request.app[_ROOT], options)
    except UploadError as exc:
        return _error(400, str(exc))
    build_id = new_build_id()
    folder = request.app[_ROOT] / build_id
    try:
        store_upload(folder, files)
    except UploadError as exc:
        return _error(400, str(exc))
    return await _start(request, "BuildMap", folder, BuildInput(build_id=build_id, **_build_fields(options)))


async def _post_baseline(request: web.Request) -> web.Response:
    try:
        data = await request.read()
    except web.HTTPRequestEntityTooLarge:
        return _error(413, f"request is larger than {MAX_UPLOAD_BYTES} bytes")
    try:
        baseline = read_baseline_request(data)
        check_core_model(request.app[_ROOT], baseline.puppet_model)
    except UploadError as exc:
        return _error(400, str(exc))
    build_id = new_build_id()
    folder = request.app[_ROOT] / build_id
    folder.mkdir(parents=True)
    build = BuildInput(
        build_id=build_id,
        map_name=baseline.map,
        rounds=baseline.rounds,
        round_minutes=baseline.round_minutes,
        bots_per_team=baseline.bots_per_team,
        insurgent_bots=baseline.insurgent_bots,
        timescale=baseline.timescale,
        tickrate=baseline.tickrate,
        mode=baseline.mode,
        director=baseline.director,
        director_wave_seconds=baseline.director_wave_seconds,
        director_cache_range=baseline.director_cache_range,
        director_cache_seconds=baseline.director_cache_seconds,
        director_security_bots=baseline.director_security_bots,
        puppets=baseline.puppets,
        puppets_insurgent=baseline.puppets_insurgent,
        puppet_fire=baseline.puppet_fire,
        puppet_hold=baseline.puppet_hold,
        puppet_rack=baseline.puppet_rack,
        puppet_charges=baseline.puppet_charges,
        puppet_intents=baseline.puppet_intents,
        puppet_strategy=baseline.puppet_strategy,
        puppet_model=baseline.puppet_model,
        puppet_model_aim_spread=baseline.puppet_model_aim_spread,
        puppet_model_exam_order=baseline.puppet_model_exam_order,
        puppet_loadout=pl.loadout_input(baseline.puppet_loadout),
    )
    return await _start(request, "Baseline", folder, build, kind="baseline")


def _damage_request(options: EngineCheckOptions) -> dict[str, Any]:
    """The damage lane's keys of the stored request: only the ones the upload set."""
    if not options.damage:
        return {}
    return {"damage": True} | {name: getattr(options, name) for name in DAMAGE_OPTIONS if getattr(options, name)}


async def _post_engine_check(request: web.Request) -> web.Response:
    try:
        data = await request.read()
    except web.HTTPRequestEntityTooLarge:
        return _error(413, f"upload is larger than {MAX_UPLOAD_BYTES} bytes")
    try:
        options, files, plugin = await asyncio.to_thread(read_engine_check_upload, data)
    except UploadError as exc:
        return _error(400, str(exc))
    build_id = new_build_id()
    folder = request.app[_ROOT] / build_id
    # Every check uploads the same large nav mesh of the fixture.
    nav = files.pop(f"{options.map_name}.nav", None)
    try:
        store_upload(folder, files)
        if nav is not None:
            store_shared(request.app[_ROOT], folder / f"{options.map_name}.nav", nav)
        if plugin:
            store_upload(folder / ps.PLUGIN_DIR, plugin)
    except UploadError as exc:
        shutil.rmtree(folder, ignore_errors=True)
        return _error(400, str(exc))
    stored: dict[str, object] = {"kind": "engine_check", "map_name": options.map_name, "weapons": options.weapons}
    if plugin:
        stored["plugin_sha256"] = ps.source_sha256(plugin)
    if options.theater is not None:
        stored["theater"] = options.theater
    stored |= _damage_request(options)
    if options.magazine_sequence is not None:
        stored["magazine_sequence"] = options.magazine_sequence.model_dump()
    if options.light_rounds is not None:
        stored["light_rounds"] = options.light_rounds
    # The options that a request holds only when they ask for something.
    held = ("cache", "burst", "ammo", "stock_fire", "movement", "bot_fire", "round_rules", "measure_steps")
    for name in (*held, "measure_grenades", "measure_weapons", "measure_armour"):
        if getattr(options, name):
            stored[name] = getattr(options, name)
    (folder / REQUEST_FILE).write_text(json.dumps(stored, indent=2, sort_keys=True) + "\n")
    check = EngineCheckInput(
        build_id=build_id,
        map_name=options.map_name,
        weapons=options.weapons,
        theater=options.theater,
        damage=options.damage,
        damage_armour=options.damage_armour,
        damage_weapons=options.damage_weapons,
        damage_distances=options.damage_distances,
        damage_shots=options.damage_shots,
        damage_walls=options.damage_walls,
        magazine_weapon=None if options.magazine_sequence is None else options.magazine_sequence.weapon,
        magazine_upgrades=[] if options.magazine_sequence is None else options.magazine_sequence.upgrades,
        magazine_pattern=[] if options.magazine_sequence is None else options.magazine_sequence.pattern,
        light_rounds=options.light_rounds,
        cache=options.cache,
        burst=options.burst,
        measure_steps=options.measure_steps,
        measure_grenades=options.measure_grenades,
        measure_weapons=options.measure_weapons,
        ammo=options.ammo,
        measure_armour=options.measure_armour,
        stock_fire=options.stock_fire,
        movement=options.movement,
        bot_fire=options.bot_fire,
        round_rules=options.round_rules,
        option_keys=sorted(options.model_fields_set),
        gateway_builder_tag=builder_tag(os.environ),
    )
    await request.app[_CLIENT].start_workflow(
        "EngineCheck", check, id=build_id, task_queue=task_queue_for("engine_check", os.environ)
    )
    return _json({"build_id": build_id, "state": "queued"}, 202)


def _puppet_record(build: BuildInput) -> dict[str, object]:
    """The puppet options of ``request.json``: each one only when it differs from its default."""
    stored: dict[str, object] = {}
    if build.puppets:
        stored["puppets"] = build.puppets
    if build.puppets_insurgent:
        stored["puppets_insurgent"] = build.puppets_insurgent
    if not build.puppet_fire:
        stored["puppet_fire"] = False
    if build.puppet_hold:
        stored["puppet_hold"] = True
    if not build.puppet_rack:
        stored["puppet_rack"] = False
    if not build.puppet_charges:
        stored["puppet_charges"] = False
    if build.puppet_intents:
        stored["puppet_intents"] = True
    if build.puppet_strategy is not None:
        stored["puppet_strategy"] = build.puppet_strategy
    if build.puppet_model is not None:
        stored["puppet_model"] = build.puppet_model
        stored["puppet_model_aim_spread"] = build.puppet_model_aim_spread
    if build.puppet_model_exam_order:
        stored["puppet_model_exam_order"] = True
    if build.puppet_loadout is not None:
        stored["puppet_loadout"] = {slot: asdict(items) for slot, items in build.puppet_loadout.items()}
    return stored


async def _start(
    request: web.Request, workflow: str, folder: Path, build: BuildInput, kind: BuildKind = "build"
) -> web.Response:
    """Record the request in the build folder, start the workflow and answer 202."""
    stored = {
        "map_name": build.map_name,
        "rounds": build.rounds,
        "round_minutes": build.round_minutes,
        "bots_per_team": build.bots_per_team,
        "timescale": build.timescale,
    }
    if build.insurgent_bots is not None:
        stored["insurgent_bots"] = build.insurgent_bots
    if build.spec_sha256 is not None:
        stored["spec_sha256"] = build.spec_sha256
    if build.from_build is not None:
        stored["from_build"] = build.from_build
    if build.tickrate is not None:
        stored["tickrate"] = build.tickrate
    if build.objective_check:
        stored["objective_check"] = True
    if build.director:
        stored["director"] = True
        stored["director_wave_seconds"] = build.director_wave_seconds
        stored["director_cache_range"] = build.director_cache_range
        stored["director_cache_seconds"] = build.director_cache_seconds
        stored["director_security_bots"] = build.director_security_bots
    stored.update(_puppet_record(build))
    if kind != "build":
        stored["kind"] = kind
    (folder / REQUEST_FILE).write_text(json.dumps(stored, indent=2, sort_keys=True) + "\n")
    await request.app[_CLIENT].start_workflow(
        workflow, build, id=build.build_id, task_queue=task_queue_for(kind, os.environ)
    )
    return _json({"build_id": build.build_id, "state": "queued"}, 202)


async def _workflow_state(client: Client, build_id: str) -> tuple[str, dict[str, Any] | None] | None:
    """The build's state and, once finished, its summary; ``None`` when Temporal doesn't know it."""
    handle = client.get_workflow_handle(build_id, result_type=BuildSummary)
    try:
        described = await handle.describe()
    except RPCError as exc:
        if exc.status == RPCStatusCode.NOT_FOUND:
            return None
        raise
    if described.status == WorkflowExecutionStatus.RUNNING:
        # An activity with a retry policy writes its started event only when it ends; while it runs it shows
        # up only as a pending activity.
        if any(a.state == _STARTED_PENDING for a in described.raw_description.pending_activities):
            return "running", None
        async for event in handle.fetch_history_events():
            if event.event_type == _STARTED_ACTIVITY:
                return "running", None
        return "queued", None
    if described.status == WorkflowExecutionStatus.COMPLETED:
        summary = await handle.result()
        return summary.state, json.loads(summary_json(summary))
    return "failed", None


async def _cancel_build(request: web.Request) -> web.Response:
    """Cancel a build that has not started running, so an abandoned wait does not hold a place in the queue.

    A build that is already running or finished is left alone (409): its work and files stay.
    """
    build_id, _folder = _build_folder(request)
    client = request.app[_CLIENT]
    known = await _workflow_state(client, build_id)
    if known is None:
        return _error(404, "no such build")
    if known[0] != "queued":
        return _error(409, f"the build is {known[0]}, not queued")
    await client.get_workflow_handle(build_id).terminate("cancelled while queued")
    return _json({"build_id": build_id, "state": "cancelled"})


async def _get_build(request: web.Request) -> web.Response:
    build_id, folder = _build_folder(request)
    known = await _workflow_state(request.app[_CLIENT], build_id)
    on_disk = _summary_on_disk(folder)
    summary: dict[str, Any] | None
    if known is None:
        if on_disk is None:
            return _error(404, "no such build")
        state, summary = str(on_disk.get("state", "failed")), on_disk
    else:
        state, summary = known
        if state == "failed" and summary is None:
            # The workflow itself ended badly; show what the build wrote, if anything.
            summary = on_disk
    stored = _stored_request(folder)
    files = _present_artifacts(folder, *stored) if stored else []
    failure = summary.get("failure") if summary else None
    if state == "failed" and failure is None:
        failure = "infrastructure"
    # The workflow result predates the worker's last step; the tag is in the summary the worker wrote.
    tag = (summary or {}).get("builder_tag") or (on_disk or {}).get("builder_tag")
    if summary is not None and isinstance(tag, str):
        summary["builder_tag"] = tag
    return _json(
        {
            "build_id": build_id,
            "builder_tag": tag if isinstance(tag, str) else None,
            "state": state,
            "failure": failure,
            "files": files,
            "summary": summary,
        }
    )


async def _post_gate_timeout(request: web.Request) -> web.Response:
    """Record that the gate of a pull request stopped waiting for this engine check, whatever its state is now."""
    build_id, folder = _build_folder(request)
    stored = _stored_request(folder)
    if stored is None or stored[1] != "engine_check":
        return _error(404, "no such engine check")
    try:
        record = GateTimeout.model_validate_json(await request.read())
    except pydantic.ValidationError as exc:
        return _error(400, f"gate timeout: {exc.errors()[0]['loc']}: {exc.errors()[0]['msg']}")
    (folder / GATE_TIMEOUT_FILE).write_text(json.dumps(record.model_dump(), indent=2, sort_keys=True) + "\n")
    return _json({"build_id": build_id, **record.model_dump()})


def gate_timeouts(root: Path) -> list[dict[str, Any]]:
    """The gate-timeout record of every build in ``root`` that has a readable one, by build id."""
    found: list[dict[str, Any]] = []
    for path in sorted(root.glob(f"build-*/{GATE_TIMEOUT_FILE}")):
        if not BUILD_ID.fullmatch(path.parent.name) or path.is_symlink():
            continue
        try:
            record = GateTimeout.model_validate_json(path.read_bytes())
        except (OSError, pydantic.ValidationError):
            continue
        found.append({"build_id": path.parent.name, **record.model_dump()})
    return found


async def _get_gate_timeouts(request: web.Request) -> web.Response:
    return _json({"builds": await asyncio.to_thread(gate_timeouts, request.app[_ROOT])})


async def _get_artifact(request: web.Request) -> web.StreamResponse:
    _, folder = _build_folder(request)
    name = request.match_info["name"]
    stored = _stored_request(folder)
    if stored is None or name not in artifact_names(*stored):
        return _error(404, "no such artifact")
    path = folder / name
    if path.is_symlink() or not path.is_file():
        return _error(404, "no such artifact")
    return web.FileResponse(path)


async def _prune_forever(app: web.Application) -> AsyncIterator[None]:
    async def loop() -> None:
        while True:
            await asyncio.to_thread(prune_builds, app[_ROOT], datetime.now(UTC))
            await asyncio.sleep(PRUNE_INTERVAL.total_seconds())

    task = asyncio.create_task(loop())
    yield
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


def create_app(
    client: Client,
    token: str | None,
    artifacts_root: Path = Path(ARTIFACTS_ROOT),
    meter: MetricMeter | None = None,
) -> web.Application:
    """The gateway app. ``token`` is the bearer token every call but ``/healthz`` needs.

    With ``token=None`` the token is not loaded yet: every call answers 503 and ``/healthz``
    reports not ready until ``set_token`` runs. A valid token is never answered with 401.
    """
    if token is not None and not token:
        raise ValueError("the gateway needs a non-empty token")
    # The metrics middleware is outermost, so it also counts the calls the token check refuses.
    middlewares = [request_metrics(meter), _require_token] if meter is not None else [_require_token]
    app = web.Application(middlewares=middlewares, client_max_size=MAX_UPLOAD_BYTES)
    app[_CLIENT] = client
    app[_TOKEN] = _TokenBox(token)
    app[_ROOT] = artifacts_root
    app.cleanup_ctx.append(_prune_forever)
    if meter is not None:
        app.cleanup_ctx.append(trace_metrics(client, meter))
    app.router.add_get("/healthz", _healthz)
    app.router.add_post("/builds", _post_build)
    app.router.add_post("/baselines", _post_baseline)
    app.router.add_post("/engine-checks", _post_engine_check)
    app.router.add_get("/builds/{build_id}", _get_build)
    app.router.add_post("/builds/{build_id}/cancel", _cancel_build)
    app.router.add_post("/builds/{build_id}/gate-timeout", _post_gate_timeout)
    app.router.add_get("/gate-timeouts", _get_gate_timeouts)
    app.router.add_get("/builds/{build_id}/{name}", _get_artifact)
    return app


def set_token(app: web.Application, token: str) -> None:
    """Load the bearer token into a running app; the app turns ready."""
    if not token:
        raise ValueError("the gateway needs a non-empty token")
    app[_TOKEN].value = token


def read_token(path: Path) -> str:
    """The bearer token from the file the chart mounts from its Secret."""
    return path.read_text(encoding="utf-8").strip()


async def serve(
    client: Client,
    token_file: Path,
    artifacts_root: Path = Path(ARTIFACTS_ROOT),
    port: int = PORT,
    meter: MetricMeter | None = None,
) -> None:
    """Serve on ``port`` until cancelled, on the event loop the Temporal client uses."""
    app = create_app(client, None, artifacts_root, meter)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, port=port).start()
        # Listen first and answer 503 until the token is read, so a client never meets a refused or 401 answer.
        while True:
            try:
                set_token(app, read_token(token_file))
                break
            except (OSError, ValueError):
                await asyncio.sleep(1.0)
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()
