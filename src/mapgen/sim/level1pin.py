"""The level-0 checkpoint a level-1 run plays over: pinned by sha256, and checked against the current code first.

The `level0` key of the `level1:` config is `scripted`, or a mapping with `path` and `sha256`. `pin_level0` hashes
the file and refuses a different hash. It then compares the fingerprint beside the checkpoint with the fingerprint
of the current code (`mapgen.sim.fingerprint`):

- a layout field differs: refuse, naming the field (retrain level 0);
- the network has no order input (it was trained with `orders` off): refuse, because level 1 sends orders to level 0;
- the network was trained with a ray ring of another step or refresh or with the crouched hull: refuse, because
  level 1's live input does not match them;
- only model versions differ: run the level-0 exams on the checkpoint, and continue only when every stage still
  retains its result; otherwise stop with the failing rules and the suggested action (fine-tune from it, and retrain
  only if the fine-tune fails);
- nothing differs: continue.

The current fingerprint is that of a freshly built network of the checkpoint's own switches, so its input width is the
width the current code gives, not the width the checkpoint has. The checkpoint's switches (senses, rays and the rest)
are read back from its recorded layout: a change to the code shows, a choice of the run does not.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
from flax import serialization

from mapgen.analyze.output import dumps
from mapgen.sim import fingerprint, level0loadout, level0weapons
from mapgen.sim.level0env import DEFAULT_RAY_STEP
from mapgen.sim.level0hook import Level0Switches
from mapgen.sim.rays import REFRESH
from mapgen.sim.trainer import (
    RUN_INFO_NAME,
    TrainConfig,
    TrainerError,
    initial_params,
    level0_net,
    with_term_values,
)

if TYPE_CHECKING:
    from mapgen.sim.hullfield import HullField
    from mapgen.sim.level1env import Level1Config
    from mapgen.sim.level1exam import LiveLevel0
    from mapgen.sim.map import SimMap

SCRIPTED: Final = "scripted"
RETRAIN: Final = "retrain level 0"
# A row of the launcher table that stands for whatever rows a run mixed in: the network's shape is the same for all.
ANY_LAUNCHER: Final = ("weapon_rpg7",)


def fine_tune(level: str) -> str:
    """The suggested action after a failed exam on a changed model."""
    return (
        f"fine-tune {level} from this checkpoint on the new simulator, "
        "and retrain it from scratch only if the fine-tune fails"
    )


class Level0PinError(TrainerError):
    """The level-0 checkpoint cannot be used under this level-1 run; the run did not start. `record` is what is
    known of the refused checkpoint (`check` says why), for `run.json`."""

    def __init__(self, message: str, record: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.record = record


@dataclass(frozen=True)
class Level0Spec:
    """The `level0` key: no `path` means the scripted level 0."""

    path: Path | None = None
    sha256: str | None = None


@dataclass(frozen=True)
class PinnedLevel0:
    """What the run plays over. `record` is what `run.json` keeps; `params` are the network's parameters (None for the
    scripted level 0)."""

    record: dict[str, Any]
    params: Any = None

    @property
    def switches(self) -> Level0Switches:
        """The switches of level 0's environment the pinned network was trained with that its layout records
        (`weapon_lowering`, `ladders`, `launcher`, `own_armour`, `own_weight`, `gun_aim`; none for the scripted level
        0). Pass them as the `switches` of the `Level0Plug`. The layout holds the lean columns whatever the run's
        switches were, so `lean` stays off here and the caller sets it."""
        layout = self.record.get("fingerprint", {}).get("layout", {})
        observation = layout.get("observation", {})
        return Level0Switches(
            weapon_lowering=bool(observation.get("weapon_lowering", False)),
            ladders=bool(observation.get("ladder_training", False)),
            launcher=bool(observation.get("launcher", False)),
            own_armour=bool(observation.get("own_armour", False)),
            own_weight=bool(observation.get("own_weight", False)),
            gun_aim=bool(observation.get("gun_aim", False)),
        )


# The failing rules of the level-0 exams on a checkpoint: empty when every stage still retains its result.
Examiner = Callable[[Path], list[str]]


def parse_spec(value: Any, key: str, error: type[TrainerError] = TrainerError) -> Level0Spec:
    """The spec of a lower-level `key`; anything else than `scripted` or a mapping of `path` and `sha256` is an
    `error`."""
    if value is None or value == SCRIPTED:
        return Level0Spec()
    if not isinstance(value, Mapping) or set(value) != {"path", "sha256"}:
        raise error(f"{key} must be `scripted` or a mapping with `path` and `sha256`")
    path, digest = value["path"], value["sha256"]
    if not isinstance(path, str) or not isinstance(digest, str):
        raise error(f"{key} path and sha256 must be text")
    return Level0Spec(Path(path), digest.lower())


def parse_level0(value: Any) -> Level0Spec:
    """The spec of a `level0` value of the `level1:` mapping."""
    return parse_spec(value, "level1: level0", Level0PinError)


def current_fingerprint(stored: Mapping[str, Any], params: Any) -> fingerprint.Fingerprint:
    """The fingerprint of the current code for a network with the switches `stored` records."""
    layout = stored.get("layout", {})
    observation, ring = layout.get("observation", {}), layout.get("rays", {})
    played = observation.get("weapon_played_columns")
    # The mode whose played columns the checkpoint records; the default when none matches. A drawn-gun run records
    # the columns of every mode, which follow from `weapon_draw` alone.
    modes: tuple[Literal["off", "aim", "full"], ...] = ("off", "aim", "full")
    guns: Literal["off", "aim", "full"] = next(
        (m for m in modes if list(level0loadout.played_columns(m)) == played),
        "off",
    )
    config = TrainConfig(
        guns=guns,
        senses=observation.get("senses", False),
        weapon_lowering=observation.get("weapon_lowering", False),
        episode_loadout=observation.get("episode_loadout", False),
        armour_seen=observation.get("armour_seen", False),
        own_armour=observation.get("own_armour", False),
        # A run with its own armour has a target that shoots, which the layout does not record.
        target_fires=observation.get("own_armour", False),
        own_weight=observation.get("own_weight", False),
        gun_aim=observation.get("gun_aim", False),
        weapon_draw=observation.get("weapon_draw") == level0weapons.WEAPON_DRAW,
        urgency=observation.get("urgency", False),
        ladder_training=observation.get("ladder_training", False),
        orders=observation.get("orders", False),
        # The layout says only that the launcher inputs are there, not which rows the run drew.
        launcher_mix=ANY_LAUNCHER if observation.get("launcher", False) else (),
        rays=ring.get("rays", 0),
        ray_step=ring.get("step", TrainConfig().ray_step),
        ray_refresh=ring.get("refresh", TrainConfig().ray_refresh),
        ray_crouch=ring.get("crouch", False),
        ring_encoder=ring.get("ring_encoder", "concat"),
    )
    throw_head = "throw" in layout.get("action_heads", {})
    fresh = initial_params(level0_net(config), config)
    if throw_head:
        # The throw head's feature count is in the action heads; its input width is the checkpoint's own.
        throw = (
            params["throw"]
            if params is not None
            else {"params": {"Dense_0": {"kernel": np.zeros((layout.get("throw_input_width", 0), 1))}}}
        )
        fresh = {"level0": fresh, "throw": throw}
    return fingerprint.level0_fingerprint(config, fresh, throw_head=throw_head)


def examine_checkpoint(checkpoint: Path) -> list[str]:
    """The level-0 exams of the run folder that holds `checkpoint` (`RUN/checkpoints/step-N.msgpack`), run on it. Each
    stage's own exams and rules come from the run's `exams.json`. Returns the rules that no longer hold, as text."""
    from mapgen.sim.curriculum_run import environments, stages_for  # noqa: PLC0415 - imports the stage environments
    from mapgen.sim.curriculum_trainer import EXAMS_NAME, read_exams_file, retention_entry  # noqa: PLC0415
    from mapgen.sim.trainer import level0_checkpoint, read_config  # noqa: PLC0415

    run_dir = checkpoint.parent.parent
    try:
        step = int(checkpoint.stem.removeprefix("step-"))
        config = read_config(run_dir / "config.yaml")
        exams = read_exams_file(run_dir / EXAMS_NAME)["exams"]
    except (OSError, ValueError, TrainerError) as error:
        raise Level0PinError(
            f"the level-0 exams cannot run on {checkpoint}: its run folder needs config.yaml and exams.json ({error})"
        ) from error
    data = level0_checkpoint(checkpoint.read_bytes())
    envs = environments(config, run_dir)
    failing: list[str] = []
    skipped: list[str] = []
    examined = 0
    for stage in stages_for(config):
        # A stage that had no exam by this checkpoint's step has nothing to compare with.
        own = [e for e in exams if e["stage"] == stage.name and int(e["step"]) <= step]
        examine = getattr(envs.get(stage.name), "examine", None)
        if examine is None or not own:
            skipped.append(stage.name)
            continue
        examined += 1
        entry = retention_entry(stage, {**examine(data), "stage": stage.name, "step": step}, own)
        if not entry["retained"]:
            rules = [f"{r['metric']} on {r['split']}" for r in entry["rules"] if not r["retained"]]
            failing.append(f"{stage.name}: {', '.join(rules) or 'the stage no longer passes'}")
    if not examined:
        raise Level0PinError(
            f"no level-0 stage could be examined on {checkpoint}: none has an exam at or before step {step} and an "
            f"`examine` ({', '.join(skipped) or 'the run has no stages'} skipped)"
        )
    return failing


def _unsupported_inputs(stored: Mapping[str, Any]) -> str | None:
    """Why level 1 cannot fill the input of the network `stored` describes, or None. Its ray ring uses level 0's default
    settings, so a ring of other settings would read other values."""
    ring = stored.get("layout", {}).get("rays", {})
    # The hook casts the ring with level 0's default step and refresh and the standing hull only.
    if ring.get("rays", 0) > 0 and (
        ring.get("step", DEFAULT_RAY_STEP) != DEFAULT_RAY_STEP
        or ring.get("refresh", REFRESH) != REFRESH
        or ring.get("crouch", False)
    ):
        return (
            f"its ray ring takes {ring.get('refresh')} decisions a sweep and samples every {ring.get('step')} units "
            f"with the crouched hull {'on' if ring.get('crouch') else 'off'}, but level 1 casts the "
            f"ring in {REFRESH} decisions, every {DEFAULT_RAY_STEP:g} units with the standing hull only"
        )
    return None


def pin_checkpoint(
    spec: Level0Spec,
    *,
    level: str,
    error: type[Level0PinError],
    examiner: Callable[[Path], list[str]],
    current: Callable[[Mapping[str, Any], Any], fingerprint.Fingerprint],
    read_params: Callable[[bytes], Any] = lambda data: None,
    order_input: bool = False,
) -> PinnedLevel0:
    """Check the checkpoint of `spec` for lower level `level` (`level 0`, `level 1`) and return what the run needs.
    `current` gives the fingerprint of the current code from the stored one and the checkpoint's parameters. Raises
    `error` before anything plays when the hash differs, the layout differs, or the exams on a model change fail;
    the error carries the record of the refused checkpoint (`check`, and the field, reason or failing rules)."""
    if spec.path is None:
        return PinnedLevel0({"source": SCRIPTED})
    path = spec.path
    name = level.replace(" ", "")
    retrain = f"retrain {level}"
    record: dict[str, Any] = {"source": "checkpoint", "path": str(path)}

    def refuse(message: str, **why: Any) -> Level0PinError:
        record.update({"check": "retrain", **why})
        return error(message, record)

    try:
        data = path.read_bytes()
    except OSError as problem:
        raise refuse(
            f"{name} checkpoint {path} cannot be read: {problem}", reason="the file cannot be read"
        ) from problem
    digest = hashlib.sha256(data).hexdigest()
    record["sha256"] = digest
    if digest != spec.sha256:
        raise refuse(
            f"{name} checkpoint {path} has sha256 {digest}, but the config pins {spec.sha256}",
            reason="the file differs from the pinned sha256",
        )
    try:
        stored = fingerprint.read_sidecar(path)
        if stored is None:
            raise refuse(
                f"{name} checkpoint {path} has no {fingerprint.sidecar_path(path).name}, so its layout cannot be "
                f"confirmed; {retrain}",
                reason="no fingerprint file",
            )
        record["fingerprint"] = stored
        # Level 1 sends orders to level 0, so a network without the order input cannot run under it.
        refusal = fingerprint.order_interface_refusal(path, TrainConfig(orders=True)) if order_input else None
        if refusal is not None:
            raise refuse(f"{name} checkpoint {path} cannot be used: {refusal}; {retrain}", reason=refusal)
        unsupported = _unsupported_inputs(stored) if order_input else None
        if unsupported is not None:
            raise refuse(f"{name} checkpoint {path} cannot be used: {unsupported}; {retrain}", reason=unsupported)
        params = read_params(data)
        verdict = fingerprint.compare(stored, current(stored, params))
    except Level0PinError:
        raise
    except (ValueError, KeyError, TypeError) as problem:
        raise refuse(
            f"{name} checkpoint {path} is not a usable {level} checkpoint: {problem}", reason=str(problem)
        ) from problem
    record["check"] = verdict.action
    if verdict.action == "retrain":
        raise refuse(
            f"{name} checkpoint {path} cannot be used: its layout field `{verdict.fields[0]}` differs from the "
            f"current code; {retrain}",
            fields=list(verdict.fields),
        )
    if verdict.action == "reexamine":
        failing = examiner(path)
        record["models_changed"] = list(verdict.fields)
        if failing:
            record.update({"check": "reexamine-failed", "failing": failing})
            raise error(
                f"{name} checkpoint {path} fails the {level} exams after a change of {', '.join(verdict.fields)}: "
                f"{'; '.join(failing)}; suggested action: {fine_tune(level)}",
                record,
            )
        record["check"] = "reexamined"
    return PinnedLevel0(record, params)


def pin_level0(spec: Level0Spec, *, examiner: Examiner = examine_checkpoint) -> PinnedLevel0:
    """Check the level-0 checkpoint of `spec` and return what the run needs (`pin_checkpoint`)."""
    return pin_checkpoint(
        spec,
        level="level 0",
        error=Level0PinError,
        examiner=examiner,
        current=current_fingerprint,
        read_params=lambda data: serialization.msgpack_restore(data)["params"],
        order_input=True,
    )


def refuse_untrained_launcher(pinned: PinnedLevel0, config: Level1Config, cache_share: float) -> None:
    """Raise `Level0PinError` when level 1 may order a launcher shot and the run of the pinned network had no launcher
    episodes. It may in a stage with launchers on, and in the rounds with a weapon cache (`cache_share` of the setups),
    whose attackers each hold one. The scripted level 0 carries out every order."""
    from mapgen.sim.trainer import read_config  # noqa: PLC0415

    explosives = config.stage.features.explosives
    orders = config.heads and (explosives.launcher or (explosives.frag and cache_share > 0.0))
    if pinned.params is None or not orders:
        return
    path = Path(pinned.record["path"])
    try:
        run = read_config(path.parent.parent / "config.yaml")
    except TrainerError as error:
        raise Level0PinError(f"level0 checkpoint {path} cannot be judged: {error}", pinned.record) from error
    if not (run.launcher_mix and run.launcher_share > 0.0):
        raise Level0PinError(
            f"level0 checkpoint {path} was not trained with launchers (`launcher_mix`), but this run's level 1 may "
            f"order a launcher shot; {RETRAIN} with them, or turn off the stage's launcher and `cache_share`",
            pinned.record,
        )


def pinned_plug(pinned: PinnedLevel0) -> LiveLevel0 | None:
    """The level 0 that plays a pinned level-0 checkpoint under level 1 (with the checkpoint's ray ring and no hull
    field yet: the caller gives each region's), or None for the scripted level 0. The network is the one of
    the checkpoint's run (`RUN/config.yaml` beside `RUN/checkpoints/`): its greedy action from the bot's own input
    and the order (`trainer.greedy_order_policy`), decoded by `level0hook.learned_level0`, with the motor switches
    it was trained with. A grenade-stage checkpoint plays its level-0 network; the throw head is not read. Raises
    `Level0PinError` when the run's config is missing or gives a network of other shapes than the checkpoint's."""
    from mapgen.sim.level0env import Level0Config  # noqa: PLC0415 - the environment is heavy to import
    from mapgen.sim.level0hook import Level0Switches, learned_carry, learned_level0  # noqa: PLC0415
    from mapgen.sim.level1env import Level0Plug  # noqa: PLC0415
    from mapgen.sim.level1exam import LiveLevel0  # noqa: PLC0415
    from mapgen.sim.trainer import ACTION, extra_choices, greedy_order_policy, read_config  # noqa: PLC0415

    if pinned.params is None:
        return None
    path = Path(pinned.record["path"])
    try:
        config = read_config(path.parent.parent / "config.yaml")
    except TrainerError as error:
        raise Level0PinError(
            f"level0 checkpoint {path} cannot be played: its run folder needs the config.yaml it was trained with "
            f"({error})",
            pinned.record,
        ) from error
    if config.launcher is not None:
        raise Level0PinError(
            f"level0 checkpoint {path} cannot be played: its run played only the launcher {config.launcher!r}, so it "
            f"never held the gun it has under level 1; {RETRAIN} with `launcher_mix`",
            pinned.record,
        )
    stored = pinned.params
    params = stored["level0"] if isinstance(stored, Mapping) and "level0" in stored else stored
    # Level 1 reads only the actor; a network with one value output still plays.
    params = with_term_values(params, config.reward_goal)
    expected = initial_params(level0_net(config), config) if config.orders else None
    if expected is None or _shapes(expected) != _shapes(params):
        raise Level0PinError(
            f"level0 checkpoint {path} cannot be played: the network its run's config.yaml builds has other "
            "shapes than the checkpoint's",
            pinned.record,
        )
    # A curriculum run's stages play the drawn gun in each gun mode, and level 1 plays the whole gun.
    drawn = config.weapon_draw or config.curriculum == "level0"
    loadout_guns = ("full" if drawn else config.guns) if config.episode_loadout else None
    switches = Level0Switches(
        lean=config.lean,
        crouch=True,
        weapon_lowering=config.weapon_lowering,
        weapon_reach=Level0Config().weapon_reach,
        ladders=config.ladder_training,
        loadout_guns=loadout_guns,
        loadout_bursts=loadout_guns is not None
        and level0loadout.plays_bursts(loadout_guns, weapon_draw=config.weapon_draw, launcher=False),
        launcher=bool(config.launcher_mix),
        own_armour=config.own_armour,
        own_weight=config.own_weight,
        gun_aim=config.gun_aim,
        loadout_drawn=loadout_guns is not None and drawn,
    )
    # The run's config.yaml gives the lean switch (a different choice builds a network of other shapes, refused
    # above). Crouch is an order field, always on here, so the config's `crouch` switch has no say. The checkpoint's
    # own layout records the other switches, and the config must agree with it.
    recorded = pinned.switches
    named = ("weapon_lowering", "ladders", "launcher", "own_armour", "own_weight", "gun_aim")
    ours, theirs = ([getattr(s, n) for n in named] for s in (switches, recorded))
    if ours != theirs:
        raise Level0PinError(
            f"level0 checkpoint {path} cannot be played: its run's config.yaml sets "
            f"{dict(zip(named, ours, strict=True))}, but the checkpoint was trained with "
            f"{dict(zip(named, theirs, strict=True))}",
            pinned.record,
        )
    width = ACTION + extra_choices(config)
    plug = Level0Plug(learned_level0(greedy_order_policy(config)), params, learned_carry(width), switches)
    checkpoint = {"path": str(path), "sha256": str(pinned.record["sha256"])}
    return LiveLevel0(plug, _no_hull_field, rays=config.rays, checkpoint=checkpoint)


def played_level0(record: Mapping[str, Any]) -> LiveLevel0:
    """The level 0 of a level-1 run's `run.json` record of a pinned checkpoint (`path` and `sha256`), as
    `pinned_plug` builds it. The file must still have the recorded sha256; otherwise `Level0PinError`."""
    path = Path(str(record.get("path")))
    try:
        data = path.read_bytes()
    except OSError as problem:
        raise Level0PinError(f"level0 checkpoint {path} cannot be read: {problem}", dict(record)) from problem
    if hashlib.sha256(data).hexdigest() != record.get("sha256"):
        raise Level0PinError(
            f"level0 checkpoint {path} differs from the sha256 the run recorded; the run played another level 0",
            dict(record),
        )
    played = pinned_plug(PinnedLevel0(dict(record), serialization.msgpack_restore(data)["params"]))
    assert played is not None
    return played


def _no_hull_field(_map: SimMap) -> HullField | None:
    return None


def _shapes(params: Any) -> Any:
    """The tree of parameter names and array shapes."""
    if isinstance(params, Mapping):
        return {str(k): _shapes(v) for k, v in params.items()}
    return tuple(np.shape(params))


def record_level0(run_dir: Path, pinned: PinnedLevel0) -> None:
    """Merge the level-0 record into the run's `run.json`."""
    path = run_dir / RUN_INFO_NAME
    info: dict[str, Any] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    info["level0"] = pinned.record
    path.write_bytes(dumps(info))


__all__ = [
    "Level0PinError",
    "Level0Spec",
    "PinnedLevel0",
    "current_fingerprint",
    "examine_checkpoint",
    "fine_tune",
    "parse_level0",
    "parse_spec",
    "pin_checkpoint",
    "pin_level0",
    "pinned_plug",
    "played_level0",
    "record_level0",
    "refuse_untrained_launcher",
]
