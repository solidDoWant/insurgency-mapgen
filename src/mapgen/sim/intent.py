"""The level-0 intent: the one data type that level 1 (skills) sends to level 0 (motor control).

The simulator's level 0 (`mapgen.sim.kinematics`) and the puppet plugin's level 0 both carry out
intents, so the type has a JSON form with a schema version. Every field is optional; an empty intent
stands still and looks nowhere.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple, Protocol, runtime_checkable

from mapgen.sim.explosive_use import FIRE_KINDS, KINDS
from mapgen.sim.policy import Observation, PolicyFormatError, Vec3, _int, _mapping, _number, _vec

INTENT_SCHEMA_VERSION = 1

PIE_CORNER = "pie_corner"
PEEK = "peek"
STRAFE_SHOOT = "strafe_shoot"
PRIMITIVES = (PIE_CORNER, PEEK, STRAFE_SHOOT)
# The fire modes in the order of `mapgen.sim.jaxmotor` (FIRE_AUTO, FIRE_SEMI, FIRE_BURST).
FIRE_MODES = ("auto", "semi", "burst")
# The order to go back to the mode that the gun starts in (`jaxmotor.FIRE_WEAPON`).
OWN_MODE = "own"
# The kinds of launcher round that an order along a view names (`Intent.throw_view`).
LAUNCHER_ROUNDS = ("rocket", "gl_40mm", "gl_40mm_smoke")
FLAGS = (
    "prone",
    "switch",
    "slide",
    "use",
    "bipod",
    "sights",
    "detonate",
    "plant",
    "take_back",
    "siderail",
    "night_vision",
    "fire_along_view",
    "knife",
)


@dataclass(frozen=True)
class Primitive:
    """A named level-0 move.

    `pie_corner`: slice around the corner at `point` on an arc, looking along the way.
    `peek`: step sideways out of cover to see `point`, hold, then step back.
    `strafe_shoot`: sidestep from side to side while firing at `point`.
    `side` is 1 for right and -1 for left.
    """

    kind: str
    point: Vec3
    side: int = 1

    def __post_init__(self) -> None:
        if self.kind not in PRIMITIVES:
            raise PolicyFormatError(f"primitive: {self.kind!r} is not one of {PRIMITIVES}")
        if self.side not in (-1, 1):
            raise PolicyFormatError("primitive.side: expected -1 or 1")


@dataclass(frozen=True)
class Intent:
    """What one bot means to do next.

    `move_to` is a nav area to walk to (None stops), `move_point` a world point to walk to; `speed`
    asks for a speed in units per second, which level 0 cuts to the game's speed. `aim_at` is an agent
    id and `aim_point` a world point. `primitive` replaces the movement while it runs.
    `reload` asks for a reload; level 0 starts one only when the gun allows it. `pickup` asks to pick up the
    dropped item that the game's use search finds from the agent's eye and view (`mapgen.sim.jaxdrops`);
    it does nothing when drops are off. `throw_kind` (one of
    `mapgen.sim.explosive_use.KINDS` or `FIRE_KINDS`) and `throw_area` (a nav area) ask for an explosive of that kind
    on that area; they come together, and level 0 refuses a throw the bot cannot make. `throw_view` stands in place
    of the area: the yaw and the pitch (up, the third number is 0) of the view along which it leaves the hand. Only a
    puppet's brain reads it, and the order counts for as long as it stands. With a view, `throw_kind` may also be one
    of `LAUNCHER_ROUNDS`: fire a launcher with that kind of round along it. `prone` overrides `crouch`.
    `lean` is -1 (left), 0 or 1 (right). `fire_mode` is one of `FIRE_MODES`, or
    `OWN_MODE` for the mode that the gun starts in; None orders none. `weapon_place` takes
    out the gun at that place of the gun list (0 the primary, 1 the secondary), `switch` takes the launcher out or puts
    it away.
    `slide` asks for a slide out of a sprint. `bipod` holds the bipod down. `view_change` is the yaw and the pitch (up)
    in degrees that the bot turns its own view by until the next decision, and 0. `aim_heights` are the heights above a
    target's feet to aim at when it stands, crouches and lies. `primitive_hold` is the seconds that a peek stays out,
    None for `PEEK_HOLD`.
    `sights` holds the aim button, which raises the sights of a gun.
    `use` presses the use key, which takes the item that the bot looks at. `jump` holds the jump key; one press is one
    jump, and the key has to be up before the next. None: a bot that never jumps by order.
    `detonate` asks to set off the bot's lying charge (`c4`); without one it does nothing. `plant` holds the plant
    button of a carried C4 down, and `take_back` presses use on the bot's own lying charge.
    `siderail` keeps the flashlight or laser of the gun in the hands on, and `night_vision` the goggles (`LightOrders`).
    `fire_along_view`: `fire` shoots along the bot's own view, whatever is there, and the bot has no aim target. Without
    it a puppet shoots only at `aim_at`.
    """

    move_to: int | None = None
    crouch: bool = False
    aim_at: int | None = None
    fire: bool = False
    move_point: Vec3 | None = None
    aim_point: Vec3 | None = None
    speed: float | None = None
    primitive: Primitive | None = None
    reload: bool = False
    pickup: bool = False
    throw_kind: str | None = None
    throw_area: int | None = None
    throw_view: Vec3 | None = None
    prone: bool = False
    lean: int = 0
    fire_mode: str | None = None
    weapon_place: int | None = None
    switch: bool = False
    slide: bool = False
    use: bool = False
    bipod: bool = False
    sights: bool = False
    jump: bool | None = None
    view_change: Vec3 | None = None
    aim_heights: Vec3 | None = None
    primitive_hold: float | None = None
    detonate: bool = False
    plant: bool = False
    take_back: bool = False
    siderail: bool = False
    night_vision: bool = False
    fire_along_view: bool = False
    knife: bool = False

    def __post_init__(self) -> None:
        if (self.throw_kind is not None) != ((self.throw_area is None) != (self.throw_view is None)):
            raise PolicyFormatError("intent: throw_kind comes with either throw_area or throw_view")
        if self.throw_kind is None and self.throw_area is not None:
            raise PolicyFormatError("intent: throw_area without throw_kind")
        kinds = (*KINDS, *FIRE_KINDS, *(() if self.throw_view is None else LAUNCHER_ROUNDS))
        if self.throw_kind is not None and self.throw_kind not in kinds:
            raise PolicyFormatError(f"intent.throw_kind: {self.throw_kind!r} is not one of {kinds}")
        if self.fire_mode is not None and self.fire_mode not in (*FIRE_MODES, OWN_MODE):
            raise PolicyFormatError(f"intent.fire_mode: {self.fire_mode!r} is not one of {(*FIRE_MODES, OWN_MODE)}")
        if self.weapon_place is not None and self.weapon_place < 0:
            raise PolicyFormatError("intent.weapon_place: expected 0 or more")
        if self.lean not in {-1, 0, 1}:
            raise PolicyFormatError("intent.lean: expected -1, 0 or 1")

    def to_dict(self) -> dict[str, object]:
        """The JSON form. The keys from `reload` on appear only when set, so an intent without them is the
        same bytes as before they existed."""
        p = self.primitive
        extra: dict[str, object] = {}
        if self.reload:
            extra["reload"] = True
        if self.pickup:
            extra["pickup"] = True
        if self.throw_kind is not None:
            extra["throw_kind"] = self.throw_kind
            at = self.throw_view
            extra |= {"throw_area": self.throw_area} if at is None else {"throw_view": list(at)}
        for key in FLAGS:
            if getattr(self, key):
                extra[key] = True
        if self.jump is not None:
            extra["jump"] = self.jump
        if self.lean:
            extra["lean"] = self.lean
        if self.fire_mode is not None:
            extra["fire_mode"] = self.fire_mode
        if self.weapon_place is not None:
            extra["weapon_place"] = self.weapon_place
        if self.view_change is not None:
            extra["view_change"] = list(self.view_change)
        if self.aim_heights is not None:
            extra["aim_heights"] = list(self.aim_heights)
        if self.primitive_hold is not None:
            extra["primitive_hold"] = self.primitive_hold
        return {
            **extra,
            "aim_at": self.aim_at,
            "aim_point": None if self.aim_point is None else list(self.aim_point),
            "crouch": self.crouch,
            "fire": self.fire,
            "move_point": None if self.move_point is None else list(self.move_point),
            "move_to": self.move_to,
            "primitive": None if p is None else {"kind": p.kind, "point": list(p.point), "side": p.side},
            "schema_version": INTENT_SCHEMA_VERSION,
            "speed": self.speed,
        }

    @classmethod
    def from_dict(cls, data: object, where: str = "intent") -> Intent:
        d: Mapping[str, object] = _mapping(data, where)
        if d.get("schema_version") != INTENT_SCHEMA_VERSION:
            raise PolicyFormatError(f"{where}: schema_version must be {INTENT_SCHEMA_VERSION}")
        for key in ("crouch", "fire"):
            if not isinstance(d.get(key), bool):
                raise PolicyFormatError(f"{where}.{key}: expected a boolean")

        def opt_int(key: str) -> int | None:
            return None if d.get(key) is None else _int(d[key], f"{where}.{key}")

        def opt_vec(key: str) -> Vec3 | None:
            return None if d.get(key) is None else _vec(d[key], f"{where}.{key}")

        if not isinstance(d.get("reload", False), bool):
            raise PolicyFormatError(f"{where}.reload: expected a boolean")
        if not isinstance(d.get("pickup", False), bool):
            raise PolicyFormatError(f"{where}.pickup: expected a boolean")
        throw_kind = d.get("throw_kind")
        if throw_kind is not None and not isinstance(throw_kind, str):
            raise PolicyFormatError(f"{where}.throw_kind: expected a string")
        for key in (*FLAGS, "jump"):
            if not isinstance(d.get(key, False), bool):
                raise PolicyFormatError(f"{where}.{key}: expected a boolean")
        fire_mode = d.get("fire_mode")
        if fire_mode is not None and not isinstance(fire_mode, str):
            raise PolicyFormatError(f"{where}.fire_mode: expected a string")
        raw = d.get("primitive")
        primitive = None
        if raw is not None:
            m = _mapping(raw, f"{where}.primitive")
            kind = m.get("kind")
            if not isinstance(kind, str):
                raise PolicyFormatError(f"{where}.primitive.kind: expected a string")
            primitive = Primitive(kind, _vec(m.get("point"), f"{where}.primitive.point"), _int(m.get("side"), "side"))
        return cls(
            move_to=opt_int("move_to"),
            crouch=bool(d["crouch"]),
            aim_at=opt_int("aim_at"),
            fire=bool(d["fire"]),
            move_point=opt_vec("move_point"),
            aim_point=opt_vec("aim_point"),
            speed=None if d.get("speed") is None else _number(d["speed"], f"{where}.speed"),
            primitive=primitive,
            reload=bool(d.get("reload", False)),
            pickup=bool(d.get("pickup", False)),
            throw_kind=throw_kind,
            throw_area=opt_int("throw_area"),
            throw_view=opt_vec("throw_view"),
            lean=opt_int("lean") or 0,
            fire_mode=fire_mode,
            weapon_place=opt_int("weapon_place"),
            view_change=opt_vec("view_change"),
            aim_heights=opt_vec("aim_heights"),
            primitive_hold=None
            if d.get("primitive_hold") is None
            else _number(d["primitive_hold"], f"{where}.primitive_hold"),
            jump=None if "jump" not in d else bool(d["jump"]),
            **{key: bool(d.get(key, False)) for key in FLAGS},
        )


class LightOrders(NamedTuple):
    """Who has the light or laser of its gun on, and who its goggles (bools, one for each player), as the policy chose.

    The simulator keeps these outside of its intent arrays (`siderail_order` and `night_vision_order` of a batch), so a
    policy for the game's puppets gives them beside its intents (`mapgen.sim.jaxscripted.JaxTeamPolicy`)."""

    siderail: Any
    night_vision: Any


@runtime_checkable
class IntentPolicy(Protocol):
    """A policy that can also give its level-0 intents, one per observation, in place of commands.

    The puppet brain sends these to the plugin, which runs level 0 in the engine.
    """

    def act_intents(self, observations: Sequence[Observation]) -> Sequence[Intent]: ...


__all__ = [
    "FIRE_MODES",
    "INTENT_SCHEMA_VERSION",
    "LAUNCHER_ROUNDS",
    "OWN_MODE",
    "PEEK",
    "PIE_CORNER",
    "PRIMITIVES",
    "STRAFE_SHOOT",
    "Intent",
    "IntentPolicy",
    "LightOrders",
    "Primitive",
]
