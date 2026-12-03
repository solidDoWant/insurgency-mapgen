"""The Director's layout plan (`layout-plan` v1) and reading the fenced YAML block of an LLM answer.

The plan works at the level of areas and stages, never coordinates. Its ids match `[a-z0-9_]+`, so the
Builder can reuse them as area and stage ids.
"""

import io
import re
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

PLAN_VERSION = 1
_ID = r"^[a-z0-9_]+$"
PlanId = Annotated[str, Field(pattern=_ID)]
# A fenced block opens with ```yaml on its own line and closes with ``` on its own line.
_FENCE = re.compile(r"^```[ \t]*yaml[ \t]*\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)


class AnswerError(ValueError):
    """An LLM answer does not hold exactly one valid fenced `yaml` block; the message says why."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _Header(_Model):
    version: Literal[1]


class PlanStage(_Model):
    id: PlanId
    objective: Literal["capture", "cache"]
    area: PlanId


class PlanArea(_Model):
    id: PlanId
    kind: Literal["room", "yard"]
    role: str


class PlanRoute(_Model):
    stage: PlanId
    areas: Annotated[list[PlanId], Field(min_length=1)]


class PlanPace(_Model):
    stage: PlanId
    fight: Literal["open", "tight"]
    distance: Literal["short", "medium", "long"]


class PlanLink(_Model):
    """A door or opening between two areas. `turn` says how the two areas meet: `straight` puts the door in line
    with the room behind it, so a sight line runs through; `l-turn` offsets the door or adds a corner, so none does."""

    a: PlanId
    b: PlanId
    turn: Literal["straight", "l-turn"] = "straight"


class LayoutPlan(_Model):
    layout_plan: Annotated[_Header, Field(alias="layout-plan")]
    stages: Annotated[list[PlanStage], Field(min_length=1)]
    areas: Annotated[list[PlanArea], Field(min_length=1)]
    routes: list[PlanRoute]
    pace: list[PlanPace]
    links: list[PlanLink] = []


def fenced_yaml(text: str) -> str:
    """The body of the one fenced `yaml` block in `text`."""
    blocks = _FENCE.findall(text)
    if len(blocks) != 1:
        raise AnswerError(f"the answer must hold exactly one fenced yaml block, it holds {len(blocks)}")
    return str(blocks[0])


def load_yaml(text: str) -> Any:
    """Parse YAML in safe mode; raise `AnswerError` when it is not YAML."""
    try:
        return YAML(typ="safe", pure=True).load(text)
    except (YAMLError, RecursionError) as error:
        raise AnswerError(f"not valid YAML: {' '.join(str(error).split())}") from error


def parse_plan(text: str) -> LayoutPlan:
    """The layout plan in YAML text; raise `AnswerError` when it does not fit the schema."""
    data = load_yaml(text)
    try:
        return LayoutPlan.model_validate(data)
    except ValidationError as error:
        problems = [f"{'.'.join(str(p) for p in item['loc']) or 'plan'}: {item['msg']}" for item in error.errors()]
        raise AnswerError("; ".join(problems)) from error


def rooms_beyond_objectives(plan: LayoutPlan) -> list[str]:
    """The ids of the stages whose objective has no room beyond it.

    A room is beyond stage N's objective when it is no stage's objective area and no route up to stage N uses it:
    the attackers have not crossed it yet, so the defenders' spawn and ring points can sit there."""
    objective_areas = {stage.area for stage in plan.stages}
    rooms = [area.id for area in plan.areas if area.kind == "room" and area.id not in objective_areas]
    used: set[str] = set()
    missing: list[str] = []
    for stage in plan.stages:
        for route in plan.routes:
            if route.stage == stage.id:
                used.update(route.areas)
        if not any(room not in used for room in rooms):
            missing.append(stage.id)
    return missing


def add_rooms_beyond_objectives(text: str) -> tuple[str, list[str]]:
    """The plan YAML `text` with a room added when some objective has none beyond it, and the ids of added rooms.

    A plan that needs nothing comes back as the same text. The added room is on no route, so it lies beyond the
    objective of every stage. It is not a dead end behind one door in line with the objective: two halls, each
    joined through an L-turn, make a loop from the last objective through the room and back, so the room has two
    exits and no straight sight line into the objective."""
    plan = parse_plan(text)
    if not rooms_beyond_objectives(plan):
        return text, []
    data = load_yaml(text)
    room = "beyond_room"
    taken = {area.id for area in plan.areas}
    while room in taken or f"{room}_hall_a" in taken or f"{room}_hall_b" in taken:
        room += "_x"
    halls = (f"{room}_hall_a", f"{room}_hall_b")
    objective = plan.stages[-1].area
    data["areas"].append({"id": room, "kind": "room", "role": "the defenders' spawn room, beyond every objective"})
    for hall in halls:
        data["areas"].append({"id": hall, "kind": "room", "role": f"a hall with a corner from {objective} to {room}"})
    links = data.get("links") or []
    for hall in halls:
        links.append({"a": objective, "b": hall, "turn": "l-turn"})
        links.append({"a": hall, "b": room, "turn": "l-turn"})
    data["links"] = links
    out = io.StringIO()
    YAML(typ="safe", pure=True).dump(data, out)
    return out.getvalue(), [room]
