"""The Director's layout plan (`layout-plan` v1) and reading the fenced YAML block of an LLM answer.

The plan works at the level of areas and stages, never coordinates. Its ids match `[a-z0-9_]+`, so the
Builder can reuse them as area and stage ids.
"""

import io
import re
from typing import Annotated, Any, Literal

import networkx as nx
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


def _walk_graph(plan: LayoutPlan) -> "nx.Graph[str]":
    """The areas joined by the plan's links and by each step of a route."""
    graph: nx.Graph[str] = nx.Graph()
    graph.add_nodes_from(area.id for area in plan.areas)
    graph.add_edges_from((link.a, link.b) for link in plan.links)
    for route in plan.routes:
        graph.add_edges_from(zip(route.areas, route.areas[1:], strict=False))
    return graph


def rooms_beyond_objectives(plan: LayoutPlan) -> list[str]:
    """The ids of the stages whose objective area has no area beyond it.

    An area is beyond a stage's objective when it joins the objective's area, is no stage's objective area, is
    off the stage's own route and lies further (by walking) from the route's first area than the objective's
    area does. The defenders' spawn and the ring points of the stage can then stand there. The plan holds no
    coordinates, so a joined area stands for one within the ring's reach."""
    graph = _walk_graph(plan)
    objective_areas = {stage.area for stage in plan.stages}
    missing: list[str] = []
    for stage in plan.stages:
        route = next((r.areas for r in plan.routes if r.stage == stage.id), None)
        if route is None or route[0] not in graph or stage.area not in graph:
            continue
        distance = nx.single_source_shortest_path_length(graph, route[0])
        if stage.area not in distance:
            continue
        beyond = [
            n
            for n in graph.neighbors(stage.area)
            if n not in objective_areas and n not in route and distance.get(n, 0) > distance[stage.area]
        ]
        if not beyond:
            missing.append(stage.id)
    return missing


def add_rooms_beyond_objectives(text: str) -> tuple[str, list[str]]:
    """The plan YAML `text` with a room added behind each objective that has none beyond it, and the added ids.

    A plan that needs nothing comes back as the same text. Each added room joins only its own objective's area,
    so it is on no route and shortens none. It is not a dead end behind one door in line with the objective: two
    halls, each joined through an L-turn, make a loop from the objective through the room and back, so the room
    has two exits and no straight sight line into the objective."""
    plan = parse_plan(text)
    missing = rooms_beyond_objectives(plan)
    if not missing:
        return text, []
    data = load_yaml(text)
    taken = {area.id for area in plan.areas}
    links = data.get("links") or []
    added: list[str] = []
    for stage in plan.stages:
        if stage.id not in missing:
            continue
        room = f"beyond_{stage.area}"
        while room in taken or f"{room}_hall_a" in taken or f"{room}_hall_b" in taken:
            room += "_x"
        halls = (f"{room}_hall_a", f"{room}_hall_b")
        taken.update((room, *halls))
        data["areas"].append({"id": room, "kind": "room", "role": f"the defenders' room, beyond {stage.area}"})
        for hall in halls:
            data["areas"].append(
                {"id": hall, "kind": "room", "role": f"a hall with a corner from {stage.area} to {room}"}
            )
            links.append({"a": stage.area, "b": hall, "turn": "l-turn"})
            links.append({"a": hall, "b": room, "turn": "l-turn"})
        added.append(room)
    data["links"] = links
    out = io.StringIO()
    YAML(typ="safe", pure=True).dump(data, out)
    return out.getvalue(), added
