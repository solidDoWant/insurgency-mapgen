"""The prompt builders take only the listed inputs.

The committed corpus ranges hold only numbers, metric keys and map names.
"""

import inspect
import json
import re

import pytest
from jinja2 import meta

from mapgen.analyze import registered
from mapgen.generate.brief import SIZE_LIMITS
from mapgen.generate.corpus_ranges import committed
from mapgen.generate.prompt import (
    _ENVIRONMENT,
    TEMPLATES,
    builder_prompt,
    director_prompt,
    prompt_version,
    prompt_versions,
    spec_schema,
    template_source,
)
from mapgen.spec.lint import WALL
from mapgen.spec.model import Spec

# The only inputs a prompt may be built from.
LISTED_INPUTS = {"brief", "plan", "spec", "findings", "change_log", "schema", "ranges", "repair"}
SHA256 = re.compile(r"^[0-9a-f]{64}$")
MAP_NAME = re.compile(r"^[a-z0-9_]+_coop$")


@pytest.mark.parametrize("builder", [director_prompt, builder_prompt])
def test_prompt_builders_take_only_the_listed_inputs(builder: object) -> None:
    assert callable(builder)
    parameters = inspect.signature(builder).parameters
    assert set(parameters) <= LISTED_INPUTS
    assert all(p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD for p in parameters.values())


@pytest.mark.parametrize("name", sorted(TEMPLATES))
def test_prompt_templates_use_only_the_listed_inputs(name: str) -> None:
    used = meta.find_undeclared_variables(_ENVIRONMENT.parse(template_source(name)))
    assert used <= LISTED_INPUTS
    assert not list(meta.find_referenced_templates(_ENVIRONMENT.parse(template_source(name))))


def test_every_prompt_template_has_a_version() -> None:
    versions = prompt_versions()
    assert sorted(versions) == ["builder", "director"]
    assert all(isinstance(v, int) and v >= 1 for v in versions.values())
    assert prompt_version("director") == versions["director"]


def _metric_keys() -> set[str]:
    ranges = committed()
    metrics = ranges["metrics"]
    assert isinstance(metrics, dict)
    return {key for scoped in metrics.values() for key in scoped}


def _leaves(node: object, path: str = "$") -> list[tuple[str, object]]:
    if isinstance(node, dict):
        return [leaf for key in sorted(node) for leaf in _leaves(node[key], f"{path}.{key}")]
    if isinstance(node, list):
        return [leaf for index, item in enumerate(node) for leaf in _leaves(item, f"{path}[{index}]")]
    return [(path, node)]


def test_corpus_ranges_hold_only_numbers_metric_keys_and_map_names() -> None:
    ranges = committed()
    maps = ranges["maps"]
    assert isinstance(maps, list)
    assert maps
    assert all(isinstance(name, str) and MAP_NAME.match(name) for name in maps)
    analyzers = {item.name for item in registered()}
    keys = _metric_keys()
    assert keys
    assert all(key.split(".", 1)[0] in analyzers for key in keys)
    for path, value in _leaves(ranges):
        if path == "$.schema.name":
            assert value == "corpus-ranges"
        elif path == "$.manifest_sha256":
            assert isinstance(value, str)
            assert SHA256.match(value)
        elif isinstance(value, str):
            assert value in maps or value in keys, f"{path}: {value!r} is not a map name or metric key"
        else:
            assert isinstance(value, int | float), f"{path}: {value!r}"
            assert not isinstance(value, bool), f"{path}: {value!r}"
    # Object keys below the scopes are metric keys or statistic names, never free text.
    for scope, scoped in ranges["metrics"].items():  # ty: ignore[missing-attribute]
        assert scope in ("map", "stage")
        for key, stats in scoped.items():
            assert key in keys
            assert set(stats) == {"count", "min", "q1", "median", "q3", "max"}


def test_prompts_include_the_spec_schema_and_corpus_ranges_from_code() -> None:
    ranges = committed()
    director = director_prompt("brief:\n  version: 1\n")
    builder = builder_prompt("stages: []\n")
    assert json.loads(spec_schema()) == Spec.model_json_schema()
    assert spec_schema() in builder
    for key in _metric_keys():
        assert f"`{key}`" in director
        assert f"`{key}`" in builder
    for name in ranges["maps"]:  # ty: ignore[not-iterable]
        assert name in director


def test_builder_prompt_lists_findings_and_solver_changes_on_a_revision() -> None:
    prompt = builder_prompt(
        "stages: []\n",
        spec="mapspec: 1\n",
        findings=[{"code": "ramp-too-steep", "ids": ["r1", "a2"], "message": "run below height"}],
        change_log=[{"solver": "grid", "id": "a1", "field": "min", "before": [1, 0, 0], "after": [0, 0, 0]}],
    )
    assert "`ramp-too-steep` [r1, a2]: run below height" in prompt
    assert "grid: `a1`.min [1, 0, 0] -> [0, 0, 0]" in prompt
    assert "mapspec: 1" in prompt


def test_prompts_are_deterministic() -> None:
    assert director_prompt("brief: {}\n") == director_prompt("brief: {}\n")
    assert builder_prompt("plan: {}\n", "mapspec: 1\n") == builder_prompt("plan: {}\n", "mapspec: 1\n")


def test_builder_prompt_states_the_wall_gap_and_the_size_limits_from_code() -> None:
    prompt = builder_prompt("stages: []\n", "size: small\n")
    assert "size: small" in prompt
    assert f"exactly {WALL} units apart" in prompt
    for limit in SIZE_LIMITS.values():
        assert str(limit) in prompt
