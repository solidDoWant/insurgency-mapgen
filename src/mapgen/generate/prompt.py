"""The Director and Builder prompts, rendered from the templates in `prompts/`.

A prompt is built only from the brief, the layout plan, the previous spec, the
findings, the solvers' change log, the spec schema and the committed corpus ranges.
The schema and the ranges are inserted from code, never copied into a template by
hand. Each template's first line carries its version (`{#- version: N -#}`), which
the run records.
"""

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from mapgen.generate.corpus_ranges import committed
from mapgen.spec.model import Spec

PROMPTS_DIR = Path(__file__).with_name("prompts")
TEMPLATES = {"director": "director.md.j2", "builder": "builder.md.j2"}
# Every value a template may use: anything else reaching a prompt is a leak.
ALLOWED_INPUTS = frozenset({"brief", "plan", "spec", "findings", "change_log", "schema", "ranges"})
_VERSION = re.compile(r"\A\{#-? version: (\d+) -?#\}")

_ENVIRONMENT = Environment(
    loader=FileSystemLoader(PROMPTS_DIR),
    autoescape=False,
    undefined=StrictUndefined,
    keep_trailing_newline=True,
)


class PromptError(ValueError):
    """A prompt template is missing its version."""


def template_source(name: str) -> str:
    return (PROMPTS_DIR / TEMPLATES[name]).read_text(encoding="utf-8")


def prompt_version(name: str) -> int:
    """The version on the first line of prompt template `name`."""
    found = _VERSION.match(template_source(name))
    if found is None:
        raise PromptError(f"{TEMPLATES[name]}: the first line must be `{{#- version: N -#}}`")
    return int(found.group(1))


def prompt_versions() -> dict[str, int]:
    return {name: prompt_version(name) for name in sorted(TEMPLATES)}


def spec_schema() -> str:
    """The spec's JSON schema, from the pydantic model."""
    return json.dumps(Spec.model_json_schema(), sort_keys=True, indent=2)


def director_prompt(
    brief: str,
    ranges: Mapping[str, object] | None = None,
    findings: Sequence[Mapping[str, object]] = (),
    repair: str | None = None,
) -> str:
    """The Director's prompt for a brief (its YAML text).

    With `findings` (`{code, ids, message}`), the prompt asks for a new plan because the last one's
    spec kept failing on them. With `repair`, the prompt also shows the error that the Director's last answer
    got from the parser or the schema."""
    return _ENVIRONMENT.get_template(TEMPLATES["director"]).render(
        brief=brief, findings=findings, repair=repair, ranges=committed() if ranges is None else ranges
    )


def builder_prompt(  # noqa: PLR0917
    plan: str,
    brief: str = "",
    spec: str | None = None,
    findings: Sequence[Mapping[str, object]] = (),
    change_log: Sequence[Mapping[str, object]] = (),
    ranges: Mapping[str, object] | None = None,
    repair: str | None = None,
) -> str:
    """The Builder's prompt for a layout plan (its YAML text).

    With `spec` (the previous revision's YAML), the prompt asks for a revision and lists
    the findings (`{code, ids, message}`) and solver changes (`{solver, id, field, before,
    after}`) on it. With `repair`, the prompt also shows the error that the Builder's last answer got
    from the parser or the schema."""
    return _ENVIRONMENT.get_template(TEMPLATES["builder"]).render(
        brief=brief,
        plan=plan,
        spec=spec,
        findings=findings,
        change_log=change_log,
        repair=repair,
        schema=spec_schema(),
        ranges=committed() if ranges is None else ranges,
    )
