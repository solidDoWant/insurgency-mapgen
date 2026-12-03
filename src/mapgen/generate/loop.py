"""The generate loop: brief, Director, Builder, solvers, lint, build, critics, up to `max_revisions` times.

The loop talks to the model only through `LLM` and to the build service only through `BuildRunner`, so it
runs the same with `claude -p` and the gateway as with a recorded transcript in tests. Every run writes its
records to `<out>/<map>/`; with `transcript.json` among them, a run can be replayed exactly.

Outcomes: `passed` when a revision has no blocking finding, `failed` after `max_revisions` Builder outputs,
and `error` when the LLM, the build service or the gate itself failed; an error uses no revision.
"""

import hashlib
import json
import re
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import TypeAdapter, ValidationError
from ruamel.yaml import YAML

from mapgen.analyze.output import dumps
from mapgen.build import validate as validation
from mapgen.build.compile_log import spec_ids_of_faults
from mapgen.build.gate import GateError
from mapgen.build.models import BuildSummary
from mapgen.build.remote import Gateway, RemoteBuildError, remote_build
from mapgen.build.speccheck import MISMATCH_KIND, SpecMismatch
from mapgen.build.submit import prepare_build, spec_sha256
from mapgen.build.vmf import BuiltMap, build_map
from mapgen.critics.blocking import BuildEvidence, blocking_findings, brief_conformance
from mapgen.critics.finding import CriticFinding, findings_json, rank
from mapgen.generate.brief import Brief, dump_brief
from mapgen.generate.llm import (
    LLM,
    MODEL,
    USAGE_KEYS,
    LLMError,
    LLMResponse,
    RecordedCall,
    recorded_call_from_json,
    sum_usage,
)
from mapgen.generate.plan import AnswerError, add_rooms_beyond_objectives, fenced_yaml, load_yaml
from mapgen.generate.prompt import builder_prompt, director_prompt, prompt_versions
from mapgen.generate.solvers import lint_solved, solve
from mapgen.report.spec_plan import write_spec_plans
from mapgen.sim.exploit import ExploitSearch
from mapgen.sim.screen import SIM_VERSION, ScreenError, SimScreen
from mapgen.spec.model import Spec, parse_spec
from mapgen.spec.ring import ring_shortages

RUN_SCHEMA = {"name": "generate-run", "version": 1}
TRANSCRIPT_SCHEMA = {"name": "generate-transcript", "version": 1}
DEFAULT_MAX_REVISIONS = 3
MAX_SCHEMA_REPAIRS = 2
RUN_FILE = "run.json"
TRANSCRIPT_FILE = "transcript.json"
_MAP_NAME = re.compile(r"[a-z0-9_]+")
_SUMMARY = TypeAdapter(BuildSummary)

Outcome = Literal["passed", "failed", "error"]
SimMode = Literal["off", "screen", "shadow"]
SIM_FINDING = "simulator_thresholds"


class GenerateError(RuntimeError):
    """The run could not start or could not go on; the message says why."""


# Blocking finding kinds that no change to the spec can fix, because they do not come from a spec element.
# A revision that has one ends the run with `error` and goes to neither the Director nor the Builder.
# `infrastructure`, a timeout or a build with no readable `summary.json` never get here: they end the run
# earlier as a build service or gate error.
PIPELINE_FAULTS: dict[str, str] = {
    MISMATCH_KIND: "the written VMF or map script does not give the stages, objectives or spawn zones of the spec",
    "validation_missing_file": "the build left out a file (.nav, .txt or .ids.json) that the validator needs",
}


class PipelineFault(GenerateError):
    """A finding that the pipeline caused and a new revision cannot fix."""

    def __init__(self, revision: int, finding: CriticFinding) -> None:
        self.record = {"revision": revision, "kind": finding.kind, "message": finding.message}
        super().__init__(f"pipeline fault in revision {revision}: {finding.kind}: {finding.message}")


@dataclass(frozen=True)
class BuildOutcome:
    """What one build gave: `summary.json`, the validation document when the map compiled, and the spec IDs
    the compile log's faults map to."""

    summary: dict[str, Any]
    validation: dict[str, Any] | None = None
    compile_spec_ids: tuple[str, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return {"summary": self.summary, "validation": self.validation, "compile_spec_ids": list(self.compile_spec_ids)}


class BuildRunner(Protocol):
    """Build one map and say how it went. Raise `RemoteBuildError` when the service could not do it."""

    def build(self, built: BuiltMap, folder: Path) -> BuildOutcome: ...

    def compile(self, built: BuiltMap, folder: Path) -> Path:
        """Compile the map and generate its nav without playing rounds; return the path of the `.bsp`, with the
        `.nav` and the map script beside it. Raise `RemoteBuildError` when the service could not do it."""
        ...


def _outcome_from_json(item: object, where: str) -> BuildOutcome:
    if not isinstance(item, Mapping) or not isinstance(item.get("summary"), Mapping):
        raise GenerateError(f"{where}: a build needs a summary object")
    found = item.get("validation")
    ids = item.get("compile_spec_ids", [])
    if found is not None and not isinstance(found, Mapping):
        raise GenerateError(f"{where}: validation is not an object")
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        raise GenerateError(f"{where}: compile_spec_ids is not a list of strings")
    return BuildOutcome(dict(item["summary"]), None if found is None else dict(found), tuple(ids))


class RecordedBuilds:
    """The fake runner: replays recorded builds in order, build k answering the k-th build of the run."""

    def __init__(self, outcomes: Sequence[BuildOutcome], compiled: Sequence[Path] = ()) -> None:
        self.outcomes = tuple(outcomes)
        self.compiled = tuple(compiled)
        self.position = 0
        self.compiles = 0

    def compile(self, built: BuiltMap, folder: Path) -> Path:
        if self.compiles >= len(self.compiled):
            raise RemoteBuildError(
                f"compile {self.compiles + 1}: the recording has only {len(self.compiled)} compiled maps"
            )
        self.compiles += 1
        return self.compiled[self.compiles - 1]

    def build(self, built: BuiltMap, folder: Path) -> BuildOutcome:
        if self.position >= len(self.outcomes):
            raise RemoteBuildError(f"build {self.position + 1}: the recording has only {len(self.outcomes)} builds")
        outcome = self.outcomes[self.position]
        self.position += 1
        return outcome


@dataclass(frozen=True)
class Transcript:
    """A recorded run: every LLM call and every build, in order."""

    calls: tuple[RecordedCall, ...]
    builds: tuple[BuildOutcome, ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": TRANSCRIPT_SCHEMA,
            "calls": [c.to_json() for c in self.calls],
            "builds": [b.to_json() for b in self.builds],
        }

    @classmethod
    def from_json(cls, data: object) -> "Transcript":
        if not isinstance(data, Mapping) or data.get("schema") != TRANSCRIPT_SCHEMA:
            raise GenerateError(f"a transcript needs schema {TRANSCRIPT_SCHEMA}")
        calls, builds = data.get("calls"), data.get("builds")
        if not isinstance(calls, list) or not isinstance(builds, list):
            raise GenerateError("a transcript needs calls and builds lists")
        try:
            recorded = tuple(recorded_call_from_json(c, f"call {i + 1}") for i, c in enumerate(calls))
        except LLMError as error:
            raise GenerateError(str(error)) from error
        return cls(recorded, tuple(_outcome_from_json(b, f"build {i + 1}") for i, b in enumerate(builds)))


class RemoteRunner:
    """Builds on the build service through its gateway, then validates the compiled map."""

    def __init__(
        self,
        gateway: Gateway,
        options: Mapping[str, int],
        wait_seconds: float,
        progress: Callable[[str], None] = lambda _message: None,
    ) -> None:
        self.gateway = gateway
        self.options = dict(options)
        self.wait_seconds = wait_seconds
        self.progress = progress
        # The compile-only build of each revision (by spec hash), for the full build to reuse.
        self.compiled: dict[str, str] = {}

    def compile(self, built: BuiltMap, folder: Path) -> Path:
        """A compile-only build (no rounds, no objective check); a later `build` of the same revision reuses it."""
        options: dict[str, int | str] = {k: v for k, v in self.options.items() if k != "objective_check"}
        options.update({"rounds": 0, "spec_sha256": spec_sha256(built)})
        request = prepare_build(built, folder, options)
        done = remote_build(self.gateway, request, folder, wait_seconds=self.wait_seconds, progress=self.progress)
        bsp = folder / f"{built.name}.bsp"
        if done.failure is not None or not bsp.is_file() or not (folder / f"{built.name}.nav").is_file():
            raise RemoteBuildError(f"{done.build_id}: the compile-only build gave no map and nav ({done.failure})")
        self.compiled[spec_sha256(built)] = done.build_id
        return bsp

    def build(self, built: BuiltMap, folder: Path) -> BuildOutcome:
        options: dict[str, int | str] = dict(self.options)
        reuse = self.compiled.get(spec_sha256(built))
        if reuse is not None:
            options.update({"spec_sha256": spec_sha256(built), "from_build": reuse})
        request = prepare_build(built, folder, options)
        remote_build(self.gateway, request, folder, wait_seconds=self.wait_seconds, progress=self.progress)
        try:
            summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise RemoteBuildError(f"the build gave no readable summary.json: {error}") from error
        if not isinstance(summary, dict):
            raise RemoteBuildError("summary.json is not a JSON object")
        ids: tuple[str, ...] = ()
        log = folder / "compile.log"
        if summary.get("failure") in ("compile_error", "leak") and log.is_file():
            ids = tuple(spec_ids_of_faults(log.read_text(encoding="utf-8", errors="replace"), built.vmf))
        found = None
        bsp = folder / f"{built.name}.bsp"
        if summary.get("failure") is None and bsp.is_file():
            try:
                found = validation.validation_document(built.name, validation.validate_map(bsp))
            except validation.ValidateError as error:
                raise RemoteBuildError(f"{bsp.name}: {error}") from error
        return BuildOutcome(summary, found, ids)


@dataclass
class RunResult:
    outcome: Outcome
    revisions: int
    folder: Path
    error: str | None = None
    run: dict[str, Any] = field(default_factory=dict)


def check_map_name(name: str) -> str:
    """The map name, when it is safe to use as a folder name."""
    if not _MAP_NAME.fullmatch(name):
        raise GenerateError(f"the map name {name!r} must match [a-z0-9_]+")
    return name


def _spec_yaml(spec: Spec) -> str:
    stream: list[str] = []
    yaml = YAML(typ="safe", pure=True)
    yaml.default_flow_style = False
    yaml.dump(spec.model_dump(mode="json"), _Writer(stream))
    return "".join(stream)


class _Writer:
    def __init__(self, parts: list[str]) -> None:
        self.parts = parts

    def write(self, text: str | bytes) -> None:
        self.parts.append(text.decode("utf-8") if isinstance(text, bytes) else text)


def _unparseable(message: str) -> CriticFinding:
    return CriticFinding("blocking", "spec_unparseable", message, (), 1)


def _feedback(findings: Sequence[CriticFinding]) -> list[dict[str, object]]:
    kept, _ = rank(findings)
    return [{"code": f.kind, "ids": list(f.spec_ids), "message": f.message} for f in kept]


@dataclass(frozen=True)
class _Previous:
    """What the next revision needs from the last one: its spec after the solvers (as YAML and as a model),
    the ranked findings, the solvers' change log and the spec IDs its blocking findings name."""

    spec_yaml: str
    findings: list[dict[str, object]]
    change_log: list[dict[str, object]]
    spec: Spec
    blocked_ids: frozenset[str]


def _elements(spec: Spec) -> dict[str, list[str]]:
    """Every element of the spec that has an `id`, as canonical JSON, by id."""
    found: dict[str, list[str]] = {}

    def walk(node: object) -> None:
        if isinstance(node, dict):
            if isinstance(node.get("id"), str):
                found.setdefault(node["id"], []).append(json.dumps(node, sort_keys=True))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(spec.model_dump(mode="json"))
    return {key: sorted(values) for key, values in found.items()}


def _changes_nothing_blocked(previous: _Previous, spec: Spec) -> bool:
    """True when every spec ID named by a blocking finding is present and equal in both specs."""
    if not previous.blocked_ids:
        return False
    before, after = _elements(previous.spec), _elements(spec)
    return all(i in before and i in after and before[i] == after[i] for i in previous.blocked_ids)


class _Run:
    """One run's state and its records folder."""

    def __init__(self, folder: Path, llm: LLM, runner: BuildRunner) -> None:
        self.folder = folder
        self.llm = llm
        self.runner = runner
        self.calls: list[RecordedCall] = []
        self.builds: list[BuildOutcome] = []
        self.plan_text = ""
        self.brief_text = ""
        self.progress: Callable[[str], None] = lambda _message: None
        self.replanned: list[int] = []
        self.repairs: list[dict[str, Any]] = []
        self.plan_repairs: list[dict[str, Any]] = []
        self.sim_mode: SimMode = "off"
        self.screen: SimScreen | None = None
        self.exploit: ExploitSearch | None = None
        self.exploits: list[dict[str, Any]] = []
        self.compiled: dict[int, Path] = {}
        self.verdicts: list[dict[str, Any]] = []

    def write(self, name: str, content: str | bytes) -> None:
        data = content.encode("utf-8") if isinstance(content, str) else content
        (self.folder / name).write_bytes(data)

    def ask(self, role: str, prompt: str) -> LLMResponse:
        number = len(self.calls) + 1
        self.write(f"{number:02d}-{role}.prompt.md", prompt)
        response = self.llm.complete(prompt)
        self.calls.append(RecordedCall(hashlib.sha256(prompt.encode("utf-8")).hexdigest(), response))
        self.write(f"{number:02d}-{role}.response.md", response.text)
        return response

    def tokens(self) -> dict[str, int | float | None]:
        """Totals over all calls; a total is None when no call reports it. The cost is in USD."""
        totals: dict[str, int | float | None] = {}
        for key in USAGE_KEYS:
            counts = [getattr(c.response, key) for c in self.calls if getattr(c.response, key) is not None]
            totals[key] = sum_usage(key, counts) if counts else None
        return totals


def _parse_answer(answer: str) -> Spec | CriticFinding:
    try:
        data = load_yaml(fenced_yaml(answer))
    except AnswerError as failure:
        return _unparseable(str(failure))
    spec, problems = parse_spec(data)
    if spec is None:
        return _unparseable("; ".join(p.message for p in problems) or "the spec does not fit the schema")
    return spec


def _ask_spec(run: _Run, prompt: str, number: int, previous: "_Previous | None", plan: str) -> Spec | CriticFinding:
    """Ask the Builder for a spec. When the answer does not parse, send the error back and ask again, up to
    `MAX_SCHEMA_REPAIRS` times. These retries are not revisions; each one is recorded in `run.repairs`."""
    parsed = _parse_answer(run.ask("builder", prompt).text)
    for attempt in range(1, MAX_SCHEMA_REPAIRS + 1):
        if not isinstance(parsed, CriticFinding):
            break
        run.repairs.append({"role": "builder", "revision": number, "attempt": attempt, "error": parsed.message})
        run.progress(f"revision {number}: the spec did not parse; asking the Builder to repair it ({attempt})")
        if previous is None:
            again = builder_prompt(plan, repair=parsed.message)
        else:
            again = builder_prompt(
                plan,
                spec=previous.spec_yaml,
                findings=previous.findings,
                change_log=previous.change_log,
                repair=parsed.message,
            )
        parsed = _parse_answer(run.ask("builder", again).text)
    return parsed


def _ask_plan(run: _Run, number: int, findings: Sequence[Mapping[str, object]] = ()) -> str:
    """Ask the Director for a plan. When the answer does not parse or fit the schema, send the error back and ask
    again, up to `MAX_SCHEMA_REPAIRS` times; the last error is raised. These retries are not revisions; each one is
    recorded in `run.repairs`, with revision 0 for the first plan."""
    repair: str | None = None
    for attempt in range(MAX_SCHEMA_REPAIRS + 1):
        answer = run.ask("director", director_prompt(run.brief_text, findings=findings, repair=repair)).text
        try:
            text = fenced_yaml(answer)
            text, added = add_rooms_beyond_objectives(text)
        except AnswerError as failure:
            if attempt == MAX_SCHEMA_REPAIRS:
                raise
            repair = str(failure)
            run.repairs.append({"role": "director", "revision": number, "attempt": attempt + 1, "error": repair})
            run.progress(f"revision {number}: the plan did not parse; asking the Director to repair it ({attempt + 1})")
        else:
            for room in added:
                run.plan_repairs.append({"revision": number, "added_room": room})
                run.progress(f"revision {number}: no room lay beyond every objective; added {room} to the plan")
            return text
    raise AssertionError("unreachable")  # pragma: no cover


def _evidence(spec: Spec, outcome: BuildOutcome, baselines: Sequence[Mapping[str, Any]]) -> BuildEvidence:
    try:
        summary = _SUMMARY.validate_python(outcome.summary)
    except ValidationError as error:
        raise GenerateError(f"the build summary does not fit its schema: {error}") from error
    found = (outcome.validation or {}).get("findings", [])
    return BuildEvidence(
        spec=spec,
        summary=summary,
        compile_spec_ids=outcome.compile_spec_ids,
        validation_findings=[
            validation.Finding(f["code"], tuple(f["spec_ids"]), f.get("stage"), f["message"]) for f in found
        ],
        baselines=baselines,
    )


def generate(
    brief: Brief,
    llm: LLM,
    runner: BuildRunner,
    out: Path,
    *,
    max_revisions: int = DEFAULT_MAX_REVISIONS,
    force: bool = False,
    baselines: Sequence[Mapping[str, Any]] = (),
    model: str = MODEL,
    claude_version: str | None = None,
    clock: Callable[[], float] = time.monotonic,
    progress: Callable[[str], None] = lambda _message: None,
    sim_mode: SimMode = "off",
    screen: SimScreen | None = None,
    exploit: ExploitSearch | None = None,
) -> RunResult:
    """Run the loop for one brief and write its records to `<out>/<map>/`."""
    if max_revisions < 1:
        raise GenerateError("max_revisions must be at least 1")
    if (sim_mode != "off") != (screen is not None):
        raise GenerateError("the simulator modes need a screen, and a screen needs a mode")
    folder = out / check_map_name(brief.map_name)
    if folder.exists():
        if not force:
            raise GenerateError(f"{folder} exists; pass --force to replace it")
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    started = clock()
    run = _Run(folder, llm, runner)
    brief_text = dump_brief(brief)
    run.write("brief.yaml", brief_text)
    run.brief_text = brief_text
    run.progress = progress
    run.sim_mode, run.screen, run.exploit = sim_mode, screen, exploit
    revisions = 0
    outcome: Outcome = "failed"
    error: str | None = None
    pipeline_fault: dict[str, Any] | None = None
    try:
        progress("director: writing the layout plan")
        plan_text = _ask_plan(run, 0)
        run.write("plan.yaml", plan_text)
        run.plan_text = plan_text
        previous: _Previous | None = None
        while revisions < max_revisions:
            revisions += 1
            progress(f"revision {revisions}: builder")
            findings, solved, changes = _revision(run, brief, previous, revisions, baselines)
            run.write(f"r{revisions:02d}.findings.json", findings_json(findings))
            if not any(f.severity == "blocking" for f in findings):
                outcome = "passed"
                break
            blocking = [f for f in findings if f.severity == "blocking"]
            previous = (
                None
                if solved is None
                else _Previous(
                    _spec_yaml(solved),
                    _feedback(findings),
                    changes,
                    solved,
                    frozenset(i for f in blocking for i in f.spec_ids),
                )
            )
    except AnswerError as failure:
        outcome, error = "error", f"the Director's plan: {failure}"
    except (LLMError, RemoteBuildError, GateError, GenerateError) as failure:
        outcome, error = "error", str(failure)
        if isinstance(failure, PipelineFault):
            pipeline_fault = failure.record
    if outcome == "error" and revisions:
        # The revision that hit the error is not counted.
        revisions -= 1
    document: dict[str, Any] = {
        "schema": RUN_SCHEMA,
        "model": model,
        "claude_version": claude_version,
        "prompt_versions": prompt_versions(),
        "seed": brief.seed,
        "brief_sha256": hashlib.sha256(brief_text.encode("utf-8")).hexdigest(),
        "revisions": revisions,
        "replans": len(run.replanned),
        "replanned": run.replanned,
        "schema_repairs": run.repairs,
        "plan_repairs": run.plan_repairs,
        "outcome": outcome,
        "error": error,
        "pipeline_fault": pipeline_fault,
        "sim": {
            "mode": sim_mode,
            "simulator_version": SIM_VERSION if screen is not None else None,
            "thresholds_sha256": screen.thresholds_sha256 if screen is not None else None,
            "revisions": run.verdicts,
        },
        "exploit_search": {"mode": "shadow" if exploit is not None else "off", "revisions": run.exploits},
        "wall_seconds": round(clock() - started, 3),
        "tokens": run.tokens(),
    }
    run.write(RUN_FILE, dumps(document))
    run.write(TRANSCRIPT_FILE, dumps(Transcript(tuple(run.calls), tuple(run.builds)).to_json()))
    return RunResult(outcome, revisions, folder, error, document)


def _compiled(run: _Run, built: BuiltMap, number: int) -> Path:
    """The compiled map of a revision, compiled once."""
    if number not in run.compiled:
        run.compiled[number] = run.runner.compile(built, run.folder / f"r{number:02d}.compile")
    return run.compiled[number]


def _exploit_search(run: _Run, built: BuiltMap, number: int) -> None:
    """Shadow mode: search the revision for exploits and record the findings; nothing here blocks the revision."""
    if run.exploit is None:
        return
    run.progress(f"revision {number}: exploit search")
    document = run.exploit.findings(_compiled(run, built, number))
    run.write(f"r{number:02d}.exploit.json", dumps(document))
    fired = sorted(k for k, v in document["findings"].items() if v["fired"])
    run.exploits.append(
        {"revision": number, "fired": fired, "error": document.get("error"), "suspect": bool(document.get("suspect"))}
    )


def _screen(run: _Run, built: BuiltMap, number: int) -> dict[str, Any] | None:
    """Compile the revision and score it in the simulator; `None` when the simulator is off."""
    if run.screen is None:
        return None
    run.progress(f"revision {number}: simulator")
    bsp = _compiled(run, built, number)
    try:
        verdict = run.screen.verdict(bsp)
    except ScreenError as failure:
        raise GenerateError(str(failure)) from failure
    run.write(f"r{number:02d}.sim.json", dumps(verdict))
    return verdict


def _sim_finding(verdict: Mapping[str, Any]) -> CriticFinding:
    parts = [
        f"{v['metric']} is {'missing' if v['value'] is None else round(v['value'], 3)}, "
        f"the stock maps range from {round(v['low'], 3)} to {round(v['high'], 3)}"
        for v in verdict["violations"]
    ]
    return CriticFinding(
        "blocking", SIM_FINDING, "the simulated rounds fall outside the stock maps: " + "; ".join(parts)
    )


def _revision(
    run: _Run,
    brief: Brief,
    previous: _Previous | None,
    number: int,
    baselines: Sequence[Mapping[str, Any]],
) -> tuple[list[CriticFinding], Spec | None, list[dict[str, object]]]:
    """One revision: ask the Builder, solve, lint, build when lint is clean, and run the critics.

    When the Builder leaves everything a blocking finding names unchanged, the revision's build is skipped:
    the Director writes a new layout plan and the Builder answers again, all within this revision."""
    if previous is None:
        prompt = builder_prompt(run.plan_text, run.brief_text)
    else:
        prompt = builder_prompt(
            run.plan_text,
            run.brief_text,
            spec=previous.spec_yaml,
            findings=previous.findings,
            change_log=previous.change_log,
        )
    parsed = _ask_spec(run, prompt, number, previous, run.plan_text)
    if isinstance(parsed, CriticFinding):
        return [parsed], None, []
    spec = parsed
    if previous is not None and _changes_nothing_blocked(previous, spec):
        run.progress(f"revision {number}: the Builder changed nothing the findings name; asking the Director again")
        run.replanned.append(number)
        run.plan_text = _ask_plan(run, number, previous.findings)
        run.write("plan.yaml", run.plan_text)
        parsed = _ask_spec(
            run,
            builder_prompt(
                run.plan_text, spec=previous.spec_yaml, findings=previous.findings, change_log=previous.change_log
            ),
            number,
            previous,
            run.plan_text,
        )
        if isinstance(parsed, CriticFinding):
            return [parsed], None, []
        spec = parsed
    solved, changes = solve(spec, brief.map_name)
    change_log = [c.as_dict() for c in changes]
    run.write(f"r{number:02d}.spec.yaml", _spec_yaml(solved))
    run.write(f"r{number:02d}.changes.json", dumps({"schema_version": 1, "changes": change_log}))
    write_spec_plans(solved, run.folder, prefix=f"r{number:02d}.")
    lint_findings = [*lint_solved(solved), *ring_shortages(solved)]
    early = brief_conformance(brief, solved) + blocking_findings(
        brief, BuildEvidence(spec=None, lint_findings=lint_findings)
    )
    if early:
        return early, solved, change_log
    built = build_map(solved)
    build_folder = run.folder / f"r{number:02d}.build"
    verdict = _screen(run, built, number)
    _exploit_search(run, built, number)
    if verdict is not None and verdict["passed"] is False and run.sim_mode == "screen":
        run.verdicts.append({"revision": number, "simulator": verdict, "engine": "skipped"})
        return [_sim_finding(verdict)], solved, change_log
    try:
        outcome = run.runner.build(built, build_folder)
    except SpecMismatch as mismatch:
        raise PipelineFault(number, CriticFinding("blocking", MISMATCH_KIND, str(mismatch))) from mismatch
    run.builds.append(outcome)
    run.write(f"r{number:02d}.summary.json", json.dumps(outcome.summary, indent=2, sort_keys=True) + "\n")
    if outcome.validation is not None:
        run.write(f"r{number:02d}.validation.json", dumps(outcome.validation))
    found = blocking_findings(brief, _evidence(solved, outcome, baselines))
    for finding in found:
        if finding.kind in PIPELINE_FAULTS:
            raise PipelineFault(number, finding)
    if run.sim_mode != "off":
        engine = "failed" if any(f.severity == "blocking" for f in found) else "passed"
        run.verdicts.append({"revision": number, "simulator": verdict, "engine": engine})
    return found, solved, change_log


__all__ = [
    "PIPELINE_FAULTS",
    "BuildOutcome",
    "BuildRunner",
    "GenerateError",
    "PipelineFault",
    "RecordedBuilds",
    "RemoteRunner",
    "RunResult",
    "SimMode",
    "Transcript",
    "check_map_name",
    "generate",
]
