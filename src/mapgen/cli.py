"""The mapgen command line."""

import argparse
import dataclasses
import io
import json
import logging
import os
import re
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path

from srctools.keyvalues import KeyValError

from mapgen import __version__
from mapgen.analyze import AnalyzeError, Registry, check_map_name, registered, write
from mapgen.analyze import analyze as run_analyzer
from mapgen.analyze.cache import cache_from_environment
from mapgen.analyze.output import dumps
from mapgen.analyze.ranges import compute_ranges, load_documents
from mapgen.build import gate, navcompare, spawn_stay, theater, theater_upgrades
from mapgen.build import idle as bot_idle
from mapgen.build import playtest as pt
from mapgen.build import reaction as bot_reaction
from mapgen.build import telemetry as round_telemetry
from mapgen.build.loop import Step, loop_document, run_steps, write_loop
from mapgen.build.models import (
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
    PUPPETS_MAX,
)
from mapgen.build.remote import (
    Gateway,
    RemoteBuildError,
    builder_tag_warning,
    current_builder_tag,
    remote_build,
    service_from_environment,
)
from mapgen.build.stuck import count_stuck_episodes
from mapgen.build.submit import prepare_build, request_options, write_local_files
from mapgen.build.trace_ingest import (
    DirectoryStore,
    ObjectStore,
    prefix_from_environment,
    reader_version,
    store_from_environment,
)
from mapgen.build.trace_ingest import counts as ingest_counts
from mapgen.build.validate import ValidateError, validate_map, validate_warnings, validation_document
from mapgen.build.validate import render_findings as render_validation
from mapgen.build.vmf import BuiltMap, build_map
from mapgen.corpus import CORPUS_ENV, DEFAULT_CORPUS, default_corpus_dir
from mapgen.corpus.importer import CorpusImportError, import_corpus
from mapgen.corpus.manifest import ManifestError, read_manifest, verify
from mapgen.corpus.run import DEFAULT_JOBS, format_timings, run_corpus
from mapgen.generate.brief import BriefError, dump_brief, load_brief, new_brief
from mapgen.generate.gate import STREAK_FILE, TARGET, git_commit, run_gate
from mapgen.generate.llm import LLM as LanguageModel
from mapgen.generate.llm import AnthropicLLM, ClaudeCodeLLM, LLMError, RecordedLLM
from mapgen.generate.loop import (
    DEFAULT_MAX_REVISIONS,
    BuildRunner,
    GenerateError,
    RecordedBuilds,
    RemoteRunner,
    SimMode,
    Transcript,
    generate,
)
from mapgen.geometry.collision import load_collision_mesh
from mapgen.geometry.displacement import DisplacementError
from mapgen.geometry.phy import PhyError
from mapgen.model.botlog import BotLogError, read_log
from mapgen.model.bsp_entities import BspEntityError, merge_script_entities, read_bsp_entities
from mapgen.model.bsp_file import BspFormatError
from mapgen.model.mapscript import MapScriptError, read_map_script
from mapgen.model.nav import NavFormatError, load_nav
from mapgen.report.built import (
    BuiltReportError,
    check_targets,
    collect_findings,
    read_ids,
    read_stuck_positions,
    read_targets,
)
from mapgen.report.html import INDEX_FILE, REPORT_FILE, render_index, render_report
from mapgen.report.plan import PlanError, read_events, read_heat, render_plan, write_plans
from mapgen.sim import confirm as sim_confirm
from mapgen.sim import evolve as sim_evolve
from mapgen.sim import play as sim_play
from mapgen.sim import regions as sim_regions
from mapgen.sim import theater_values
from mapgen.sim.bench import benchmark_bytes, default_sweep
from mapgen.sim.calibrate import (
    DEFAULT_OPTIMIZER,
    FIT_ROUNDS,
    FIT_SEED,
    HELD_OUT,
    OPTIMIZERS,
    SIM_ROUNDS,
    SPLIT_SEED,
    CalibrationError,
    MapInput,
    fit_path,
    load_inputs,
    measure_fit_noise,
    read_fit,
    write_fit,
    write_report,
    write_timing,
)
from mapgen.sim.calibrate import calibrate as calibrate_maps
from mapgen.sim.calibrate_timing import FIT_ROUNDS as TIMING_FIT_ROUNDS
from mapgen.sim.calibrate_timing import POPULATION as TIMING_POPULATION
from mapgen.sim.calibrate_timing import fit_maps as timing_fit_maps
from mapgen.sim.calibrate_timing import set_timing_command_buffers, time_grouped_fit
from mapgen.sim.calibration_inputs import (
    REFIT_SCHEMA,
    STATUS_SCHEMA,
    current_simulator_inputs,
    mismatched_maps,
    read_baselines,
    stale_inputs,
)
from mapgen.sim.calibration_inputs import warning as stale_warning
from mapgen.sim.confirm import calibration_input, read_genome, read_report
from mapgen.sim.exploit import ExploitSearch, read_archive
from mapgen.sim.explosives import ExplosiveTables, build_tables, read_tables, tables_path, write_tables
from mapgen.sim.human_limits import measure as measure_human_limits
from mapgen.sim.human_limits import theater_weapon_classes
from mapgen.sim.map import SIM_CACHE_ENV, SimMap, SimMapError, build_sim_map, read_sim_map, sim_cache_dir, write_sim_map
from mapgen.sim.screen import SCREEN_ROUNDS, ScreenError, SimScreen, read_thresholds, thresholds_from_corpus
from mapgen.sim.trace import HumanTrace, TraceError, convert_trace, load_trace
from mapgen.sim.tracereport import write_report as write_trace_report
from mapgen.sim.workload import Scenario, WorkloadError, objective_scenario
from mapgen.sim.xlaflags import (
    command_buffer_line,
    default_export_xla_flags,
    set_command_buffers,
    set_parallel_codegen,
)
from mapgen.spec import findings_document, lint_file, lint_text, parse_spec, render_findings
from mapgen.spec.lint import load_yaml

# Errors the input readers raise for a malformed nav, BSP, map script or
# collision model; every command reports them as one line instead of a traceback.
INPUT_ERRORS = (
    NavFormatError,
    MapScriptError,
    BspEntityError,
    BspFormatError,
    DisplacementError,
    PhyError,
    KeyValError,
)

# Exit status for a command line the user got wrong (argparse uses it too).
USAGE_ERROR = 2
DEFAULT_ANALYZE_OUT = Path("build/analyze")
DEFAULT_PLAN_OUT = Path("build/plan")
DEFAULT_BOTLOG_OUT = Path("build/botlog/events.json")
DEFAULT_METRICS_OUT = Path("build/corpus/metrics.json")
DEFAULT_REPORT_OUT = Path("build/report")
DEFAULT_RUN_OUT = Path("build/corpus-run")
DEFAULT_BASELINES = Path("tests/corpus/expected.json")
DEFAULT_GENERATE_OUT = Path("generate")
DEFAULT_GATE_OUT = Path("gate")


def _spec_lint(arguments: argparse.Namespace) -> int:
    try:
        findings = lint_file(arguments.spec)
    except (OSError, UnicodeDecodeError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    document = findings_document(findings)
    print(json.dumps(document, indent=2, sort_keys=True))
    for line in render_findings(document):
        print(line, file=sys.stderr)
    if findings:
        print(f"mapgen: {arguments.spec}: {len(findings)} findings", file=sys.stderr)
        return 1
    return 0


def _brief_new(arguments: argparse.Namespace) -> int:
    try:
        text = dump_brief(new_brief(arguments.seed))
    except BriefError as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return USAGE_ERROR
    if arguments.out is None:
        sys.stdout.write(text)
        return 0
    try:
        arguments.out.write_text(text, encoding="utf-8")
    except OSError as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    return 0


DEFAULT_SIM_THRESHOLDS = Path(__file__).parent / "generate" / "sim_thresholds.json"


def _add_sim_options(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--sim",
        action="store_true",
        help="score each revision in the simulator first and send only passing maps to the engine",
    )
    group.add_argument(
        "--sim-shadow",
        action="store_true",
        help="send every revision to the simulator and the engine, and record both verdicts",
    )
    parser.add_argument(
        "--exploit-search",
        action="store_true",
        help="after each revision compiles, search the map for exploits and record the findings (shadow mode: "
        "they never block a map)",
    )
    parser.add_argument(
        "--exploit-archive",
        type=Path,
        help="the co-evolution archive.json the exploit search starts from (default: the default policies)",
    )
    parser.add_argument(
        "--sim-thresholds",
        type=Path,
        default=DEFAULT_SIM_THRESHOLDS,
        help=f"the simulator thresholds file (default: {DEFAULT_SIM_THRESHOLDS.name} in the package)",
    )


def _exploit_choice(arguments: argparse.Namespace) -> ExploitSearch | None:
    """The shadow-mode exploit search of the flags, started from the archive file when one is given."""
    if arguments.exploit_archive is not None and not arguments.exploit_search:
        raise ValueError("--exploit-archive needs --exploit-search")
    if not arguments.exploit_search:
        return None
    archive = None if arguments.exploit_archive is None else read_archive(arguments.exploit_archive)
    return ExploitSearch(archive)


def _sim_choice(arguments: argparse.Namespace) -> tuple[SimMode, SimScreen | None]:
    """The simulator mode of the flags and its screen, which reads the thresholds file."""
    if not (arguments.sim or arguments.sim_shadow):
        return "off", None
    thresholds = read_thresholds(arguments.sim_thresholds)
    recorded = thresholds.get("calibration_inputs")
    if recorded is not None:
        changed = stale_inputs(recorded, current_simulator_inputs())
        if changed:
            print(f"mapgen: warning: {arguments.sim_thresholds}: {stale_warning(changed)}", file=sys.stderr)
    return ("screen" if arguments.sim else "shadow"), SimScreen(thresholds)


def _backend(arguments: argparse.Namespace) -> "ClaudeCodeLLM | AnthropicLLM":
    """The LLM backend of --llm; the API is used only when --llm api is given."""
    backend = AnthropicLLM() if arguments.llm == "api" else ClaudeCodeLLM()
    print(f"mapgen: LLM backend: {backend.name}", file=sys.stderr)
    return backend


def _add_llm_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--llm",
        choices=("claude", "api"),
        default="claude",
        help="LLM backend: claude (`claude -p`, default), api (Anthropic API, needs ANTHROPIC_API_KEY)",
    )


def _generate(arguments: argparse.Namespace) -> int:
    progress = lambda message: print(message, file=sys.stderr)  # noqa: E731
    try:
        sim_mode, screen = _sim_choice(arguments)
        exploit = _exploit_choice(arguments)
        brief = load_brief(arguments.brief)
        baselines = json.loads(arguments.baselines.read_text(encoding="utf-8"))["stuck_baselines"]
        llm: LanguageModel
        runner: BuildRunner
        version: str | None
        if arguments.replay is not None:
            transcript = Transcript.from_json(json.loads(arguments.replay.read_text(encoding="utf-8")))
            llm, runner, version = RecordedLLM(transcript.calls), RecordedBuilds(transcript.builds), None
        else:
            claude = _backend(arguments)
            llm, version = claude, claude.version()
            options = _gate_round_options(arguments)
            runner = RemoteRunner(
                Gateway(*service_from_environment()), options, arguments.wait_minutes * 60.0, progress
            )
        result = generate(
            brief,
            llm,
            runner,
            arguments.out,
            max_revisions=arguments.max_revisions,
            force=arguments.force,
            baselines=baselines,
            claude_version=version,
            progress=progress,
            sim_mode=sim_mode,
            screen=screen,
            exploit=exploit,
        )
    except (BriefError, GenerateError, LLMError, RemoteBuildError, OSError, ValueError, KeyError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    print(result.folder / "run.json")
    if result.error is not None:
        print(f"mapgen: {result.error}", file=sys.stderr)
    print(f"{result.outcome} after {result.revisions} revisions", file=sys.stderr)
    print(_cost_line(result.run["tokens"]["total_cost_usd"]), file=sys.stderr)
    return 0 if result.outcome == "passed" else 1


def _cost_line(cost: float | None) -> str:
    return "total cost: not reported" if cost is None else f"total cost: ${cost:.4f}"


def _gate_round_options(arguments: argparse.Namespace) -> dict[str, int]:
    """The build options of the rounds that ``generate`` and ``gate`` request.

    The director is on with its default options: without a human player, stock Security bots stay at spawn
    and the rounds would measure nothing.
    """
    return request_options(
        rounds=3,
        round_minutes=arguments.round_minutes,
        timescale=arguments.timescale,
        insurgent_bots=gate.BASELINE_INSURGENT_BOTS,
        objective_check=True,
        director={
            "director_wave_seconds": DIRECTOR_WAVE_SECONDS,
            "director_cache_range": DIRECTOR_CACHE_RANGE,
            "director_cache_seconds": DIRECTOR_CACHE_SECONDS,
            "director_security_bots": DIRECTOR_SECURITY_BOTS,
        },
    )


def _gate(arguments: argparse.Namespace) -> int:
    progress = lambda message: print(message, file=sys.stderr)  # noqa: E731
    try:
        sim_mode, screen = _sim_choice(arguments)
        exploit = _exploit_choice(arguments)
        baselines = json.loads(arguments.baselines.read_text(encoding="utf-8"))["stuck_baselines"]
        claude = _backend(arguments)
        version = claude.version()
        options = _gate_round_options(arguments)
        runner = RemoteRunner(Gateway(*service_from_environment()), options, arguments.wait_minutes * 60.0, progress)
        result = run_gate(
            claude,
            runner,
            arguments.out,
            from_seed=arguments.from_seed,
            target=arguments.target,
            max_maps=arguments.max_maps,
            max_revisions=arguments.max_revisions,
            baselines=baselines,
            claude_version=version,
            commit=git_commit(),
            progress=progress,
            sim_mode=sim_mode,
            screen=screen,
            exploit=exploit,
            parallel=arguments.parallel,
        )
    except (BriefError, GenerateError, LLMError, RemoteBuildError, OSError, ValueError, KeyError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    print(arguments.out / STREAK_FILE)
    document = result.document
    print(f"streak {document['streak']} of {document['target']}", file=sys.stderr)
    print(_cost_line(document["totals"]["total_cost_usd"]), file=sys.stderr)
    if result.stopped is not None:
        print(f"mapgen: stopped on an error, {result.stopped}", file=sys.stderr)
        return 1
    return 0 if document["passed"] else 1


def _built_from_spec(path: Path) -> BuiltMap | None:
    """Lint the spec file and build it; report why on stderr and return ``None`` when that is not possible."""
    try:
        text = path.read_text(encoding="utf-8")
        findings = lint_text(text)
        spec, _ = parse_spec(load_yaml(text)) if not findings else (None, [])
    except (OSError, UnicodeDecodeError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return None
    if spec is None:
        for finding in findings:
            print(finding, file=sys.stderr)
        print(f"mapgen: {path}: {len(findings)} findings, nothing built", file=sys.stderr)
        return None
    return build_map(spec)


def _build(arguments: argparse.Namespace) -> int:
    built = _built_from_spec(arguments.spec)
    if built is None:
        return 1
    write_local_files(built, arguments.out)
    for suffix in (".vmf", ".txt", ".ids.json"):
        print(f"wrote {arguments.out / f'{built.name}{suffix}'}")
    return 0


def _remote_build(arguments: argparse.Namespace) -> int:
    built = _built_from_spec(arguments.spec)
    if built is None:
        return 1
    try:
        vmf = arguments.vmf.read_bytes() if arguments.vmf is not None else built.vmf.encode("utf-8")
        gateway = Gateway(*service_from_environment())
        director = (
            {
                "director_wave_seconds": arguments.director_wave_seconds,
                "director_cache_range": arguments.director_cache_range,
                "director_cache_seconds": arguments.director_cache_seconds,
                "director_security_bots": arguments.director_security_bots,
            }
            if arguments.director
            else None
        )
        options = request_options(
            rounds=arguments.rounds,
            round_minutes=arguments.round_minutes,
            timescale=arguments.timescale,
            tickrate=arguments.tickrate,
            bots_per_team=arguments.bots_per_team,
            insurgent_bots=arguments.insurgent_bots,
            objective_check=arguments.objective_check,
            director=director,
            puppets=arguments.puppets,
            puppets_insurgent=arguments.puppets_insurgent,
            puppet_fire=not arguments.no_puppet_fire,
            puppet_hold=arguments.puppet_hold,
            puppet_rack=not arguments.no_puppet_rack,
            puppet_charges=not arguments.no_puppet_charges,
            puppet_intents=arguments.puppet_intents,
            puppet_strategy=read_genome(arguments.puppet_strategy) if arguments.puppet_strategy else None,
            puppet_model=arguments.puppet_model,
            puppet_model_aim_spread=arguments.puppet_model_aim_spread,
            puppet_model_exam_order=arguments.puppet_model_exam_order,
        )
        result = remote_build(
            gateway,
            prepare_build(built, arguments.out, options, vmf),
            arguments.out,
            wait_seconds=arguments.wait_minutes * 60.0,
            progress=lambda message: print(message, file=sys.stderr),
        )
    except (RemoteBuildError, sim_confirm.ConfirmError, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    for path in result.files:
        print(f"wrote {path}")
    print(f"builder image tag: {result.builder_tag or 'unknown'}")
    warning = builder_tag_warning(result.builder_tag, current_builder_tag(gateway.url))
    if warning:
        print(f"mapgen: warning: {warning}", file=sys.stderr)
    if result.state != "succeeded":
        print(f"mapgen: {result.build_id} failed: {result.failure or 'unknown'} (see summary.json)", file=sys.stderr)
        return 1
    return 0


def _stuck_episodes(arguments: argparse.Namespace) -> int:
    files = []
    for path in arguments.logs:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as error:
            print(f"mapgen: {path}: {error}", file=sys.stderr)
            return 1
        lines = pt.without_leader(ln for ln in text.splitlines() if ln.startswith("L "))
        files.append(
            {
                "file": path.name,
                "stuck_events": sum(1 for ln in lines if " stuck (position " in ln),
                "stuck_episodes": count_stuck_episodes(lines),
            }
        )
    totals = {k: sum(int(f[k]) for f in files) for k in ("stuck_events", "stuck_episodes")}
    print(json.dumps({"files": files, **totals}, indent=2, sort_keys=True))
    return 0


def _loop_gate(summary_path: Path, baselines_path: Path) -> int:
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        baselines = json.loads(baselines_path.read_text(encoding="utf-8"))["stuck_baselines"]
        result = gate.check(summary, baselines)
    except (OSError, ValueError, KeyError, gate.GateError) as error:
        print(f"mapgen: stuck-rate gate: {error}", file=sys.stderr)
        return 1
    verdict = "passed" if result.passed else "failed"
    print(f"stuck rate {result.rate:.3f} per bot-minute, limit {result.limit:.3f}, {result.kills} kills: {verdict}")
    if result.kills == 0:
        print("mapgen: stuck-rate gate: no kills were logged, so the bots did not fight", file=sys.stderr)
    return 0 if result.passed else 1


def _loop(arguments: argparse.Namespace, registry: Registry) -> int:
    if not arguments.ranges.exists():
        print(
            f"mapgen: {arguments.ranges} does not exist; run `mapgen analyze all` for every corpus map and "
            "`mapgen corpus metrics` first, so the report has its corpus ranges",
            file=sys.stderr,
        )
        return 1
    spec_path: Path = arguments.spec
    out: Path = arguments.out
    probe = _built_from_spec(spec_path) if spec_path.exists() else None
    name = probe.name if probe is not None else spec_path.stem
    folder = out / name
    remote = argparse.Namespace(
        spec=spec_path,
        out=folder,
        rounds=arguments.rounds,
        round_minutes=arguments.round_minutes,
        timescale=arguments.timescale,
        tickrate=None,
        bots_per_team=arguments.bots_per_team,
        # The loop's gate compares with the stored baselines, unless the caller chose the team size.
        insurgent_bots=gate.BASELINE_INSURGENT_BOTS if arguments.bots_per_team is None else None,
        vmf=None,
        wait_minutes=arguments.wait_minutes,
        objective_check=False,
        director=False,
        director_wave_seconds=DIRECTOR_WAVE_SECONDS,
        director_cache_range=DIRECTOR_CACHE_RANGE,
        director_cache_seconds=DIRECTOR_CACHE_SECONDS,
        director_security_bots=DIRECTOR_SECURITY_BOTS,
        puppets=0,
        puppets_insurgent=0,
        no_puppet_fire=False,
        puppet_hold=False,
        no_puppet_rack=False,
        no_puppet_charges=False,
        puppet_intents=False,
        puppet_strategy=None,
        puppet_model=None,
        puppet_model_aim_spread=0.0,
        puppet_model_exam_order=False,
    )
    report = argparse.Namespace(
        map=name,
        built=out,
        out=out / "report",
        analyzed=DEFAULT_ANALYZE_OUT,
        ranges=arguments.ranges,
        corpus=None,
        nav=None,
        spec=spec_path,
        ids=None,
        botlog=None,
    )
    steps = [
        Step("lint", lambda: _spec_lint(argparse.Namespace(spec=spec_path))),
        Step("build", lambda: _build(argparse.Namespace(spec=spec_path, out=folder))),
        Step("remote-build", lambda: _remote_build(remote)),
        Step("validate", lambda: _validate(argparse.Namespace(bsp=folder / f"{name}.bsp"))),
        Step("gate", lambda: _loop_gate(folder / "summary.json", arguments.baselines)),
        Step("report", lambda: _report(report, registry)),
    ]
    results = run_steps(steps, lambda message: print(message, file=sys.stderr))
    document = loop_document(name, results)
    print(write_loop(out, document))
    return 0 if document["passed"] else 1


def _validate(arguments: argparse.Namespace) -> int:
    try:
        findings = validate_map(arguments.bsp)
        warnings = validate_warnings(arguments.bsp)
    except (ValidateError, *INPUT_ERRORS, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    document = validation_document(arguments.bsp.stem, findings, warnings)
    print(json.dumps(document, indent=2, sort_keys=True))
    for line in render_validation(document):
        print(line, file=sys.stderr)
    if findings:
        print(f"mapgen: {arguments.bsp}: {len(findings)} findings", file=sys.stderr)
        return 1
    return 0


def _corpus_verify(arguments: argparse.Namespace) -> int:
    corpus: Path = arguments.dir if arguments.dir is not None else default_corpus_dir()
    try:
        count, problems = verify(corpus)
    except ManifestError as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    if problems:
        print(f"mapgen: {corpus}: {len(problems)} of {count} files do not match the manifest:", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        return 1
    print(f"{corpus}: all {count} files match the manifest")
    return 0


def _corpus_metrics(arguments: argparse.Namespace) -> int:
    corpus: Path = arguments.corpus if arguments.corpus is not None else default_corpus_dir()
    try:
        maps = sorted({item.map_name for item in read_manifest(corpus)})
        documents = {name: load_documents(arguments.analyzed, name) for name in maps}
    except (ManifestError, AnalyzeError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_bytes(dumps(compute_ranges(documents)))
    print(arguments.out)
    return 0


def _corpus_run(arguments: argparse.Namespace) -> int:
    corpus: Path = arguments.corpus if arguments.corpus is not None else default_corpus_dir()
    try:
        timings = run_corpus(
            corpus,
            arguments.out,
            jobs=arguments.jobs,
            maps=arguments.maps,
            cache=cache_from_environment(arguments.no_cache),
        )
    except (AnalyzeError, ManifestError, PlanError, *INPUT_ERRORS, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    print(arguments.out)
    print(format_timings(timings))
    return 0


def _corpus_import(arguments: argparse.Namespace) -> int:
    try:
        result = import_corpus(arguments.game_dir, arguments.out)
    except (CorpusImportError, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    print(f"{arguments.out}: imported {len(result.maps)} checkpoint maps from {result.build}: {' '.join(result.maps)}")
    return 0


def _analyze(arguments: argparse.Namespace, registry: Registry) -> int:
    corpus: Path = arguments.corpus if arguments.corpus is not None else default_corpus_dir()
    try:
        known = sorted({item.map_name for item in read_manifest(corpus)})
    except ManifestError as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    if arguments.map not in known:
        print(f"mapgen: {corpus} has no map {arguments.map!r}. Known maps:", file=sys.stderr)
        for name in known:
            print(f"  {name}", file=sys.stderr)
        return USAGE_ERROR
    names = registry.names() if arguments.analyzer == "all" else [arguments.analyzer]
    documents: dict[str, bytes] = {}
    for name in names:
        try:
            target = write(
                registry[name],
                corpus,
                arguments.map,
                arguments.out,
                nav=arguments.nav,
                registry=registry,
                documents=documents,
                cache=cache_from_environment(arguments.no_cache),
            )
        except (AnalyzeError, *INPUT_ERRORS, OSError) as error:
            print(f"mapgen: {error}", file=sys.stderr)
            return 1
        print(target)
    return 0


def _plan(arguments: argparse.Namespace, registry: Registry) -> int:
    corpus: Path = arguments.corpus if arguments.corpus is not None else default_corpus_dir()
    try:
        known = sorted({item.map_name for item in read_manifest(corpus)})
    except ManifestError as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    if arguments.map not in known:
        print(f"mapgen: {corpus} has no map {arguments.map!r}. Known maps:", file=sys.stderr)
        for name in known:
            print(f"  {name}", file=sys.stderr)
        return USAGE_ERROR
    try:
        document = run_analyzer(registry["objectives"], corpus, arguments.map, nav=arguments.nav, registry=registry)
        nav_path = arguments.nav if arguments.nav is not None else corpus / arguments.map / f"{arguments.map}.nav"
        events = read_events(arguments.events) if arguments.events is not None else []
        heat = read_heat(arguments.events) if arguments.events is not None else []
        results = document["results"]
        assert isinstance(results, dict)
        paths = write_plans(
            load_nav(nav_path), results, arguments.out / arguments.map, title=arguments.map, events=events, heat=heat
        )
    except (AnalyzeError, PlanError, *INPUT_ERRORS, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    for path in paths:
        print(path)
    return 0


def _botlog(arguments: argparse.Namespace, registry: Registry) -> int:
    corpus: Path = arguments.corpus if arguments.corpus is not None else default_corpus_dir()
    try:
        known = sorted({item.map_name for item in read_manifest(corpus)})
    except ManifestError as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    if arguments.map not in known:
        print(f"mapgen: {corpus} has no map {arguments.map!r}. Known maps:", file=sys.stderr)
        for name in known:
            print(f"  {name}", file=sys.stderr)
        return USAGE_ERROR
    try:
        document = run_analyzer(registry["objectives"], corpus, arguments.map, nav=arguments.nav, registry=registry)
        results = document["results"]
        assert isinstance(results, dict)
        objectives = {
            entry["stage"]: (entry["objective"]["position"][0], entry["objective"]["position"][1])
            for entry in results["stages"]
            if entry["objective"] is not None
        }
        events = read_log(arguments.log, objectives, arguments.telemetry)
        events["map"] = arguments.map
        arguments.out.parent.mkdir(parents=True, exist_ok=True)
        arguments.out.write_bytes(dumps(events))
    except (AnalyzeError, BotLogError, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    print(arguments.out)
    return 0


def _descriptions(registry: Registry) -> dict[str, str]:
    return {analyzer.name: analyzer.description for analyzer in registry}


def _read_ranges(path: Path) -> dict[str, object]:
    try:
        ranges = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise AnalyzeError(f"{path}: cannot read the corpus ranges ({error}); run `mapgen corpus metrics`") from error
    if not isinstance(ranges, dict) or "metrics" not in ranges or "maps" not in ranges:
        raise AnalyzeError(f"{path} is not a corpus-metrics document")
    return ranges


def _report(arguments: argparse.Namespace, registry: Registry) -> int:
    built: Path | None = arguments.built
    corpus: Path = built or arguments.corpus or default_corpus_dir()
    if built is None:
        try:
            known = sorted({item.map_name for item in read_manifest(corpus)})
        except ManifestError as error:
            print(f"mapgen: {error}", file=sys.stderr)
            return 1
        if arguments.map not in known:
            print(f"mapgen: {corpus} has no map {arguments.map!r}. Known maps:", file=sys.stderr)
            for name in known:
                print(f"  {name}", file=sys.stderr)
            return USAGE_ERROR
    try:
        ranges = _read_ranges(arguments.ranges)
        if built is None:
            documents = load_documents(arguments.analyzed, arguments.map)
        else:
            check_map_name(arguments.map)
            documents = [run_analyzer(a, corpus, arguments.map, nav=arguments.nav, registry=registry) for a in registry]
        objectives = run_analyzer(registry["objectives"], corpus, arguments.map, nav=arguments.nav, registry=registry)
        nav_path = arguments.nav if arguments.nav is not None else corpus / arguments.map / f"{arguments.map}.nav"
        mesh = load_nav(nav_path)
        results = objectives["results"]
        assert isinstance(results, dict)
        plans = {}
        for entry in results["stages"]:
            buffer = io.BytesIO()
            render_plan(mesh, results, entry["stage"], title=arguments.map).save(buffer, format="PNG", compress_level=6)
            plans[entry["stage"]] = buffer.getvalue()
        target_rows = findings = None
        if built is not None:
            if arguments.spec is not None:
                target_rows = check_targets(read_targets(arguments.spec), documents, ranges)
            ids_path = arguments.ids or corpus / arguments.map / f"{arguments.map}.ids.json"
            elements = read_ids(ids_path) if ids_path.exists() or arguments.ids else []
            stuck = [] if arguments.botlog is None else read_stuck_positions(arguments.botlog)
            findings = collect_findings(documents, elements, stuck)
        page = render_report(
            arguments.map, documents, ranges, _descriptions(registry), plans, targets=target_rows, findings=findings
        )
        target = arguments.out / arguments.map / REPORT_FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(page, encoding="utf-8")
    except (AnalyzeError, PlanError, BuiltReportError, *INPUT_ERRORS, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    print(target)
    return 0


def _index(arguments: argparse.Namespace, registry: Registry) -> int:
    try:
        ranges = _read_ranges(arguments.ranges)
        documents = {name: load_documents(arguments.analyzed, name) for name in ranges["maps"]}  # ty: ignore[not-iterable]
        page = render_index(documents, ranges, _descriptions(registry))
        target = arguments.out / INDEX_FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(page, encoding="utf-8")
    except (AnalyzeError, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    print(target)
    return 0


def _add_run_parser(corpus_commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    run_parser = corpus_commands.add_parser(
        "run",
        help="run every analyzer, the corpus metrics, plan views and reports on the corpus",
        description=(
            "Run every analyzer on every corpus map, then the corpus metrics, the plan views and the reports, "
            "into one folder: analyze/, metrics.json, plan/ and report/ (with index.html). "
            "Maps run in parallel worker processes. Prints the time spent per analyzer."
        ),
    )
    run_parser.add_argument(
        "--jobs", type=int, default=DEFAULT_JOBS, help=f"worker processes (default: {DEFAULT_JOBS})"
    )
    run_parser.add_argument(
        "--out", type=Path, default=DEFAULT_RUN_OUT, help=f"output folder (default: {DEFAULT_RUN_OUT})"
    )
    run_parser.add_argument(
        "--corpus", type=Path, help=f"the corpus directory (default: ${CORPUS_ENV}, else {DEFAULT_CORPUS})"
    )
    run_parser.add_argument("--maps", nargs="+", metavar="MAP", help="run only these maps (default: all)")
    run_parser.add_argument(
        "--no-cache",
        action="store_true",
        help="neither read nor write the analyzer output cache (also: MAPGEN_NO_CACHE=1)",
    )
    run_parser.set_defaults(handler=_corpus_run)


def _add_botlog_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]", analyzers: Registry) -> None:
    botlog = commands.add_parser(
        "botlog",
        help="turn a dedicated-server bot log into events in map coordinates",
        description=(
            "Read a server log and write kills, deaths, stuck events and round results as JSON, each with the "
            "stage it happened in. Stages come from <log>.stages when it exists (one 'HH:MM:SS stage N' line "
            "per stage start); otherwise each event goes to the stage with the nearest objective. The kill line "
            "has only the victim's position, so killer_position is null. Lines that do not parse are counted "
            "in skipped_lines. The file works with `mapgen plan --events`."
        ),
    )
    botlog.add_argument("log", type=Path, help="the server log")
    botlog.add_argument("map", help="the corpus map the log was played on, for example ministry_coop")
    botlog.add_argument(
        "--out", type=Path, default=DEFAULT_BOTLOG_OUT, help=f"output file (default: {DEFAULT_BOTLOG_OUT})"
    )
    botlog.add_argument(
        "--corpus", type=Path, help=f"the corpus directory (default: ${CORPUS_ENV}, else {DEFAULT_CORPUS})"
    )
    botlog.add_argument("--nav", type=Path, help="a nav file to read instead of the corpus map's nav")
    botlog.add_argument(
        "--telemetry",
        type=Path,
        nargs="+",
        default=[],
        help="telemetry-<round>.jsonl files: adds movement heat (64-unit cells) for `mapgen plan --events`",
    )
    botlog.set_defaults(handler=lambda arguments: _botlog(arguments, analyzers))


def _add_stuck_episodes_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    parser = commands.add_parser(
        "stuck-episodes",
        help="count stuck lines and stuck episodes in round server logs",
        description=(
            "Read the server.log of each round (server.log, server-2.log, server-3.log of a build folder) and "
            "print, for each file and in total, the stuck log lines and the stuck episodes. Use it to recompute "
            "a stock baseline as episodes."
        ),
    )
    parser.add_argument("logs", type=Path, nargs="+", help="round server logs")
    parser.set_defaults(handler=_stuck_episodes)


def _add_build_commands(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    spec = commands.add_parser("spec", help="work with map specs")
    spec_commands = spec.add_subparsers(dest="spec_command", required=True, metavar="COMMAND")
    lint_parser = spec_commands.add_parser(
        "lint",
        help="check a map spec before any geometry exists",
        description=(
            "Check a map spec file. Prints a JSON document of findings on stdout, each with the spec IDs involved, "
            "and the same findings as text on stderr. Exits 1 on any finding."
        ),
    )
    lint_parser.add_argument("spec", type=Path, help="the spec YAML file")
    lint_parser.set_defaults(handler=_spec_lint)
    brief = commands.add_parser("brief", help="work with generation briefs")
    brief_commands = brief.add_subparsers(dest="brief_command", required=True, metavar="COMMAND")
    brief_new = brief_commands.add_parser(
        "new",
        help="write a brief from a seed",
        description="Write a brief for a seed. The same seed gives the same brief. Prints it, or writes it to --out.",
    )
    brief_new.add_argument("--seed", type=int, required=True, help="the seed, from 1 to 2147483647")
    brief_new.add_argument("--out", type=Path, default=None, help="write the brief to this file")
    brief_new.set_defaults(handler=_brief_new)
    _add_generate_parser(commands)
    _add_gate_parser(commands)
    _add_build_command(commands)


def _add_gate_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    parser = commands.add_parser(
        "gate",
        help="generate maps from consecutive briefs and keep the streak",
        description=(
            "Draw briefs from consecutive seeds, run the generate loop on each and keep the streak of passing "
            f"maps in <out>/{STREAK_FILE}. A failure resets the streak. Stops when the streak reaches --target, "
            "after --max-maps maps, or on an error (which leaves the streak as it was; the seed runs again on "
            "the next call). Starts a new streak when the code, prompts, model or baselines changed. "
            "Exits 0 when the gate passes."
        ),
    )
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_GATE_OUT, help=f"records folder (default: {DEFAULT_GATE_OUT})"
    )
    parser.add_argument("--from-seed", type=int, default=None, help="first seed to run (default: after the last one)")
    parser.add_argument("--target", type=int, default=TARGET, help=f"streak that passes the gate (default: {TARGET})")
    parser.add_argument("--max-maps", type=int, default=100, help="most maps for one call (default: 100)")
    parser.add_argument("--parallel", type=int, default=5, help="seeds to run at once (default: 5)")
    _add_llm_option(parser)
    parser.add_argument("--max-revisions", type=int, default=DEFAULT_MAX_REVISIONS, help="most Builder outputs per map")
    parser.add_argument(
        "--baselines", type=Path, default=DEFAULT_BASELINES, help=f"stuck-rate baselines (default: {DEFAULT_BASELINES})"
    )
    parser.add_argument("--round-minutes", type=int, default=15, help="game minutes per bot round (default: 15)")
    parser.add_argument("--timescale", type=int, default=4, help="engine time scale of the rounds (default: 4)")
    parser.add_argument("--wait-minutes", type=float, default=240.0, help="longest wait per build (default: 240)")
    _add_sim_options(parser)
    parser.set_defaults(handler=_gate)


def _add_generate_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    parser = commands.add_parser(
        "generate",
        help="turn a brief into a checked map with the LLM and the build service",
        description=(
            "Run the generate loop for a brief: the Director writes a layout plan, the Builder writes the spec, "
            "the solvers, lint, the build service and the critics check it, up to --max-revisions times. "
            "Writes every prompt, answer, spec, build summary and the findings to <out>/<map>/. "
            "Exits 0 when the map passes, 1 when it fails or the run ends with an error."
        ),
    )
    parser.add_argument("brief", type=Path, help="the brief YAML file")
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_GENERATE_OUT, help=f"records folder (default: {DEFAULT_GENERATE_OUT})"
    )
    parser.add_argument("--force", action="store_true", help="replace <out>/<map>/ when it exists")
    parser.add_argument(
        "--max-revisions",
        type=int,
        default=DEFAULT_MAX_REVISIONS,
        help=f"most Builder outputs for one run (default: {DEFAULT_MAX_REVISIONS})",
    )
    parser.add_argument(
        "--replay", type=Path, help="replay a recorded transcript.json instead of calling the LLM and building"
    )
    parser.add_argument(
        "--baselines", type=Path, default=DEFAULT_BASELINES, help=f"stuck-rate baselines (default: {DEFAULT_BASELINES})"
    )
    parser.add_argument("--round-minutes", type=int, default=15, help="game minutes per bot round (default: 15)")
    parser.add_argument("--timescale", type=int, default=4, help="engine time scale of the rounds (default: 4)")
    parser.add_argument("--wait-minutes", type=float, default=240.0, help="longest wait per build (default: 240)")
    _add_llm_option(parser)
    _add_sim_options(parser)
    parser.set_defaults(handler=_generate)


def _add_build_command(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    build = commands.add_parser(
        "build",
        help="write the VMF for a map spec",
        description="Lint a map spec, then write DIR/mg_<name>_coop.vmf and its spec-ID map.",
    )
    build.add_argument("spec", type=Path, help="the spec YAML file")
    build.add_argument("--out", type=Path, required=True, help="the output folder")
    build.set_defaults(handler=_build)
    _add_remote_build_parser(commands)
    _add_validate_parser(commands)
    _add_nav_compare_parser(commands)
    _add_bot_idle_parser(commands)
    _add_spawn_stay_parser(commands)
    _add_theater_upgrades_parser(commands)
    _add_theater_records_parser(commands)
    _add_theater_values_parser(commands)
    _add_trace_parser(commands)
    _add_bot_reaction_parser(commands)


def _add_remote_build_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    remote = commands.add_parser(
        "remote-build",
        help="build a map spec on the build service and download the result",
        description=(
            "Lint and build a map spec, send it to the build service (MAPGEN_BUILD_URL, MAPGEN_BUILD_TOKEN), "
            "wait for the build and download its files into DIR. A failed build still downloads its summary "
            "and logs, then the command prints the failure and exits 1."
        ),
    )
    remote.add_argument("spec", type=Path, help="the spec YAML file")
    remote.add_argument("--out", type=Path, required=True, help="the folder to download into")
    remote.add_argument("--rounds", type=int, default=3, choices=[1, 2, 3], help="bot rounds to play (default 3)")
    remote.add_argument("--round-minutes", type=int, default=15, help="minutes of each round, 5 to 30 (default 15)")
    remote.add_argument(
        "--timescale", type=int, default=4, choices=range(1, 17), help="engine time scale, 1 to 16 (default 4)"
    )
    remote.add_argument(
        "--tickrate", type=int, default=None, choices=range(16, 67), help="server tick rate, 16 to 66 (default: none)"
    )
    remote.add_argument("--bots-per-team", type=int, default=None, help="bots on each team (service default 6)")
    remote.add_argument(
        "--insurgent-bots", type=int, default=None, help="Insurgent bots, when not --bots-per-team of them"
    )
    remote.add_argument(
        "--objective-check",
        action="store_true",
        help="complete each stage's objective by console command before the rounds and record whether spawns moved",
    )
    remote.add_argument(
        "--director",
        action="store_true",
        help="load the mapgen_director plugin, which steers Security bots to the active objective (default off)",
    )
    remote.add_argument(
        "--director-wave-seconds",
        type=int,
        default=DIRECTOR_WAVE_SECONDS,
        choices=range(DIRECTOR_WAVE_SECONDS_MIN, DIRECTOR_WAVE_SECONDS_MAX + 1),
        metavar=f"{{{DIRECTOR_WAVE_SECONDS_MIN}..{DIRECTOR_WAVE_SECONDS_MAX}}}",
        help=f"with --director, game seconds between waves that respawn dead Security bots "
        f"(default {DIRECTOR_WAVE_SECONDS})",
    )
    remote.add_argument(
        "--director-cache-range",
        type=int,
        default=DIRECTOR_CACHE_RANGE,
        choices=range(DIRECTOR_CACHE_RANGE_MIN, DIRECTOR_CACHE_RANGE_MAX + 1),
        metavar=f"{{{DIRECTOR_CACHE_RANGE_MIN}..{DIRECTOR_CACHE_RANGE_MAX}}}",
        help=f"with --director, units from the active cache within which a Security bot plants a charge "
        f"(default {DIRECTOR_CACHE_RANGE})",
    )
    remote.add_argument(
        "--director-cache-seconds",
        type=int,
        default=DIRECTOR_CACHE_SECONDS,
        choices=range(DIRECTOR_CACHE_SECONDS_MIN, DIRECTOR_CACHE_SECONDS_MAX + 1),
        metavar=f"{{{DIRECTOR_CACHE_SECONDS_MIN}..{DIRECTOR_CACHE_SECONDS_MAX}}}",
        help=f"with --director, game seconds a Security bot stays near the active cache before its charge "
        f"destroys it (default {DIRECTOR_CACHE_SECONDS})",
    )
    remote.add_argument(
        "--director-security-bots",
        type=int,
        default=DIRECTOR_SECURITY_BOTS,
        choices=range(DIRECTOR_SECURITY_BOTS_MIN, DIRECTOR_SECURITY_BOTS_MAX + 1),
        metavar=f"{{{DIRECTOR_SECURITY_BOTS_MIN}..{DIRECTOR_SECURITY_BOTS_MAX}}}",
        help=f"with --director, how many Security bots play the round (default {DIRECTOR_SECURITY_BOTS})",
    )
    remote.add_argument(
        "--puppets-insurgent",
        type=int,
        default=0,
        choices=range(0, PUPPETS_MAX + 1),
        metavar=f"{{0..{PUPPETS_MAX}}}",
        help="Insurgent puppet players; the Insurgent bots fill the other places of --bots-per-team (default 0)",
    )
    remote.add_argument(
        "--puppets",
        type=int,
        default=0,
        choices=range(0, PUPPETS_MAX + 1),
        metavar=f"{{0..{PUPPETS_MAX}}}",
        help="Security puppet players that the puppet brain drives; they replace the Security bots (default 0)",
    )
    remote.add_argument(
        "--no-puppet-fire",
        action="store_true",
        help="with --puppets, the puppets walk their route but never fire",
    )
    remote.add_argument(
        "--puppet-hold",
        action="store_true",
        help="with --puppets, the puppets stay where they spawn and never fire",
    )
    remote.add_argument(
        "--no-puppet-rack",
        action="store_true",
        help="with --puppets, the puppets move out after a spawn or a resupply without racking their firearms",
    )
    remote.add_argument(
        "--no-puppet-charges",
        action="store_true",
        help="with --puppets, no stand-in charge at a cache: only the explosives of the puppets damage it",
    )
    remote.add_argument(
        "--puppet-intents",
        action="store_true",
        help="with --puppets, the brain sends level-0 intents of the layered skills, which the plugin runs every tick",
    )
    remote.add_argument(
        "--puppet-strategy",
        type=Path,
        default=None,
        metavar="GENOME",
        help=(
            "with --puppets, replay this attackers' genome (a `strategy-N.genome.json` of `mapgen sim confirm plan`) "
            "through the layered skills; it implies --puppet-intents"
        ),
    )
    remote.add_argument(
        "--puppet-model",
        default=None,
        metavar="NAME",
        help="with --puppets, this saved model of the simulator's core plays the puppets; "
        "the service must hold it in its folder of models",
    )
    remote.add_argument(
        "--puppet-model-aim-spread",
        type=float,
        default=0.0,
        metavar="DEGREES",
        help="with --puppet-model, the aim error of its puppets; 0, the default, is that of its training",
    )
    remote.add_argument(
        "--puppet-model-exam-order",
        action="store_true",
        help="for test matches: with --puppet-model of a level 0 alone, its puppets get the order of the 8v8 exam",
    )
    remote.add_argument("--vmf", type=Path, default=None, help="send this VMF instead of the built one (tests only)")
    remote.add_argument("--wait-minutes", type=float, default=240.0, help="give up waiting after this long")
    remote.set_defaults(handler=_remote_build)


def _sim_map(arguments: argparse.Namespace) -> int:
    from mapgen.sim import jaxcache  # noqa: PLC0415 - lazy JAX import

    jaxcache.configure()
    try:
        sim = build_sim_map(arguments.bsp)
        target = write_sim_map(sim, arguments.out or sim_cache_dir())
    except (SimMapError, *INPUT_ERRORS, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    print(f"mapgen: {sim.map_name}: {sim.inferred_link_count} inferred walk links", file=sys.stderr)
    print(target)
    return 0


def _bench_tables(map_path: Path, sim: SimMap, bsp: Path | None) -> ExplosiveTables:
    """The map's explosive tables: read from beside the map, or built from the BSP and saved there."""
    path = tables_path(map_path)
    if path.exists():
        return read_tables(path, sim)
    if bsp is None:
        raise SimMapError(f"{path} does not exist; give --bsp to build the explosive tables")
    tables = build_tables(sim, sim.collision_mesh())
    write_tables(tables, path)
    return tables


def _on_mesh(scenario: Scenario, map_path: Path, bsp: Path | None, *, allow_stale: bool = False) -> Scenario:
    """The scenario on the map's collision mesh, or as it is, with a warning, when there is no mesh."""
    mesh = sim_play.played_mesh(scenario.sim_map, map_path, bsp, allow_stale=allow_stale)
    if mesh is None:
        print(
            f"mapgen: warning: {scenario.sim_map.map_name} has no collision mesh, so walls do not stop the bots and "
            "a fall costs no health; pass --bsp to load it",
            file=sys.stderr,
        )
        return scenario
    print(f"mapgen: {scenario.sim_map.map_name}: preparing the collision mesh", file=sys.stderr, flush=True)
    return sim_play.with_mesh(scenario, mesh, map_path.parent)


def _sim_bench(arguments: argparse.Namespace) -> int:
    try:
        if arguments.sweep_batch is None:
            sizes: list[int] = []
        elif arguments.sweep_batch:
            sizes = [int(part) for part in arguments.sweep_batch.split(",")]
        else:
            sizes = list(default_sweep(arguments.backend))
        sim = read_sim_map(arguments.sim_map, arguments.bsp)
        if sim.ray_visibility is None and arguments.bsp is not None:
            sim = sim.with_ray_visibility(sim.collision_mesh())
            write_sim_map(sim, arguments.sim_map.parent)
        scenario = objective_scenario(sim, arguments.agents, arguments.agents, time_limit=arguments.time_limit)
        scenario = _on_mesh(scenario, arguments.sim_map, arguments.bsp, allow_stale=arguments.allow_stale_export)
        data = benchmark_bytes(
            scenario,
            arguments.backend,
            seed=arguments.seed,
            rounds=arguments.rounds,
            batch_size=arguments.batch_size,
            sweep=sizes,
            explosive_tables=_bench_tables(arguments.sim_map, sim, arguments.bsp) if arguments.explosives else None,
        )
        if arguments.out is None:
            sys.stdout.write(data.decode("utf-8"))
        else:
            arguments.out.write_bytes(data)
            print(arguments.out)
    except (WorkloadError, SimMapError, ValueError, *INPUT_ERRORS, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    return 0


def _record_base(out: Path | None, replay: Path | None) -> Path | None:
    """Record files go beside the summary (or, without one, the replay) and share its name."""
    target = out if out is not None else replay
    return None if target is None else target.with_suffix("")


def _sim_play(arguments: argparse.Namespace) -> int:
    try:
        sim = read_sim_map(arguments.sim_map, arguments.bsp)
        if sim.ray_visibility is None and arguments.bsp is not None:
            sim = sim.with_ray_visibility(sim.collision_mesh())
            write_sim_map(sim, arguments.sim_map.parent)
        scenario = objective_scenario(sim, arguments.agents, arguments.agents, time_limit=arguments.time_limit)
        scenario = _on_mesh(scenario, arguments.sim_map, arguments.bsp, allow_stale=arguments.allow_stale_export)
        data = sim_play.run(
            scenario,
            seed=sim_play.draw_seed() if arguments.seed is None else arguments.seed,
            rounds=arguments.rounds,
            rounds_file=None if arguments.out is None else arguments.out.with_suffix(".npz"),
            record_rounds=arguments.record_rounds,
            record_base=_record_base(arguments.out, arguments.replay),
            replay=arguments.replay,
            size=arguments.size,
            step=arguments.step,
            record_flagged_max=arguments.record_flagged_max,
        )
        if arguments.out is None:
            sys.stdout.write(data.decode("utf-8"))
        else:
            arguments.out.write_bytes(data)
            print(arguments.out)
    except (WorkloadError, SimMapError, ValueError, *INPUT_ERRORS, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    return 0


def _sim_render(arguments: argparse.Namespace) -> int:
    from mapgen.sim import render  # noqa: PLC0415

    try:
        if (arguments.all is None) != (arguments.out is not None or bool(arguments.records)):
            raise WorkloadError("give record files and --out, or --all FOLDER")
        if arguments.all is None and (arguments.out is None or not arguments.records):
            raise WorkloadError("give the record files and the video file with --out")
        render.check_video_suffix(arguments.out if arguments.all is None else Path(f"x{arguments.format}"))
        sim = read_sim_map(arguments.sim_map, None)
        if arguments.all is None:
            jobs = [render.RenderJob(arguments.records, arguments.out)]
        else:
            files = sorted(arguments.all.glob("*.round-*.npz"))
            if not files:
                raise WorkloadError(f"no record files (*.round-N.npz) in {arguments.all}")
            jobs = [render.RenderJob([f], f.with_suffix(arguments.format)) for f in files]
        render.render_jobs(jobs, sim, size=arguments.size, step=arguments.step, workers=arguments.workers)
        for job in jobs:
            print(job.video)
    except (WorkloadError, SimMapError, ValueError, *INPUT_ERRORS, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    return 0


def _sim_calibrate_core(arguments: argparse.Namespace) -> int:
    """Dispatch `mapgen sim calibrate` onto the unified GPU core calibrator."""
    from mapgen.sim.core.calibrator import (  # noqa: PLC0415
        MapSpecSource,
        OptimizerKind,
        calibrate_maps_gpu,
        discover_map_paths_from_cache,
        load_engine_dataset,
        read_cache_num_stages,
    )
    from mapgen.sim.core.map_bridge import MapSpec, map_spec_from_simmap  # noqa: PLC0415

    def _lazy_input_loader(item: MapInput) -> Callable[[], MapSpec]:
        def _load() -> MapSpec:
            return map_spec_from_simmap(
                item.sim_map,
                num_agents=max(2, item.attackers + item.defenders),
            )

        return _load

    try:
        if getattr(arguments, "sim_cache", None) is not None:
            map_paths = discover_map_paths_from_cache(arguments.sim_cache)
            num_stages_by_map = read_cache_num_stages(map_paths)
            map_sources: Mapping[str, MapSpecSource] = map_paths
        else:
            inputs = load_inputs(arguments.engine_dir, arguments.corpus or default_corpus_dir())
            num_stages_by_map = {item.name: max(len(item.sim_map.stages), 1) for item in inputs}
            map_sources = {item.name: _lazy_input_loader(item) for item in inputs}
        engine_stats = load_engine_dataset(
            arguments.engine_dir,
            list(map_sources),
            num_stages_by_map=num_stages_by_map,
        )
        core_opt: OptimizerKind = "sep_cma" if arguments.optimizer in ("sep_cmaes", "sep_cma") else "cma"
        generations = 8 if arguments.max_iterations is None else int(arguments.max_iterations)
        report = calibrate_maps_gpu(
            map_sources,
            engine_stats,
            held_out_count=arguments.held_out,
            split_seed=arguments.split_seed,
            optimizer=core_opt,
            generations=generations,
            popsize=arguments.population,
            batch_size=max(1, int(arguments.fit_rounds)),
            seed=arguments.seed,
            fit_maps_at_once=arguments.fit_maps_at_once,
            out_path=arguments.out,
        )
    except (CalibrationError, ValueError, *INPUT_ERRORS, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    print(arguments.out)
    print(f"mapgen: the fit took {report['elapsed_seconds']:.1f} s", file=sys.stderr)
    return 0


def _sim_calibrate(arguments: argparse.Namespace) -> int:  # noqa: PLR0911
    if arguments.status is not None:
        return _sim_calibrate_status(arguments)
    if arguments.engine_dir is None:
        print("mapgen: calibrate needs ENGINE_DIR (or --status REPORT)", file=sys.stderr)
        return 2
    if arguments.refit is not None:
        try:
            report = json.loads(arguments.refit.read_text(encoding="utf-8"))
            recorded = report.get("inputs") if isinstance(report, dict) else None
            rebaseline = mismatched_maps(recorded, read_baselines(arguments.engine_dir))
        except (*INPUT_ERRORS, OSError) as error:
            print(f"mapgen: {error}", file=sys.stderr)
            return 2
        if rebaseline:
            sys.stdout.buffer.write(dumps({"schema": REFIT_SCHEMA, "refit": False, "rebaseline": rebaseline}))
            return 1
    if arguments.neutral and (arguments.fit_from is not None or arguments.warm_start is not None):
        print("mapgen: --neutral cannot be used with --fit-from or --warm-start", file=sys.stderr)
        return 2
    if getattr(arguments, "sim_backend", "core") == "core":
        return _sim_calibrate_core(arguments)
    # Before the first JAX call: XLA reads its flags when the backend starts. Only the fit command sets them,
    # so other runs and tests keep their compile cache keys.
    set_parallel_codegen()
    print(f"calibrate: {command_buffer_line(os.environ)}", file=sys.stderr)
    set_command_buffers()
    try:
        warm = json.loads(arguments.warm_start.read_text(encoding="utf-8")) if arguments.warm_start else None
        fit_from = read_fit(json.loads(arguments.fit_from.read_text(encoding="utf-8"))) if arguments.fit_from else None
        inputs = load_inputs(arguments.engine_dir, arguments.corpus or default_corpus_dir())
        if arguments.measure_noise is not None:
            return _sim_measure_noise(arguments, inputs, warm)
        timing: dict[str, float] = {}
        document = calibrate_maps(
            inputs,
            seed=arguments.seed,
            split_seed=arguments.split_seed,
            held_out=arguments.held_out,
            rounds=arguments.rounds,
            fit_rounds=arguments.fit_rounds,
            max_iterations=arguments.max_iterations,
            population=arguments.population,
            warm_start=warm,
            confirmation=calibration_input([read_report(p) for p in arguments.confirmation])
            if arguments.confirmation
            else None,
            fit_concurrency=arguments.fit_maps_at_once,
            timing=timing,
            grouped_fit=arguments.grouped_fit,
            fit_from=fit_from,
            neutral=arguments.neutral,
            optimizer=arguments.optimizer,
            on_fit=lambda fit: write_fit(fit, fit_path(arguments.out)),
        )
        write_report(document, arguments.out)
        write_timing(timing, arguments.out)
    except (CalibrationError, ValueError, *INPUT_ERRORS, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    print(arguments.out)
    print(f"mapgen: the fit took {timing['fit_seconds']:.1f} s", file=sys.stderr)
    if document["suspect"]:
        print(
            f"mapgen: the simulated rounds are suspect, so the report has no τ: {document['suspect_maps']}",
            file=sys.stderr,
        )
    return 0


def _sim_smoke(arguments: argparse.Namespace) -> int:
    from mapgen.sim.smoke import (  # noqa: PLC0415
        DEFAULT_PEAK_MIB,
        DEFAULT_WALL_SECONDS,
        MEMORY_ENV,
        WALL_ENV,
        SmokeError,
        default_fixtures,
        run_smoke,
    )

    try:
        wall = arguments.wall_seconds or float(os.environ.get(WALL_ENV) or DEFAULT_WALL_SECONDS)
        peak = arguments.peak_mib or float(os.environ.get(MEMORY_ENV) or DEFAULT_PEAK_MIB)
        result = run_smoke(arguments.fixtures or default_fixtures(), wall, peak)
    except (SmokeError, ValueError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 2
    for failure in result.failures:
        print(f"mapgen: smoke test failed: {failure}", file=sys.stderr)
    device = "" if result.device_peak_mib is None else f", device peak {result.device_peak_mib:.0f} MiB"
    gap = (
        "" if result.setup_seconds is None else f", {result.setup_seconds:.1f} s from baselines loaded to first compile"
    )
    print(
        f"smoke {'passed' if result.passed else 'FAILED'}: {result.wall_seconds:.1f} s of {wall:.0f} s, "
        f"peak {result.peak_mib:.0f} MiB of {peak:.0f} MiB{device}{gap}"
    )
    return 0 if result.passed else 1


def _sim_calibrate_timing(arguments: argparse.Namespace) -> int:
    """Time one grouped fit evaluation at each --fit-rounds value and print the timing JSON."""
    if any(r < 1 for r in arguments.fit_rounds) or arguments.population < 1:
        print("mapgen: --fit-rounds and --population need values of at least 1", file=sys.stderr)
        return 2
    # Before the first JAX call: XLA reads its flags when the backend starts.
    set_parallel_codegen()
    set_timing_command_buffers(not arguments.no_command_buffers)
    try:
        inputs = load_inputs(arguments.engine_dir, arguments.corpus or default_corpus_dir())
        maps = timing_fit_maps(inputs, split_seed=arguments.split_seed, held_out=arguments.held_out)
        document = time_grouped_fit(
            maps,
            fit_rounds=arguments.fit_rounds,
            population=arguments.population,
            seed=arguments.seed,
            per_map=arguments.per_map,
            command_buffers=not arguments.no_command_buffers,
        )
    except (CalibrationError, *INPUT_ERRORS, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    if arguments.out is None:
        sys.stdout.buffer.write(dumps(document))
    else:
        arguments.out.write_bytes(dumps(document))
        print(arguments.out)
    return 0


def _sim_measure_noise(arguments: argparse.Namespace, inputs: list[MapInput], warm: object | None) -> int:
    """Score one candidate with several seeds at each of `--noise-rounds`; write the JSON to `--out`."""
    try:
        rounds = [int(v) for v in arguments.noise_rounds.split(",")]
    except ValueError:
        print(f"mapgen: --noise-rounds must be integers separated by commas: {arguments.noise_rounds}", file=sys.stderr)
        return 2
    seconds: dict[int, float] = {}
    document = measure_fit_noise(
        inputs,
        rounds=rounds,
        repeats=arguments.measure_noise,
        seed=arguments.seed,
        split_seed=arguments.split_seed,
        held_out=arguments.held_out,
        warm_start=warm,
        fit_concurrency=arguments.fit_maps_at_once,
        seconds=seconds,
    )
    write_report(document, arguments.out)
    write_timing({f"rounds_{n}_seconds": v for n, v in seconds.items()}, arguments.out)
    print(arguments.out)
    return 0


def _sim_calibrate_status(arguments: argparse.Namespace) -> int:
    """Name the inputs of a calibration report that have changed; exit 1 when there is one."""
    try:
        report = json.loads(arguments.status.read_text(encoding="utf-8"))
        current = current_simulator_inputs()
        if arguments.engine_dir is not None:
            found = read_baselines(arguments.engine_dir)
            current["maps"] = sorted(found)
            current["baselines"] = found
        recorded = report.get("inputs") if isinstance(report, dict) else None
        changed = stale_inputs(recorded, current)
    except (*INPUT_ERRORS, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 2
    sys.stdout.buffer.write(dumps({"schema": STATUS_SCHEMA, "stale": bool(changed), "changed": changed}))
    return 1 if changed else 0


def _sim_confirm_plan(arguments: argparse.Namespace) -> int:
    try:
        archive = json.loads(arguments.archive.read_text(encoding="utf-8"))
        paths = sim_confirm.write_plan(sim_confirm.plan(archive, arguments.map, arguments.count), arguments.out)
    except (sim_confirm.ConfirmError, *INPUT_ERRORS, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    for path in paths:
        print(path)
    return 0


def _sim_confirm_report(arguments: argparse.Namespace) -> int:
    try:
        if (arguments.stock is None) == (arguments.bsp is None):
            raise sim_confirm.ConfirmError("give the map with exactly one of --stock and --bsp")
        item = sim_evolve.load_maps(
            arguments.cache or sim_cache_dir(),
            arguments.corpus or default_corpus_dir(),
            [arguments.stock] if arguments.stock else [],
            [arguments.bsp] if arguments.bsp else [],
        )[0]
        document = sim_confirm.report(
            json.loads(arguments.plan.read_text(encoding="utf-8")),
            item,
            arguments.engine_dir,
            rounds=arguments.rounds,
            seed=arguments.seed,
        )
        arguments.out.parent.mkdir(parents=True, exist_ok=True)
        arguments.out.write_bytes(dumps(document))
    except (sim_confirm.ConfirmError, sim_evolve.EvolveError, *INPUT_ERRORS, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    print(arguments.out)
    for run in document["disagreements"]:
        print(f"disagreement: {run}")
    return 0


def _sim_evolve(arguments: argparse.Namespace) -> int:
    try:
        maps = sim_evolve.load_maps(
            arguments.cache or sim_cache_dir(),
            arguments.corpus or default_corpus_dir(),
            arguments.stock,
            arguments.map,
        )
        settings = sim_evolve.EvolveSettings(
            seed=arguments.seed,
            population=arguments.population,
            generations=arguments.generations,
            opponents=arguments.opponents,
            rounds=arguments.rounds,
        )
        paths = sim_evolve.write_documents(sim_evolve.evolve(maps, settings), arguments.out)
    except (sim_evolve.EvolveError, *INPUT_ERRORS, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    for path in paths:
        print(path)
    return 0


def _sim_thresholds(arguments: argparse.Namespace) -> int:
    try:
        report = json.loads(arguments.report.read_text(encoding="utf-8"))
        vector = [float(p["fitted"]) for p in report["fit"]["parameters"]]
        corpus = arguments.corpus or default_corpus_dir()
        bsps = [corpus / n / f"{n}.bsp" for n in sorted(p.name for p in corpus.iterdir() if p.is_dir())]
        document = thresholds_from_corpus([b for b in bsps if b.is_file()], vector, rounds=arguments.rounds)
        if isinstance(report.get("inputs"), dict):
            document["calibration_inputs"] = report["inputs"]
        arguments.out.parent.mkdir(parents=True, exist_ok=True)
        arguments.out.write_bytes(dumps(document))
    except (ScreenError, *INPUT_ERRORS, OSError, KeyError, TypeError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    print(arguments.out)
    return 0


def _add_allow_stale_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--allow-stale-export",
        action="store_true",
        help="read exported map files that other code wrote (for a measurement; training and exams refuse them)",
    )


def _sim_export_regions(arguments: argparse.Namespace) -> int:
    from mapgen.workerpool import keep_little_heap  # noqa: PLC0415

    keep_little_heap()
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")
    default_export_xla_flags()
    corpus = arguments.corpus if arguments.corpus is not None else default_corpus_dir()
    outside = arguments.map or []
    # Maps given by path alone export only themselves; the stock maps are the default without either option.
    names = arguments.maps if arguments.maps else ([] if outside else sim_regions.STOCK_MAPS)
    export_log = logging.getLogger("mapgen.export")
    export_log.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stderr)
    export_log.addHandler(handler)
    try:
        written = sim_regions.export_sources(
            corpus,
            arguments.out,
            names,
            maps=outside,
            hull_links=not arguments.no_hull_links,
            jobs=arguments.jobs,
            map_workers=arguments.map_workers,
            game_dir=arguments.game_dir,
            missing_models=arguments.allow_missing_models,
        )
    except (sim_regions.RegionError, SimMapError, *INPUT_ERRORS, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    finally:
        export_log.removeHandler(handler)
    for path in written:
        print(path)
    return 0


def _add_export_regions_parser(sim_commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    parser = sim_commands.add_parser(
        "export-regions",
        help="write the derived files the level-0 regions need, so a host without game files can train",
        description=(
            "For each stock map, write into --out the simulator map files and the collision mesh with the static "
            "props applied: everything the trainer's `region_files` key reads. The folder holds no BSP, nav, "
            "model or other game file, but its files are derived from game content: never commit or publish it. "
            "Prints the files written."
        ),
    )
    parser.add_argument("--corpus", type=Path, default=None, help="the corpus folder (default: the usual corpus)")
    parser.add_argument("--out", type=Path, required=True, help="the folder to write")
    parser.add_argument(
        "--game-dir",
        type=Path,
        default=None,
        help="the game install (the directory holding insurgency/): the collision mesh then holds the material "
        "of each face, read from its files. Without it every face is unknown",
    )
    parser.add_argument(
        "--maps", nargs="+", default=None, help="the corpus maps to export (default: the stock maps, unless --map)"
    )
    parser.add_argument(
        "--map",
        type=Path,
        action="append",
        default=None,
        metavar="BSP",
        help="a map that is not in the corpus: its .bsp, with its .nav and .txt next to it; the props' models "
        "come from --corpus. Its name is the file name without .bsp. Repeat for more maps",
    )
    parser.add_argument(
        "--no-hull-links",
        action="store_true",
        help="do not write the hull links (<map>.simhull.json): building them on the CPU takes minutes for each "
        "map. The first training run builds them (on the GPU) and keeps them in the folder. The map then gets no "
        "links out of the parts of its nav mesh that no walk leaves",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=None,
        metavar="N",
        help="export N maps at once (sharing one GPU/JAX process via worker threads when GPU is active, or "
        "one OS process each on CPU; default: 2 concurrent maps on GPU, or as many as the cores and free "
        "memory allow on CPU). The files are the same as with 1",
    )
    parser.add_argument(
        "--map-workers",
        type=int,
        default=None,
        metavar="N",
        help="export up to N maps concurrently in-process (overlapping CPU parsing/writing with serialized GPU "
        "kernels; defaults to 2 when GPU raytracing is active, otherwise follows --jobs). "
        "The files are the same as with 1",
    )
    parser.add_argument(
        "--allow-missing-models",
        action="store_true",
        help="export a map although the model of a solid prop is neither in the corpus nor in the map: the prop "
        "is then missing from the mesh (the export check names it). Without it the export stops before it builds",
    )
    parser.set_defaults(handler=_sim_export_regions)


def _sim_jump_links(arguments: argparse.Namespace) -> int:
    from mapgen.sim.jumplinks import build_jump_links  # noqa: PLC0415 - heavy import, only this command needs it

    try:
        for name in arguments.maps:
            print(build_jump_links(arguments.folder, name), flush=True)
    except (sim_regions.RegionError, SimMapError, *INPUT_ERRORS, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    return 0


def _add_jump_links_parser(sim_commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    parser = sim_commands.add_parser(
        "jump-links",
        help="build the links that only a jump passes, ahead of a run with the jump on",
        description=(
            "For each map, try every link that a walk does not pass with the measured jump and keep the result beside "
            "the exported map (<map>.jumplinks.json), where a run with `jumping: true` reads it. It takes minutes for "
            "each map. A map whose file is there and fits is skipped, so the command can be stopped and started "
            "again; the map it was working on starts over."
        ),
    )
    parser.add_argument("folder", type=Path, help="a folder `sim export-regions` wrote")
    parser.add_argument("--maps", nargs="+", default=sorted(sim_regions.STOCK_MAPS), help="default: the stock maps")
    parser.set_defaults(handler=_sim_jump_links)


def _sim_perf(arguments: argparse.Namespace) -> int:
    from mapgen.sim import perfbench, perfcompare  # noqa: PLC0415

    failures: list[str] = []
    try:
        if arguments.compare is None:
            measured = perfbench.run_all(arguments.only)
            print(perfbench.table(measured))
            document = perfbench.report(measured)
        else:
            benches = perfbench.select(arguments.only)
            commit = arguments.compare or perfcompare.baseline_commit()
            with perfcompare.checkout(commit) as baseline:
                results = perfcompare.compare(lambda: perfcompare.processes(baseline, perfcompare.ROOT), benches)
            print(perfcompare.table(results, commit))
            document = perfcompare.report(results, commit)
            failures = [perfcompare.failure(r, commit) for r in results if r.failed]
        if arguments.out is not None:
            arguments.out.write_bytes(perfbench.report_bytes(document))
    except (perfbench.PerfBenchError, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    for failure in failures:
        print(f"mapgen: perf gate: {failure}", file=sys.stderr)
    return 1 if failures else 0


def _add_bench_parser(sim_commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    bench = sim_commands.add_parser(
        "bench",
        help="time the simulator on the JAX core",
        description=(
            "Play ROUNDS rounds of the objective scenario (attackers walk to the active objective, defenders hold) "
            "of a simulator map in batches of --batch-size, and write the rounds per minute with the batch size, "
            "backend, device, thread count and library versions as JSON. With --sweep-batch it also times each "
            "batch size of the list, to show where the device saturates. The map needs the ray matrix "
            "(`mapgen sim map`). The timings differ from run to run."
        ),
    )
    bench.add_argument("sim_map", type=Path, help="the DIR/<name>.simmap.json of `mapgen sim map`")
    _add_allow_stale_argument(bench)
    bench.add_argument(
        "--bsp",
        type=Path,
        default=None,
        help="the compiled .bsp; when the map has no ray matrix yet it is computed from it and saved next to the map",
    )
    bench.add_argument(
        "--backend",
        choices=("jax", "gpu", "jax-gpu"),
        default="jax",
        help="the simulator core: jax (default; jax.default_backend() picks the device), or gpu to require CUDA",
    )
    bench.add_argument("--rounds", type=int, default=1000, help="rounds to time (rounded up to whole batches)")
    bench.add_argument("--batch-size", type=int, default=250, help="rounds stepped together")
    bench.add_argument(
        "--sweep-batch",
        nargs="?",
        const="",
        default=None,
        metavar="SIZES",
        help="also time each batch size of this comma list (default 1,4,16,64,256,1024; GPU 256,1024,4096,16384)",
    )
    bench.add_argument(
        "--explosives",
        action="store_true",
        help="also time the JAX core with and without explosives (needs the map's .simexp.npy tables)",
    )
    bench.add_argument("--agents", type=int, default=6, help="attackers, and defenders, in each round")
    bench.add_argument(
        "--time-limit",
        type=float,
        default=None,
        help="game seconds a round may last (default: the round clock decides)",
    )
    bench.add_argument("--seed", type=int, default=1)
    bench.add_argument("--out", type=Path, default=None, help="the JSON file (default: print to stdout)")
    bench.set_defaults(handler=_sim_bench)
    perf = sim_commands.add_parser(
        "perf",
        help="time each sim path on a small fixed workload, and gate the rates",
        description=(
            "Play a fixed, small workload for each sim path (the level-0 env, a level-1 round, a level-2 game and "
            "the three exams) 3 times and print the median rate of each with its unit. The rates differ from machine "
            "to machine and with its load. With --compare, play them in turns with another commit instead and exit "
            "with status 1 when one is more than 25%% slower here (the CI gate)."
        ),
    )
    perf.add_argument(
        "--only", action="append", default=[], metavar="NAME", help="run only this benchmark (repeatable)"
    )
    perf.add_argument(
        "--compare",
        nargs="?",
        const="",
        default=None,
        metavar="COMMIT",
        help="compare with this commit (default: the one in perf-baseline.json)",
    )
    perf.add_argument("--out", type=Path, default=None, help="also write the report JSON here")
    perf.set_defaults(handler=_sim_perf)


def _sim_net_latency(arguments: argparse.Namespace) -> int:
    if arguments.bots < 1 or arguments.repetitions < 1 or any(h < 1 for h in arguments.hidden):
        print("mapgen: --bots, --repetitions and --hidden must be at least 1", file=sys.stderr)
        return 2
    if arguments.cpu:
        from mapgen.sim import inferbench  # noqa: PLC0415

        inferbench.pin_cpu()
    from mapgen.sim import netlatency  # noqa: PLC0415

    for hidden in arguments.hidden:
        print(json.dumps(netlatency.latency(hidden, arguments.bots, arguments.repetitions), sort_keys=True), flush=True)
    return 0


def _add_net_latency_parser(sim_commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    parser = sim_commands.add_parser(
        "net-latency",
        help="time one forward pass of the level-0 network for a batch of bots at each width",
        description=(
            "For each --hidden width print one JSON line with the p50 and p99 in milliseconds of one jitted forward "
            "pass for --bots bots, including the copies to and from the device, on the device JAX picks (--cpu: "
            "the CPU, 2 threads). Writes no file."
        ),
    )
    parser.add_argument("--hidden", type=int, nargs="+", default=[64, 128, 256], help="the widths to time")
    parser.add_argument("--bots", type=int, default=50, help="the bots in one batch (default: 50)")
    parser.add_argument("--repetitions", type=int, default=500, help="timed calls per width (default: 500)")
    parser.add_argument("--cpu", action="store_true", help="pin JAX to the CPU with 2 threads")
    parser.set_defaults(handler=_sim_net_latency)


def _sim_infer_bench(arguments: argparse.Namespace) -> int:
    from mapgen.sim import inferbench  # noqa: PLC0415

    try:
        inferbench.pin_cpu()
        sim = read_sim_map(arguments.sim_map, None)
        report = inferbench.run(
            sim,
            repetitions=arguments.repetitions,
            budget_ms=arguments.budget_ms,
            team_size=arguments.team_size,
            loop_seconds=arguments.loop_seconds,
        )
        data = inferbench.report_bytes(report)
        if arguments.out is not None:
            arguments.out.write_bytes(data)
    except (inferbench.InferBenchError, SimMapError, *INPUT_ERRORS, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    print("\n".join(inferbench.summary_lines(report)))
    return 0 if report["within_budget"] else 1


def _train_curriculum(config: Path, run_dir: Path) -> str | None:
    """Run the curriculum or level-1 training that the config names and say how it ended; None for the plain stage."""
    from mapgen.sim import curriculum_run, trainer  # noqa: PLC0415

    curriculum = trainer.read_config(config).curriculum
    if curriculum == "level1":
        from mapgen.sim import level1run  # noqa: PLC0415

        result = level1run.train_level1(run_dir, config=config)
        return f"{'stopped' if result.stopped else 'trained'} in {run_dir}"
    if curriculum is None:
        return None
    run = curriculum_run.train_curriculum(run_dir, config=config)
    return f"{run.stopped or 'every stage ran'}; step {run.step} in {run_dir}"


def _sim_preflight(arguments: argparse.Namespace) -> int:
    from mapgen.sim import preflight  # noqa: PLC0415

    passed = preflight.run(arguments.run_dir)
    print(f"the checks {'passed' if passed else 'did not pass'}: {arguments.run_dir / preflight.RECORD_NAME}")
    return 0 if passed else 1


def _require_checks(run_dir: Path, curriculum: str | None) -> None:
    """Raises `TrainerError` when the run may not start. Names the guessed values that a run on a device trains with."""
    import jax  # noqa: PLC0415

    from mapgen.sim import preflight, trainer  # noqa: PLC0415

    backend = jax.default_backend()
    reason = preflight.refusal(run_dir, backend)
    if reason is not None:
        raise trainer.TrainerError(reason)
    if backend != "cpu":
        for line in preflight.placeholders(curriculum):
            print(f"placeholder {line}")


def _sim_train_core(arguments: argparse.Namespace, run_dir: Path) -> int:
    """Dispatch `mapgen sim train` onto the unified JAX core trainer."""
    from mapgen.sim import trainer  # noqa: PLC0415
    from mapgen.sim.core.train_runner import (  # noqa: PLC0415
        CoreLevel,
        core_config_from_train_config,
        train_level0_core,
        train_level1_core,
        train_level2_core,
    )

    try:
        cfg = trainer.read_config(arguments.config)
        _require_checks(run_dir, cfg.curriculum)
        level: CoreLevel
        if cfg.curriculum == "level1":
            level = "level1"
        elif cfg.curriculum == "level2":
            level = "level2"
        else:
            level = "level0"
        core_cfg = core_config_from_train_config(cfg, level=level)
        resume_from: Path | None = getattr(arguments, "resume", None)
        lower_ckpt: Path | None = getattr(arguments, "lower_checkpoint", None)
        l0_ckpt: Path | None = getattr(arguments, "l0_checkpoint", None)
        partial_ctrl_prob = float(getattr(arguments, "partial_control_prob", 0.0) or 0.0)
        core_cfg = dataclasses.replace(
            core_cfg,
            resume_from=resume_from if resume_from is not None else core_cfg.resume_from,
            lower_checkpoint=lower_ckpt,
            l0_checkpoint=l0_ckpt,
            partial_control_prob=partial_ctrl_prob,
        )
        sim_cache = getattr(arguments, "sim_cache", None)
        maps: list[Path] | None = None
        if sim_cache is not None:
            found = sorted(sim_cache.glob("*.simmap.json"))
            if not found:
                raise trainer.TrainerError(f"no *.simmap.json files found in {sim_cache}")
            maps = found
        if level == "level1":
            result = train_level1_core(maps, run_dir, core_cfg)
        elif level == "level2":
            result = train_level2_core(maps, run_dir, core_cfg)
        else:
            result = train_level0_core(maps, run_dir, core_cfg)
    except (trainer.TrainerError, *INPUT_ERRORS, ValueError, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1 if isinstance(error, OSError) else USAGE_ERROR
    print(f"trained to step {result.steps_completed} in {run_dir}")
    return 0


def _sim_train(arguments: argparse.Namespace) -> int:  # noqa: PLR0911
    from mapgen.sim import curriculum_trainer, trainer  # noqa: PLC0415

    if arguments.action == "end-stage":
        if arguments.run_dir is None or not arguments.run_dir.is_dir():
            print("mapgen: end-stage needs --run-dir, the run folder", file=sys.stderr)
            return 1
        path = curriculum_trainer.request_end_stage(arguments.run_dir, arguments.stage)
        print(f"requested: {path}; the stage ends at its next checkpoint")
        return 0
    if arguments.config is None:
        print("mapgen: train needs --config", file=sys.stderr)
        return USAGE_ERROR
    run_dir = arguments.run_dir if arguments.run_dir is not None else arguments.config.parent
    if getattr(arguments, "sim_backend", "core") == "core":
        return _sim_train_core(arguments, run_dir)
    try:
        _require_checks(run_dir, trainer.read_config(arguments.config).curriculum)
        message = _train_curriculum(arguments.config, run_dir)
        if message is not None:
            print(message)
            return 0
        step = trainer.train(run_dir, config=arguments.config)
    except (trainer.TrainerError, *INPUT_ERRORS, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        # trainer/run.sh never restarts on the input code: running again fails the same way.
        return 1 if isinstance(error, OSError) else USAGE_ERROR
    print(f"trained to step {step} in {run_dir}")
    return 0


def _add_train_parser(sim_commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    parser = sim_commands.add_parser(
        "train",
        help="train the policy or curriculum that the config names (level 0, 1 or 2) into a run folder",
        description=(
            "Train from config.yaml. The run folder (default: the folder of the config) gets the config, "
            "checkpoints, metrics.jsonl, exams.json and replays, and nothing outside it is written. Run it again "
            "to continue from the last checkpoint. SIGTERM stops with a checkpoint. The device is the one JAX picks."
        ),
    )
    parser.add_argument(
        "action",
        nargs="?",
        choices=("end-stage",),
        help="end-stage: end the stage the trainer is on at its next checkpoint, and go on to the next stage",
    )
    parser.add_argument("--config", type=Path, default=None, help="the run settings (config.yaml)")
    parser.add_argument("--run-dir", type=Path, default=None, help="the run folder (default: the folder of the config)")
    parser.add_argument("--stage", default=None, help="end-stage: only when this is the stage being trained")
    parser.add_argument(
        "--sim-backend",
        choices=("core", "legacy"),
        default="core",
        help="simulator backend: unified GPU core (default) or legacy simulator",
    )
    parser.add_argument(
        "--sim-cache",
        type=Path,
        default=None,
        help="directory of pre-exported *.simmap.json files for the core backend",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="checkpoint directory to resume core training from",
    )
    parser.add_argument(
        "--lower-checkpoint",
        type=Path,
        default=None,
        help="frozen lower-level checkpoint directory (L0 for L1 training, or L1/L0 for L2 commander training)",
    )
    parser.add_argument(
        "--l0-checkpoint",
        type=Path,
        default=None,
        help="optional frozen L0 checkpoint directory used beneath a frozen L1 checkpoint in L2 commander training",
    )
    parser.add_argument(
        "--partial-control-prob",
        type=float,
        default=0.0,
        help="per-episode probability of partial team control in L2 commander training (0.0 to 1.0)",
    )
    parser.set_defaults(handler=_sim_train)


def _sim_pause(arguments: argparse.Namespace) -> int:
    from mapgen.sim import heartbeat  # noqa: PLC0415

    if not arguments.run_dir.is_dir():
        print(f"mapgen: {arguments.run_dir} is not a folder", file=sys.stderr)
        return 1
    if arguments.clear:
        heartbeat.clear_pause_note(arguments.run_dir)
    else:
        heartbeat.write_pause_note(arguments.run_dir, arguments.reason)
    return 0


def _add_pause_parser(sim_commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    parser = sim_commands.add_parser(
        "pause",
        help="leave a note on a run folder that the run is paused on purpose",
        description=(
            "Write paused.json with a reason; the live dashboard shows it while the run is paused. The trainer "
            "removes the note when it starts again. This does not stop the trainer: stop it with SIGTERM first."
        ),
    )
    parser.add_argument("run_dir", type=Path, help="the run folder")
    parser.add_argument("--reason", default="paused by the operator", help="why the run is paused")
    parser.add_argument("--clear", action="store_true", help="remove the note")
    parser.set_defaults(handler=_sim_pause)


def _sim_sweep(arguments: argparse.Namespace) -> int:
    from mapgen.sim import sweep, sweep_driver, trainer  # noqa: PLC0415

    directory: Path = arguments.sweep_dir
    try:
        if arguments.action == "result":
            from mapgen.sim import sweep_result  # noqa: PLC0415

            for path in sweep_result.write_result(directory, arguments.out):
                print(path)
            return 0
        if arguments.action == "pause":
            sweep_driver.pause(directory)
            print(f"paused: {directory / sweep_driver.PAUSE_NAME}; trials stop at their next checkpoint")
            return 0
        sweep_driver.clear_pause(directory)
        if arguments.action == "resume" or (
            arguments.config is None and (directory / sweep_driver.CONFIG_NAME).exists()
        ):
            config = sweep_driver.SweepConfig.from_json((directory / sweep_driver.CONFIG_NAME).read_text("utf-8"))
        else:
            if arguments.config is None or arguments.stage is None:
                print("mapgen: a new sweep needs --config and --stage", file=sys.stderr)
                return 2
            trainer.read_config(arguments.config)
            base = json.loads(json.dumps(trainer.read_yaml_mapping(arguments.config)))
            config = sweep_driver.SweepConfig(
                stage=arguments.stage,
                base=base,
                trials=arguments.trials,
                seeds=tuple(arguments.seeds),
                sampler_seed=arguments.sampler_seed,
                parallel=arguments.parallel,
                trial_memory_mb=arguments.trial_memory_mb,
                checkpoint=(
                    str(arguments.checkpoint[0].resolve())
                    if arguments.checkpoint and len(arguments.checkpoint) == 1
                    else None
                ),
                checkpoints=(
                    tuple(sorted(str(c.resolve()) for c in arguments.checkpoint))
                    if arguments.checkpoint and len(arguments.checkpoint) > 1
                    else None
                ),
                window=None if arguments.window is None else (arguments.window[0], arguments.window[1]),
                smoke=arguments.smoke,
                settings=None if not arguments.setting else tuple(arguments.setting),
            )
        _require_checks(directory, config.base.get("curriculum"))
        finished = sweep_driver.SweepDriver(directory, config).run()
    except (sweep.SweepError, trainer.TrainerError, *INPUT_ERRORS, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    print("sweep finished" if finished else f"sweep stopped; run the same command again to continue: {directory}")
    return 0


def _add_sweep_parser(sim_commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    parser = sim_commands.add_parser(
        "sweep",
        help="run, resume or pause a hyperparameter sweep of one training stage",
        description=(
            "start: run a sweep in SWEEP_DIR, or continue it when SWEEP_DIR already holds one (run the same "
            "command again after any stop, crash or reboot). resume: continue from the saved settings. pause: "
            "ask a running sweep to stop each trial at its next checkpoint and start none. SIGTERM does the "
            "same. result: write trainer/tuned/STAGE.yaml and STAGE-sweep.json (see --out) from the sweep. "
            "status.json in SWEEP_DIR is the live status."
        ),
    )
    parser.add_argument("action", choices=("start", "resume", "pause", "result"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("trainer/tuned"),
        help="with result: the folder for STAGE.yaml and STAGE-sweep.json",
    )
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--config", type=Path, default=None, help="the base run settings (config.yaml)")
    parser.add_argument("--stage", default=None, help="the stage to tune")
    parser.add_argument("--trials", type=int, default=24, help="settings to try (default: 24)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3], help="the seeds of every setting")
    parser.add_argument("--sampler-seed", type=int, default=0)
    parser.add_argument("--parallel", type=int, default=1, help="most trials at once (default: 1)")
    parser.add_argument("--trial-memory-mb", type=int, default=None, help="device memory of one trial")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        action="append",
        default=None,
        help=(
            "the checkpoint the stage starts from. Repeat it to give one checkpoint for each network size: each "
            "trial starts from the one whose `hidden` equals its own"
        ),
    )
    parser.add_argument("--window", nargs=2, metavar=("FROM", "TO"), default=None, help="no trials in HH:MM-HH:MM")
    parser.add_argument(
        "--setting",
        action="append",
        metavar="NAME",
        default=None,
        help="tune only this setting of trainer/sweep_space.yaml (repeat for more); the others keep the base config",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="check the tools in minutes: keep the config's rollout_episodes and exam_episodes",
    )
    parser.set_defaults(handler=_sim_sweep)


def _sim_train_profile(arguments: argparse.Namespace) -> int:
    from mapgen.sim import trainer, trainprofile  # noqa: PLC0415

    if arguments.steps < 1 or any(n < 1 for n in arguments.rollout_episodes or []):
        print("mapgen: --steps and --rollout-episodes must be at least 1", file=sys.stderr)
        return 2
    tracing = arguments.trace_fused is not None
    if tracing != (arguments.trace_dir is not None) or (tracing and arguments.trace_fused < 1):
        print("mapgen: --trace-fused N (at least 1) and --trace-dir go together", file=sys.stderr)
        return 2
    try:
        config = trainer.read_config(arguments.config)
        cache = trainprofile.region_cache_for(config, arguments.config, arguments.region_cache)
        if cache is not None:
            config = config.model_copy(update={"region_cache": str(cache)})
        sizes = sorted(set(arguments.rollout_episodes or [config.rollout_episodes]))
        if arguments.trace_fused is not None and sizes[-1] > trainprofile.TRACE_MAX_EPISODES:
            print(
                f"mapgen: a traced run takes at most {trainprofile.TRACE_MAX_EPISODES} rollout episodes",
                file=sys.stderr,
            )
            return 2
        for episodes in sizes:
            sized = config.model_copy(update={"rollout_episodes": episodes})
            if arguments.trace_fused is not None:
                folder = arguments.trace_dir / str(episodes)
                row = trainprofile.trace_fused(sized, arguments.trace_fused, folder)
            else:
                row = trainprofile.profile(sized, arguments.steps, one_call_per_step=arguments.one_call_per_step)
            print(json.dumps(row, sort_keys=True), flush=True)
    except (trainer.TrainerError, *INPUT_ERRORS, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    return 0


def _add_train_profile_parser(sim_commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    parser = sim_commands.add_parser(
        "train-profile",
        help="time the parts of a PPO step and sweep the episodes per step, on the device JAX picks",
        description=(
            "For each --rollout-episodes value (smallest first; default: the config's), print one JSON line: "
            "the seconds per PPO iteration of each part (reset, rollout, advantages and updates, copying the "
            "logged numbers to the host, checkpoint bytes), steps and samples per second of --steps iterations "
            "in one call and in one call each, and the device's peak memory and use. Writes no file, except "
            "the traces of --trace-fused."
        ),
    )
    parser.add_argument("--config", type=Path, required=True, help="the run settings (config.yaml)")
    parser.add_argument("--steps", type=int, default=20, help="PPO iterations per timing (default: 20)")
    parser.add_argument(
        "--rollout-episodes", type=int, nargs="+", default=None, help="the episodes per PPO iteration to try"
    )
    parser.add_argument(
        "--one-call-per-step",
        action="store_true",
        help=(
            "also time one host call per step (off by default: it needs a second compiled step and its memory); "
            'its rate is "out_of_memory" when the step does not fit, and "skipped" when this flag is absent'
        ),
    )
    parser.add_argument(
        "--region-cache",
        type=Path,
        default=None,
        help=(
            "the folder of saved regions (default: the config's region_cache, else the regions/ folder next to "
            "the config when it exists, as in a run folder), so the setup does not sample them again"
        ),
    )
    parser.add_argument(
        "--trace-fused",
        type=int,
        default=None,
        metavar="N",
        help=(
            "instead of the timings, write a device trace of N iterations in one call and nothing else "
            "(at most 256 rollout episodes; needs --trace-dir)"
        ),
    )
    parser.add_argument(
        "--trace-dir", type=Path, default=None, help="the folder of the traces (one subfolder per batch size)"
    )
    parser.set_defaults(handler=_sim_train_profile)


def _add_infer_bench_parser(sim_commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    parser = sim_commands.add_parser(
        "infer-bench",
        help="time one batched decision of a 16-bot team at each level on 2 CPU threads",
        description=(
            "Pin JAX to the CPU with 2 threads, then time one batched decision of a team of 16 bots (--team-size) "
            "at level 0 "
            "(motor), level 1 (skills) and level 2 (team commander) of a simulator map, after a warm-up. Print p50 "
            "and p99 per level and for one 64 Hz tick (level 0 every tick, level 1 at 10 Hz, level 2 at 1 Hz) and "
            "write them as JSON. Exit 1 when the p99 of a tick is over --budget-ms. The timings differ from "
            "machine to machine."
        ),
    )
    parser.add_argument("sim_map", type=Path, help="the DIR/<name>.simmap.json of `mapgen sim map`")
    parser.add_argument("--repetitions", type=int, default=200, help="timed calls per level")
    parser.add_argument("--budget-ms", type=float, default=2.0, help="the p99 limit of one tick, in milliseconds")
    parser.add_argument("--team-size", type=int, default=16, help="bots in the team, from 1 to 25 (default 16)")
    parser.add_argument(
        "--loop-seconds", type=float, default=20.0, help="wall time of the loop run (default 20: 1,280 level-0 ticks)"
    )
    parser.add_argument("--out", type=Path, default=None, help="the JSON file")
    parser.set_defaults(handler=_sim_infer_bench)


def _sim_dashboard(arguments: argparse.Namespace) -> int:
    from mapgen.report import dashboard  # noqa: PLC0415

    try:
        from mapgen.report import host_rule, sweep_site  # noqa: PLC0415

        if arguments.maps is not None and not (arguments.site or arguments.serve):
            raise dashboard.DashboardError("--maps needs --site or --serve")
        hosts = host_rule.for_command(arguments.serve, arguments.host, arguments.allow_host, arguments.allow_all_hosts)
        above_runs = sweep_site.is_sweep(arguments.run_dir) or sweep_site.is_root(arguments.run_dir)
        if arguments.serve and above_runs:
            from mapgen.report import runs  # noqa: PLC0415

            above_runs = not runs.serves_live(arguments.run_dir)  # several levels and runs are served live
        if arguments.maps is not None and above_runs:
            raise dashboard.DashboardError("--maps works on one run folder, not on a sweep")
        if arguments.serve and above_runs:
            sweep_site.serve(
                arguments.run_dir,
                arguments.port,
                lambda url: print(f"Serving {url} (Ctrl-C stops)", flush=True),
                arguments.host,
                hosts=hosts,
            )
            return 0
        if arguments.site and above_runs:
            if arguments.out is None:
                raise dashboard.DashboardError("--site needs --out, the folder to write")
            for path in sweep_site.write(arguments.run_dir, arguments.out):
                print(path)
            return 0
        if arguments.serve:
            from mapgen.report import live  # noqa: PLC0415

            live.serve(
                arguments.run_dir,
                arguments.port,
                lambda url: print(f"Serving {url} (Ctrl-C stops)", flush=True),
                arguments.host,
                arguments.maps,
                hosts=hosts,
                cache_dir=arguments.map_cache,
            )
            return 0
        if arguments.site:
            from mapgen.report import site  # noqa: PLC0415

            if arguments.out is None:
                raise dashboard.DashboardError("--site needs --out, the folder to write")
            for path in site.write_site(arguments.run_dir, arguments.out, maps_dir=arguments.maps):
                print(path)
            return 0
        print(dashboard.write_dashboard(arguments.run_dir, arguments.out))
    except (dashboard.DashboardError, *INPUT_ERRORS, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    return 0


def _sim_exam_replays(arguments: argparse.Namespace) -> int:
    from mapgen.sim import exam_replays  # noqa: PLC0415

    try:
        for video in exam_replays.render_run(arguments.run_dir):
            print(video)
    except (WorkloadError, *INPUT_ERRORS, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    return 0


def _sim_setup_value(arguments: argparse.Namespace) -> int:
    from mapgen.sim import level1setupvalue, trainer  # noqa: PLC0415
    from mapgen.sim.level1exam import ExamError  # noqa: PLC0415

    try:
        kits = [level1setupvalue.parse_kit(text) for text in arguments.kit] or None
        document = level1setupvalue.measure_run(
            arguments.run_dir,
            checkpoint=arguments.checkpoint,
            region_count=arguments.regions,
            setups_per_region=arguments.setups_per_region,
            replicates=arguments.replicates,
            kits=kits,
            holdout=arguments.holdout,
            skill=arguments.skill,
        )
        data = level1setupvalue.report_bytes(document)
        if arguments.out is None:
            sys.stdout.buffer.write(data)
        else:
            arguments.out.write_bytes(data)
    except (ExamError, trainer.TrainerError, *INPUT_ERRORS, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    return 0


def _sim_team_exam(arguments: argparse.Namespace) -> int:
    from mapgen.sim import level1team, trainer  # noqa: PLC0415
    from mapgen.sim.level1exam import ExamError  # noqa: PLC0415

    try:
        document = level1team.measure_run(
            arguments.run_dir,
            checkpoint=arguments.checkpoint,
            games=arguments.games,
            region_count=arguments.regions,
            holdout=not arguments.training_regions,
            skill=arguments.skill,
            window_seconds=arguments.window,
            workers=arguments.workers if arguments.workers is not None else min(os.cpu_count() or 1, 2),
        )
        data = dumps(document)
        if arguments.out is None:
            sys.stdout.buffer.write(data)
        else:
            arguments.out.write_bytes(data)
    except (ExamError, trainer.TrainerError, *INPUT_ERRORS, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    return 0


def _add_team_exam_parser(sim_commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    parser = sim_commands.add_parser(
        "team-exam",
        help="measure a level-1 checkpoint's win rate, trades and hang-back (the reward-share mode comparison)",
        description=(
            "Play a level-1 checkpoint against the scripted benchmark with the seats swapped and write its win rate, "
            "trade share and hang-back share, labelled with the run's rewards.share_mode, as deterministic JSON "
            "(level1_team_exam). Reads the run folder; writes only --out."
        ),
    )
    parser.add_argument("run_dir", type=Path, help="the level-1 run folder (config.yaml and checkpoints/)")
    parser.add_argument("--checkpoint", default=None, help="checkpoint name, for example level1-00012 (default: last)")
    parser.add_argument("--games", type=int, default=192, help="games to play, in seat-swapped pairs (default: 192)")
    parser.add_argument("--regions", type=int, default=8, help="how many regions of the run to play (default: 8)")
    parser.add_argument("--window", type=float, default=5.0, help="the trade window in seconds (default: 5)")
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="worker processes (spawn) that play the games; 1 plays in this process (default: CPU count, at most 2)",
    )
    parser.add_argument(
        "--skill",
        default="mid",
        choices=["low", "mid", "high"],
        help="the skill setting of the policy's bots only; the benchmark bots stay at mid",
    )
    parser.add_argument(
        "--training-regions", action="store_true", help="play the training regions (default: the hold-out regions)"
    )
    parser.add_argument("--out", type=Path, default=None, help="write the JSON here (default: standard output)")
    parser.set_defaults(handler=_sim_team_exam)


def _add_setup_value_parser(sim_commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    parser = sim_commands.add_parser(
        "setup-value",
        help="measure how much setup advantage the level-1 critic's value at step 0 explains",
        description=(
            "Play seeded seat-swapped pairs of a level-1 checkpoint against the scripted benchmark, record the "
            "critic's value at step 0 of each game and the result, and write the correlation for all setups, "
            "per region and per goal pair as deterministic JSON (level1_setup_value). Reads the run folder; writes "
            "only --out."
        ),
    )
    parser.add_argument("run_dir", type=Path, help="the level-1 run folder (config.yaml and checkpoints/)")
    parser.add_argument("--checkpoint", default=None, help="checkpoint name, for example level1-00012 (default: last)")
    parser.add_argument("--regions", type=int, default=8, help="how many regions of the run to play (default: 8)")
    parser.add_argument(
        "--setups-per-region", type=int, default=6, help="setups on each region, at least 3 (default: 6)"
    )
    parser.add_argument(
        "--replicates",
        type=int,
        default=2,
        help="games for each seat of a setup: same starts, other play seeds (default: 2)",
    )
    parser.add_argument(
        "--kit", action="append", default=[], help="a kit such as frag=1,smoke=1 for every bot; repeat for more"
    )
    parser.add_argument("--skill", default="mid", choices=["low", "mid", "high"], help="the learner's skill setting")
    parser.add_argument(
        "--holdout", action="store_true", help="play hold-out regions (default: the training regions, as the exam does)"
    )
    parser.add_argument("--out", type=Path, default=None, help="write the JSON here (default: standard output)")
    parser.set_defaults(handler=_sim_setup_value)


def _sim_map3d(arguments: argparse.Namespace) -> int:
    from mapgen.report import map3d  # noqa: PLC0415
    from mapgen.sim.regions import RegionError  # noqa: PLC0415

    try:
        regions = [map3d.parse_region(text) for text in arguments.region]
        for path in map3d.write_viewer(
            arguments.export_dir, arguments.out, regions, allow_stale=arguments.allow_stale_export
        ):
            print(path)
    except (RegionError, *INPUT_ERRORS, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    return 0


def _add_map3d_parser(sim_commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    parser = sim_commands.add_parser(
        "map3d",
        help="write the 3D map viewer for the exported stock maps",
        description=(
            "Write a page that draws the collision mesh, the areas, their connections and their sight in 3D, "
            "from a folder `sim export-regions` wrote. The files hold data derived from game content: write them "
            "to a local folder, never to a published place."
        ),
    )
    parser.add_argument("export_dir", type=Path, help="the folder of exported simulator map files")
    parser.add_argument("--out", type=Path, required=True, help="the folder to write the viewer into")
    parser.add_argument(
        "--region",
        action="append",
        default=[],
        metavar="[LEVEL:]MAP@ANCHOR",
        help="outline the region of an episode, with its anchor, on its map (LEVEL 0 or 1; repeat for more)",
    )
    _add_allow_stale_argument(parser)
    parser.set_defaults(handler=_sim_map3d)


def _add_exam_replays_parser(sim_commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    parser = sim_commands.add_parser(
        "exam-replays",
        help="draw the exam trajectories of a training run folder as one GIF per checkpoint",
        description=(
            "Draw replays/step-N.json of the run folder as replays/step-N.gif, top-down, with the renderer of "
            "`sim render`. Reads and writes only the run folder. The dashboard links each video from its checkpoint."
        ),
    )
    parser.add_argument("run_dir", type=Path, help="the training run folder")
    parser.set_defaults(handler=_sim_exam_replays)
    _add_setup_value_parser(sim_commands)
    _add_team_exam_parser(sim_commands)
    _add_map3d_parser(sim_commands)


def _add_dashboard_parser(sim_commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    parser = sim_commands.add_parser(
        "dashboard",
        help="write the static training dashboard page of a run folder",
        description=(
            "Write one self-contained HTML file from a training run folder (config.yaml, metrics.jsonl, "
            "checkpoints/, exams/, replays/). It needs no server. Default output: RUN_DIR/dashboard.html."
        ),
    )
    parser.add_argument("run_dir", type=Path, help="the training run folder")
    parser.add_argument("--out", type=Path, default=None, help="the HTML file to write (with --site: the folder)")
    parser.add_argument(
        "--site",
        action="store_true",
        help="write the multi-page curriculum site (overview, one page per stage, checkpoints, run info) into --out",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="serve the live dashboard of the run folder on 127.0.0.1 and update it while the trainer writes",
    )
    parser.add_argument("--port", type=int, default=8000, help="the port of --serve (default 8000)")
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="the address --serve listens on and accepts in the Host header (default 127.0.0.1, which only this "
        "machine reaches; the WSL or LAN address, or 0.0.0.0 for all, lets others connect)",
    )
    parser.add_argument(
        "--allow-host",
        action="append",
        default=[],
        metavar="HOST",
        help="another host name or address --serve accepts in the Host header (repeatable): exact match, "
        "any case, any port. It does not change where the server listens (see --host)",
    )
    parser.add_argument(
        "--allow-all-hosts",
        action="store_true",
        help="--serve accepts every Host header. This gives up the DNS rebinding protection: any web page open "
        "in a browser that can reach the server can then read the run folder's pages, replays and checkpoints",
    )
    parser.add_argument(
        "--maps",
        type=Path,
        default=None,
        help="a folder `sim export-regions` wrote: adds the 3D map viewer to --site or --serve. The viewer "
        "files hold data derived from game content, so write such a site only to a local folder",
    )
    parser.add_argument(
        "--map-cache",
        type=Path,
        default=None,
        help="the folder where --serve keeps the 3D map data it built (default: mapgen/map3d in the user's cache "
        "folder)",
    )
    parser.set_defaults(handler=_sim_dashboard)


def _add_render_parser(sim_commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    render = sim_commands.add_parser(
        "render",
        help="draw recorded rounds (the OUT.round-N.npz files of `sim play`) as a top-down video on the CPU",
        description=(
            "Draw record files as one animation (.mp4 or .gif by the --out name), or with --all FOLDER draw every "
            "*.round-N.npz in the folder to its own video beside it, several in parallel processes. The map is the "
            "DIR/<name>.simmap.json the records were played on. The same record gives the same pictures."
        ),
    )
    render.add_argument("records", type=Path, nargs="*", help="record files, drawn one after the other")
    render.add_argument("--map", dest="sim_map", type=Path, required=True, help="the DIR/<name>.simmap.json of the run")
    render.add_argument("--out", type=Path, default=None, help="the video file, .mp4 or .gif")
    render.add_argument("--all", type=Path, default=None, help="render every record in this folder")
    render.add_argument("--format", default=".mp4", help="with --all, the video suffix (.mp4 or .gif)")
    render.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="processes for --all")
    render.add_argument("--size", type=int, default=768, help="the picture width in pixels")
    render.add_argument("--step", type=int, default=5, help="game ticks (0.1 s) per frame")
    render.set_defaults(handler=_sim_render)


def _add_play_parser(sim_commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    play = sim_commands.add_parser(
        "play",
        help="play rounds with the scripted policies on the JAX core and draw a top-down replay",
        description=(
            "Play ROUNDS rounds of the objective scenario with the scripted attackers and defenders on the JAX "
            "core (jax.default_backend() picks the GPU or the CPU) and write the round summary as JSON, "
            "with the per-round results beside it as OUT.npz. The rounds of --record-rounds keep their per-tick "
            "state inside the same run and are written as OUT.round-N.npz. With --replay the recorded rounds "
            "(round 0 when none are named) are drawn from their record files as an animation (.mp4 or .gif by "
            "the file name). The same seed gives the same bytes."
        ),
    )
    play.add_argument("sim_map", type=Path, help="the DIR/<name>.simmap.json of `mapgen sim map`")
    play.add_argument(
        "--bsp",
        type=Path,
        default=None,
        help="the compiled .bsp: its walls stop the bots and its falls cost health; it also gives a missing ray matrix",
    )
    _add_allow_stale_argument(play)
    play.add_argument("--rounds", type=int, default=100, help="rounds to play")
    play.add_argument("--replay", type=Path, default=None, help="the replay file, .mp4 or .gif")
    play.add_argument("--record-rounds", default=None, help="comma list of the round numbers to record (default: none)")
    play.add_argument(
        "--record-flagged-max",
        type=int,
        default=8,
        help="also record up to this many rounds that the sanity checks flag, the first by round index (default: 8)",
    )
    play.add_argument("--size", type=int, default=768, help="the replay picture size in pixels (square)")
    play.add_argument(
        "--step", type=int, default=5, help="game ticks (0.1 s) per replay frame; the video has 10 frames a second"
    )
    play.add_argument("--agents", type=int, default=6, help="attackers, and defenders, in each round")
    play.add_argument(
        "--time-limit",
        type=float,
        default=None,
        help="game seconds a round may last (default: the round clock decides)",
    )
    play.add_argument(
        "--seed",
        type=int,
        default=None,
        help="0 to 2**32 - 1 (default: drawn from the system's entropy); the summary and stderr give the seed used",
    )
    play.add_argument("--out", type=Path, default=None, help="the summary JSON file (default: print to stdout)")
    play.set_defaults(handler=_sim_play)


def _add_confirm_parser(sim_commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    confirm = sim_commands.add_parser(
        "confirm",
        help="replay a map's top strategies in the engine and compare with the simulator",
        description=(
            "`plan` picks the best attacker strategies of an archive and writes plan.json and one genome file for "
            "each, which `mapgen remote-build --puppets N --puppet-strategy` replays in the engine. `report` compares "
            "the engine runs (folders named in the plan) with the simulator and marks each disagreement."
        ),
    )
    confirm_commands = confirm.add_subparsers(dest="confirm_command", required=True, metavar="COMMAND")
    plan = confirm_commands.add_parser("plan", help="pick the top strategies of an archive and write the replay files")
    plan.add_argument("archive", type=Path, help="the archive.json of `mapgen sim evolve`")
    plan.add_argument("--map", required=True, help="the map the strategies were evolved on")
    plan.add_argument("--count", type=int, default=sim_confirm.DEFAULT_COUNT, help="strategies to replay")
    plan.add_argument("--out", type=Path, required=True, help="output directory")
    plan.set_defaults(handler=_sim_confirm_plan)
    compare = confirm_commands.add_parser("report", help="compare the engine runs of a plan with the simulator")
    compare.add_argument("plan", type=Path, help="the plan.json")
    compare.add_argument("engine_dir", type=Path, help="the folder with one run folder for each strategy of the plan")
    compare.add_argument("--stock", default=None, metavar="NAME", help="the map is a stock map in the sim cache")
    compare.add_argument("--bsp", type=Path, default=None, help="the map is this generated BSP")
    compare.add_argument("--cache", type=Path, default=None, help=f"the sim cache (default: ${SIM_CACHE_ENV})")
    compare.add_argument("--corpus", type=Path, default=None, help="the corpus directory (for a stock map's BSP)")
    compare.add_argument("--rounds", type=int, default=sim_confirm.SIM_ROUNDS, help="simulated rounds")
    compare.add_argument("--seed", type=int, default=sim_confirm.SIM_SEED)
    compare.add_argument("--out", type=Path, default=Path("confirmation.json"), help="the report file")
    compare.set_defaults(handler=_sim_confirm_report)


def _add_smoke_parser(sim_commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    smoke = sim_commands.add_parser(
        "smoke",
        help="run a small calibration end to end and check its time and memory budgets",
        description=(
            "Calibrate three small fixture maps twice (the second run must read the simulator cache) and fail when "
            "the run is wrong, takes longer than the wall-time budget or peaks above the memory budget. Run it "
            "before a full calibration, in a fresh process."
        ),
    )
    smoke.add_argument(
        "--fixtures", type=Path, default=None, help="the tests/fixtures folder (default: the checkout's)"
    )
    smoke.add_argument(
        "--wall-seconds", type=float, default=None, help="wall-time budget (default: $MAPGEN_SMOKE_WALL_SECONDS)"
    )
    smoke.add_argument(
        "--peak-mib", type=float, default=None, help="peak memory budget in MiB (default: $MAPGEN_SMOKE_PEAK_MIB)"
    )
    smoke.set_defaults(handler=_sim_smoke)


def _add_calibrate_fit_options(calibrate: argparse.ArgumentParser) -> None:
    """The flags of `sim calibrate` that change how the fit runs or whether it runs."""
    calibrate.add_argument(
        "--fit-from",
        type=Path,
        metavar="FIT",
        help=(
            "skip the fit and run only the report from the fitted parameters of this fit file (the `.fit.json` "
            "beside the report of an earlier run, written when its fit ended); refused when its schema version "
            "or parameter list differs"
        ),
    )
    calibrate.add_argument(
        "--neutral",
        action="store_true",
        help=(
            "skip the fit and run only the report with neutral parameters (scales 1.0, aggression 0.5, the "
            "simulator's defaults for the rest); the report's fit block says it is not a fit; refused with "
            "--fit-from or --warm-start"
        ),
    )
    calibrate.add_argument(
        "--grouped-fit",
        action="store_true",
        help=(
            "an experiment, off by default: play the fit maps of each team-size group together, padded to shared "
            "shapes, in one batched loop for each shape; the report is the same"
        ),
    )
    calibrate.add_argument(
        "--optimizer",
        choices=OPTIMIZERS,
        default=DEFAULT_OPTIMIZER,
        help="optimization strategy for the fit (default: sep_cmaes; de uses legacy scipy differential_evolution)",
    )
    calibrate.add_argument(
        "--sim-backend",
        choices=("core", "legacy"),
        default="core",
        help="simulator backend: unified GPU core (default) or legacy simulator",
    )
    calibrate.add_argument(
        "--sim-cache",
        type=Path,
        default=None,
        help="directory of pre-exported *.simmap.json files for the core backend (optional; falls back to --corpus)",
    )


def _add_calibrate_timing_parser(sim_commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    timing = sim_commands.add_parser(
        "calibrate-timing",
        help="time one grouped fit evaluation at several fit_rounds values",
        description=(
            "Load the maps like `mapgen sim calibrate`, pick the fit maps, and play one population of the fit with "
            "the fit maps of each team-size group together (--grouped-fit) at each --fit-rounds value. Prints JSON "
            "with the wall time, the loops played, their batch shapes and the team-size groups."
        ),
    )
    timing.add_argument("engine_dir", type=Path, help="the engine telemetry folder")
    timing.add_argument("--corpus", type=Path, default=None, help="the corpus folder (default: the usual corpus)")
    timing.add_argument(
        "--fit-rounds", type=int, nargs="+", default=list(TIMING_FIT_ROUNDS), help="the fit_rounds values to time"
    )
    timing.add_argument("--population", type=int, default=TIMING_POPULATION, help="population multiplier")
    timing.add_argument("--seed", type=int, default=FIT_SEED, help="seed of the candidates and the rounds")
    timing.add_argument("--split-seed", type=int, default=SPLIT_SEED, help="seed that picks the held-out maps")
    timing.add_argument("--held-out", type=int, default=HELD_OUT, help="maps held out of the fit")
    timing.add_argument("--per-map", action="store_true", help="also time the default per-map evaluation")
    timing.add_argument(
        "--no-command-buffers", action="store_true", help="turn XLA's GPU command buffers off for this run"
    )
    timing.add_argument("--out", type=Path, default=None, help="write the JSON here instead of stdout")
    timing.set_defaults(handler=_sim_calibrate_timing)


def _add_measure_parsers(sim_commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    _add_bench_parser(sim_commands)
    _add_infer_bench_parser(sim_commands)
    _add_train_parser(sim_commands)
    preflight = sim_commands.add_parser(
        "preflight",
        help="play the simulator's checks on the CPU and record the result in a run folder",
        description=(
            "Plays the checks that a training run needs and writes checks.json into the run folder. "
            "`mapgen sim train` refuses a device other than the CPU without a pass at the same commit."
        ),
    )
    preflight.add_argument("--run-dir", type=Path, required=True, help="the run folder")
    preflight.set_defaults(handler=_sim_preflight)
    _add_pause_parser(sim_commands)
    _add_train_profile_parser(sim_commands)
    _add_net_latency_parser(sim_commands)
    _add_sweep_parser(sim_commands)


def _add_sim_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    sim = commands.add_parser("sim", help="the playtest simulator")
    sim_commands = sim.add_subparsers(dest="sim_command", required=True, metavar="COMMAND")
    map_parser = sim_commands.add_parser(
        "map",
        help="build the simulator map of a compiled map",
        description=(
            "Write <out>/<name>.simmap.json (the nav areas with connections and walking costs, and each stage's "
            "spawn zones, spawn points and objective resolved to nav areas) and <out>/<name>.simvis.npy (the "
            "resolved nav visibility). Reads the .nav and .txt next to the BSP. Prints the path of the JSON file."
        ),
    )
    map_parser.add_argument("bsp", type=Path, help="the compiled DIR/<name>.bsp")
    map_parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=f"output directory (default: ${SIM_CACHE_ENV}, else /workspace/sim-cache)",
    )
    map_parser.set_defaults(handler=_sim_map)
    calibrate = sim_commands.add_parser(
        "calibrate",
        help="fit the simulator to engine telemetry and report the rank agreement",
        description=(
            "Read engine rounds from ENGINE_DIR/<map>/<run>/ (summary.json and telemetry-N.jsonl for each round "
            "of the summary), fit the engagement and policy parameters on some maps, hold the others out, and "
            "write the calibration report (EMD for each map, Kendall tau on the held-out maps) as JSON. "
            "Reads <corpus>/<map>/<map>.bsp and its nav and script. Prints the path of the report."
        ),
    )
    calibrate.add_argument("engine_dir", type=Path, nargs="?", default=None, help="the engine telemetry folder")
    calibrate.add_argument(
        "--status",
        type=Path,
        metavar="REPORT",
        help=(
            "do not fit: compare the current inputs with the inputs of this calibration report and print the ones "
            "that changed as JSON; exits 1 when one changed. With ENGINE_DIR it also compares the baselines"
        ),
    )
    calibrate.add_argument(
        "--refit",
        type=Path,
        metavar="REPORT",
        help=(
            "refit from the stored baselines only when none of their engine-side inputs (builder tag, theater, "
            "rules) differ from this report's. Otherwise do not fit: print the maps that need new baselines as "
            "JSON and exit 1"
        ),
    )
    calibrate.add_argument("--corpus", type=Path, default=None, help="the corpus folder (default: the usual corpus)")
    calibrate.add_argument("--out", type=Path, default=Path("calibration.json"), help="the report file")
    calibrate.add_argument("--seed", type=int, default=FIT_SEED, help="seed of the fit and of the simulated rounds")
    calibrate.add_argument("--split-seed", type=int, default=SPLIT_SEED, help="seed that picks the held-out maps")
    calibrate.add_argument("--held-out", type=int, default=HELD_OUT, help="maps held out of the fit")
    calibrate.add_argument("--rounds", type=int, default=SIM_ROUNDS, help="simulated rounds for each map in the report")
    calibrate.add_argument("--fit-rounds", type=int, default=FIT_ROUNDS, help="simulated rounds in each fit evaluation")
    calibrate.add_argument(
        "--measure-noise",
        type=int,
        default=None,
        metavar="K",
        help=(
            "do not fit: score one candidate (the fitted parameters of --warm-start, else the middle of every "
            "range) with K seeds at each of --noise-rounds, and write the losses' spread to --out"
        ),
    )
    calibrate.add_argument(
        "--noise-rounds", default="20,50,100", help="fit_rounds values for --measure-noise, separated by commas"
    )
    calibrate.add_argument(
        "--max-iterations", type=int, default=None, help="generations of the fit (default: 4, or 2 with --warm-start)"
    )
    calibrate.add_argument(
        "--population",
        type=int,
        default=None,
        help="population multiplier of the fit (default: 2, or 1 with --warm-start)",
    )
    calibrate.add_argument(
        "--warm-start",
        type=Path,
        metavar="REPORT",
        help=(
            "start the fit from the fitted parameters of this calibration report and run a short local search "
            "(fewer generations, a smaller population) instead of the global search; refused when the parameter "
            "list changed"
        ),
    )
    calibrate.add_argument(
        "--confirmation",
        action="append",
        default=[],
        type=Path,
        metavar="REPORT",
        help="a `mapgen sim confirm report` file; its disagreements are listed in the report (the fit is unchanged)",
    )
    calibrate.add_argument(
        "--fit-maps-at-once",
        type=int,
        default=None,
        metavar="N",
        help=(
            "score N fit maps at the same time (1: one after the other, for debugging); the losses are the same "
            "at any N (default: from the cores, the fit maps and the free memory)"
        ),
    )
    _add_calibrate_fit_options(calibrate)
    calibrate.set_defaults(handler=_sim_calibrate)
    for add_parser in (
        _add_smoke_parser,
        _add_calibrate_timing_parser,
        _add_confirm_parser,
        _add_export_regions_parser,
        _add_jump_links_parser,
    ):
        add_parser(sim_commands)
    evolve = sim_commands.add_parser(
        "evolve",
        help="co-evolve attacker and defender policies and write the archive and hall of fame",
        description=(
            "Evolve two populations of the layered policies' parameters against each other on the stock maps "
            "of the sim cache and the generated maps given with --map. Writes archive.json, hall-of-fame.json "
            "and summary.json to --out and prints their paths. The same seed, maps and settings give the same bytes."
        ),
    )
    evolve.add_argument("--out", type=Path, required=True, help="output directory")
    evolve.add_argument(
        "--stock", action="append", default=[], metavar="NAME", help="a stock map (default: all in the cache)"
    )
    evolve.add_argument(
        "--map", action="append", default=[], type=Path, metavar="BSP", help="a generated map's BSP; repeatable"
    )
    evolve.add_argument("--cache", type=Path, default=None, help=f"the sim cache (default: ${SIM_CACHE_ENV})")
    evolve.add_argument("--corpus", type=Path, default=None, help="the corpus directory (for the stock maps' BSPs)")
    evolve.add_argument("--seed", type=int, default=1)
    evolve.add_argument("--population", type=int, default=sim_evolve.EvolveSettings.population)
    evolve.add_argument("--generations", type=int, default=sim_evolve.EvolveSettings.generations)
    evolve.add_argument("--opponents", type=int, default=sim_evolve.EvolveSettings.opponents)
    evolve.add_argument("--rounds", type=int, default=sim_evolve.EvolveSettings.rounds, help="rounds in one match")
    evolve.set_defaults(handler=_sim_evolve)
    thresholds = sim_commands.add_parser(
        "thresholds",
        help="play the stock maps with the fitted parameters and write the simulator thresholds",
        description=(
            "Read the fitted parameters of a calibration report, play every stock map of the corpus for "
            "--rounds simulated rounds, and write the lowest and highest value of each screen metric, with "
            "the hash of the parameters, as the thresholds file that `generate --sim` reads. Prints its path."
        ),
    )
    thresholds.add_argument("report", type=Path, help="the calibration report")
    thresholds.add_argument("--corpus", type=Path, default=None, help="the corpus folder (default: the usual corpus)")
    thresholds.add_argument("--out", type=Path, default=DEFAULT_SIM_THRESHOLDS, help="the thresholds file")
    thresholds.add_argument("--rounds", type=int, default=SCREEN_ROUNDS, help="simulated rounds for each map")
    thresholds.set_defaults(handler=_sim_thresholds)
    _add_play_parser(sim_commands)
    _add_render_parser(sim_commands)
    _add_dashboard_parser(sim_commands)
    _add_exam_replays_parser(sim_commands)
    _add_measure_parsers(sim_commands)


def _point(text: str) -> tuple[float, float, float]:
    try:
        x, y, z = (float(part) for part in text.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"expected X,Y,Z numbers, got {text!r}") from error
    return (x, y, z)


def _nav_compare(arguments: argparse.Namespace) -> int:
    try:
        text = navcompare.compare_json(
            load_nav(arguments.ours), load_nav(arguments.stock), arguments.point, arguments.radius
        )
    except (*INPUT_ERRORS, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    sys.stdout.write(text)
    return 0


def _bot_idle(arguments: argparse.Namespace) -> int:
    try:
        lines = [
            line for log in arguments.logs for line in log.read_text(encoding="utf-8", errors="replace").splitlines()
        ]
    except OSError as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    sys.stdout.write(bot_idle.measure_json(round_telemetry.parse_round(lines).samples))
    return 0


def _spawn_stay(arguments: argparse.Namespace) -> int:
    try:
        script = read_map_script(arguments.script, arguments.bsp.stem)
        entities = merge_script_entities(read_bsp_entities(arguments.bsp, arguments.bsp.stem), script)
        rounds = [
            round_telemetry.parse_round(log.read_text(encoding="utf-8", errors="replace").splitlines()).samples
            for log in arguments.logs
        ]
    except (*INPUT_ERRORS, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    boxes = spawn_stay.defender_boxes(entities.entities, script, arguments.stage)
    if not boxes:
        print(f"mapgen: stage {arguments.stage} has no defender spawn zone", file=sys.stderr)
        return 1
    sys.stdout.write(spawn_stay.measure_json(rounds, boxes, arguments.stage))
    return 0


def _theater_upgrades(arguments: argparse.Namespace) -> int:
    try:
        sys.stdout.write(theater_upgrades.read_stock_upgrades(arguments.vpk))
    except (theater_upgrades.TheaterError, OSError, ValueError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    return 0


def _theater_records(arguments: argparse.Namespace) -> int:
    try:
        sys.stdout.write(theater.report_json(theater.load_path(arguments.theater, arguments.mode)))
    except (theater.TheaterError, OSError, ValueError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    return 0


def _trace_convert(arguments: argparse.Namespace) -> int:
    try:
        written = convert_trace(arguments.source, arguments.out)
    except (TraceError, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    for path in written:
        print(path)
    return 0


def _trace_report(arguments: argparse.Namespace) -> int:
    compare: dict[str, Path] = {}
    for item in arguments.compare:
        label, _, folder = item.partition("=")
        if not label or not folder or label in {"human", "bots"}:
            print(
                f"mapgen: --compare needs LABEL=FOLDER with a label other than human or bots, not {item!r}",
                file=sys.stderr,
            )
            return 2
        compare[label] = Path(folder)
    if arguments.jobs < 1:
        print("mapgen: --jobs must be at least 1", file=sys.stderr)
        return 2
    try:
        report = write_trace_report(arguments.folder, compare, arguments.out, arguments.jobs)
    except OSError as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    print(f"{len(report['maps'])} maps written to {arguments.out}")  # ty: ignore[invalid-argument-type]
    return 0


def _trace_measure(arguments: argparse.Namespace) -> int:
    files: list[Path] = []
    for path in arguments.sources:
        files.extend(sorted(path.rglob("*.trace.json.gz")) if path.is_dir() else [path])
    skipped: dict[str, int] = {}

    def readable() -> Iterator[HumanTrace]:
        for path in files:
            try:
                yield load_trace(path)
            except TraceError as error:
                reason = re.sub(r"\[\d+\]", "[]", str(error).removeprefix(f"{path}: "))
                skipped[reason] = skipped.get(reason, 0) + 1

    try:
        classes = None if arguments.theater is None else theater_weapon_classes(theater.load_path(arguments.theater))
        result = measure_human_limits(readable(), theater_classes=classes)
    except (OSError, theater.TheaterError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    result["skipped"] = dict(sorted(skipped.items()))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _trace_ingest_status(arguments: argparse.Namespace) -> int:
    environ = dict(os.environ)
    try:
        store: ObjectStore = (
            DirectoryStore(arguments.directory) if arguments.directory else store_from_environment(environ)
        )
        found = ingest_counts(store, arguments.prefix or prefix_from_environment(environ), reader_version(environ))
    except (OSError, ValueError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    print(f"ingested: {found.ingested}")
    print(f"pending: {found.pending}")
    print(f"rejected: {found.rejected}")
    if found.unprocessed:
        print(f"not yet looked at: {found.unprocessed}")
    return 0


def _add_trace_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    trace = commands.add_parser("trace", help="work with human traces")
    trace_commands = trace.add_subparsers(dest="trace_command", required=True, metavar="COMMAND")
    convert = trace_commands.add_parser(
        "convert",
        help="check a version 2 human trace and write its Parquet copy",
        description=(
            "Read and check a version 2 human trace (gzip or plain JSON), then write its Parquet copy as "
            "OUT.samples.parquet, OUT.events.parquet and OUT.players.parquet. OUT may also end in .trace.parquet."
        ),
    )
    convert.add_argument("source", type=Path, help="the trace, <round>.trace.json.gz")
    convert.add_argument("out", type=Path, help="the shared prefix of the three Parquet files")
    convert.set_defaults(handler=_trace_convert)
    report = trace_commands.add_parser(
        "report",
        help="report how players behave, next to bots and simulator runs",
        description=(
            "Read the version 2 traces in FOLDER (a Parquet copy is used when there is one, else the JSON) and "
            "write trace-report.json and trace-report.html: occupancy, lifetimes, engagements and movement "
            "for the human and bot players of each map, with sample counts and 95% bands."
        ),
    )
    report.add_argument("folder", type=Path, help="the folder of traces")
    report.add_argument("--out", type=Path, required=True, help="the folder to write the report to")
    report.add_argument(
        "--compare",
        action="append",
        default=[],
        metavar="LABEL=FOLDER",
        help="more traces (simulator or trained-bot runs in the same format) to put next to the human ones",
    )
    report.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="worker processes that read rounds (default 1); the report is the same bytes for any value",
    )
    report.set_defaults(handler=_trace_report)
    measure = trace_commands.add_parser(
        "measure",
        help="measure the turn rate and the aim error of people from version 2 human traces",
        description=(
            "Read version 2 traces (files, or folders searched for *.trace.json.gz) and print JSON with the "
            "turn-rate and aim-error distributions of the people in them, per weapon class, beside the "
            "simulator's values. The reaction time needs a sight test that a trace cannot give, so it is "
            "not measured here."
        ),
    )
    measure.add_argument("sources", type=Path, nargs="+", help="traces, or folders of traces")
    measure.add_argument(
        "--theater",
        type=Path,
        help=(
            "the server's theater (a theater file, or a folder holding default.theater): a weapon the built-in "
            "tables do not know takes its class from the weapon_class key of its entry"
        ),
    )
    measure.set_defaults(handler=_trace_measure)
    status = trace_commands.add_parser(
        "ingest-status",
        help="count the traces the build service ingested, left pending or rejected",
        description=(
            "Count the rounds in the trace bucket (MAPGEN_TRACE_BUCKET, MAPGEN_TRACE_ENDPOINT and the AWS_* "
            "credentials) by outcome. Pending rounds hold an event or field this reader does not know yet."
        ),
    )
    status.add_argument("--directory", type=Path, help="count a folder laid out like the bucket instead")
    status.add_argument("--prefix", help="the key prefix to count (default MAPGEN_TRACE_PREFIX or v2/)")
    status.set_defaults(handler=_trace_ingest_status)


def _add_theater_upgrades_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    parser = commands.add_parser(
        "theater-upgrades",
        help="list the stock weapon upgrades that change magazines or reloads",
        description=(
            "Read the stock theater from the game's insurgency_misc_dir.vpk and print JSON with each weapon "
            "of the stock kits, its upgrades that change magazines or reloads, and which upgrades the bot kits use."
        ),
    )
    parser.add_argument("vpk", type=Path, help="the game's insurgency_misc_dir.vpk")
    parser.set_defaults(handler=_theater_upgrades)


def _add_spawn_stay_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    parser = commands.add_parser(
        "spawn-stay",
        help="count the defenders still in their spawn zone 30 s and 60 s into puppet-hold rounds",
        description=(
            "Read the mapgen_telemetry position lines of each round's server log and print JSON with the "
            "number of Insurgent bots inside the defender spawn zone of the stage at 30 s and at 60 s, per "
            "round and per map."
        ),
    )
    parser.add_argument("bsp", type=Path, help="the map's .bsp")
    parser.add_argument("script", type=Path, help="the map's script (.txt)")
    parser.add_argument("logs", type=Path, nargs="+", help="one server log file per round")
    parser.add_argument("--stage", type=int, default=0, help="the active stage (default 0)")
    parser.set_defaults(handler=_spawn_stay)


def _bot_reaction(arguments: argparse.Namespace) -> int:
    try:
        mesh = load_collision_mesh(arguments.bsp)
        rounds = []
        for log in arguments.logs:
            lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
            parsed = round_telemetry.parse_round(lines)
            rounds.append(bot_reaction.measure(parsed.samples, parsed.fires, parsed.deaths, mesh))
    except (*INPUT_ERRORS, OSError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    sys.stdout.write(bot_reaction.measure_json(rounds))
    return 0


def _add_bot_reaction_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    parser = commands.add_parser(
        "bot-reaction",
        help="measure how long Insurgent bots take to react after they see a puppet",
        description=(
            "Read the telemetry lines of rounds on one map and print JSON with each Insurgent bot's time from "
            "its first sight of a Security puppet to its first turn, move or shot, and a summary."
        ),
    )
    parser.add_argument("--bsp", type=Path, required=True, help="the compiled map the rounds were played on")
    parser.add_argument("logs", type=Path, nargs="+", help="one server log file per round")
    parser.set_defaults(handler=_bot_reaction)


def _add_nav_compare_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    parser = commands.add_parser(
        "nav-compare",
        help="compare our nav with a stock map's",
        description=(
            "Print JSON with the features bots read from each nav (areas, attributes, hiding spots, encounter "
            "paths, place names, Insurgency area data) and the ones that differ."
        ),
    )
    parser.add_argument("ours", type=Path, help="our .nav file")
    parser.add_argument("stock", type=Path, help="a stock map's .nav file")
    parser.add_argument(
        "--point",
        type=_point,
        action="append",
        default=[],
        metavar="X,Y,Z",
        help="a position (a control point) to count hiding spots around; repeat for more",
    )
    parser.add_argument("--radius", type=float, default=1500.0, help="units around each --point (default 1500)")
    parser.set_defaults(handler=_nav_compare)


def _add_bot_idle_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    parser = commands.add_parser(
        "bot-idle",
        help="measure how long bots take to first move in a round",
        description=(
            "Read the mapgen_telemetry position lines of a round's server log and print JSON with each bot's "
            "time to first move and the fraction of bots idle for more than 30 s."
        ),
    )
    parser.add_argument("logs", type=Path, nargs="+", help="server log files of one round")
    parser.set_defaults(handler=_bot_idle)


def _add_validate_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    validate = commands.add_parser(
        "validate",
        help="check a compiled map",
        description=(
            "Check a compiled map: every stage resolves, spawn points sit in their zone with clearance, "
            "team numbers and control point links match the script, one viewpoint exists and no limit is "
            "80% full. Reads the .nav, .txt and .ids.json next to the BSP. Prints a JSON document of "
            "findings on stdout and the same as text on stderr. Exits 1 on any finding."
        ),
    )
    validate.add_argument("bsp", type=Path, help="the compiled DIR/<name>.bsp")
    validate.set_defaults(handler=_validate)


def _add_report_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]", analyzers: Registry) -> None:
    report = commands.add_parser(
        "report",
        help="write the HTML report of a corpus map",
        description=(
            "Write <out>/<map>/report.html: the plan views, every metric of the map and where it falls in the "
            "corpus range. Run `mapgen analyze all` for the map and `mapgen corpus metrics` first. "
            "Exits 2 and lists the known maps when the map is not in the corpus."
        ),
    )
    report.add_argument("map", help="the corpus map, for example ministry_coop")
    report.add_argument(
        "--out", type=Path, default=DEFAULT_REPORT_OUT, help=f"output directory (default: {DEFAULT_REPORT_OUT})"
    )
    report.add_argument(
        "--analyzed", type=Path, default=DEFAULT_ANALYZE_OUT, help=f"analyzer output (default: {DEFAULT_ANALYZE_OUT})"
    )
    report.add_argument(
        "--ranges", type=Path, default=DEFAULT_METRICS_OUT, help=f"corpus ranges (default: {DEFAULT_METRICS_OUT})"
    )
    report.add_argument(
        "--corpus", type=Path, help=f"the corpus directory (default: ${CORPUS_ENV}, else {DEFAULT_CORPUS})"
    )
    report.add_argument("--nav", type=Path, help="a nav file to read instead of the corpus map's nav")
    report.add_argument(
        "--built",
        type=Path,
        metavar="DIR",
        help=(
            "report on a built map: DIR/<map>/ holds <map>.bsp, <map>.nav, <map>.txt and <map>.ids.json. "
            "The analyzers run on it directly, and the page adds the spec's targets and the findings with spec IDs"
        ),
    )
    report.add_argument("--spec", type=Path, help="with --built: the map spec whose `targets` the report checks")
    report.add_argument(
        "--ids", type=Path, help="with --built: the spec-ID map (default: <map>.ids.json beside the BSP)"
    )
    report.add_argument("--botlog", type=Path, help="with --built: the JSON `mapgen botlog` wrote, for stuck clusters")
    report.set_defaults(handler=lambda arguments: _report(arguments, analyzers))


def _add_loop_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]", analyzers: Registry) -> None:
    loop = commands.add_parser(
        "loop",
        help="run the whole build loop for a map spec",
        description=(
            "Run lint, build, remote build, validate, the stuck-rate gate and the report for a map spec, and write "
            "everything into DIR: the map's files in DIR/<map>/, the report in DIR/report/ and DIR/loop.json with "
            "the result of each step. Stops at the first failing step and exits 1. Needs the corpus ranges "
            "(`mapgen corpus metrics`) and the build service (MAPGEN_BUILD_URL, MAPGEN_BUILD_TOKEN)."
        ),
    )
    loop.add_argument("spec", type=Path, help="the spec YAML file")
    loop.add_argument("--out", type=Path, required=True, help="the one folder for everything")
    loop.add_argument("--rounds", type=int, default=3, choices=[1, 2, 3], help="bot rounds to play (default 3)")
    loop.add_argument("--round-minutes", type=int, default=15, help="minutes of each round, 5 to 30 (default 15)")
    loop.add_argument(
        "--timescale", type=int, default=4, choices=range(1, 17), help="engine time scale, 1 to 16 (default 4)"
    )
    loop.add_argument("--bots-per-team", type=int, default=None, help="bots on each team (service default 6)")
    loop.add_argument("--wait-minutes", type=float, default=240.0, help="give up waiting for the build after this long")
    loop.add_argument(
        "--ranges", type=Path, default=DEFAULT_METRICS_OUT, help=f"corpus ranges (default: {DEFAULT_METRICS_OUT})"
    )
    loop.add_argument(
        "--baselines",
        type=Path,
        default=DEFAULT_BASELINES,
        help=f"the file with the shipped-nav stuck baselines (default: {DEFAULT_BASELINES})",
    )
    loop.set_defaults(handler=lambda arguments: _loop(arguments, analyzers))


def build_parser(registry: Registry | None = None) -> argparse.ArgumentParser:
    """The argument parser; registry defaults to every analyzer in the package."""
    analyzers = registered() if registry is None else registry
    parser = argparse.ArgumentParser(prog="mapgen", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    _add_build_commands(commands)
    _add_sim_parser(commands)
    _add_stuck_episodes_parser(commands)

    corpus = commands.add_parser("corpus", help="work with the official map corpus")
    corpus_commands = corpus.add_subparsers(dest="corpus_command", required=True, metavar="COMMAND")
    verify_parser = corpus_commands.add_parser(
        "verify",
        help="check every file MANIFEST.json lists against its size and sha256",
        description=(
            "Check every file MANIFEST.json lists against its size and sha256. "
            "Exits 1 and lists the problems when any file is missing or differs."
        ),
    )
    verify_parser.add_argument(
        "dir",
        nargs="?",
        type=Path,
        help=f"the corpus directory (default: ${CORPUS_ENV}, else {DEFAULT_CORPUS})",
    )
    verify_parser.set_defaults(handler=_corpus_verify)
    import_parser = corpus_commands.add_parser(
        "import",
        help="build the corpus directory from an Insurgency install",
        description=(
            "Copy every checkpoint map's BSP, nav, map script and overview from an "
            "Insurgency install into OUT, one directory per map, and write MANIFEST.json. "
            "OUT must be outside any git repository."
        ),
    )
    import_parser.add_argument("game_dir", type=Path, help="the game install (the directory holding insurgency/)")
    import_parser.add_argument("out", type=Path, help="the corpus directory to write")
    import_parser.set_defaults(handler=_corpus_import)

    metrics_parser = corpus_commands.add_parser(
        "metrics",
        help="write the spread of every metric across the corpus maps",
        description=(
            "Read the analyzer output of every corpus map (from `mapgen analyze all`) and write min, quartiles, "
            "median and max of every numeric metric, with the maps that hold the min and max. "
            "Exits 1 when a map has no analyzer output."
        ),
    )
    metrics_parser.add_argument(
        "--analyzed", type=Path, default=DEFAULT_ANALYZE_OUT, help=f"analyzer output (default: {DEFAULT_ANALYZE_OUT})"
    )
    metrics_parser.add_argument(
        "--out", type=Path, default=DEFAULT_METRICS_OUT, help=f"output file (default: {DEFAULT_METRICS_OUT})"
    )
    metrics_parser.add_argument(
        "--corpus", type=Path, help=f"the corpus directory (default: ${CORPUS_ENV}, else {DEFAULT_CORPUS})"
    )
    metrics_parser.set_defaults(handler=_corpus_metrics)

    _add_run_parser(corpus_commands)

    analyze = commands.add_parser(
        "analyze",
        help="run an analyzer on a corpus map and write its JSON",
        description=(
            "Run one analyzer (or 'all') on one corpus map and write <out>/<map>/<analyzer>.json. "
            "An analyzer that uses another analyzer's output runs it and writes it there too; "
            "JSON already in <out> is never read. "
            "Exits 2 and lists the known maps when the map is not in the corpus."
        ),
    )
    analyze.add_argument("analyzer", choices=["all", *analyzers.names()], help="the analyzer to run, or 'all'")
    analyze.add_argument("map", help="the corpus map, for example ministry_coop")
    analyze.add_argument(
        "--out", type=Path, default=DEFAULT_ANALYZE_OUT, help=f"output directory (default: {DEFAULT_ANALYZE_OUT})"
    )
    analyze.add_argument(
        "--corpus",
        type=Path,
        help=f"the corpus directory (default: ${CORPUS_ENV}, else {DEFAULT_CORPUS})",
    )
    analyze.add_argument(
        "--nav",
        type=Path,
        help="a nav file to read instead of the corpus map's nav, for every analyzer that reads the nav",
    )
    analyze.add_argument(
        "--no-cache",
        action="store_true",
        help="neither read nor write the analyzer output cache (also: MAPGEN_NO_CACHE=1)",
    )
    analyze.set_defaults(handler=lambda arguments: _analyze(arguments, analyzers))

    plan = commands.add_parser(
        "plan",
        help="draw the plan view of a corpus map",
        description=(
            "Write one top-down PNG per checkpoint stage to <out>/<map>/stage-<n>.png: nav areas shaded by "
            "height, the stage's objective and spawn zones, and bot-log points and movement heat when "
            "--events is given. "
            "Exits 2 and lists the known maps when the map is not in the corpus."
        ),
    )
    plan.add_argument("map", help="the corpus map, for example ministry_coop")
    plan.add_argument(
        "--out", type=Path, default=DEFAULT_PLAN_OUT, help=f"output directory (default: {DEFAULT_PLAN_OUT})"
    )
    plan.add_argument(
        "--corpus", type=Path, help=f"the corpus directory (default: ${CORPUS_ENV}, else {DEFAULT_CORPUS})"
    )
    plan.add_argument("--nav", type=Path, help="a nav file to read instead of the corpus map's nav")
    plan.add_argument("--events", type=Path, help="a bot-log JSON file: its kill, death and stuck points are drawn")
    plan.set_defaults(handler=lambda arguments: _plan(arguments, analyzers))

    _add_botlog_parser(commands, analyzers)

    _add_report_parser(commands, analyzers)
    _add_loop_parser(commands, analyzers)

    index = commands.add_parser(
        "index",
        help="write the index page that compares all corpus maps",
        description=(
            "Write <out>/index.html: the headline metrics of every corpus map side by side, with a link to "
            "<map>/report.html for each. Write the reports into the same <out> with `mapgen report`."
        ),
    )
    index.add_argument(
        "--out", type=Path, default=DEFAULT_REPORT_OUT, help=f"output directory (default: {DEFAULT_REPORT_OUT})"
    )
    index.add_argument(
        "--analyzed", type=Path, default=DEFAULT_ANALYZE_OUT, help=f"analyzer output (default: {DEFAULT_ANALYZE_OUT})"
    )
    index.add_argument(
        "--ranges", type=Path, default=DEFAULT_METRICS_OUT, help=f"corpus ranges (default: {DEFAULT_METRICS_OUT})"
    )
    index.set_defaults(handler=lambda arguments: _index(arguments, analyzers))
    return parser


def main(argv: Sequence[str] | None = None, registry: Registry | None = None) -> int:
    arguments = build_parser(registry).parse_args(argv)
    result: int = arguments.handler(arguments)
    return result


def _theater_values(arguments: argparse.Namespace) -> int:
    try:
        stock = json.loads(arguments.stock.read_text(encoding="utf-8"))
        tug = json.loads(arguments.tug.read_text(encoding="utf-8"))
        if not isinstance(stock, dict) or not isinstance(tug, dict):
            raise theater_values.TheaterValuesError("a theater report is not a JSON object")
        theater_values.write(theater_values.document(stock, tug), arguments.out, arguments.page)
    except (OSError, ValueError) as error:
        print(f"mapgen: {error}", file=sys.stderr)
        return 1
    return 0


def _add_theater_values_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    parser = commands.add_parser(
        "theater-values",
        help="write the stock and TUG values of every theater key the simulator reads",
        description=(
            "Read two reports of `mapgen theater-records` (the stock theater and the TUG 3.9 theater) and write "
            "the value of each key the simulator reads in both: the JSON values file and the table in the "
            "mechanics inventory. A key a theater leaves unset is written as unset."
        ),
    )
    parser.add_argument("stock", type=Path, help="the theater-records report of the stock theater")
    parser.add_argument("tug", type=Path, help="the theater-records report of the TUG 3.9 theater")
    parser.add_argument("--out", type=Path, default=theater_values.VALUES_FILE, help="the values file to write")
    parser.add_argument(
        "--page", type=Path, default=Path("docs/design/game-mechanics.md"), help="the page whose table to rewrite"
    )
    parser.set_defaults(handler=_theater_values)


def _add_theater_records_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    parser = commands.add_parser(
        "theater-records",
        help="read the theater into weapon, ammo, explosive, upgrade and class records",
        description=(
            "Read a theater, merge its #base files and imports as the game does, and print JSON with the "
            "weapon, ammo, explosive, upgrade and player template records. Every value names its file and key "
            "path. The report holds numbers, definition names and key paths only."
        ),
    )
    parser.add_argument(
        "theater",
        type=Path,
        help="the game's insurgency_misc_dir.vpk, a theater file, or a directory holding default.theater",
    )
    parser.add_argument(
        "--mode",
        help="read default_<mode>.theater (for example checkpoint) instead of default.theater; "
        "the squads are defined in the mode theaters",
    )
    parser.set_defaults(handler=_theater_records)


if __name__ == "__main__":
    sys.exit(main())
