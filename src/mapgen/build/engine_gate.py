"""The pull request gate of the engine check: send the branch's fixture and plugin source, compare the results.

CI runs this module (``.tekton/engine-check.yaml``) on a pull request that changes the puppet plugin,
the measurement code, the fixture or the golden values. It packs ``fixture_measure``, the weapons table
of the golden file and the plugin source of ``images/builder/sourcemod/`` into one tar, sends it to the
build service (``POST /engine-checks``), waits for the check, downloads its results and compares them
with the golden values of the branch (``mapgen.build.golden``). With ``--theater`` (a report of
``mapgen theater-records``) it also compares the measured fire cycles and magazine capacities with it
(``mapgen.build.theater_compare``). When the wait ends on a build that is still running, the gate exits 0
and says so (see ``TIMEOUT_MARK``). It also records the build, the pull request and the commit on the
service (``--pull-request``, ``--commit``). The agents' scheduler reads that record and runs this module
again with ``--read-build`` on a checkout of the commit, which judges the finished build the same way.
The gate fails when the comparison
fails, when the check failed, or when the service did not run the branch's plugin.

A pull request sent by Renovate skips the gate before it reads the token: a dependency bump does not
touch the plugin, and third-party code never gets the build service's token.

The module uses only the standard library and the stdlib-only parts of ``mapgen.build``, so CI runs it
with a plain Python image and ``PYTHONPATH=src``, without the project's virtualenv.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import tarfile
import time
from collections.abc import Callable, Mapping
from pathlib import Path

from mapgen.build import golden, theater_compare
from mapgen.build import plugin_source as ps
from mapgen.build.remote import (
    FINAL_STATES,
    BuildQueuedError,
    BuildUnfinishedError,
    Gateway,
    RemoteBuildError,
    RemoteResult,
    TransientGatewayError,
    remote_build,
    service_from_environment,
)

MAP_NAME = "fixture_measure"
FIXTURE_DIR = Path("tests/fixtures/src")
# The operator's nav mesh of the fixture and the hash of the VMF it was made from: the light run's stock
# bot needs them, and the service refuses a nav made from another VMF.
NAV_DIR = Path("tests/fixtures") / MAP_NAME
# ``mapgen.build.engine_check.NAV_SOURCE_SUFFIX``; the gate runs on the standard library alone, so it does
# not import that module.
NAV_SOURCE_SUFFIX = ".vmf.sha256"
GOLDEN_FILE = Path("tests/fixtures/engine_golden.json")
PLUGIN_SOURCE_DIR = Path("images/builder/sourcemod")
ENDPOINT = "/engine-checks"
# The owner's limit on the extra time a pull request may wait for the gate is 8 minutes; the check
# itself takes about 5. The CI step's timeout stops a hung gate.
WAIT_SECONDS = 7 * 60.0
POLL_SECONDS = 10.0
# Exit codes: 0 passed, 1 the check or a golden value failed, 2 the service could not be used, and
# this one when the build never left the queue. The scheduler re-runs the stage on 3 and on the line
# that starts with QUEUED_MARK, instead of sending the pull request to its worker.
EXIT_QUEUED = 3
QUEUED_MARK = "INFRA: build queued"
# With --read-build: the build has no result yet, so there is nothing to judge.
EXIT_UNFINISHED = 4
# When the wait ends on a build that has left the queue but not finished, the gate exits 0 and prints
# this line first: Pipelines-as-Code reports a Pipeline's result as success or failure only, so the
# line in the stage's text is how the timeout stays visible. A build that ends failed still fails.
TIMEOUT_MARK = "gate timeout"
REPORT_FILE = "report.json"
THEATER_REPORT_FILE = "theater_compare.json"
SUMMARY_FILE = "summary.json"
MEASURE_FILE = "measure.json"
AIM_FILE = "aim.json"
AIM_RANGE_FILE = "aim_range.json"
# The files of a build that the gate judges it by.
RESULT_FILES = (SUMMARY_FILE, MEASURE_FILE, AIM_FILE, AIM_RANGE_FILE)
# How often the gate tries to record a timeout while the service has a connection problem.
RECORD_TRIES = 3
RECORD_WAIT_SECONDS = 5.0


def is_renovate(sender: str) -> bool:
    """True for a login with ``renovate`` in it: ``renovate[bot]`` and the self-hosted
    ``infra-mk3-renovate-operator[bot]`` that opens this repository's dependency pull requests."""
    return "renovate" in sender.lower()


def plugin_files(repo: Path) -> dict[str, bytes]:
    """The plugin source of the branch, by plain name: every file the service would compile, in name order."""
    folder = repo / PLUGIN_SOURCE_DIR
    return {
        path.name: path.read_bytes()
        for path in sorted(folder.iterdir())
        if path.is_file() and ps.SOURCE_NAME.fullmatch(path.name)
    }


def pack_check(repo: Path, theater_name: str | None = None) -> bytes:
    """The engine-check tar of the branch: the fixture, its nav mesh with the hash of its VMF,
    ``options.json`` and the plugin source."""
    table = json.loads((repo / GOLDEN_FILE).read_text(encoding="utf-8"))
    fields: dict[str, object] = {"map_name": MAP_NAME, "weapons": table["weapons"]}
    if theater_name is not None:
        fields["theater"] = theater_name
    options = json.dumps(fields, sort_keys=True).encode()
    members = {
        f"{MAP_NAME}.vmf": (repo / FIXTURE_DIR / f"{MAP_NAME}.vmf").read_bytes(),
        f"{MAP_NAME}.txt": (repo / FIXTURE_DIR / f"{MAP_NAME}.txt").read_bytes(),
        f"{MAP_NAME}.nav": (repo / NAV_DIR / f"{MAP_NAME}.nav").read_bytes(),
        f"{MAP_NAME}{NAV_SOURCE_SUFFIX}": (repo / NAV_DIR / f"{MAP_NAME}{NAV_SOURCE_SUFFIX}").read_bytes(),
        "options.json": options,
        **{f"{ps.PLUGIN_DIR}/{name}": data for name, data in plugin_files(repo).items()},
    }
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def _load(path: Path) -> Mapping[str, object] | None:
    if not path.is_file():
        return None
    document = json.loads(path.read_text(encoding="utf-8"))
    return document if isinstance(document, dict) else None


def _run_phase_lines(run: Mapping[str, object]) -> list[str]:
    """The phase lines of one run of the summary's ``engine_runs``."""
    lines: list[str] = []
    total = run.get("seconds")
    if not isinstance(total, int | float):
        return []
    start = run.get("start_seconds")
    if isinstance(start, int | float):
        lines.append(
            f"phase run {run.get('name')}: server start {start:.1f} s, play {total - start:.1f} s, total {total:.1f} s"
        )
    else:
        lines.append(f"phase run {run.get('name')}: {total:.1f} s")
    lead, tail = run.get("lead_seconds"), run.get("tail_seconds")
    if isinstance(lead, int | float) and isinstance(tail, int | float):
        lines.append(
            f"phase run {run.get('name')}: {lead:.1f} s from the start commands to the plugin's first line, "
            f"{tail:.1f} s from the last step to the end"
        )
    stop = run.get("stop_seconds")
    if isinstance(stop, int | float):
        lines.append(f"phase run {run.get('name')}: {stop:.1f} s from the end of the run until the server is gone")
    steps = run.get("step_seconds")
    for step, game_seconds in sorted(steps.items()) if isinstance(steps, dict) else []:
        if isinstance(game_seconds, int | float):
            lines.append(f"phase step {run.get('name')} {step}: {game_seconds:.0f} game s")
    return lines


def phase_lines(summary: Mapping[str, object]) -> list[str]:
    """The seconds the service spent on each phase of the check, from its ``summary.json``.

    A field the service did not record (an older service) is left out, not shown as zero.
    """
    lines: list[str] = []
    if isinstance(summary.get("queue_seconds"), int | float):
        lines.append(f"phase queue: {summary['queue_seconds']:.1f} s")
    if summary.get("bsp_cached") is True:
        lines.append("phase fixture compile: cached")
    elif isinstance(summary.get("compile_seconds"), int | float):
        lines.append(f"phase fixture compile: {summary['compile_seconds']:.1f} s")
    if isinstance(summary.get("plugin_compile_seconds"), int | float):
        lines.append(f"phase plugin compile: {summary['plugin_compile_seconds']:.1f} s")
    if isinstance(summary.get("engine_setup_seconds"), int | float):
        lines.append(f"phase engine setup before the first server: {summary['engine_setup_seconds']:.1f} s")
    if isinstance(summary.get("engine_finish_seconds"), int | float):
        lines.append(f"phase engine finish after the last server: {summary['engine_finish_seconds']:.1f} s")
    runs = summary.get("engine_runs")
    for run in runs if isinstance(runs, list) else []:
        if isinstance(run, dict):
            lines += _run_phase_lines(run)
    failed = summary.get("engine_failed_steps")
    lines += [f"step with failed tries: {step}" for step in (failed if isinstance(failed, list) else [])]
    return lines


def run_gate(
    gateway: Gateway,
    repo: Path,
    out: Path,
    *,
    wait_seconds: float = WAIT_SECONDS,
    poll_seconds: float = POLL_SECONDS,
    theater: Path | None = None,
    theater_name: str | None = None,
    sleep: Callable[[float], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
    say: Callable[[str], None] = print,
) -> bool:
    """Run the check of the branch in ``repo`` on the service and say why it fails; True when it passes."""
    result = remote_build(
        gateway,
        pack_check(repo, theater_name),
        out,
        endpoint=ENDPOINT,
        wait_seconds=wait_seconds,
        poll_seconds=poll_seconds,
        progress=say,
        clock=clock,
        sleep=time.sleep if sleep is None else sleep,
    )
    return judge(gateway, repo, out, result, theater=theater, say=say)


def read_build(
    gateway: Gateway, build_id: str, repo: Path, out: Path, *, say: Callable[[str], None] = print
) -> bool | None:
    """Judge a build that was sent earlier from the commit in ``repo``; None while it is not finished."""
    if not re.fullmatch(r"build-[0-9A-Z]{26}", build_id):
        raise RemoteBuildError(f"not a build id: {build_id!r}")
    status = gateway.json(f"/builds/{build_id}")
    state = str(status.get("state"))
    if state not in FINAL_STATES:
        say(f"{build_id} is still {state}")
        return None
    out.mkdir(parents=True, exist_ok=True)
    listed = status.get("files")
    files = [name for name in RESULT_FILES if isinstance(listed, list) and name in listed]
    for name in files:
        gateway.download(f"/builds/{build_id}/{name}", out / name)
    failure, tag = status.get("failure"), status.get("builder_tag")
    result = RemoteResult(
        build_id,
        state,
        failure if isinstance(failure, str) else None,
        [out / name for name in files],
        tag if isinstance(tag, str) else None,
    )
    return judge(gateway, repo, out, result, say=say)


def judge(
    gateway: Gateway,
    repo: Path,
    out: Path,
    result: RemoteResult,
    *,
    theater: Path | None = None,
    say: Callable[[str], None] = print,
) -> bool:
    """Compare the downloaded files of a finished check with the branch in ``repo`` and say why it fails."""
    expected_hash = ps.source_sha256(plugin_files(repo))
    say(f"engine check {result.build_id}: {result.state} on builder {result.builder_tag}")
    say(f"result files: {gateway.url}/builds/{result.build_id}")
    summary = _load(out / SUMMARY_FILE) or {}
    for line in phase_lines(summary):
        say(line)
    passed = True
    if result.state != "succeeded":
        passed = False
        say(f"FAIL: the check failed: {result.failure}")
        errors = summary.get("errors")
        for error in errors if isinstance(errors, list) else []:
            say(f"  {error}")
    if summary.get("plugin") != "tar" or summary.get("plugin_sha256") != expected_hash:
        passed = False
        say(
            f"FAIL: the service did not run this branch's plugin source (plugin {summary.get('plugin')}, "
            f"hash {summary.get('plugin_sha256')}, expected {expected_hash})"
        )
    measure = _load(out / MEASURE_FILE)
    if measure is None:
        say(f"FAIL: the check returned no {MEASURE_FILE}")
        return False
    golden_values = golden._load(repo / GOLDEN_FILE)
    report = golden.compare(
        golden_values,
        measure,
        _load(out / AIM_FILE),
        _load(out / AIM_RANGE_FILE),
        cache_ran=golden.cache_ran(summary),
    )
    (out / REPORT_FILE).write_text(golden.to_json(report), encoding="utf-8")
    for row in report["values"]:  # ty: ignore[not-iterable]
        mark = "FAIL" if row["result"] in golden.FAILING else "    "
        say(f"{mark} {row['name']}: {row['result']} (expected {row['expected']}, got {row['actual']})")
    verdict = report.get("aim_range")
    rows = verdict.get("rows", []) if isinstance(verdict, dict) else []
    for row in rows:
        if not row["ok"]:
            mode = (
                ""
                if row["stance"] is None
                else f"{row['stance']} speed={row['speed_band']:g}+ sights={int(row['sights'])} "
            )
            say(
                f"FAIL aim_range {row['weapon']} {mode}{row['distance']:g} {row['axis']} {row['check']}: "
                f"std {row['actual']} outside {row['low']}..{row['high']} (expected {row['expected']}, "
                f"{row['shots']} shots)"
            )
    if not report["pass"]:
        passed = False
        say("FAIL: the results do not match the golden values")
    if theater is not None:
        comparison = theater_compare.compare(theater_compare.load(theater), measure)
        (out / THEATER_REPORT_FILE).write_text(theater_compare.to_json(comparison), encoding="utf-8")
        for line in theater_compare.failure_lines(comparison):
            say(f"FAIL: theater {line}")
        if not comparison["pass"]:
            passed = False
            say("FAIL: the measurement does not match the theater")
    return passed


def record_timeout(
    gateway: Gateway, build_id: str, pull_request: int, commit: str, sleep: Callable[[float], None] = time.sleep
) -> None:
    """Record on the service that nobody read this build, so that a late failure is still reported.

    An error is printed and changes nothing else: the stage stays neutral, because the branch is not at fault.
    """
    for attempt in range(1, RECORD_TRIES + 1):
        try:
            gateway.record_gate_timeout(build_id, pull_request, commit)
        except RemoteBuildError as error:
            if isinstance(error, TransientGatewayError) and attempt < RECORD_TRIES:
                sleep(RECORD_WAIT_SECONDS)
                continue
            print(f"could not record the timeout, so a late failure of {build_id} is not reported: {error}")
            return
        print(f"recorded {build_id} for pull request {pull_request}: a late failure is reported on master")
        return


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the engine check of this branch on the build service.")
    parser.add_argument("--repo", type=Path, default=Path(), help="the checkout of the branch")
    parser.add_argument("--out", type=Path, required=True, help="where the check's files go")
    parser.add_argument(
        "--theater", type=Path, help="a report of `mapgen theater-records`: compare it with the results"
    )
    parser.add_argument(
        "--theater-name",
        help="play the check with this theater of the server (scripts/theaters/NAME.theater) instead of the stock one",
    )
    parser.add_argument("--sender", default="", help="the login that sent the pull request")
    parser.add_argument("--pull-request", type=int, help="the pull request that the check is for")
    parser.add_argument("--commit", help="the commit in --repo; with --pull-request, a timeout is recorded")
    parser.add_argument(
        "--read-build", metavar="BUILD", help="judge this build, which an earlier run sent, and send nothing"
    )
    args = parser.parse_args(argv)
    if is_renovate(args.sender):
        print(f"engine check skipped: the pull request is from {args.sender}")
        return 0
    try:
        url, token = service_from_environment()
        if args.read_build is not None:
            passed = read_build(Gateway(url, token), args.read_build, args.repo, args.out)
            return EXIT_UNFINISHED if passed is None else 0 if passed else 1
        return (
            0
            if run_gate(Gateway(url, token), args.repo, args.out, theater=args.theater, theater_name=args.theater_name)
            else 1
        )
    except BuildQueuedError as exc:
        print(f"{QUEUED_MARK}: {exc.build_id} waited {exc.waited:.0f} s for a worker", file=sys.stderr)
        try:
            Gateway(url, token).cancel(exc.build_id)
            print(f"cancelled {exc.build_id}", file=sys.stderr)
        except (RemoteBuildError, OSError) as cancel_error:
            print(f"could not cancel {exc.build_id}: {cancel_error}", file=sys.stderr)
        return EXIT_QUEUED
    except BuildUnfinishedError as exc:
        print(
            f"{TIMEOUT_MARK}: {exc.build_id} still {exc.state} after {exc.waited:.0f} s (neutral): "
            "the check was not read, so this run proves nothing either way"
        )
        if args.pull_request is not None and args.commit:
            record_timeout(Gateway(url, token), exc.build_id, args.pull_request, args.commit)
        return 0
    except (RemoteBuildError, OSError, ValueError, KeyError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
