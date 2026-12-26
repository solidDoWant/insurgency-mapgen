import json
import re
import subprocess
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TypedDict, Unpack

import pytest

from mapgen.build.remote import RemoteBuildError
from mapgen.generate.brief import Brief
from mapgen.generate.gate import GateResult, git_commit, run_gate, streak_length
from mapgen.generate.llm import LLMError, LLMResponse
from mapgen.generate.loop import BuildOutcome, RecordedBuilds
from tests.generate.test_loop import BUILDER, COMPILE_ERROR, DIRECTOR, PASS, brief


class Script:
    """Answers each call with the next scripted text; an exception in the script is raised instead."""

    def __init__(self, answers: Sequence[str | Exception]) -> None:
        self.answers = list(answers)

    def complete(self, prompt: str) -> LLMResponse:
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return LLMResponse(answer, "claude-sonnet-5-5", 5, 7, 11, 13, 0.25)


class Router:
    """Answers a Director prompt with the plan and a Builder prompt with the spec, however often each is asked."""

    def complete(self, prompt: str) -> LLMResponse:
        text = DIRECTOR if "You are the Director" in prompt else BUILDER
        return LLMResponse(text, "claude-sonnet-5-5", 5, 7, 11, 13, 0.25)


def passing(count: int) -> list[str]:
    return [DIRECTOR, BUILDER] * count


def tagged(tag: str) -> BuildOutcome:
    return BuildOutcome({**PASS.summary, "builder_tag": tag}, PASS.validation)


class Recorded(TypedDict, total=False):
    """The keywords of ``run_gate`` whose values the streak records."""

    baselines: Sequence[Mapping[str, Any]]
    model: str
    claude_version: str
    commit: str | None


class GateOptions(Recorded, total=False):
    """The keywords of ``run_gate`` that these tests set."""

    from_seed: int
    target: int
    max_maps: int
    brief_for: Callable[[int], Brief]
    clock: Callable[[], float]
    parallel: int


def gate(out: Path, llm: Script | Router, builds: Sequence[BuildOutcome], **options: Unpack[GateOptions]) -> GateResult:
    options.setdefault("commit", "abc")
    options.setdefault("clock", lambda: 100.0)
    options.setdefault("brief_for", lambda seed: brief().model_copy(update={"seed": seed}))
    return run_gate(llm, RecordedBuilds(builds), out, **options)


def read(out: Path) -> dict[str, Any]:
    document: dict[str, Any] = json.loads((out / "streak.json").read_text())
    return document


def test_consecutive_seeds_pass_and_reach_the_target(tmp_path: Path) -> None:
    result = gate(tmp_path, Script(passing(3)), [PASS] * 3, target=3)
    document = read(tmp_path)
    assert result.document["passed"] is True
    assert document["streak"] == 3
    assert [m["seed"] for m in document["maps"]] == [1, 2, 3]
    assert {m["map"] for m in document["maps"]} == {"first"}
    assert set(document["maps"][0]) == {"seed", "map", "outcome", "revisions", "wall_seconds", "tokens"}
    assert document["schema"] == {"name": "gate-streak", "version": 1}
    assert document["totals"]["maps"] == 3
    assert document["totals"]["revisions"] == 3
    assert document["totals"]["input_tokens"] == 3 * 2 * 5
    assert document["maps"][0]["tokens"]["cache_creation_input_tokens"] == 2 * 11
    assert document["maps"][0]["tokens"]["total_cost_usd"] == 0.5
    assert document["totals"]["cache_creation_input_tokens"] == 3 * 2 * 11
    assert document["totals"]["cache_read_input_tokens"] == 3 * 2 * 13
    assert document["totals"]["total_cost_usd"] == 1.5


def test_a_failure_resets_the_streak_and_a_later_pass_counts_again(tmp_path: Path) -> None:
    # Seed 2 fails: three Builder outputs that do not build.
    builds = [PASS, COMPILE_ERROR, COMPILE_ERROR, COMPILE_ERROR, PASS]
    gate(tmp_path, Router(), builds, target=99, max_maps=3)
    document = read(tmp_path)
    assert [m["outcome"] for m in document["maps"]] == ["passed", "failed", "passed"]
    assert document["streak"] == 1
    assert document["passed"] is False


def test_an_error_stops_the_gate_without_touching_the_streak_and_the_seed_reruns(tmp_path: Path) -> None:
    answers: list[str | Exception] = [DIRECTOR, BUILDER, LLMError("usage limit")]
    result = gate(tmp_path, Script(answers), [PASS], target=5)
    assert result.stopped is not None
    assert "seed 2" in result.stopped
    assert [m["seed"] for m in read(tmp_path)["maps"]] == [1]
    gate(tmp_path, Script(passing(1)), [PASS], target=5, max_maps=1)
    assert [m["seed"] for m in read(tmp_path)["maps"]] == [1, 2]
    assert read(tmp_path)["streak"] == 2


def test_a_build_service_error_is_also_an_error(tmp_path: Path) -> None:
    result = gate(tmp_path, Script([DIRECTOR, BUILDER]), [], target=2)
    assert result.stopped is not None
    assert read(tmp_path)["maps"] == []


def test_from_seed_continues_after_a_reset(tmp_path: Path) -> None:
    gate(tmp_path, Script(passing(1)), [PASS], target=9, max_maps=1)
    gate(tmp_path, Script(passing(1)), [PASS], target=9, max_maps=1, from_seed=7)
    document = read(tmp_path)
    assert [m["seed"] for m in document["maps"]] == [7]
    assert document["streak"] == 1


@pytest.mark.parametrize(
    "change",
    [{"commit": "def"}, {"model": "other-model"}, {"claude_version": "9.9"}, {"baselines": [{"map": "x"}]}],
)
def test_a_changed_recorded_value_starts_a_new_streak(tmp_path: Path, change: Recorded) -> None:
    gate(tmp_path, Script(passing(1)), [PASS], target=9, max_maps=1)
    gate(tmp_path, Script(passing(1)), [PASS], target=9, max_maps=1, **change)
    document = read(tmp_path)
    assert [m["seed"] for m in document["maps"]] == [1]
    assert document["streak"] == 1


def test_a_changed_builder_image_starts_a_new_streak(tmp_path: Path) -> None:
    gate(tmp_path, Script(passing(2)), [tagged("a"), tagged("a")], target=9, max_maps=2)
    assert read(tmp_path)["environment"]["builder_tag"] == "a"
    assert read(tmp_path)["streak"] == 2
    gate(tmp_path, Script(passing(1)), [tagged("b")], target=9, max_maps=1)
    document = read(tmp_path)
    assert [m["seed"] for m in document["maps"]] == [3]
    assert document["environment"]["builder_tag"] == "b"
    assert document["streak"] == 1


def test_the_same_values_keep_the_streak(tmp_path: Path) -> None:
    gate(tmp_path, Script(passing(1)), [tagged("a")], target=9, max_maps=1)
    gate(tmp_path, Script(passing(1)), [tagged("a")], target=9, max_maps=1)
    assert read(tmp_path)["streak"] == 2


def test_a_result_waits_for_every_lower_seed() -> None:
    def item(seed: int, outcome: str = "passed") -> dict[str, object]:
        return {"seed": seed, "outcome": outcome}

    assert streak_length([item(1), item(2), item(4)]) == 2
    assert streak_length([item(4), item(2), item(1), item(3)]) == 4
    assert streak_length([item(1), item(2, "failed"), item(3)]) == 1
    assert streak_length([item(1), item(2, "failed")]) == 0


def test_the_streak_file_is_byte_identical_across_runs(tmp_path: Path) -> None:
    gate(tmp_path / "a", Script(passing(2)), [PASS] * 2, target=2)
    gate(tmp_path / "b", Script(passing(2)), [PASS] * 2, target=2)
    assert (tmp_path / "a" / "streak.json").read_bytes() == (tmp_path / "b" / "streak.json").read_bytes()


class Gated:
    """A fake build runner that holds the first build of each seed until the test releases it.

    The seed is read from the folder name. Seeds in `failing` always fail to compile; the others pass.
    The test controls the finishing order with events, never with sleeps.
    """

    def __init__(self, failing: Sequence[int] = (), erroring: Sequence[int] = ()) -> None:
        self.failing = set(failing)
        self.erroring = set(erroring)
        self.begun: dict[int, threading.Event] = {s: threading.Event() for s in range(1, 30)}
        self.release: dict[int, threading.Event] = {s: threading.Event() for s in range(1, 30)}
        self.waited: set[int] = set()
        self.done: dict[int, threading.Event] = {s: threading.Event() for s in range(1, 30)}
        self.builds: dict[int, int] = {}
        self.lock = threading.Lock()

    @staticmethod
    def seed_of(folder: Path) -> int:
        return next(int(part[1:]) for part in reversed(folder.parts) if re.fullmatch(r"s\d+", part))

    def compile(self, built: object, folder: Path) -> Path:
        raise RemoteBuildError("no compile in this recording")

    def build(self, built: object, folder: Path) -> BuildOutcome:
        seed = self.seed_of(folder)
        with self.lock:
            first = seed not in self.waited
            self.waited.add(seed)
        if first:
            self.begun[seed].set()
            assert self.release[seed].wait(timeout=60)
        if seed in self.erroring:
            raise RemoteBuildError("infrastructure")
        with self.lock:
            self.builds[seed] = self.builds.get(seed, 0) + 1
            if seed not in self.failing or self.builds[seed] == 3:
                self.done[seed].set()
        return COMPILE_ERROR if seed in self.failing else tagged("tag")


def run_in_thread(out: Path, runner: Gated, **options: Unpack[GateOptions]) -> tuple[threading.Thread, dict[str, Any]]:
    holder: dict[str, Any] = {}

    def target() -> None:
        options.setdefault("commit", "abc")
        options.setdefault("clock", lambda: 100.0)
        options.setdefault("brief_for", lambda seed: brief().model_copy(update={"seed": seed, "name": f"s{seed}"}))
        holder["result"] = run_gate(Router(), runner, out, **options)

    thread = threading.Thread(target=target)
    thread.start()
    return thread, holder


def finish(thread: threading.Thread) -> None:
    thread.join(timeout=60)
    assert not thread.is_alive()


def await_begun(runner: Gated, *seeds: int) -> None:
    for seed in seeds:
        assert runner.begun[seed].wait(timeout=60)


def test_seeds_that_finish_out_of_order_are_recorded_in_seed_order(tmp_path: Path) -> None:
    runner = Gated()
    thread, holder = run_in_thread(tmp_path, runner, target=3, parallel=3)
    await_begun(runner, 1, 2, 3)
    runner.release[3].set()
    runner.release[2].set()
    runner.release[1].set()
    finish(thread)
    document = holder["result"].document
    assert [m["seed"] for m in document["maps"]] == [1, 2, 3]
    assert document["streak"] == 3
    assert document["passed"] is True


def test_no_new_seed_starts_once_the_started_seeds_can_reach_the_target(tmp_path: Path) -> None:
    runner = Gated()
    thread, holder = run_in_thread(tmp_path, runner, target=2, parallel=5)
    await_begun(runner, 1, 2)
    for seed in (1, 2):
        runner.release[seed].set()
    finish(thread)
    assert not runner.begun[3].is_set()
    assert [m["seed"] for m in holder["result"].document["maps"]] == [1, 2]


def test_a_failure_behind_a_running_pass_stops_new_seeds_and_the_pass_still_counts(tmp_path: Path) -> None:
    runner = Gated(failing=[2])
    thread, holder = run_in_thread(tmp_path, runner, target=9, parallel=2, max_maps=3)
    await_begun(runner, 1, 2)
    runner.release[2].set()
    # Seed 2 failed while seed 1 still runs: seed 3 must not start before seed 1 is done.
    assert runner.done[2].wait(timeout=60)
    # An absence check needs a bounded wait; it passes whatever the speed and fails when seed 3 starts early.
    assert not runner.begun[3].wait(timeout=1)
    runner.release[1].set()
    await_begun(runner, 3)
    runner.release[3].set()
    finish(thread)
    document = holder["result"].document
    assert [(m["seed"], m["outcome"]) for m in document["maps"]] == [(1, "passed"), (2, "failed"), (3, "passed")]
    assert document["streak"] == 1


def test_an_error_in_the_middle_drops_later_seeds_and_keeps_earlier_ones(tmp_path: Path) -> None:
    runner = Gated(erroring=[2])
    # A seed above 3 may start before the error is seen; it must not block.
    for seed in range(4, 30):
        runner.release[seed].set()
    thread, holder = run_in_thread(tmp_path, runner, target=9, parallel=3)
    await_begun(runner, 1, 2, 3)
    runner.release[3].set()
    runner.release[2].set()
    runner.release[1].set()
    finish(thread)
    result = holder["result"]
    assert result.stopped is not None
    assert "seed 2" in result.stopped
    assert [m["seed"] for m in read(tmp_path)["maps"]] == [1]


def test_parallel_one_writes_the_same_streak_file_as_the_sequential_run(tmp_path: Path) -> None:
    runner = Gated()
    for seed in runner.release:
        runner.release[seed].set()
    thread, _ = run_in_thread(tmp_path / "one", runner, target=3, parallel=1)
    finish(thread)
    sequential = Gated()
    for seed in sequential.release:
        sequential.release[seed].set()
    thread, _ = run_in_thread(tmp_path / "many", sequential, target=3, parallel=3)
    finish(thread)
    assert (tmp_path / "one" / "streak.json").read_bytes() == (tmp_path / "many" / "streak.json").read_bytes()


def test_an_unknown_commit_never_continues_a_saved_streak(tmp_path: Path) -> None:
    gate(tmp_path, Script(passing(1)), [PASS], target=9, max_maps=1, commit=None)
    gate(tmp_path, Script(passing(1)), [PASS], target=9, max_maps=1, commit=None)
    document = read(tmp_path)
    assert [m["seed"] for m in document["maps"]] == [1]
    assert document["streak"] == 1


def test_the_commit_is_that_of_the_code_whatever_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = Path(__file__).resolve().parents[2]
    expected = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=code, capture_output=True, text=True, check=True
    ).stdout.strip()
    plain = tmp_path / "plain"
    plain.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=other, check=True)
    subprocess.run(
        ["git", "-c", "user.email=a@b", "-c", "user.name=x", "commit", "-q", "--allow-empty", "-m", "x"],
        cwd=other,
        check=True,
    )
    for folder in (plain, other):
        monkeypatch.chdir(folder)
        assert git_commit() == expected
