import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from mapgen.generate.gate import run_gate, streak_length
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


def gate(out: Path, llm: Script | Router, builds: Sequence[BuildOutcome], **options: object):  # type: ignore[no-untyped-def]
    options.setdefault("commit", "abc")
    options.setdefault("clock", lambda: 100.0)
    options.setdefault("brief_for", lambda seed: brief().model_copy(update={"seed": seed}))
    return run_gate(llm, RecordedBuilds(builds), out, **options)  # type: ignore[arg-type]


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
def test_a_changed_recorded_value_starts_a_new_streak(tmp_path: Path, change: dict[str, object]) -> None:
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
