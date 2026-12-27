"""The rounds that ``generate`` and ``gate`` request run with the director on."""

from pathlib import Path
from typing import Any

import pytest

from mapgen import cli
from mapgen.generate.loop import GenerateError


class _Claude:
    name = "claude"

    def version(self) -> str:
        return "test"


def _capture(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str) -> list[dict[str, Any]]:
    baselines = tmp_path / "baselines.json"
    baselines.write_text('{"stuck_baselines": {}}', encoding="utf-8")
    seen: list[dict[str, Any]] = []

    def runner(_gateway: object, options: dict[str, Any], *_rest: object) -> object:
        seen.append(dict(options))
        return object()

    def stop(*_args: object, **_kwargs: object) -> object:
        raise GenerateError("stop")

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(cli, "ClaudeCodeLLM", _Claude)
    monkeypatch.setattr(cli, "service_from_environment", lambda: ("http://x", "token"))
    monkeypatch.setattr(cli, "Gateway", lambda *_args: object())
    monkeypatch.setattr(cli, "RemoteRunner", runner)
    monkeypatch.setattr(cli, "load_brief", lambda _path: object())
    monkeypatch.setattr(cli, name, stop)
    return seen


@pytest.mark.parametrize("command", ["gate", "generate"])
def test_rounds_are_requested_with_the_default_director(
    command: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _capture(monkeypatch, tmp_path, "run_gate" if command == "gate" else "generate")
    arguments = [command, "--baselines", str(tmp_path / "baselines.json"), "--out", str(tmp_path / "out")]
    if command == "generate":
        arguments.insert(1, str(tmp_path / "brief.yaml"))
    assert cli.main(arguments) == 1
    assert len(seen) == 1
    assert seen[0]["director"] is True
    assert seen[0]["director_security_bots"] == 6
    assert seen[0]["rounds"] == 3
    assert seen[0]["objective_check"] is True
    # The count the stored stuck-rate baselines were played with.
    assert seen[0]["insurgent_bots"] == 4


class _Api:
    name = "api"


def _choose(monkeypatch: pytest.MonkeyPatch, flags: list[str], key: str | None) -> str:
    monkeypatch.setattr(cli, "ClaudeCodeLLM", _Claude)
    monkeypatch.setattr(cli, "AnthropicLLM", _Api)
    if key is None:
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    else:
        monkeypatch.setenv("ANTHROPIC_API_KEY", key)
    arguments = cli.build_parser().parse_args(["generate", "brief.yaml", *flags])
    return str(cli._backend(arguments).name)


def test_an_api_key_in_the_environment_does_not_change_the_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _choose(monkeypatch, [], "sk-test") == "claude"


def test_the_api_backend_is_used_only_when_asked_for(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _choose(monkeypatch, ["--llm", "api"], None) == "api"
    assert _choose(monkeypatch, ["--llm", "claude"], "sk-test") == "claude"
