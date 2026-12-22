"""The LLM implementations: `claude -p` against a fake executable on PATH, and the recorded replay."""

import json
import os
import stat
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from mapgen.generate.llm import (
    MODEL,
    AnthropicLLM,
    ClaudeCodeLLM,
    LLMError,
    LLMResponse,
    RecordedCall,
    RecordedLLM,
    prompt_sha256,
    record,
    recorded_call_from_json,
)

# A stand-in for `claude`: it logs its arguments, working directory and standard input
# to $FAKE_CLAUDE_LOG, then prints $FAKE_CLAUDE_OUTPUT and exits with $FAKE_CLAUDE_EXIT.
FAKE_CLAUDE = f"""#!{sys.executable}
import json, os, sys
with open(os.environ["FAKE_CLAUDE_LOG"], "a", encoding="utf-8") as log:
    log.write(json.dumps({{"argv": sys.argv[1:], "cwd": os.getcwd(), "files": sorted(os.listdir(".")),
                          "stdin": sys.stdin.read()}}) + "\\n")
if sys.argv[1:] == ["--version"]:
    print("9.9.9 (Claude Code)")
else:
    sys.stdout.write(os.environ["FAKE_CLAUDE_OUTPUT"])
sys.exit(int(os.environ.get("FAKE_CLAUDE_EXIT", "0")))
"""


@pytest.fixture
def fake_claude(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    executable = bin_dir / "claude"
    executable.write_text(FAKE_CLAUDE, encoding="utf-8")
    executable.chmod(executable.stat().st_mode | stat.S_IXUSR)
    log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(log))
    return log


def _answer(monkeypatch: pytest.MonkeyPatch, document: object, exit_code: int = 0) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_OUTPUT", json.dumps(document))
    monkeypatch.setenv("FAKE_CLAUDE_EXIT", str(exit_code))


def _calls(log: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


def test_claude_returns_text_model_and_tokens(fake_claude: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _answer(
        monkeypatch,
        {
            "type": "result",
            "is_error": False,
            "result": "```yaml\nstages: []\n```",
            "usage": {"input_tokens": 1200, "output_tokens": 345},
            "modelUsage": {"claude-sonnet-5-5": {"inputTokens": 1200}},
        },
    )
    response = ClaudeCodeLLM().complete("the prompt")
    assert response == LLMResponse("```yaml\nstages: []\n```", "claude-sonnet-5-5", 1200, 345)


def test_claude_reports_null_tokens_when_usage_is_missing(fake_claude: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _answer(monkeypatch, {"type": "result", "is_error": False, "result": "ok"})
    response = ClaudeCodeLLM().complete("the prompt")
    assert response.input_tokens is None
    assert response.output_tokens is None
    assert response.model == MODEL
    assert response.to_json() == {
        "text": "ok",
        "model": MODEL,
        "input_tokens": None,
        "output_tokens": None,
        "cache_creation_input_tokens": None,
        "cache_read_input_tokens": None,
        "total_cost_usd": None,
    }


def test_claude_returns_cache_tokens_and_cost(fake_claude: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _answer(
        monkeypatch,
        {
            "type": "result",
            "is_error": False,
            "result": "ok",
            "total_cost_usd": 0.125,
            "usage": {
                "input_tokens": 6,
                "output_tokens": 345,
                "cache_creation_input_tokens": 9000,
                "cache_read_input_tokens": 41000,
            },
        },
    )
    response = ClaudeCodeLLM().complete("the prompt")
    assert response == LLMResponse("ok", MODEL, 6, 345, 9000, 41000, 0.125)
    call = RecordedCall(prompt_sha256("the prompt"), response)
    assert recorded_call_from_json(call.to_json(), "call") == call


def test_a_recording_without_the_cost_fields_still_loads() -> None:
    old = {"prompt_sha256": "ab", "response": {"text": "t", "model": MODEL, "input_tokens": 3, "output_tokens": 4}}
    assert recorded_call_from_json(old, "call").response == LLMResponse("t", MODEL, 3, 4, None, None, None)


def test_a_recording_with_a_negative_cost_is_refused() -> None:
    bad = {"prompt_sha256": "ab", "response": {"text": "t", "model": MODEL, "total_cost_usd": -1}}
    with pytest.raises(LLMError):
        recorded_call_from_json(bad, "call")


def test_claude_runs_isolated_with_the_pinned_model(fake_claude: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _answer(monkeypatch, {"type": "result", "is_error": False, "result": "ok"})
    ClaudeCodeLLM().complete("the prompt text")
    (call,) = _calls(fake_claude)
    argv = call["argv"]
    assert isinstance(argv, list)
    assert MODEL == "claude-sonnet-5-5"
    assert argv[0] == "-p"
    assert argv[argv.index("--model") + 1] == "claude-sonnet-5-5"
    assert argv[argv.index("--output-format") + 1] == "json"
    assert argv[argv.index("--tools") + 1] == ""
    assert "--strict-mcp-config" in argv
    assert json.loads(argv[argv.index("--mcp-config") + 1]) == {"mcpServers": {}}
    assert argv[argv.index("--setting-sources") + 1] == ""
    assert "--no-session-persistence" in argv
    assert call["stdin"] == "the prompt text"
    assert call["files"] == []
    cwd = Path(str(call["cwd"]))
    assert cwd.resolve() != Path.cwd().resolve()
    assert not cwd.exists()


def test_claude_passes_the_prompt_as_data_not_shell(fake_claude: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _answer(monkeypatch, {"type": "result", "is_error": False, "result": "ok"})
    prompt = "$(touch pwned); `id` && echo 'x' > y"
    ClaudeCodeLLM().complete(prompt)
    (call,) = _calls(fake_claude)
    assert call["stdin"] == prompt
    assert prompt not in call["argv"]  # ty: ignore[unsupported-operator]


def test_claude_version_is_reported(fake_claude: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _answer(monkeypatch, {})
    assert ClaudeCodeLLM().version() == "9.9.9 (Claude Code)"


@pytest.mark.parametrize(
    ("document", "exit_code"),
    [
        ({"type": "result", "is_error": True, "result": "Not logged in"}, 1),
        ({"type": "result", "is_error": True, "result": "usage limit reached"}, 0),
        ({"type": "result", "is_error": False}, 0),
        ("not an object", 0),
    ],
)
def test_claude_failures_raise(
    fake_claude: Path, monkeypatch: pytest.MonkeyPatch, document: object, exit_code: int
) -> None:
    _answer(monkeypatch, document, exit_code)
    with pytest.raises(LLMError):
        ClaudeCodeLLM().complete("the prompt")


def test_claude_missing_executable_raises(tmp_path: Path) -> None:
    with pytest.raises(LLMError, match="not on PATH"):
        ClaudeCodeLLM(executable=str(tmp_path / "no-such-claude")).complete("the prompt")


def _recording(*prompts: str) -> list[RecordedCall]:
    return [
        RecordedCall(prompt_sha256(prompt), LLMResponse(f"answer {index + 1}", MODEL, None, 7))
        for index, prompt in enumerate(prompts)
    ]


def test_recorded_replays_in_order() -> None:
    llm = RecordedLLM(_recording("first", "second"))
    assert llm.complete("first").text == "answer 1"
    assert llm.complete("second").text == "answer 2"


def test_recorded_fails_on_a_prompt_mismatch() -> None:
    llm = RecordedLLM(_recording("first", "second"))
    with pytest.raises(LLMError, match="call 1: the prompt does not match"):
        llm.complete("second")


def test_recorded_fails_when_the_recording_runs_out() -> None:
    llm = RecordedLLM(_recording("first"))
    llm.complete("first")
    with pytest.raises(LLMError, match="call 2: the recording has only 1 responses"):
        llm.complete("first")


def test_recorded_round_trips_through_json() -> None:
    calls: list[RecordedCall] = []
    source = RecordedLLM(_recording("one", "two"))
    record(source, "one", calls)
    record(source, "two", calls)
    assert calls[0].prompt_sha256 == prompt_sha256("one")
    replay = RecordedLLM.from_json(json.loads(json.dumps([call.to_json() for call in calls])))
    assert replay.complete("one") == LLMResponse("answer 1", MODEL, None, 7)
    assert replay.complete("two") == LLMResponse("answer 2", MODEL, None, 7)


@pytest.mark.parametrize(
    "items",
    [
        {"not": "a list"},
        [{"response": {"text": "x", "model": MODEL}}],
        [{"prompt_sha256": "0" * 64, "response": {"text": 3, "model": MODEL}}],
        [{"prompt_sha256": "0" * 64, "response": {"text": "x", "model": MODEL, "input_tokens": -1}}],
    ],
)
def test_recorded_rejects_malformed_recordings(items: object) -> None:
    with pytest.raises(LLMError):
        RecordedLLM.from_json(items)


class _FakeStream:
    def __init__(self, message: object) -> None:
        self.message = message

    def __enter__(self) -> "_FakeStream":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def get_final_message(self) -> object:
        return self.message


class _FakeClient:
    """Records the request and answers with a canned Messages API response."""

    def __init__(self, message: object) -> None:
        self.requests: list[dict[str, object]] = []
        self.messages = self
        self._message = message

    def stream(self, **request: object) -> _FakeStream:
        self.requests.append(request)
        return _FakeStream(self._message)


def _api_message(stop_reason: str = "end_turn") -> object:
    usage = SimpleNamespace(
        input_tokens=1_000, output_tokens=2_000, cache_creation_input_tokens=10_000, cache_read_input_tokens=100_000
    )
    content = [SimpleNamespace(type="text", text="spec: yes")]
    return SimpleNamespace(content=content, model=MODEL, usage=usage, stop_reason=stop_reason)


def test_api_backend_reports_text_tokens_and_cost() -> None:
    client = _FakeClient(_api_message())
    response = AnthropicLLM(client=client).complete("hello")
    assert (response.text, response.model) == ("spec: yes", MODEL)
    assert (response.input_tokens, response.output_tokens) == (1_000, 2_000)
    assert (response.cache_creation_input_tokens, response.cache_read_input_tokens) == (10_000, 100_000)
    # 1000*2 + 2000*10 + 10000*2.5 + 100000*0.1 dollars per million tokens
    assert response.total_cost_usd == pytest.approx(0.057)
    request = client.requests[0]
    assert request["model"] == MODEL
    content = request["messages"][0]["content"]  # ty: ignore[not-subscriptable]
    assert content[0]["text"] == "hello"
    assert content[0]["cache_control"] == {"type": "ephemeral"}


def test_api_backend_fails_on_a_stopped_answer() -> None:
    with pytest.raises(LLMError, match="max_tokens"):
        AnthropicLLM(client=_FakeClient(_api_message("max_tokens"))).complete("hello")


def test_api_backend_needs_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        AnthropicLLM()
