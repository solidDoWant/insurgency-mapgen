"""The LLM interface and its implementations.

`AnthropicLLM` calls the Messages API directly with the `anthropic` SDK and an
`ANTHROPIC_API_KEY` from the environment. The model sees only the prompt, the prompt
is cached, and the SDK retries 429 and 5xx answers with backoff. Cost comes from the
price table below, because the API reports tokens and not dollars.

`ClaudeCodeLLM` runs headless Claude Code (`claude -p`) with the machine's existing
login. Each call is isolated so the model sees only the prompt: an empty temporary
working directory, no built-in tools, no MCP servers, no user, project or local
settings (and so no memory or CLAUDE.md), and no saved session. `--bare` would also
do this, but it never reads the OAuth login, so `--setting-sources ""` is used.

`RecordedLLM` replays saved responses in order for tests: response k answers call k,
and the prompt of each call must have the sha256 recorded with it.
"""

import hashlib
import json
import os
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import anthropic

# The model for both the Director and the Builder. Changing it is an operator decision.
MODEL = "claude-sonnet-5-5"
CLAUDE_EXECUTABLE = "claude"
# Upper bound on one call, so a hung CLI fails the run instead of stalling it.
TIMEOUT_SECONDS = 1800.0
# Largest answer of one call; a spec is far smaller.
API_MAX_TOKENS = 32000
# The SDK retries 429, 5xx and connection errors this many times, with backoff.
API_MAX_RETRIES = 5
API_KEY_VARIABLE = "ANTHROPIC_API_KEY"
# US dollars per million tokens: input, output, cache write (5 minute), cache read.
# Source: the Anthropic API price list for claude-sonnet-5-5: $2.00 input, $10.00 output,
# $0.10 cache read; a 5 minute cache write costs 1.25 times the input price.
API_PRICES: dict[str, tuple[float, float, float, float]] = {MODEL: (2.0, 10.0, 2.5, 0.1)}


USAGE_KEYS = (
    "input_tokens",
    "output_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
    "total_cost_usd",
)


def sum_usage(key: str, values: Sequence[int | float]) -> int | float:
    """The sum of one usage value; costs are rounded so the total does not depend on float noise."""
    total = sum(values)
    return round(total, 6) if key == "total_cost_usd" else total


class LLMError(RuntimeError):
    """The LLM call failed: the CLI errored or gave no usable answer, or a recording does not match."""


@dataclass(frozen=True)
class LLMResponse:
    """One answer. Token counts and the cost are None when Claude reports none.

    `input_tokens` leaves out the cached input; the two cache counts hold it.
    """

    text: str
    model: str
    input_tokens: int | None
    output_tokens: int | None
    cache_creation_input_tokens: int | None = None
    cache_read_input_tokens: int | None = None
    total_cost_usd: float | None = None

    def to_json(self) -> dict[str, object]:
        return {
            "text": self.text,
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_creation_input_tokens": self.cache_creation_input_tokens,
            "cache_read_input_tokens": self.cache_read_input_tokens,
            "total_cost_usd": self.total_cost_usd,
        }


class LLM(Protocol):
    """Send a prompt, get the answer."""

    def complete(self, prompt: str) -> LLMResponse: ...


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def _token_count(usage: object, key: str) -> int | None:
    if not isinstance(usage, Mapping):
        return None
    value = usage.get(key)
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _cost(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
        return float(value)
    return None


def claude_arguments(executable: str, model: str) -> list[str]:
    """The `claude -p` command line; the prompt goes on standard input."""
    return [
        executable,
        "-p",
        "--model",
        model,
        "--output-format",
        "json",
        "--tools",
        "",
        "--strict-mcp-config",
        "--mcp-config",
        '{"mcpServers":{}}',
        "--setting-sources",
        "",
        "--no-session-persistence",
    ]


class ClaudeCodeLLM:
    """`claude -p` as a subprocess, one isolated call per prompt."""

    name = "claude"

    def __init__(
        self, model: str = MODEL, executable: str = CLAUDE_EXECUTABLE, timeout: float = TIMEOUT_SECONDS
    ) -> None:
        self.model = model
        self.executable = executable
        self.timeout = timeout

    def version(self) -> str:
        """What `claude --version` prints, for the records."""
        with tempfile.TemporaryDirectory(prefix="mapgen-claude-") as workdir:
            result = self._run([self.executable, "--version"], "", workdir, 60.0)
        if result.returncode != 0:
            raise LLMError(f"`{self.executable} --version` exited {result.returncode}: {result.stderr.strip()}")
        return result.stdout.strip()

    def complete(self, prompt: str) -> LLMResponse:
        with tempfile.TemporaryDirectory(prefix="mapgen-claude-") as workdir:
            result = self._run(claude_arguments(self.executable, self.model), prompt, workdir, self.timeout)
        try:
            answer = json.loads(result.stdout)
        except json.JSONDecodeError:
            answer = None
        if not isinstance(answer, dict):
            raise LLMError(
                f"`{self.executable} -p` exited {result.returncode} without a JSON result: "
                f"{(result.stderr or result.stdout).strip()[:500]}"
            )
        text = answer.get("result")
        if result.returncode != 0 or answer.get("is_error") or not isinstance(text, str):
            raise LLMError(f"`{self.executable} -p` failed (exit {result.returncode}): {str(text)[:500]}")
        usage = answer.get("usage")
        used = answer.get("modelUsage")
        models = sorted(used) if isinstance(used, Mapping) else []
        return LLMResponse(
            text=text,
            model=models[0] if len(models) == 1 else self.model,
            input_tokens=_token_count(usage, "input_tokens"),
            output_tokens=_token_count(usage, "output_tokens"),
            cache_creation_input_tokens=_token_count(usage, "cache_creation_input_tokens"),
            cache_read_input_tokens=_token_count(usage, "cache_read_input_tokens"),
            total_cost_usd=_cost(answer.get("total_cost_usd")),
        )

    def _run(
        self, arguments: list[str], stdin: str, workdir: str, timeout: float
    ) -> "subprocess.CompletedProcess[str]":
        try:
            return subprocess.run(
                arguments,
                input=stdin,
                capture_output=True,
                text=True,
                encoding="utf-8",
                cwd=workdir,
                timeout=timeout,
                check=False,
            )
        except FileNotFoundError as error:
            raise LLMError(f"cannot run `{self.executable}`: it is not installed or not on PATH") from error
        except subprocess.TimeoutExpired as error:
            raise LLMError(f"`{self.executable}` did not answer within {timeout:g} s") from error


def api_cost(model: str, usage: object) -> float | None:
    """Dollars for one response's usage, or None when the model has no known price."""
    prices = API_PRICES.get(model)
    counts = [_token_count(usage, key) for key in USAGE_KEYS[:4]]
    if prices is None or counts[0] is None or counts[1] is None:
        return None
    total = sum(count * price for count, price in zip(counts, prices, strict=True) if count is not None)
    return round(total / 1_000_000, 6)


class AnthropicLLM:
    """The Messages API through the `anthropic` SDK, one call per prompt."""

    name = "api"

    def __init__(self, model: str = MODEL, client: Any = None, timeout: float = TIMEOUT_SECONDS) -> None:
        self.model = model
        if client is None:
            if not os.environ.get(API_KEY_VARIABLE):
                raise LLMError(f"the API backend needs {API_KEY_VARIABLE} in the environment")
            client = anthropic.Anthropic(max_retries=API_MAX_RETRIES, timeout=timeout)
        self.client = client

    def version(self) -> str:
        return f"anthropic-sdk {anthropic.__version__}"

    def complete(self, prompt: str) -> LLMResponse:
        try:
            with self.client.messages.stream(
                model=self.model,
                max_tokens=API_MAX_TOKENS,
                messages=[
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": prompt, "cache_control": {"type": "ephemeral"}}],
                    }
                ],
            ) as stream:
                message = stream.get_final_message()
        except anthropic.APIError as error:
            raise LLMError(f"the Anthropic API failed: {type(error).__name__}: {str(error)[:500]}") from error
        if message.stop_reason in ("refusal", "max_tokens"):
            raise LLMError(f"the Anthropic API stopped with {message.stop_reason}")
        text = "".join(block.text for block in message.content if block.type == "text")
        if not text:
            raise LLMError("the Anthropic API returned no text")
        usage = message.usage
        counts = {key: _token_count(vars(usage), key) for key in USAGE_KEYS[:4]}
        return LLMResponse(
            text=text,
            model=message.model,
            input_tokens=counts["input_tokens"],
            output_tokens=counts["output_tokens"],
            cache_creation_input_tokens=counts["cache_creation_input_tokens"],
            cache_read_input_tokens=counts["cache_read_input_tokens"],
            total_cost_usd=api_cost(message.model, counts),
        )


@dataclass(frozen=True)
class RecordedCall:
    """One recorded call: the sha256 of its prompt and the response it got."""

    prompt_sha256: str
    response: LLMResponse

    def to_json(self) -> dict[str, object]:
        return {"prompt_sha256": self.prompt_sha256, "response": self.response.to_json()}


def _optional_count(value: object, where: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    raise LLMError(f"{where}: not a token count: {value!r}")


def _optional_cost(value: object, where: str) -> float | None:
    if value is None:
        return None
    cost = _cost(value)
    if cost is None:
        raise LLMError(f"{where}: not a cost: {value!r}")
    return cost


def recorded_call_from_json(item: object, where: str) -> RecordedCall:
    """A RecordedCall from its JSON form; LLMError when it is malformed."""
    if not isinstance(item, Mapping):
        raise LLMError(f"{where}: not an object")
    response = item.get("response")
    digest = item.get("prompt_sha256")
    if not isinstance(digest, str) or not isinstance(response, Mapping):
        raise LLMError(f"{where}: needs prompt_sha256 and response")
    text, model = response.get("text"), response.get("model")
    if not isinstance(text, str) or not isinstance(model, str):
        raise LLMError(f"{where}: the response needs text and model strings")
    return RecordedCall(
        digest,
        LLMResponse(
            text,
            model,
            _optional_count(response.get("input_tokens"), f"{where}.input_tokens"),
            _optional_count(response.get("output_tokens"), f"{where}.output_tokens"),
            _optional_count(response.get("cache_creation_input_tokens"), f"{where}.cache_creation_input_tokens"),
            _optional_count(response.get("cache_read_input_tokens"), f"{where}.cache_read_input_tokens"),
            _optional_cost(response.get("total_cost_usd"), f"{where}.total_cost_usd"),
        ),
    )


class RecordedLLM:
    """Replays recorded responses in order, checking each prompt against its recorded sha256."""

    def __init__(self, calls: Sequence[RecordedCall]) -> None:
        self.calls = tuple(calls)
        self.position = 0

    @classmethod
    def from_json(cls, items: object) -> "RecordedLLM":
        if not isinstance(items, list):
            raise LLMError("a recording is a list of calls")
        return cls([recorded_call_from_json(item, f"call {index + 1}") for index, item in enumerate(items)])

    def complete(self, prompt: str) -> LLMResponse:
        number = self.position + 1
        if self.position >= len(self.calls):
            raise LLMError(f"call {number}: the recording has only {len(self.calls)} responses")
        call = self.calls[self.position]
        digest = prompt_sha256(prompt)
        if digest != call.prompt_sha256:
            raise LLMError(
                f"call {number}: the prompt does not match the recording "
                f"(sha256 {digest}, recorded {call.prompt_sha256})"
            )
        self.position += 1
        return call.response


def record(llm: LLM, prompt: str, calls: list[RecordedCall]) -> LLMResponse:
    """Call llm and append the call to calls, so a run can be replayed with RecordedLLM."""
    response = llm.complete(prompt)
    calls.append(RecordedCall(prompt_sha256(prompt), response))
    return response
