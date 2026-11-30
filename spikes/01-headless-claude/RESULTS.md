# Experiment 1: headless Claude Code on the subscription

Run 2026-11-30 with Claude Code 2.1.332.

## Usage limit: how a headless run reports it

Tested against a local mock API (`mock_limit_api.py`) that answers every request with HTTP 429 and
the "unified" rate-limit headers marking the 5-hour limit as reached. No real usage was spent: the
run used an isolated config directory, a fake OAuth token and `ANTHROPIC_BASE_URL` pointing at the mock.

```
claude -p "say hi" --model haiku --output-format json < /dev/null
```

- Exit code **1**, returned in about 3 seconds. One request, no retries.
- The JSON result has machine-readable fields:
  - `"is_error": true`
  - `"api_error_status": 429`
  - `"api_error": "usage_limit_reached"`
  - `"terminal_reason": "api_error"`
  - `"result": "You've hit your 5-hour limit · resets 6:28am (UTC)"`

**Pipeline rule:** a run whose JSON has `api_error == "usage_limit_reached"` pauses the workflow
(not a failure) and retries later. Every other non-zero exit is retried a few times with a short
backoff, then fails the activity. The reset time only appears inside `result` as text, so the
pipeline backs off on a schedule rather than parsing it.

Caveat: the mock's headers are our best reconstruction of the real ones. The CLI recognised them
(it produced `usage_limit_reached` and a reset time), but the first real limit hit should be logged
in full to confirm.

## Reading images

One real call on Haiku with the `Read` tool and a 64×64 PNG of a blue square: answered "Blue",
2 turns, an estimated $0.003 equivalent. Vision critique from files on disk works in `-p` mode.

## Other notes

- Pass `< /dev/null`, or `-p` waits 3 seconds for stdin and prints a warning.
- Not yet tested: the long-lived token (`claude setup-token` / `CLAUDE_CODE_OAUTH_TOKEN`) inside a
  cluster pod. It needs the owner to run `setup-token` once; deferred until the pipeline first
  runs LLM steps in the cluster.
