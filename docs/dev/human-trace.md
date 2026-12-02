# Human traces

For: developers of the simulator, and the owner who exports server telemetry.

A human trace records one round played by people. The simulator and the calibration read it with `mapgen.sim.trace.read_trace`. The reader gives the same round record as engine telemetry, so `mapgen.sim.calibrate.distributions` compares it with engine and simulated rounds (occupancy and kill locations on 64-unit cells, lives, time per objective).

A trace holds no names and no SteamIDs. Players get random ids. Traces from live servers never go into git. The fixture `tests/fixtures/human_trace/round.json` is synthetic.

## Format

One JSON file for each round. Schema `human-trace`, version `1`. Every key below is required. The reader refuses any other key, so a `name` or `steamid` field fails.

| Key | Meaning |
| --- | --- |
| `schema`, `version` | `"human-trace"` and `1`. |
| `session` | Random id of the session: 32 lowercase hex digits. |
| `rate_hz` | Position rate, from 16 to 128. |
| `stages` | Number of objectives in the round (1 to 64). |
| `round_seconds` | Round length in seconds. |
| `players` | Up to 64 players: `id` (random, 32 hex digits, new for each session), `team` (2 attackers or 3 defenders), `start` (seconds), and `samples`. |
| `events` | `{"type": "capture", "t": seconds}` and `{"type": "kill", "t": seconds, "victim": player id}`. |

`samples` holds one `[x, y, z, yaw, pitch]` for each tick at `rate_hz`, from `start` until the player dies or the round ends. Positions are Hammer units (within 65536 of the origin), yaw is from -180 to 180 degrees, pitch from -90 to 90. Times are in seconds from the round start.

## How the reader compares it

The engine logs one position every 5 seconds. The reader takes the same steps: at each multiple of 5 seconds while the player lives, it takes the position of that tick. A life is the number of those steps times 5 seconds. A kill location is the victim's position at the kill time. Objective times come from the `capture` events, with the same censoring as the calibration.

Any error raises `TraceError` with the file and the field.
