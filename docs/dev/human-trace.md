# Human traces

For: developers of the simulator, and whoever writes traces from a live server (the tug2 stats plugins).

A human trace records one round played by people. The simulator and the calibration read it with `mapgen.sim.trace.read_trace`. The reader gives the same round record as engine telemetry, so `mapgen.sim.calibrate.distributions` compares it with engine and simulated rounds (occupancy and kill locations on 64-unit cells, lives, time per objective).

There are two versions. Version 1 holds positions, view angles, captures and kills. Version 2 adds movement state, kit, ammo, health, shots, damage, reloads, the objective timeline and the server settings, for training bots that play like people. A server should write version 2.

## Privacy

A trace holds no names, no SteamIDs, no IP addresses and nothing else that maps back to a person. Players get a random id for each connection. The reader refuses any key it doesn't know, at any depth, so an identifying field can't slip in.

Traces from live servers never go into git. The fixtures under `tests/fixtures/human_trace/` are synthetic.

## Conventions (both versions)

- Positions are Hammer units, within 65536 of the origin.
- Times are seconds from the round start, as floats.
- Yaw is from -180 to 180 degrees, pitch from -90 to 90 degrees (negative is up, as in the engine).
- Random ids are 32 lowercase hex digits.
- Teams are 2 (Security) and 3 (Insurgents).
- Every key listed is required unless it says *optional*. An optional key may be left out; it is never `null` unless that is listed as a value.

## Version 1

One JSON file for each round. Schema `human-trace`, version `1`.

| Key | Meaning |
| --- | --- |
| `schema`, `version` | `"human-trace"` and `1`. |
| `session` | Random id of the session. |
| `rate_hz` | Position rate, from 16 to 128. |
| `stages` | Number of objectives in the round (1 to 64). |
| `round_seconds` | Round length in seconds. |
| `players` | Up to 64 players: `id` (random, new for each session), `team`, `start` (seconds), and `samples`. |
| `events` | `{"type": "capture", "t": seconds}` and `{"type": "kill", "t": seconds, "victim": player id}`. |

`samples` holds one `[x, y, z, yaw, pitch]` for each tick at `rate_hz`, from `start` until the player dies or the round ends.

## Version 2

### Files

A server writes one file for each round: `<round>.trace.json.gz`, a gzip-compressed JSON object as described below. A converter (`mapgen trace convert`) writes a Parquet copy of the same round, `<round>.trace.parquet` (see [Parquet layout](#parquet-layout)). The reader accepts either.

### Top level

| Key | Type | Meaning |
| --- | --- | --- |
| `schema` | string | `"human-trace"` |
| `version` | int | `2` |
| `round` | id | Random id of this round. |
| `session` | id | Random id of the map run (the same for every round of one map). |
| `map` | string | Map name, for example `ministry_coop`. |
| `mode` | string | Game mode, for example `checkpoint`. |
| `started_at` | string | UTC time of the round start, ISO 8601 (`2026-12-04T06:30:00Z`). |
| `rate_hz` | int | Sample rate of human players, 16 to 128. |
| `bot_rate_hz` | int | Sample rate of bots, 0 to `rate_hz`. 0 means bots have no samples (their lives, kits and events are still written). |
| `round_seconds` | float | Round length. |
| `stages` | int | Number of objectives in the round, 1 to 64. |
| `settings` | object | The server settings in effect (below). |
| `players` | list | Up to 128 players (below). |
| `events` | list | Every event, in time order (below). |

### `settings`

The same object in every round of a map run.

| Key | Type | Meaning |
| --- | --- | --- |
| `tickrate` | int | Server tick rate. |
| `theater` | object | `name` (string) and `sha256` (64 hex digits) of the theater file in effect. Fire rates, magazines, damage and upgrades come from it. |
| `cvars` | object | Cvar name to value, both strings. Only cvars whose names start with one of these prefixes: `mp_cp_`, `mp_checkpoint_counterattack_`, `sm_respawn_`, `sm_botspawn`, `mp_supply_`, `mp_player_resupply_`, `ins_bot_`, `bot_`, `mp_friendlyfire`, `mp_friendly_fire_`, `mp_fire_support_`, `sm_firesupport_`. Write every cvar with those prefixes. |

### `players`

| Key | Type | Meaning |
| --- | --- | --- |
| `id` | id | Random, new for each connection. |
| `bot` | bool | `true` for a bot. |
| `team` | int | 2 or 3. A player who changes team gets a new entry with a new id. |
| `lives` | list | One entry per life, in order. |

A life runs from a spawn to the death or the round end.

| Key | Type | Meaning |
| --- | --- | --- |
| `start` | float | Spawn time. |
| `end` | float | Death time, or the round end. |
| `died` | bool | `true` if the life ended in a death. |
| `kit` | object | The kit at this spawn (below). |
| `samples` | list | One sample per tick at the player's rate (`rate_hz` for people, `bot_rate_hz` for bots), from `start` to `end`. Empty for bots when `bot_rate_hz` is 0. |
| `mags` | list | Once per second: `[t, [rounds, ...]]`, the rounds in each magazine the player carries for the current primary weapon, not counting the one in the weapon. An empty list for weapons loaded round by round. |

`kit`:

| Key | Type | Meaning |
| --- | --- | --- |
| `class` | string | Class (player template) name. |
| `primary` | string | Primary weapon item name, for example `weapon_m4a1`, or `""`. |
| `primary_attachments` | list of strings | Attachment item names on the primary. |
| `secondary` | string | Secondary weapon item name, or `""`. |
| `explosives` | object | Item name to count, for example `{"weapon_m67": 2}`. |
| `armor` | string | Armour item name, or `""`. |

A sample is an array of 15 values, in this order:

| # | Field | Type | Meaning |
| --- | --- | --- | --- |
| 0–2 | `x`, `y`, `z` | float | Position (feet), rounded to 0.1. |
| 3, 4 | `yaw`, `pitch` | float | View angles, rounded to 0.1. |
| 5–7 | `vx`, `vy`, `vz` | float | Velocity in units per second, rounded to 0.1. |
| 8 | `stance` | int | 0 standing, 1 crouched, 2 prone. |
| 9 | `lean` | int | -1 left, 0 none, 1 right. |
| 10 | `sprint` | int | 1 while sprinting, else 0. |
| 11 | `buttons` | int | Bit flags of buttons held: 1 fire, 2 aim down sights, 4 reload, 8 use. |
| 12 | `weapon` | string | Item name of the weapon in hand, or `""`. |
| 13 | `clip` | int | Rounds in the weapon in hand, including a chambered round if the game counts it. -1 for a weapon with no magazine. |
| 14 | `health` | int | 0 to 100. |

### `events`

Every event has `t` (float) and `type` (string), plus the fields of its type. `player`, `attacker`, `victim` and `by` are player ids (`attacker` and `by` may be `null` for the world). Positions are `[x, y, z]`; directions are `[yaw, pitch]`.

| `type` | Fields | Meaning |
| --- | --- | --- |
| `round_start` | — | The round starts (after any freeze time). |
| `round_end` | `reason` (string: `capture`, `wipe`, `time` or `other`) | The round ends. |
| `objective_active` | `stage` (int, from 0), `kind` (`capture` or `cache`) | The stage's objective becomes the active one. |
| `zone_enter`, `zone_leave` | `player`, `stage` | A player enters or leaves the active objective's capture zone. |
| `capture_start` | `stage`, `attackers_alive` (int) | Attackers start capturing. |
| `capture_interrupted` | `stage`, `attackers_alive` | The capture stops before it completes. |
| `capture_end` | `stage`, `attackers_alive` | The capture completes. |
| `cache_destroyed` | `stage`, `by`, `weapon` (string) | A cache is destroyed. `weapon` is what destroyed it. |
| `counterattack_start`, `counterattack_end` | `stage` | A counterattack starts or ends. |
| `shot` | `player`, `weapon`, `origin`, `dir`, `spread` (float, degrees); *optional* `pellets` (list of `[yaw, pitch]`) | A shot is fired. `origin` and `dir` are where the bullet really starts and goes, as the game fires it: after free aim, sway, lean and recoil, not the view. `spread` is the cone the game applied. For a shotgun, `pellets` gives each pellet's direction when the server can read them. |
| `damage` | `attacker`, `victim`, `weapon` (string), `hitgroup` (int), `amount` (float) | A player takes damage. `weapon` also names explosive sources: `obj_weapon_cache` for a cache blast, and the grenade or rocket item name. `hitgroup` is the engine's hit group (0 generic, 1 head, 2 chest, 3 stomach, 4 left arm, 5 right arm, 6 left leg, 7 right leg). |
| `kill` | `attacker`, `victim`, `weapon` (string) | A player is killed. |
| `throw` | `player`, `weapon` (string, item name), `origin`, `dir` | A grenade is thrown, or a rocket or launcher round fired. The item is in `weapon` because `type` is already the event type. |
| `detonate` | `weapon` (string), `pos`; *optional* `player` | It goes off. |
| `reload_start` | `player`, `weapon`, `kind` (`tactical` or `empty`), `clip` (int) | A reload starts. `tactical` means rounds were left in the weapon. |
| `reload_end` | `player`, `weapon`, `clip` (int), `interrupted` (bool); *optional* `mag_out` (int), `mag_in` (int) | A reload ends. `mag_out` is the rounds left in the magazine taken out, `mag_in` the rounds in the magazine put in. `interrupted` is `true` if the player fired or switched before it finished. |
| `round_loaded` | `player`, `weapon`, `clip` (int) | One round is loaded into a weapon loaded round by round (pump shotguns, bolt-action rifles). |
| `resupply` | `player` | The player resupplies. |
| `kit_change` | `player`, `kit` (as in a life) | The player's kit changes during a life. |

Unknown event types are refused.

### Parquet layout

The Parquet copy holds the same data in three tables, written as three files with a shared prefix: `<round>.samples.parquet`, `<round>.events.parquet` and `<round>.players.parquet`. Each file's key-value metadata holds `trace` as JSON: every top-level key of the round except `players` and `events` (so `schema`, `version`, `round`, `settings` and the rest).

- `samples`: one row per sample. Columns `player` (string), `life` (int32, the life's index), `t` (float32), then the 15 sample fields under their names (floats as float32, ints as int8 or int16, `weapon` as a dictionary-encoded string).
- `events`: one row per event. Columns `t` (float32), `type` (dictionary string), then one nullable column for every event field in the table above, typed as listed. Positions and directions are list columns (`origin`, `dir`, `pos`, `pellets`); `kit` is a JSON string.
- `players`: one row per life. Columns `player`, `bot`, `team`, `life`, `start`, `end`, `died`, `class`, `primary`, `primary_attachments` (list of strings), `secondary`, `explosives` (JSON string), `armor`, and `mags` (JSON string of the life's `mags` list).

### Index row

A server that stores traces in object storage also writes one database row per round, so traces can be found without listing the bucket. Suggested columns: `round`, `session`, `map`, `mode`, `started_at`, `round_seconds`, `stages`, `players` (count of people), `bots` (count), `version`, `json_key` and `parquet_key` (object keys; `parquet_key` empty until the copy exists). mapgen doesn't read this row.

## How the reader compares it

The engine logs one position every 5 seconds. The reader takes the same steps: at each multiple of 5 seconds while the player lives, it takes the position of that tick. A life is the number of those steps times 5 seconds. A kill location is the victim's position at the kill time. Objective times come from the `capture` events (version 1) or the `capture_end` and `cache_destroyed` events (version 2), with the same censoring as the calibration.

Any error raises `TraceError` with the file and the field.

`read_trace` reads version 1 and version 2 JSON, plain or gzip-compressed. It does not read the Parquet copy yet. `mapgen.sim.trace.load_trace` reads all of a version 2 file into typed structures (`mapgen.sim.trace_v2.HumanTrace`). The synthetic fixture `tests/fixtures/human_trace/round_v2.json.gz` has every event type. `tests/fixtures/src/build_human_trace.py` writes it.

## Limits the reader checks

A trace comes from a server, so the reader checks every value. If a value is wrong, the reader raises `TraceError`. The message gives the file and the path of the field, for example `players[0].lives[0].samples[3] health: outside 0 to 100`. The message never repeats the refused value.

- The file is plain JSON or gzip-compressed JSON (the reader looks at the first two bytes). The JSON text is at most 1 GiB.
- The reader refuses any key that the tables do not list.
- The reader refuses an identity key at any depth, also in `cvars` and `explosives`. An identity key is `name`, `nickname`, `steamid`, `steam_id`, `accountid`, `userid`, `ip`, `ip_address`, `email` and similar, or a key with one of these words between underscores (`player_name`). The one exception is `settings.theater.name`.
- The reader refuses any string that contains a SteamID (`STEAM_0:1:123`, `[U:1:123]`, or a 17-digit SteamID64 that starts with `7656119`) or an IPv4 address.
- A string is printable and at most 256 characters. A name (`class`, `weapon`, a cvar value) can be `""` only where the tables allow it.
- `map` and `mode` are 1 to 64 letters, digits, `_`, `.` or `-`. `started_at` has a UTC offset of zero.
- `round_seconds` is from 0 to 86400. `tickrate` is from 1 to 1000. Every `t` is from 0 to `round_seconds`.
- Each player has at most 1024 lives. A life starts at or after the end of the life before it, and ends at or before `round_seconds`. Sample `i` of a life is at `start + i / rate`, and the last sample is not later than `end`. The whole file has at most 8,000,000 samples and 2,000,000 events.
- Velocities are from -10000 to 10000. `buttons` is from 0 to 15. `clip`, `mag_out`, `mag_in` and magazine rounds are at most 1000. A life carries at most 64 magazines. A kit has at most 64 attachments and 64 explosive items, each with a count from 0 to 1000.
- `mags` entries are in time order, within the life.
- Events are in time order. A player field names a player in `players`. A `stage` is from 0 to `stages` - 1. `spread` is from 0 to 180. `pellets` has at most 64 directions. `amount` is from 0 to 100000. `attackers_alive` is from 0 to 128.
- A kill needs a victim alive at its time. If the victim has no samples (a bot when `bot_rate_hz` is 0), the kill adds no kill location.

## Example

A short synthetic round: one person, one life of two samples at 16 samples a second, and three events.

```json
{
  "schema": "human-trace",
  "version": 2,
  "round": "0123456789abcdef0123456789abcdef",
  "session": "5c0ffee5c0ffee5c5c0ffee5c0ffee5c",
  "map": "ministry_coop",
  "mode": "checkpoint",
  "started_at": "2026-12-04T06:30:00Z",
  "rate_hz": 16,
  "bot_rate_hz": 8,
  "round_seconds": 1.0,
  "stages": 1,
  "settings": {
    "tickrate": 64,
    "theater": {"name": "default_checkpoint", "sha256": "abababababababababababababababababababababababababababababababab"},
    "cvars": {"mp_cp_capture_time": "30", "sm_respawn_delay_team_ins": "15"}
  },
  "players": [
    {
      "id": "a1b2c3d4e5f60718a1b2c3d4e5f60718",
      "bot": false,
      "team": 2,
      "lives": [
        {
          "start": 0.0,
          "end": 1.0,
          "died": false,
          "kit": {
            "class": "template_rifleman_security",
            "primary": "weapon_m4a1",
            "primary_attachments": ["optic_aimpoint"],
            "secondary": "weapon_m9",
            "explosives": {"weapon_m67": 2},
            "armor": ""
          },
          "samples": [
            [100.0, 200.0, 64.0, 0.0, -2.5, 40.0, 0.0, 0.0, 0, 0, 1, 2, "weapon_m4a1", 30, 100],
            [102.5, 200.0, 64.0, 0.5, -2.5, 40.0, 0.0, 0.0, 0, 0, 1, 3, "weapon_m4a1", 29, 100]
          ],
          "mags": [[0.0, [30, 30, 30]], [1.0, [30, 30, 30]]]
        }
      ]
    }
  ],
  "events": [
    {"t": 0.0, "type": "round_start"},
    {"t": 0.0625, "type": "shot", "player": "a1b2c3d4e5f60718a1b2c3d4e5f60718", "weapon": "weapon_m4a1",
     "origin": [102.5, 200.0, 128.0], "dir": [0.7, -2.1], "spread": 0.35},
    {"t": 1.0, "type": "round_end", "reason": "time"}
  ]
}
```
