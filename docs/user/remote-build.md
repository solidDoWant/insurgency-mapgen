# Build a map on the build service

`mapgen remote-build` makes a map from a spec on the build service. The service compiles the map, makes the nav mesh and plays bot rounds on it. The command waits and downloads the result.

## Set up

Set two environment variables:

- `MAPGEN_BUILD_URL`: the address of the build service, for example `https://mapgen-build.example`.
- `MAPGEN_BUILD_TOKEN`: the token that the service accepts. The command sends it with every call.

## Run

```
mapgen remote-build specs/examples/first.yaml --out build/first
```

The command checks the spec and builds the VMF and the map script on your machine. It sends them to the service and waits. It prints each state change (`queued`, `running`, `succeeded` or `failed`) on stderr. Then it downloads the files into the `--out` folder. A build with the default three rounds takes about 30 minutes: the compile, the nav mesh and about 11 minutes of rounds at time scale 4.

If the service is briefly unavailable (a connection error or HTTP 502, 503 or 504) while the command waits or downloads, the command tries again. It waits longer between tries, and prints each retry on stderr. It gives up when the errors last 5 minutes in a row. Any other error, such as a 4xx answer, stops the command at once. The command never sends the build twice.

Options:

- `--rounds N`: the number of bot rounds, 1 to 3. The default is 3.
- `--round-minutes N`: the length of each round, 5 to 30. The default is 15.
- `--objective-check`: before the timed rounds, complete each stage's objective with console commands and record whether the spawns moved. The result is `objective_check` in the [build summary](build-summary.md). The default is off.
- `--director`: load the `mapgen_director` plugin on the round server. The plugin is a test. It tries to make the Security bots go to the active objective. To do this it adds a hidden puppet player to Security near the active objective, and the Security bots follow it as their leader. The puppet is not counted as a bot in the summary or the telemetry. The plugin also respawns dead Security bots in waves. The default is off.
- `--director-wave-seconds N`: with `--director`, the game seconds between two waves that respawn dead Security bots, from 5 to 300. The default is 30. A wave also comes at once when all Security bots are dead. The summary lists the waves of each stage in the round's `waves`.
- `--director-cache-range N`: with `--director`, how many units a Security bot can be from the active cache when it plants a charge, from 50 to 2000. The default is 300.
- `--director-cache-seconds N`: with `--director`, how many game seconds a Security bot must stay near the active cache, with sight of it, before its charge destroys the cache. From 1 to 120. The default is 10. The summary tells how each cache fell in the round's `caches`.
- `--director-security-bots N`: with `--director`, how many Security bots play the round. From 1 to 8. The default is 6. Eight is the most the game allows, because the game gives Security only eight squad roles. A larger value is refused with an error. The Insurgent bots stay at `--bots-per-team`.
- `--puppets N`: Security puppet players play the round. A puppet is a fake player that the puppet brain controls, so no Security bots play. N is from 0 to 32. The default is 0. The Insurgents stay stock bots, counterattacks are off, and the round runs at `--timescale`. The build folder gets `puppets-round-N.json` for each round. It holds every request of the game and every answer of the brain, so the round can be replayed. Do not use `--puppets` with `--director`.
- `--puppets-insurgent N`: Insurgent puppet players play the round too. N is from 0 to 32 and less than `--bots-per-team`. The default is 0. The Insurgent bots fill the other places, so the round has `--bots-per-team` minus N Insurgent bots.
- `--no-puppet-fire`: with `--puppets`, the puppets still walk to each stage's objective, but they never fire. Use it to measure how the Insurgent bots react to a Security player who does not shoot.
- `--no-puppet-rack`: with `--puppets`, the puppets move out at once after a spawn. By default, each puppet first draws each of its firearms and waits until it can fire, as players do to rack their weapons. Use it to compare rounds with and without this rack.
- `--no-puppet-charges`: with `--puppets`, no stand-in charge at a cache. Only the explosives of the puppets damage it. By default a puppet that stays near the cache gets a charge planted, which destroys it.
- `--puppet-strategy FILE`: with `--puppets`, the puppets play the strategy in `FILE`, a genome file from `mapgen sim confirm plan`. It turns on `--puppet-intents`. Use it to replay a simulated strategy in the game.
- `--puppet-intents`: with `--puppets`, the puppets play with the newer layered skills. The puppet plugin in the game server then carries out each order in every server tick. Use it to compare these skills in the game with the simulator. Without it, the puppets play with the default skills.
- `--timescale N`: the engine time scale of the rounds, 1 to 8. The default is 4. Round lengths are in game time, so a 15-minute round takes about 4 real minutes at time scale 4.
- `--bots-per-team N`: the number of bots on each team. The service default is 6.
- `--wait-minutes N`: stop waiting after this time. The default is 240.
- `--vmf FILE`: send this VMF in place of the built one. This is for tests.

## The result

The folder gets the files that the build made: `<map>.bsp`, `<map>.nav`, `<map>.lin`, `compile.log`, `server-x64.log`, `server-x64-output.log`, `xvfb-output.log`, `server.log`, `console-linux.log`, `console.log`, `server-logs.log` (and the same four with `-2` and `-3` before the `.log` for rounds 2 and 3), `telemetry-1.jsonl` to `telemetry-3.jsonl` and `summary.json`. The [summary](build-summary.md) says what happened.

If the build fails, the command still downloads `summary.json` and the logs that exist. Then it prints the `failure` value and exits with status 1. If the spec has findings, or the service cannot be reached, the command exits with status 1 and sends nothing.

The command prints the `builder image tag` that ran the build. If the service now reports a different tag, the command also prints a warning that names both tags. Your build ran on an older image. Run it again to use the current one.

## Check the service

`make build-check` runs the tests that need the service. It asks `GET /healthz` first. If the service does not answer, the tests are skipped with a message, and the scenarios that need it are not passing. CI never runs this target.

`make generate-check` runs one real `mapgen generate` on the brief in `tests/fixtures/real_run/`. It needs the service and a `claude` that is logged in. If either is missing, the tests are skipped with a message, and the two scenarios that use them are not passing. CI never runs this target.
