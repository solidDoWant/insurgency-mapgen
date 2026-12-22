# Benchmarking the simulator on JAX

For: developers of the simulator and the operator who runs the GPU half.

`mapgen sim bench` times the JAX simulator on one scenario. The code is `mapgen.sim.bench` and `mapgen.sim.workload`. The JAX core is described in [the simulator core](sim-core.md#the-jax-core).

## The scenario

The bench plays the rounds that `mapgen sim play` plays, on one simulator map: the scripted attackers and defenders, engagement and the checkpoint rules. The collision mesh loads as for `play` ([How the bots move](#how-the-bots-move)). By default each side has 6 agents with rifles. Each objective gets 900 game seconds: the round clock resets at each capture. Sight is the ray matrix of the map, with no ray refinement. A scenario refuses settings that turn on counterattacks, `bm2_respawn` or the lives respawn mode.

The core uses 32-bit floats. The same seed gives the same bytes on the same backend and device. A round depends on the seed and its index only, not on the batch size.

## Commands

Run `mapgen sim bench MAP.simmap.json --backend jax|jax-gpu`. Without `--backend`, the command uses `jax`. `jax` runs on the device JAX picks. `jax-gpu` (also spelled `gpu`) is the same code, and the command stops with an error unless JAX sees a CUDA device. The map needs a ray matrix. If it has none, pass `--bsp DIR/NAME.bsp` once. The command then computes the matrix and saves it next to the map file.

- `--rounds N` and `--batch-size B`: time N rounds (rounded up to whole batches) in batches of B.
- `--sweep-batch [SIZES]`: also time each batch size in a comma list, to find where the device stops getting faster. Without a list, the sizes are 1,4,16,64,256,1024, and for `jax-gpu` 256,1024,4096,16384. A sweep run plays at most 16 batches, so small sizes stay short.
- Progress goes to stderr: the batch size, rounds done, rounds per minute and the ETA, about every 5 seconds. JAX prints `compiling for batch N...` first. stdout holds only the JSON when `--out` is not set.
- `--agents`, `--time-limit`, `--seed`: scenario settings. Without `--time-limit`, the round clock of the checkpoint rules ends each round (a full `round_time` for each objective).
- `--out FILE`: write the JSON to a file instead of stdout.
- `--explosives`: also time the JAX core without and with explosives. The command reads the explosive tables `NAME.simexp.npy` beside the map. If the file does not exist, pass `--bsp`, and the command builds the tables and saves them there. In the run with explosives, every explosive kind is on. Each agent has 2 of each kind and uses one every 10 game seconds at the first objective. Both runs play the objective scenario with the checkpoint rules only.

The JSON has the schema `sim_bench`, version 7. It holds `backend`, `device`, `threads`, `versions`, `batch_size`, `rounds`, `seconds`, `rounds_per_minute`, `sweep` with one entry per batch size, and `explosives`. Without `--explosives`, `explosives` is null. With it, `explosives` holds `rounds`, `batch_size`, `rounds_per_minute_without`, `rounds_per_minute_with` and `speed_cost`, the share of speed that explosives cost (1 minus the ratio of the two rates). The main run and every sweep entry carry the same checks of the run:

- `summary`: `objectives_per_round` and `seconds_per_objective` (null when no objective was taken). Compare them across batch sizes and backends. If a large batch gives fewer objectives than a small one, the batch is wrong.
- `flags`: the sanity flags of the rounds, as in [Sanity flags](#sanity-flags).
- `live_round_ticks`: the total of the ticks in which a round had not yet ended, over all rounds. It comes from the end time of each round.
- `loop_ticks`: the ticks the batch loop ran, summed over batches. The loop runs until the longest round of a batch ends.
- `agent_updates_per_second`: `live_round_ticks` times the agents in a round, over `seconds`.

The timings change from run to run. For JAX, the compile of each batch size happens before the timed batches. A round does not depend on the batch size: the same seed and round index give the same outcome, end time and stage times in a batch of any size. A test checks this on the CPU, and on a GPU for a batch of 65,536 rounds.

## JAX on a GPU

The lock file holds the CPU wheel of JAX. The GPU run happens in WSL2 Ubuntu, where the Windows driver provides `libcuda` from `/usr/lib/wsl/lib`. The simulator map files (`NAME.simmap.json`, `NAME.simvis.npy`, `NAME.simray.npy`) come from the operator. They are derived from game files, so they are not in the repository. Put the three files in one directory.

1. Install `uv` and clone the repository. Check out the branch.
2. Run `scripts/bench-wsl.sh DIR/NAME.simmap.json 2000`.

The script does this:

- It exports `UV_PYTHON_DOWNLOADS=automatic` and `UV_PYTHON_PREFERENCE=managed` once, for every `uv` command in the script. The repository settings suit the Nix shell and stop `uv` from fetching a Python.
- It runs `uv sync` and `uv pip install "jax[cuda12]"`.
- It stops with a message if `jax.devices()` lists no CUDA device.
- It runs the `jax-gpu` bench with the batch sweep. The report is `bench-out/jax-gpu.json`.

If you run the commands by hand, export the two variables first, in the same shell. For a long GPU run, call the bench by hand with `--batch-size 1024 --rounds 4096`, and again with `--sweep-batch`.

Memory: JAX preallocates 75% of the GPU memory. On a desktop GPU that also drives the display, the log shows `bfc_allocator ... initial shared region is 3.70GiB`. This is harmless. If a large batch runs out of memory, set `XLA_PYTHON_CLIENT_PREALLOCATE=false`.

Attach the JSON file.

## Where the GPU stops getting faster

A bigger batch makes the GPU faster only up to a point. The owner measured this on an RTX 4090 (JAX 0.12.1, `ministry_coop`, 6 v 6):

| Batch | Rounds per minute |
|---|---|
| 4,096 | 170,756 |
| 16,384 | 560,469 |
| 32,768 | 988,745 |
| 65,536 | about 1,342,000 |
| 262,144 | about 1,352,000 |

Batch 262,144 adds only about 10,000 rounds per minute over batch 65,536. The speed levels off near 1.35 million rounds per minute.

Large batches do not change how the rounds play. At batch 65,536 a round has 4.406 objectives. At batch 250 it has 4.379. Seconds per objective are 44.07 in both runs.

**Rule for the trainer's default batch.** On this GPU, use 32,768 to 65,536 rounds. Use a smaller batch when a training stage needs GPU memory for policy updates.

**Find the point on another GPU.** Run the bench with `--sweep-batch` and a list of sizes that reaches past the point where the speed levels off. Pick the smallest batch whose `rounds_per_minute` is within about 5% of the largest `rounds_per_minute` in the sweep.

## Loops inside a step

A loop inside a step is slow on a GPU. At every pass, the GPU copies the condition of the loop to the host. This holds for `lax.while_loop`, `lax.scan` and `lax.fori_loop`. `jnp.interp` has such a loop too, and so does `jnp.searchsorted` with its default method.

- **Count the loops.** Lower the step for the GPU and count `stablehlo.while` in the text. `tests/sim/test_play_loop.py` does this for the play loop. The CPU text also shows loops for random draws, and the GPU has none of these.
- **Read a curve** with `mapgen.sim.bullet_hits.interp`. It gives the same numbers as `jnp.interp`, except for the rounding of the last digit.
- **Search a short table** with `jnp.searchsorted(..., method="compare_all")`.
- **Write out a short loop** of a fixed length as a Python loop.

Measure on the GPU before you land a change for speed. A change that is faster on the CPU can be slower on the GPU. One change to the walls at level 0 had one more loop and read the damage curves twice. The step then took 97 ms where it took 80 ms before (512 episodes of 60 steps on `siege_coop` and `embassy_coop`).

## Playing rounds and watching a replay

`mapgen sim play MAP.simmap.json --rounds N --out play.json` plays N rounds of the objective scenario with the scripted attackers and defenders on the JAX core. `jax.default_backend()` picks the GPU when JAX sees one. The code is `mapgen.sim.play`. The map needs the ray matrix, as for the bench (`--bsp` computes it once). [How the bots move](#how-the-bots-move) tells what a collision mesh changes. `--seed` takes a number from 0 to 2^32 - 1. If you do not give `--seed`, the command draws a seed from the entropy of the operating system. The summary (`seed`) and the `play:` line on stderr give the seed that the run used. Give that seed with `--seed` to play the same bytes again. The limit is 32 bits because JAX keeps only the low 32 bits of a larger seed when 64-bit types are off.

### How the bots move

Every bot moves through the motor, the part of level 0 that turns an order into movement. The scripted level 0 carries out the orders of the policies, as in the environments of levels 1 and 2.

`play` loads the collision mesh of the map from one of two places. If you give `--bsp`, the mesh comes from that file. When the parent folder of the map folder holds `models/`, as in the corpus, the static props are part of the mesh. Without `--bsp`, `play` reads the file `NAME.simmesh.npz` beside the map file, which `mapgen sim export-regions` writes.

With a mesh:

- Walls stop the bots, and the routes leave out the links that a player cannot pass. `play` finds those links once and keeps them beside the map file as `NAME.simhull.json`. On a stock map this takes minutes the first time, and a progress line shows the count of finished tiles.
- A bot that walks off a ledge falls, and the landing costs health by the rule of the game.
- The line between two eyes in the mesh decides who sees whom, in place of the ray matrix.

Without a mesh, `play` prints a warning, and a fall costs no health. Each bot then stays on the nav areas and on the straight strip between two linked ones, so walls that the nav areas do not show stop nobody. If you want results to trust, give a mesh. The same rules apply to `mapgen sim bench`, which plays the same rounds.

### What `play` writes

`play` writes:

- The summary, JSON with the schema `sim_play`, version 6, to `--out` (or stdout): the map, seed, round count, `level0` (the [level-0 knobs](sim-scripted.md) of each agent, in agent order), the same `summary` block as the bench (`objectives_per_round`, `seconds_per_objective`) plus `attackers_win_rate`, the count of each outcome, the `flags` block of the [sanity flags](#sanity-flags) and `friendly_kills`. `friendly_kills` gives the agents that their own team killed, by cause. The only cause in the simulator is `weapon` (gunfire). It is 0 when the engagement model runs without guns. It has no row for each round. The same seed gives the same bytes. `play` uses the scripted policies, so its numbers match the bench only where the bench's simple attackers play the same way.
- With `--out FILE.json`, the per-round results next to it as `FILE.npz` (an `.npz` that `numpy.load` reads, named by the `--out` file with the suffix changed; the JSON names it in `rounds_file`). The arrays have one row for each round: `outcome` (index into `time_limit`, `attackers_win`, `defenders_win`), `ended_at` (game seconds, NaN if the round did not end), `stage_done` (rounds by stages, game seconds, NaN if not taken), `alive_at_end` (rounds by agents), `positions_at_end` (rounds by agents by x and y), `team` (the team of each agent) and `flags` (rounds by the four sanity flags). The same seed gives equal arrays. Without `--out` no `.npz` is written.
- With `--record-rounds 0,5,9`, a record file for each named round, next to the `--out` file as `FILE.round-N.npz` (without `--out`, next to the `--replay` file and named after it). The JSON lists the file names in `record_files`. No round is recorded by default. The batch keeps the per-tick state of the named rounds in a buffer on the device, inside its own jitted run. So a recorded round is the same round as in the results, and the results do not change when you record. The batch copies the buffer to the host once, at its end.
- With `--replay FILE`, an animated top-down view of the recorded rounds, one after the other. If `--record-rounds` is not given, round 0 is recorded. The video is drawn from the record files only, by `mapgen sim render` (see below), which `play` starts in a worker process and waits for. The suffix picks the format: `.gif` (Pillow) or `.mp4` (imageio with its bundled ffmpeg). It draws the nav areas, the agents by team (orange attackers, blue defenders), a cone in front of each living agent, a white line for each agent that fires at a target, a cross for 3 seconds where an agent died, the objectives (yellow active, with a progress pie; green taken), a caption with the round, the game time, the stage and the sanity flags of the round, and a legend under the map (team colours, the death cross, the objective colours).

The results file and the record files are zip files with a fixed time stamp, so the same seed gives the same bytes. A record file holds these arrays. T is the number of ticks of the round plus one: entry 0 is the state before the first tick, and the last entry is the tick the round ended. A is the number of agents.

| Array | Type | Shape | Meaning |
| --- | --- | --- | --- |
| `schema`, `version` | text, int16 | one value | `sim_record` and 5 |
| `map`, `seed`, `round` | text, int64, int32 | one value | the map name, the seed and the round number |
| `tick_seconds` | float32 | one value | game seconds in a tick (0.1) |
| `team`, `attacking_team` | int8 | A, one value | the team of each agent and the attacking team |
| `outcome` | int8 | one value | index into `time_limit`, `attackers_win`, `defenders_win` |
| `ended_tick`, `stage_done_tick` | int32 | one value, stages | the tick the round ended and the tick each stage was taken (-1 if not) |
| `stage`, `progress` | int8, float16 | T | the active stage and its capture progress (0 to 1) |
| `alive` | bool | T x A | who is alive |
| `positions` | float16 | T x A x 2 | x and y in game units. float16 keeps about 3 significant digits: the error is at most 4 units for a coordinate up to 16384 units from the origin. |
| `facing` | uint16 | T x A | the yaw of the view of each agent: 65536 steps for 360 degrees, counterclockwise from +x |
| `aim` | int8 | T x A | the agent that each agent fires at, or -1 |
| `flags` | bool | 4 | the sanity flags of the round, in the order `stall`, `idle`, `camping`, `impossible` |

Flags: `--size` is the picture width in pixels (default 768). The map keeps its aspect ratio and fills the width, so the frame is not square: its height is the map's height plus a legend band, rounded up to an even number for the MP4 encoder. A tall map is limited to about `--size` pixels of height. `--step` is the game ticks (0.1 s each) in one frame (default 5); the video shows 10 frames a second, so the default plays 5 times faster than the game. `--agents`, `--time-limit` and `--seed` are as for the bench.

`play` prints one line to stderr, not into the JSON, so the JSON stays the same from run to run: `play: device cpu; simulate 36.9 s, compile 9.2 s, run 27.7 s, summarise 0.0 s, record 3.1 s, render 12.0 s`. The device is `jax.default_backend()`. `simulate` is `compile` plus `run`. `compile` is the time to trace and compile the batch loop. It is 0 when the process already compiled a loop of the same shapes. `simulate` includes the recording. `record` is the time to write the record files and appears only when rounds are recorded. `render` appears only with `--replay`.

### Drawing records: `mapgen sim render`

`mapgen sim render A.round-0.npz [B.round-3.npz ...] --map DIR/NAME.simmap.json --out video.mp4` draws record files, one after the other, into one video. `mapgen sim render --all FOLDER --map DIR/NAME.simmap.json` draws every `*.round-N.npz` of the folder into its own video beside it (`--format .gif` instead of the default `.mp4`), several records at the same time in separate processes (`--workers`, default one for each CPU). It runs on the CPU and does not load JAX. The map is the one the records were played on. `--size` and `--step` are as for `play` (768 and 5). The code is `mapgen.sim.render`.

The nav areas and the legend are drawn once; each frame copies that picture and draws only the agents, the objectives and the caption. Frames go to the encoder one at a time. On the fixture map, one 9001-tick round (6 against 6) at `--size 1080 --step 10` is 901 frames and takes about 2.8 s, 1.0 s of it drawing. The time of a frame grows with the area of the map in pixels, so measure a real map; the owner's machine is expected to take under a minute for 15 game minutes.

The recorded facing is the yaw of the view that the motor turns. Before the first tick a bot has no view, so entry 0 holds the yaw of entry 1.

To run it in WSL on the GPU, set up as in [JAX on a GPU](#jax-on-a-gpu) (`uv sync` and `uv pip install "jax[cuda12]"`), put the three simulator map files in one directory, then run `uv run mapgen sim play DIR/NAME.simmap.json --rounds 1000 --record-rounds 0,1,2 --replay play.mp4 --out play.json`.

## Sanity flags

The simulator flags rounds that look broken. The code is `mapgen.sim.sanity`. The JAX core computes the flags for each round inside the jitted loop, from what it already tracks. The thresholds are the fields of `SanitySettings`. These are the defaults:

- `stall`: for more than 60 game seconds there is no objective progress, no kill and no stage taken, while both teams have living agents.
- `idle`: a living agent stays within 128 units of one place for more than 30 game seconds. Both teams have living agents. It sees no enemy and has no hold order from its policy. `idle_share` is the share of living agent-time that agents spend in this state.
- `camping`: attackers are in, or one nav edge from, the active objective's zone for more than 20 game seconds. The objective makes no progress, and no agent dies in or next to the zone.
- `impossible`: a position that is not a number, is outside the map or is outside its nav area by more than 64 units, an area index that is not in the nav graph, or a stage that changes by other than 0 or 1 in one tick. The core keeps health only from 0 to 100, and it has no ammo, so these cannot be negative and are not checked.

The `flags` block of the `sim play` and `sim bench` summaries has, for each flag, `rounds`, `share` (of all rounds) and `round_ids` (sorted, at most 20). It also has `idle_share`, `suspect_share` (2 %), `suspect` and `friendly_kills`. `friendly_kills` has `rounds` (the rounds with a friendly kill), `round_ids` (sorted, at most 20) and `kills` (the total). Friendly kills are normal play, so they never make a run suspect. `suspect` is true when the share of rounds of any one flag is above `suspect_share`. A suspect run must not be used for calibration, the screen or the exploit search.

`sim play` records flagged rounds too. `--record-flagged-max N` (default 8) records the first N flagged rounds by round index, written as `FILE.round-N.npz` and listed in `record_files`. The flags are known only when the batch ends, so `play` then plays the batch again with those rounds in the record mask. The results do not change. `--record-flagged-max 0` turns it off. Flagged rounds are recorded only when `--out` or `--replay` gives a place to write them. `--replay` draws only the rounds from `--record-rounds`.

## Inference cost on 2 CPU threads

`mapgen sim infer-bench MAP.simmap.json` checks that one team of 16 bots (`--team-size` sets 1 to 25) can decide in real time on 2 CPU cores. The command pins JAX to the CPU with 2 threads before JAX starts. Level 0 runs once per tick. Levels 1 and 2 run on their own threads, so a new order takes effect on the next level-0 tick.

- `--repetitions N`: timed calls per level (default 200).
- `--loop-seconds X`: wall time of the loop run (default 20, which is 1,280 level-0 ticks). A paced worker must finish at least half the cycles its interval allows in that time, or the command fails.
- `--budget-ms X`: the limit for the p99 of one level-0 tick (default 2.0). The command exits with code 1 when any loop is over its budget.
- `--out FILE`: write the JSON (schema `sim_infer_bench`, version 4).

The report has two parts. The top level (`levels`, `tick`) times the scripted policies. Its rate-weighted tick average is for information only and is not a pass line.

### The learned loops

The `learned` block uses random weights, because speed does not depend on training. It runs the three loops together:

- **Level 0** (`loops.level0`): one tick every 1/64 s on the calling thread. A tick packs the input (the base features and the ray distances of the refreshed slots, which live come from the plugin's engine traces) and runs the network (128 wide, 32 rays through the ring encoder). The budget is `--budget-ms` at p99. A tick over it is a missed tick: `missed_ticks` and `miss_rate` count them, and `tick_alone` is the same tick with no other loop running. `engine_traces_per_refresh` is the game-thread cost of one ray refresh: rays refreshed (4 of 32 at `ray_refresh` 8) times the traces per ray with the standing hull only, times the bots. Rays refresh at the 10 Hz decision rate, not every tick, so `engine_traces_per_second` is 10 refreshes a second (the count of `rays.traces_per_second`, against the 10,000 budget). These traces run on the game thread and are outside the 2 ms. The benchmark packs a refresh into every tick, which is the worst case for the tick. `simulator_ray_cast` is the simulator's JAX ray cast on a synthetic open field. That is a simulator cost, not a game cost, and it is not in the tick.
- **Level 1** (`loops.level1`): its input building and the design-size network (`L1_design`: attention over 20 area rows, over the 9 enemy and ally slots and over the 16 event rows, then a 2 x 128 MLP; the entity and event inputs are zeros, so only the network is timed for them), one cycle every 100 ms on its own thread. The budget is 100 ms at p99 per cycle. Level 1 is not staggered here: its cycle is far under its interval.
- **Level 2** (`loops.level2`): its input building and the design-size network (`L2_design`, about 5 million parameters), one cycle every second on its own thread. The budget is 1000 ms at p99 per cycle.

The reported loops are paced: level 1 starts a cycle every 100 ms and level 2 every second. `stress_back_to_back` is a second, shorter run (a quarter of `--loop-seconds`) where both workers loop with no pause. It is more load than the real rates, so read it as a stress row only. All loops share the 2 threads that JAX is pinned to, and one process shares one GIL. Nothing splits the cores between them, so the level-0 miss rate includes both CPU and GIL contention. A core split (level 0 on one core, levels 1 and 2 on the other, by `sched_setaffinity` or a separate process) is not measured here. `order_delay_ticks` is each worker's cycle p99 in whole ticks, plus the level-0 tick that picks up the order. If level 0 misses its deadline, the plugin repeats the last motor command for that tick.

The input times of levels 1 and 2 are the simulator's Python and JAX builders (`Level1Env.observation`, `Level2Env.observation`). They are an upper bound on a compiled plugin builder, which does not exist yet. `levels` has each network and input builder timed alone, with p50, p99 and max (`L1` and `L2` are today's networks, `L1_design` and `L2_design` are the design sizes). `baseline_all_in_one_tick` is the sum of all levels in one tick, kept only as a baseline.

### The profile

`learned.profile` says where the time goes. Run it on the machine you care about; every value but the program structure changes from machine to machine.

- For the level-0, level-1 and level-2 networks: `hlo_ops` (ops in the compiled program), `top_ops_by_count` (by count only; per-op times are not measured), `multiply_adds` per call, `achieved_gflops` at the p50, and `share_of_peak` against `peak_gflops_nominal` (threads x clock x 32 flops per cycle, or 64 with AVX-512).
- `L1_design_split`: the p50 of the row encoders, the attention layers, and the MLP with the heads. Each part is the difference between runs that stop earlier.
- For the level-1 and level-2 input builders (host code): `function_calls_per_call` and the top functions by own time, from `cProfile`.

The timings change from machine to machine. The other fields (levels, team size, threads, schema) do not.

## The perf gate

`mapgen sim perf` times each sim path on a small, fixed workload and prints a table of rates. Run it on the host to compare machines (for example the CI runner and the RTX 4090). It needs a checkout, because it plays the fixture map in `tests/fixtures/`.

| Benchmark | Workload | Unit |
| --- | --- | --- |
| `level0_env` | one scripted rollout of 8 episodes of 1 s | env steps/s |
| `level1_round` | one 3 s level-1 round with the scripted policy | game seconds/s |
| `level2_game` | one 6 s level-2 game with the scripted commander | game seconds/s |
| `warm_check` | level-1 games (`play_cell` on a region map, scripted policy in a trained policy's place) | games/s |
| `level0_exam` | one cell of the level-0 exam (mixed setting) | cells/s |
| `level1_exam` | one cell of the level-1 exam (`play_cell`, no Elo) | games/s |
| `level2_exam` | one cell of the level-2 exam (`play_cell`, first cross cell) | cells/s |

Each benchmark plays its workload once to compile (not timed), then 3 times. The rate is the median of the 3. `--only NAME` runs one benchmark; `--out FILE` writes the rates as JSON (`sim_perf_bench`).

### Comparing two commits

A rate says as much about the load of the machine as about the code. So the gate never judges a rate on its own. `mapgen sim perf --compare [COMMIT]` runs both commits at the same time, one process each, and they play in turns of about a second (A B, B A, ...). A load slows both turns of a pair, so their ratio stays. The default commit is the one in `perf-baseline.json`.

1. Each benchmark plays 6 pairs. A median ratio of 0.9 or more passes.
2. A benchmark below 0.9 is measured again, by new processes, with 12 pairs. It fails when this second median is below 0.75, so when this commit is more than 25% slower.

A failure prints both rates, the load average, and how much of the time a process waited for a CPU.

The CI stage `perf` runs this on master only. **The baseline moves only when somebody moves it**, so many small losses add up until the gate fails. Then make the slow path faster. To accept the loss, set `commit` in `perf-baseline.json` to a newer master commit, and give the reason in `why`. Move it also after a large gain, so that the gain is not lost again unseen. The baseline runs with the libraries of this commit. If a library change breaks it, the gate says so, and the baseline has to move. A benchmark that the baseline does not have is not compared.

The code is `mapgen.sim.perfcompare`. Of the baseline it uses `BENCHES`, `REPETITIONS` and `FIXTURE_BSP` in `mapgen.sim.perfbench`.
