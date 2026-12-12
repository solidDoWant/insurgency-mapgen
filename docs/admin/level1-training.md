# Train level 1 and check its memory

For: the operator.

A level-1 run trains the area policy against a league of past checkpoints. This page shows the configuration for a run and the command that reports the memory of the run.

## The configuration

Make an empty run folder on the GPU host. Put this file in it as `config.yaml`:

```yaml
curriculum: level1
region_files: /path/to/sim-regions
region_count: 16
memory_every: 1
level1:
  rounds: 4
  episode_seconds: 30
  area_rows: 6
  iterations: 6
  episodes_per_iteration: 4
  checkpoint_every: 3
  warm_band: 0.5
  league:
    pool_size: 8
```

These keys have these meanings:

- `curriculum: level1` selects the level-1 trainer. Without it, the `level1:` mapping is an error.
- `region_files` is the folder that `mapgen sim export-regions` wrote. See [the corpus page](README.md#region-files-for-a-gpu-host-without-the-game). Use `corpus` instead of `region_files` on a host that has the corpus. Do not set both.
- `region_count` is the number of regions that the run samples. The run uses the training maps only, never the held-out maps.
- `region_cache` is an optional folder that keeps the sampled regions between runs.
- `memory_every: 1` writes one memory line to `timing.jsonl` after each iteration. The value 0 writes none.
- `level1:` holds the settings of the level-1 environment and trainer. An unknown key stops the run with exit code 2. The [developer page](../dev/sim-trainer.md#running-it-from-a-config) lists the keys.
- `level1.warm_band: 0.5` skips the warm-start gate. See the next section.
- `league.pool_size` is the number of past checkpoints that the league keeps on the GPU.

## The warm-start gate

The run first trains a warm start (it copies the scripted policy). Then the run plays the warm start against the scripted policy. PPO starts only when the warm start wins a share of its games that is close to a target. If it does not, the run stops before the first PPO update.

These keys in `level1:` control the gate:

- `bc_epochs` is the number of cloning epochs between two checks.
- `bc_max_epochs` is the most cloning epochs that the run trains before it gives up.
- `warm_games` is the number of games in each check.
- `warm_target` is the win rate that the warm start must be near.
- `warm_band` is how far from `warm_target` the win rate can be. The edge counts as inside.

The default values are in the `Level1TrainConfig` class in `src/mapgen/sim/level1trainer.py`. They can change, so this page does not copy them.

If the gate fails, the trainer prints a message that starts with "the warm start won", and it ends with "PPO was not started". The trainer exits with code 2 and writes no `peak_memory.json`. Running again does not help.

To measure memory only, set `warm_band: 0.5` as in the example above. Every win rate is then inside the band, so PPO always starts. Do not use that value for a run whose policy you want to keep, because it accepts a bad warm start.

## Check the GPU memory

Install `jq` on the GPU host first. The command uses it.

Run this command from a checkout of `master` on the GPU host. Run `uv sync` first. Replace `RUN` with the run folder.

```
uv run mapgen sim train --config RUN/config.yaml && cat RUN/peak_memory.json && jq -s '[.[] | select(.phase == "memory") | .rss_bytes] | max' RUN/timing.jsonl
```

The run writes `RUN/peak_memory.json` after each PPO update. Once PPO has started, the last reading covers the whole run: the warm start, the rollouts, the pool and the PPO update. The command prints that file and then the highest process memory of the run.

Return these values:

- `device.peak_bytes_in_use` from `peak_memory.json`. This is the peak GPU memory of the whole run, in bytes.
- `process.rss_bytes` from `peak_memory.json`. This is the host memory of the process at the last iteration.
- The number that `jq` prints. This is the peak host memory over all iterations, in bytes.
- The commit of `master` that you ran (`git rev-parse HEAD`).

If the trainer exits with code 2 and `peak_memory.json` is missing, the warm-start gate stopped the run. Make sure that the config has `warm_band: 0.5`.

If `device` is empty, JAX ran on the CPU. Make sure that the GPU is visible to JAX, then run the command again in a new run folder.

## Measure the step-0 value of a checkpoint

A level-1 setup can favour one seat: the start, the goal or the map can be easier for one side. The exam plays each setup twice with the seats swapped, so the advantage cancels in the score. This command asks a different question: does the critic of the checkpoint see the advantage at step 0, before anyone moves? The critic is the value head of the network. It reads only the bot's own observation.

Run it from a checkout of `master` on the GPU host, in the run folder of a finished level-1 run. Replace `RUN` with the run folder.

```
uv run mapgen sim setup-value RUN --setups 48 --out RUN/setup_value.json
```

The command reads `RUN/config.yaml` and the last `RUN/checkpoints/level1-N.msgpack`. It plays seeded seat-swapped pairs against the scripted benchmark on hold-out regions. Use `--checkpoint level1-00012` for a different checkpoint. Use `--kit frag=1,smoke=1` (more than once for more kits) to measure other kits. Both seats get the same kit. Use `--training-maps` to play the training regions instead. The same inputs give the same bytes.

Return these items:

- `RUN/setup_value.json`.
- The commit of `master` that you ran (`git rev-parse HEAD`).
- The number of GPU or CPU minutes the run took.

In the file, `r_squared` is the share of the setup advantage that the step-0 value explains, for all pairs (`all`), for each region (`by_region`) and for each kit (`by_kit_pair`). The value is `null` when a group has fewer than 3 pairs or no spread.
