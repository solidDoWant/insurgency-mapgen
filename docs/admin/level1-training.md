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
  league: {pool_size: 8}
```

These keys have these meanings:

- `curriculum: level1` selects the level-1 trainer. Without it, the `level1:` mapping is an error.
- `region_files` is the folder that `mapgen sim export-regions` wrote. See [the corpus page](README.md#region-files-for-a-gpu-host-without-the-game). Use `corpus` instead of `region_files` on a host that has the corpus. Do not set both.
- `region_count` is the number of regions that the run samples. The run uses the training maps only, never the held-out maps.
- `region_cache` is an optional folder that keeps the sampled regions between runs.
- `memory_every: 1` writes one memory line to `timing.jsonl` after each iteration. The value 0 writes none.
- `level1:` holds the settings of the level-1 environment and trainer. An unknown key stops the run with exit code 2. The [developer page](../dev/sim-trainer.md#running-it-from-a-config) lists the keys.
- `league.pool_size` is the number of past checkpoints that the league keeps on the GPU.

## Check the GPU memory

Run this command from a checkout of `master` on the GPU host. Run `uv sync` first. Replace `RUN` with the run folder.

```
uv run mapgen sim train --config RUN/config.yaml && cat RUN/peak_memory.json && jq -s '[.[] | select(.phase == "memory") | .rss_bytes] | max' RUN/timing.jsonl
```

The run writes `RUN/peak_memory.json` after each PPO update. The last reading covers the whole run: the warm start, the rollouts, the pool and the PPO update. The command prints that file and then the highest process memory of the run.

Return these values:

- `device.peak_bytes_in_use` from `peak_memory.json`. This is the peak GPU memory of the whole run, in bytes.
- `process.rss_bytes` from `peak_memory.json`. This is the host memory of the process at the last iteration.
- The number that `jq` prints. This is the peak host memory over all iterations, in bytes.
- The commit of `master` that you ran (`git rev-parse HEAD`).

If `device` is empty, JAX ran on the CPU. Make sure that the GPU is visible to JAX, then run the command again in a new run folder.
