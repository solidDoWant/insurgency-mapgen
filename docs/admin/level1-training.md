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
  kit_stats: true
  iterations: 6
  episodes_per_iteration: 4
  checkpoint_every: 3
  league:
    pool_size: 8
```

These keys have these meanings:

- `curriculum: level1` selects the level-1 trainer. Without it, the `level1:` mapping is an error.
- `region_files` is the folder that `mapgen sim export-regions` wrote. See [the corpus page](README.md#region-files-for-a-gpu-host-without-the-game). Use `corpus` instead of `region_files` on a host that has the corpus. Do not set both.
- `level1: {jumping: true}` lets the bots jump. Each map then needs the links that only a jump passes. They lie beside the map (`<map>.jumplinks.json`), and levels 1 and 2 read the same file. Build them before the run with `mapgen sim jump-links <region_files folder>`. This takes minutes for each map. You can stop the command and start it again: it skips the maps that are done. If a file is missing or does not fit the map, the run names the command and builds the links itself.
- `region_maps` names the maps to load, for an export that does not hold all stock maps. Name at least one held-out map and one training map. Without the key, the run loads all stock maps and stops with a list of the missing ones.
- `region_count` is the number of regions that the run samples. The run uses the training maps only, never the held-out maps.
- `region_cache` is an optional folder that keeps the sampled regions between runs.
- `memory_every: 1` writes one memory line to `timing.jsonl` after each iteration. The value 0 writes none.
- `level1:` holds the settings of the level-1 environment and trainer. An unknown key stops the run with exit code 2. A run with combat on (the default) needs `kit_stats: true`: without it the config does not load, and the message names `kit_stats`. The [developer page](../dev/sim-trainer.md#running-it-from-a-config) lists the keys.
- `level1.level0` is the level-0 checkpoint under level 1: `scripted` (the default), or a mapping with `path` and `sha256` of the checkpoint file (a relative `path` is read from the folder the command runs in). The run hashes the file and stops before playing when the hash differs. It then compares the fingerprint beside the checkpoint (`step-N.fingerprint.json`) with the current code. If a layout field differs (observation, rays, order input or action heads), the run stops and names the field: retrain level 0. If only a simulator model version differs (movement, gun, recoil, turn and aim limits, aim model, hit model, ladders, weapon lowering or the exam rules), the run first runs the level-0 exams on the checkpoint, from the `config.yaml` and `exams.json` of the level-0 run folder that holds it. It goes on only if every stage still passes. If not, it stops, lists the failing rules and suggests fine-tuning level 0 from the checkpoint (retrain from scratch only if the fine-tune fails). A checkpoint with no fingerprint file is refused. Only a level-0 checkpoint trained with `orders: true` can be pinned: any other reads "retrain level 0". `run.json` records the path, the sha256, the fingerprint and the result of the check. If the checks pass, the pinned checkpoint plays the bots of the learner team in every league game of the run. Level 1 gives each bot an order, and the frozen level-0 network carries it out through the motor on the hull field of the region. Level 1 does not change the level-0 network. The level-1 exam of a checkpoint of the run plays the same level-0 checkpoint. The fingerprint file of each level-1 checkpoint and the resume file record the path and the sha256 of the level 0 that the run played over (`level0_checkpoint`, or `scripted`). If you resume the run with another level 0 pinned, the run stops before it plays. If `run.json` names another level 0 than the one a level-1 checkpoint was trained over, the level-1 exam of that checkpoint stops. A moved file with the same sha256 is the same level 0. The run reads the network size from the `config.yaml` of the level-0 run folder that holds the checkpoint. If that file is missing, or if it gives a network of other shapes than the checkpoint, the run stops before it plays. A pinned checkpoint needs `combat` on (the default) and a map with a collision mesh. The `level1:` mapping has no `bullet_damage` key anymore: with `combat` on, every round hits a body part and takes health. If a config still sets `bullet_damage`, the run stops with an error that names the key.
- `level1.workers` is the number of processes that play the league games of each PPO iteration (default 1: one process). Each worker is a separate process that imports JAX and takes up to about 1.6 GB, so keep it low on a 16 GB machine (not above 4). The results, the checkpoints and `exams/league.json` have the same bytes for any worker count. A run with a pinned `level1.level0` does not support more than 1 worker yet: the run stops before it plays.
- `position_noise`, `health_noise`, `voice_lines` and `team_skills` under `level1:` set how well the bots see, hear and are told. By default, the bots see exact enemy positions and hear no voice lines. They hear about half of their teammates' calls that an enemy is in sight, each 0 to 3 s late. The [developer page](../dev/sim-trainer.md#running-it-from-a-config) lists the values. For example, `health_noise: null` turns off the flash that a player sees when it is hit.
- `level1.cache_share` is the share of the training setups whose goal is a weapon cache instead of an area (default 0.25). It works only with `heads: true` and a stage with frags; without them every goal is an area. The value 0 turns these rounds off.
- `level1.supply_share` is the share of the other training setups in which each side has a place for a new kit (default 0.1). It works only with `combat` and `contract` on. The value 0 turns these rounds off.
- `level1.unguarded_share` is the share of the setups of the stage `level1-5-weapon-cache` where nobody guards the cache while the learner attacks it (default 0.25). In that stage every setup has a cache, and `cache_share` does nothing. The stage needs `heads: true`, and at least one region where an attacker can throw at a cache from a distance.
- `league.pool_size` is the number of past checkpoints that the league keeps on the GPU.

## No warm start

The run starts from the initialized policy, with no copy of the scripted policy first. The keys of the old warm start no longer exist: `bc_groups`, `bc_epochs`, `bc_learning_rate`, `bc_max_epochs`, `warm_games`, `warm_workers`, `warm_target` and `warm_band`. A `level1:` mapping that sets one of them stops the run with exit code 2, and the message names the key. Remove the key from the config.

The league still holds the initialized policy as a member named `initial_policy`. The run does not write it to a checkpoint.

## Check the GPU memory

Install `jq` on the GPU host first. The command uses it.

Run this command from a checkout of `master` on the GPU host. Run `uv sync` first. Replace `RUN` with the run folder.

```
uv run mapgen sim train --config RUN/config.yaml && cat RUN/peak_memory.json && jq -s '[.[] | select(.phase == "memory") | .rss_bytes] | max' RUN/timing.jsonl
```

The run writes `RUN/peak_memory.json` after each PPO update. The last reading covers the whole run: the rollouts, the pool and the PPO update. The command prints that file and then the highest process memory of the run.

Return these values:

- `device.peak_bytes_in_use` from `peak_memory.json`. This is the peak GPU memory of the whole run, in bytes.
- `process.rss_bytes` from `peak_memory.json`. This is the host memory of the process at the last iteration.
- The number that `jq` prints. This is the peak host memory over all iterations, in bytes.
- The commit of `master` that you ran (`git rev-parse HEAD`).

If the trainer exits with code 2 and `peak_memory.json` is missing, the config was refused. Read the message: a removed warm-start key names itself.

If `device` is empty, JAX ran on the CPU. Make sure that the GPU is visible to JAX, then run the command again in a new run folder.

## Measure the step-0 value of a checkpoint

A level-1 setup can favour one seat: the start, the goal or the map can be easier for one side. The exam plays each setup twice with the seats swapped, so the advantage cancels in the score. This command asks a different question: does the critic of the checkpoint see the advantage at step 0, before anyone moves? The critic is the value head of the network. It reads only the bot's own observation, and that includes the bot's own goal.

Run it from a checkout of `master` on the GPU host, in the run folder of a finished level-1 run. Replace `RUN` with the run folder.

```
uv run mapgen sim setup-value RUN --out RUN/setup_value.json
```

The command reads `RUN/config.yaml` and the last `RUN/checkpoints/level1-N.msgpack`. It plays the first 8 regions of the run (`--regions`), 6 setups on each (`--setups-per-region`, at least 3), and each seat of each setup 2 times (`--replicates`). The replicates keep the starts of the setup and change only what happens during the rounds. Each region plays each of the 6 goal orders once. That is 48 setups and 192 games against the scripted benchmark. Use `--checkpoint level1-00012` for a different checkpoint. The default regions are the training regions, as in the exam. `--holdout` plays hold-out regions instead. `--kit frag=1,smoke=1` (more than once for more kits) adds a breakdown by kit; both seats get the same kit. The same inputs give the same bytes.

Time: on a shared CPU VM, a game of 2 rounds and 3 game seconds took about 3 seconds. A game costs about in proportion to `rounds` times `episode_seconds`. At the config of the example above (4 rounds of 30 seconds: 2 times the rounds and 10 times the seconds of that test game, so about 20 times the work), one game takes about a minute on that CPU, and the 192 games take about 3 hours. Nobody has timed it on the GPU host, and it should be faster. Report the real time. Lower `--replicates` or `--regions` to shorten it.

Return these items:

- `RUN/setup_value.json`.
- The commit of `master` that you ran (`git rev-parse HEAD`).
- The minutes the run took.

How to read the file:

- A pair's `value` and `result` are the first-seat game minus the second-seat game, over two. A setup that favours the first seat gives a positive `result`.
- `r_squared` is the share of the variance of the mean result difference that the step-0 value follows. That variance includes game noise (what differs between replicates of one setup), so a high noise level caps `r_squared`. `r_interval` and `r_squared_interval` are 95% bootstrap intervals over the setups.
- `variance` splits the result variance into `setup` and `noise` (the spread between replicates of the same setup). `setup_share` is the share that is setup. `r_squared_of_setup_variance` is `r_squared` divided by `reliability`, the share of the variance of the setup means that is setup and not noise, capped at 1. It estimates how much of the real setup advantage the value follows.
- `by_goals` gives the numbers inside each goal pair. The critic sees its own goal, so a high overall `r_squared` with low values in `by_goals` means the critic reads the goal and not the setup.
- `within_goals` is the number to read first: `r` and `r_squared` after the mean of each goal pair is taken out of the value and the result. It cannot come from the critic reading the goal.
- `by_region` gives the numbers for each region. Every region has at least 3 setups.
- Any value is `null` when a group has too few setups or no spread.

## Compare the reward-share modes

Level-1 bots in the many-v-many stages share a part of their teammates' damage terms. The configuration key `rewards.share_mode` sets whose terms count: `none` (nobody's), `local` (teammates in the same fight) or `team` (every living teammate). The default is `local`. This measurement trains one policy for each mode and plays each one in the team exam. The team exam reports the win rate, the trade share and the hang-back share of the policy's team.

Run these steps from a checkout of `master` on the GPU host. Run `uv sync` first. Use one run folder for each mode: `RUN_NONE`, `RUN_LOCAL` and `RUN_TEAM`.

1. Write one configuration for a level-1 run, as for any other level-1 run. Under `level1:`, set `stage: level1-2-many-v-many` and `start_from`, and set `learners` and `opponents_count` to 2 or more. Without `stage`, the run plays one v one, where the three modes are the same, and the team exam refuses it. `start_from` is the finished run folder of the stage before, or `untrained` for a new network. Copy the file to each run folder as `config.yaml`.
2. In `RUN_NONE/config.yaml`, set `rewards: {share_mode: none}` under `level1:`. Set `local` in `RUN_LOCAL/config.yaml` and `team` in `RUN_TEAM/config.yaml`. Change nothing else, including `seed`.
3. Train each run. Run the command once for each folder:

```
uv run mapgen sim train --config RUN/config.yaml
```

4. Play the team exam on the last checkpoint of each run. Run the command once for each folder:

```
uv run mapgen sim team-exam RUN --out RUN/team_exam.json
```

The command reads `RUN/config.yaml` and the last `RUN/checkpoints/level1-N.msgpack`. It plays 192 games (`--games`) on up to 8 hold-out regions (`--regions`) against the scripted benchmark, with the seats swapped. The trade window is 5 seconds (`--window`). The games run in `--workers` separate processes (default: the CPU count, at most 2; each worker takes up to about 1.6 GB, and 4 workers made a 16 GB machine thrash, so raise it only on a larger machine; `--workers 1` plays in one process). The command prints progress and a heartbeat to standard error. The report has the same bytes for any worker count. Use `--checkpoint level1-00012` for a different checkpoint and `--training-regions` to play the training regions. The same inputs give the same bytes. The report labels itself with the `share_mode` of the run, and it holds `benchmark_measures` for the benchmark's team in the same games.

Level 1 and level 2 envs run JAX on the CPU by default, also on a machine with a GPU. They copy the whole game state to the host on every tick, and a GPU makes that slower: a team exam took 34 ms per tick on the CPU and 205 ms on the GPU, with the same results. This covers `sim team-exam`, the level 1 and level 2 exams, warm checks and `setup-value`. Training keeps the GPU for the network update, because only the env's own calls move to the CPU. To let the env use the GPU, set `MAPGEN_SIM_DEVICE=default`. The default is `cpu`. Level 0 is not changed.

Return these items:

- `RUN_NONE/team_exam.json`, `RUN_LOCAL/team_exam.json` and `RUN_TEAM/team_exam.json`.
- The commit of `master` that you ran (`git rev-parse HEAD`).
- The minutes that each training run and each exam took.
