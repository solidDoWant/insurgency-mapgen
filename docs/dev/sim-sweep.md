# Sweep space and trial runner

Tuning a stage means running many short trials of that stage with different settings. This page covers the file that says what may be tuned, the runner for one trial and the sweep driver. The plan is in `docs/design/hyperparameter-tuning.md`.

## The sweep space file

`trainer/sweep_space.yaml` lists each tunable setting with its range. `mapgen.sim.sweep.load_space` reads it. `distributions(space, stage)` gives the Optuna search space of one stage.

Each setting has:

- `target`: `config` (a key of a run's `config.yaml`), `stage` (a field of the stage declaration) or `reward` (a weight of the stage's reward).
- `kind`: `float`, `int` (both with `low`, `high`, and optional `log` and `step`) or `choice` (with `values`).
- `stages`: `all`, or the stages the setting applies to.

Rules for the file:

- A range must be legal for its setting. A test checks both ends of every range against `TrainConfig`.
- Reward weights stay above zero. They reward outcomes only: the goal, time, a fall, the distance from the route and a hit. No weight rewards a stance, a primitive, a reload, a throw or a position. The goal weight never falls below the hit weight.
- A `reward` setting writes the config key `reward_<key>` into the trial's `config.yaml` (for example `reward_goal`). The stage environment reads it; see the reward keys in `docs/dev/sim-trainer.md`.
- The time setting is the base weight of the urgency-weighted time cost. Urgency is drawn for each episode and is never tuned. With `orders` (which refuse urgency) it is the base weight of the time cost that grades the ordered stance and gait.
- Physics read from the theater, the exam, its pass rules and the held-out maps are never tuned. The reach radius is not tuned either, because the movement exam reads it.

Reward weights are not yet config keys of the stage environments. A trial that sets one stops with an error until they are.

`min_log_std` is a `choice` of `null` (off) and -3 to -2 in steps of 0.25. It applies to the four level-0 stages other than aim. Aim has its own setting, `min_log_std_aim`, with only `null`, -3 and -2.75, until the floor is understood; both write the `min_log_std` key. The floor never applies to the view-angle heads. `min_log_std_view` is a `choice` of `null`, -4, -3.5, -3 and -2.5, for every stage: it is the floor of the view-angle heads. The trial's `config.yaml` carries it to the trainer (`sim-trainer.md`).

## The trial runner

`run_trial(trial_dir, stage=..., base=..., values=..., seed=..., checkpoint=...)` runs one trial:

- The trial folder gets its own `config.yaml` (the base config, the trial's values and its seed, as sorted JSON). A folder keeps its config: a different config for the same folder is an error.
- Only the stage being tuned runs, from `checkpoint` (the best checkpoint of the previous stage; none for the first stage).
- The folder is a normal curriculum run folder, so the run dashboard shows it unchanged.
- SIGTERM stops the trial at its next checkpoint. Calling `run_trial` again on the folder continues from that checkpoint and ends with the same bytes as a trial that was never stopped.

`run_trial` also takes `stop`, an event that stops the trial at its next checkpoint like SIGTERM does. A caller that runs trials in threads passes it.

The tests are in `tests/sim/test_sweep.py`. They use a tiny fake stage on the CPU.

## The sweep driver

`mapgen sim sweep start SWEEP_DIR --config config.yaml --stage STAGE [--trials 24 --seeds 1 2 3 --parallel N --trial-memory-mb M --checkpoint PATH ... --window 18:00 23:00 --setting NAME ... --smoke]` runs the sweep. `mapgen.sim.sweep_driver.SweepDriver` is the code.

What it does:

- One Optuna trial is one setting. It runs the setting with every seed (`trials/trial-NNNN/seed-S`, each a trial run folder), one checkpoint at a time in step. After each round it reports the median exam rank of the seeds (the rank that picks the best checkpoint; see `sim-trainer.md`, so two passing settings with different margins score differently) to the successive-halving pruner. The score of a finished trial is that median; `seed_scores` keeps each seed.
- The sampler is TPE with 12 random start trials. It is re-seeded from the trial number at each draw, so the study does not depend on where it was stopped.
- `sweep.json` in the sweep folder keeps the settings of the sweep. Run the start command again after any stop and the sweep continues. A start command with other settings is an error. `sweep resume SWEEP_DIR` reads `sweep.json`.
- The study is `study.journal` in the sweep folder. A trial that was running when the driver stopped stays running in the study. The next run continues it first, under the same number, from its checkpoints. Only then does it start new trials, until `--trials` trials exist.
- Stop: SIGTERM, the file `SWEEP_DIR/pause` (`mapgen sim sweep pause SWEEP_DIR` writes it; a start or resume removes it) or the time window `--window FROM TO` (local time) makes each running trial stop at its next checkpoint. No new trial starts.
- Runs at once: `--parallel` is the most trials at once (threads, one process). The driver measures the seconds of a checkpoint for each number running at once, and uses the largest number whose slowdown stays under 1.5 times a single run (`choose_parallel`). With `--trial-memory-mb` (from `mapgen sim train-profile`) it starts no trial when the GPU shows less free device memory than that.
- `status.json` (schema `sweep_status`, version 1) is rewritten atomically after every change. It has the stage, every trial (`number`, `settings`, `seeds`, `status` of `done`, `running`, `pruned` or `failed`, `reason`, `score`, `seed_scores`, `seed_spread`, `seconds`, `run` relative to the sweep folder), `best` (the chosen trial, see below), `top` (the trial with the top score), `choice_reason`, `elapsed_seconds`, `remaining_seconds` and the `gpu` state (`unknown` when neither NVML nor JAX gives a figure). A failed trial (a seed raised) has `score` `null` and `null` for the failed seed in `seed_scores`; Optuna records it as failed, so it is never the best trial and never counts in `importance`.
- The chosen trial (`best`) is the smallest model within the exam noise band of the top score (`mapgen.sim.sweep_choice`). The band of a trial is half its `seed_spread`. A larger model wins only when it beats the smaller one by more than the band of the higher-scoring trial; on a tie the smaller one wins, because it is cheaper to run live. Size is `hidden`, `depth` and `ring_encoder` (`concat` is smaller than `conv`). A trial is smaller when no size setting is larger and one is smaller. If the trials in the band have no single smallest size (one is wider, the other deeper), the rule gives no answer: the top-score trial is chosen and `choice_reason` says so. Equal sizes pick the higher score. Training cost is not part of the rule.
- `ppo_stats` of each trial (`mapgen.sim.sweep_stats`): `entropy`, `kl`, `clip_fraction` and `grad_norm`, each with `last` and `worst`, read from the seed runs' `metrics.jsonl` rows of the stage. For one seed, `last` is the last logged value and `worst` is the lowest entropy or the highest of the others. Across seeds, `last` is the mean of the seeds' last values and `worst` the worst of their worst values. A stat with no logged value is missing. The trials table of the sweep dashboard shows each as `last / worst`, and the result file keeps them. Nothing picks the winner from them: the score is still the exam rank.
- GPU state: one NVML session per process (`nvidia-ml-py`), else the memory figures of the JAX device (`utilisation` is `null` then). The code never starts `nvidia-smi`: on WSL every such process leaks driver memory until a GPU restart.
- `--setting NAME` (repeat it) tunes only the named settings of `trainer/sweep_space.yaml`; the others keep the base config's values. The names go into `sweep.json`, so a resume uses the same list. An unknown name, or one that does not apply to the stage, is an error. The aim stage's warm-start length is `aim_bc_steps` (0 to 10,000, step 500).
- A sweep that starts from one `--checkpoint` refuses a network size that differs from the checkpoint's `hidden`: the weights would not load. This holds for the base config's `hidden`, and for `hidden` when it is tuned (every choice must equal the checkpoint's). Leave `hidden` out of `--setting` then.
- The network's shape is `hidden`, `depth` and `layer_norm`. A start checkpoint holds the weights of one shape. A sweep with one `--checkpoint` refuses a base or tuned `depth` or `layer_norm` that differs from the checkpoint's, the same way as `hidden`. `activation` has no weights, so any checkpoint loads into either choice.
- `entropy_coef` is a choice of 0, 0.001 and 0.01.
- To tune `hidden` from a warm start, repeat `--checkpoint PATH`, once for each network shape (`hidden`, `depth` and `layer_norm`). The driver reads each checkpoint's shape. Every trial (all its seeds) starts from the checkpoint whose shape equals the trial's. The sweep is refused at start when two checkpoints have the same shape, when a checkpoint is not a network checkpoint, or when a shape the sweep can run (every choice, or the base config's when it is not tuned) has no checkpoint. The message names the missing shape. A checkpoint of a size the sweep never runs is allowed. `sweep.json` keeps the paths as `checkpoints`, so a resume uses the same ones, and a start command with other checkpoints is an error. A sweep with one `--checkpoint` writes the same `sweep.json` as before.
- `--smoke` checks the tools in minutes: it leaves `bc_steps` and `rollout_episodes` out of the search, so every trial keeps the values of the base config (which also holds the stage iteration caps). Use it with a small base config such as `trainer/gpu-smoke.yaml`. A sweep without `--smoke` is unchanged.

The tests are in `tests/sim/test_sweep_driver.py`.

## The result files

`mapgen sim sweep result SWEEP_DIR [--out trainer/tuned]` writes two files from the sweep (`mapgen.sim.sweep_result`):

- `STAGE-sweep.json` (schema `sweep_result`, version 1): every trial sorted by number (settings, seed scores, score, status, whether it was pruned, seconds), the ranges of the stage's settings, the seeds, the chosen trial, the parameter importance, and `check`. `check` is the content of `SWEEP_DIR/check.json` (the winner run on new seeds) or null. The file holds no clock time and no path, and the same sweep gives the same bytes.
- `STAGE.yaml`: the winning settings under the key names of `trainer/config.yaml` (a reward weight is `reward_<key>`). With no finished trial there is no winner, and the command stops with an error.

`status.json` also holds `importance`: how much each setting explains the score, from Optuna's PED-ANOVA. It is empty until 4 trials finished. The sweep dashboard draws from these files: `docs/dev/sim-dashboard.md`.
