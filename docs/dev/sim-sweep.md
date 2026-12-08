# Sweep space and trial runner

Tuning a stage means running many short trials of that stage with different settings. This page covers the two parts that exist so far: the file that says what may be tuned, and the runner for one trial. The plan is in `docs/design/hyperparameter-tuning.md`.

## The sweep space file

`trainer/sweep_space.yaml` lists each tunable setting with its range. `mapgen.sim.sweep.load_space` reads it. `distributions(space, stage)` gives the Optuna search space of one stage.

Each setting has:

- `target`: `config` (a key of a run's `config.yaml`), `stage` (a field of the stage declaration, such as `plateau_window`) or `reward` (a weight of the stage's reward).
- `kind`: `float`, `int` (both with `low`, `high`, and optional `log` and `step`) or `choice` (with `values`).
- `stages`: `all`, or the stages the setting applies to.

Rules for the file:

- A range must be legal for its setting. A test checks both ends of every range against `TrainConfig`.
- Reward weights stay above zero. They reward outcomes only: the goal, time, a fall, the distance from the route and a hit. No weight rewards a stance, a primitive, a reload, a throw or a position. The goal weight never falls below the hit weight.
- A `reward` setting writes the config key `reward_<key>` into the trial's `config.yaml` (for example `reward_goal`). The stage environment reads it; see the reward keys in `docs/dev/sim-trainer.md`.
- The time setting is the base weight of the urgency-weighted time cost. Urgency is drawn for each episode and is never tuned.
- Physics read from the theater, the exam, its pass rules and the held-out maps are never tuned. The reach radius is not tuned either, because the movement exam reads it.

Reward weights are not yet config keys of the stage environments. A trial that sets one stops with an error until they are.

## The trial runner

`run_trial(trial_dir, stage=..., base=..., values=..., seed=..., checkpoint=...)` runs one trial:

- The trial folder gets its own `config.yaml` (the base config, the trial's values and its seed, as sorted JSON). A folder keeps its config: a different config for the same folder is an error.
- Only the stage being tuned runs, from `checkpoint` (the best checkpoint of the previous stage; none for the first stage).
- The folder is a normal curriculum run folder, so the run dashboard shows it unchanged.
- SIGTERM stops the trial at its next checkpoint. Calling `run_trial` again on the folder continues from that checkpoint and ends with the same bytes as a trial that was never stopped.

The tests are in `tests/sim/test_sweep.py`. They use a tiny fake stage on the CPU.
