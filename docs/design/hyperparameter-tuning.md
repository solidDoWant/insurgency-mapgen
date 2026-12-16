# Design: tuning training hyperparameters per stage

Status: approved by the owner (2026-12-08), with the decisions at the end of this page. Nothing here changes a `SPEC.md` principle or the acceptance checklist.

The owner's direction is that training settings come from multiple training runs, not from hand-set values, as far as the run time allows. Today every value in `trainer/config.yaml` is hand-set: learning rate, `rollout_episodes`, PPO epochs and clipping, entropy, network width (`hidden`), BC steps, and the exam and plateau settings. So are env constants such as the reach radius and the reward weights. This page decides how a sweep (a set of trial runs that compare settings) finds better values.

Terms. A trial is one training run of one stage with one setting. A seed is the random seed of one trial. The rank is the held-out exam rank that the curriculum already uses to pick the best checkpoint (`docs/dev/sim-trainer.md`, "The curriculum and its stages").

## 1. The unit of tuning is one stage

A sweep tunes one stage at a time. Each trial starts from the best checkpoint of the previous stage and runs only the stage being tuned. A trial costs minutes (the movement stage took about 10 minutes at 2,048 episodes per step), not the whole curriculum.

Stages are tuned in curriculum order. When a stage has a winner, the winner's best checkpoint becomes the start point for the sweep of the next stage. If the winner of an earlier stage later changes, the later stages are swept again.

The trial reuses the existing `CurriculumTrainer` start option (`run(start=..., checkpoint=...)`). A trial is one run folder with its own config, so the existing resume and byte-identical rules apply to it.

## 2. The objective

The score of a trial is the rank of its best checkpoint on the held-out exam. This is the same number that the curriculum uses, so the sweep and the curriculum cannot disagree on what "better" means. A trial that does not pass the stage's pass rules scores below every trial that passes, ordered by its pass margin.

Wall time is a secondary cost. Among trials whose scores differ by less than the noise (below), the faster one wins.

Noise control: each setting runs with 3 seeds (the same 3 seeds for every setting). The score of a setting is the median over its seeds. Setting A beats setting B only if the median of A is higher and the worst seed of A is not below the worst seed of B. Otherwise the two settings tie and the faster one wins. The final winner is run again with 5 new seeds. The committed result must hold on those seeds, or the next best setting is checked.

## 3. The search method

Three methods fit the budget.

| Method | Strength | Weakness for this project |
|---|---|---|
| Random search | Simple. Needs no library. Runs trials fully in parallel. | Wastes trials on bad settings. No early stop. |
| Bayesian method (a model of score against setting that picks the next trial) | Fewer trials for the same quality when trials are costly. | Trials with 3 seeds are noisy, so the model learns slowly. It is serial by nature unless it uses a batch mode. |
| Population-based training (PBT: a group of runs that copy the best members and change their settings during the run) | Finds a schedule, not one value. | Needs many runs at once, which one 4090 cannot hold. The winner is a path of settings, not a config that a person can commit and reproduce from a start checkpoint. |

Decision: Optuna, with its TPE sampler (a Bayesian method that handles mixed and conditional settings) and its successive-halving pruner (it stops a trial early when its exam rank at a checkpoint is behind the other trials at the same step). Optuna is a maintained library, so no search code is hand-written (`SPEC.md`, principle 4). The first 12 trials of a sweep are random, so TPE starts with data. Optuna stores the study in a SQLite file in the sweep folder, so a sweep resumes after the GPU is yielded.

PBT is not chosen because its winner is not a committed config and it needs a larger population than the GPU holds. Plain random search is the fallback. If Optuna is not worth its dependency in the first build, the sweep driver uses Optuna's `RandomSampler` with the same pruner, with no change to the rest of this design.

Determinism (`SPEC.md`, principle 2): the study uses a fixed sampler seed. Parallel trials make the order of results depend on the clock, so the sweep records each trial's setting and score, and the committed winner is a pure function of the recorded trial table. The sweep folder is not required to reproduce byte for byte. The winner config is: re-running the winner's config and seed gives the same exam rank as in the table.

## 4. What is tunable and what is not

Each tunable setting has a range in `trainer/sweep_space.yaml`. The sweep never goes outside its range.

Tuned freely (learning settings): learning rate, its decay length and final fraction, `rollout_episodes`, `ppo_epochs`, the PPO clip, `target_kl`, the entropy coefficient (0, 0.001 or 0.01), the network's `depth` (2 or 3), `activation` (`tanh` or `silu`) and `layer_norm` (off or on), `min_log_std` (the floor on the log-std of the move noise; "off" is one of its values) for the aim stage and every other stage with continuous actions, the discount and GAE values, `hidden` (64, 128 or 256), `bc_steps`, and `bc_batch`.

The sweep records each trial's entropy, KL, clip fraction and gradient norm in the trial table and shows them on the tuning page, so a collapse or an unstable update shows per setting. A series becomes one value per trial as its last value and its worst value over the trial (`docs/dev/sim-sweep.md`). The score, and so the winner, does not read them. The operator decided both on the tuning issue.

Tuned only inside a range that keeps the owner's rule (outcomes, not scripted tactics): the weights of the outcome rewards (damage, deaths, the goal result, time) and radii such as the reach radius. A range must keep each weight positive and keep the order that the reward page states (for example an objective is worth more than one kill). No sweep adds a reward term, and none sets a weight on a stance, a primitive, a reload, a throw or a position. The agents set the ranges and post them for the operator to check before the first sweep.

Never tuned: how a trial is measured or stopped (`exam_episodes`, `checkpoint_every`, `plateau_window`; every trial uses the base config's and the curriculum's values, and the sweep refuses them in the space), physics and game values that the simulator reads from the theater (speeds, damage, ranges, magazine sizes) and anything the calibration fits. The exam definition, its pass rules and the held-out maps are also fixed. A sweep that changed them would change the score it is trying to raise.

A reward weight changes what the rank means for the trained policy only through the exam, which is fixed. The exam must not read the reward. A test checks that the exam metrics do not import the reward weights.

## 5. Budget and scheduling on one 4090

Budget per stage (a plan to confirm with real numbers once the fused PPO step is merged, because trial cost depends on it):

- 24 settings, 3 seeds each: 72 trials. The pruner stops about half of them early, so the cost is about 45 full-trial equivalents.
- A full trial is about 10 minutes for movement, and other stages are expected to be of the same order. Total: about 8 hours of GPU time per stage in the first sweep, if 3 trials run at once and each one is slowed by sharing by no more than 1.5 times. The sweep driver measures this slowdown on its first batch and sets the number of runs at once to the largest value where the slowdown stays under 1.5 times.
- A later re-sweep of a stage (after an earlier winner changes) uses 12 settings.

Runs at once: while the step loop is overhead-bound, several small runs share the GPU. When `rollout_episodes` is large enough to fill the GPU, one run at a time is faster, and the driver then runs one. The driver reads the device memory from `mapgen sim train-profile` and never starts a trial that does not fit.

Yielding the GPU: the owner runs `mapgen sim sweep pause SWEEP_DIR`, or the driver sees a pause file in the sweep folder. Each running trial stops at its next checkpoint and exits (SIGTERM already does this). No new trial starts. `mapgen sim sweep resume SWEEP_DIR` continues from the same study and resumes the stopped trials from their checkpoints. The driver can also read a time window in its configuration (for example "no trials from 18:00 to 23:00") and pause itself.

Owner requirement: the sweep is checkpointed and resumable. These rules hold:

- The Optuna study is a journal file in the sweep folder, so finished and pruned trials survive any stop.
- Each trial is a normal run folder with checkpoints. After a stop, a trial that was running continues from its checkpoint under the same trial number. It is not lost, not marked failed, not counted twice, and no new trial replaces it.
- One command: stop the driver in any way (kill, reboot, WSL restart), then run the same start command again. The sweep continues where it left off. Nothing lives only in memory or in `/tmp`.
- Clean stop: on SIGTERM or when `mapgen sim sweep pause SWEEP_DIR` writes the pause file, each running trial stops at its next checkpoint and exits, and no new trial starts.
- The driver writes `status.json` in the sweep folder after every change (atomic write), for the dashboard.

The sweep is a command the operator or owner runs on the 4090 machine. It is not part of CI, and no agent runs it. The tests of the driver use a tiny fake stage that finishes in seconds.

## 6. Output

For each stage `mapgen sim sweep result SWEEP_DIR [--out trainer/tuned]` writes two files. The directory `trainer/tuned/` is the default output; it does not exist until the command runs, and nothing reads it. The owner copies the winning values into `trainer/config.yaml` by hand.

- `trainer/tuned/STAGE.yaml`: the winning settings for the stage, as a JSON object (the keys are the settings' names; reward settings carry the `reward_` prefix).
- `trainer/tuned/STAGE-sweep.json`: the sweep result, with a schema version. It lists every trial (setting, seed, score, pass state, wall time, pruned or not) sorted by trial number, the ranges, the seeds, the chosen setting, and the check run of the winner with 5 new seeds. It holds no clock time and no path.

The dashboard (`mapgen sim dashboard`) shows tuning as the level above a run: sweep, then trial, then that trial's run pages, unchanged. A sweep folder gives four pages, all drawn from JSON (the sweep's `status.json`, which also holds the importance): the overview (trials done, running, pruned and failed, the chosen trial (the smallest model within the noise band of the top score) with its seed spread and the per-size-setting comparison, time elapsed and left, the GPU state, the best score over trials), the trials table (settings, score, seed spread, status, why pruned, sortable, a link to each trial's run pages), the charts (score against each setting, parameter importance from Optuna) and the comparison of two or more trials (exam results and learning curves side by side). Each trial's run pages show a breadcrumb back to the sweep. The top level lists sweeps and standalone runs. The pages update while the sweep runs and stay correct after a stop and resume: a trial shows once, by its number. At most one alert shows, when the search stops improving beyond the seed noise.

## Order of work

1. Wait for the fused PPO steps. Measure trial cost and fill in section 5 with real numbers.
2. The sweep space file and the trial runner for one stage (a trial is a run folder that starts from a given checkpoint). Tests use a tiny fake stage.
3. The Optuna driver: seeds, pruning, pause and resume, runs at once.
4. The result files and the dashboard page.
5. A first sweep of the movement stage by the operator, and the commit of its winner.

Each step is its own issue.

## Owner decisions

1. About 8 hours of GPU time per stage is accepted. Sweeps start only after one complete level-0 run passes its stages on the fixed code. Long sweeps run overnight, when the owner is not at the PC, and the operator schedules them.
2. Optuna is the library.
3. The agents set the reward-weight ranges. The ranges must keep the owner's rule: outcomes only, and no term that rewards a tactic. The worker that builds the sweep space posts the ranges on the build issue before the first sweep, so the operator can check them.
