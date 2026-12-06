# The trainer

`mapgen sim train --config RUN_DIR/config.yaml` (or `trainer/run.sh RUN_DIR/config.yaml`) trains the level-0 network by behaviour cloning from the scripted level-0 controller. The scenario is a point agent that must reach a target in the plane. The network is a small Flax MLP, trained with Optax (Adam). JAX picks the device (`jax.default_backend()`).

The run folder is the folder of the config, or `--run-dir`. The trainer writes nothing outside it:

| Path | Content |
|---|---|
| `config.yaml` | The settings of the run (`trainer/config.yaml` is an example). Unknown keys are an error. |
| `checkpoints/step-N.msgpack` | Parameters, optimiser state and step. |
| `metrics.jsonl` | One line per `log_every` steps: `step` and `loss`. |
| `exams.json` | Schema `trainer_exams`. At each checkpoint: the network's final distance and reach rate on fixed targets, the same for the scripted controller, and whether the network beat its own start. |
| `replays/step-N.json` | Schema `trainer_replay`. The exam paths at that checkpoint. |

A run is a function of the seed and the step. Run the command again to resume from the last checkpoint: the result is the same as an uninterrupted run. SIGTERM stops with a checkpoint first. A different config in an existing run folder is refused.

## The level-0 training environment

`mapgen.sim.level0env` is the environment of the level-0 curriculum stage. The stage teaches movement and aim. The trainer and the exam use the same pair of functions. `reset(key, config)` starts a batch of episodes. `step(state, action)` plays one step of 0.1 game seconds. `scripted_policy(obs, key)` is the scripted level-0 controller, with the same signature as a learned policy. `rollout` plays whole episodes, and `scores` gives the mean path error and the hit rate.

An episode lasts `episode_seconds` (5 by default). It has two bots on a micro-map:

- The learner (id 0) follows a route, a seeded walk over the areas of the map. Its path error is its distance, in units, from the point where the route says it must be at that time, at `MAX_SPEED`.
- The target (id 1) walks its own seeded walk at `MAX_SPEED`. It never turns back unless it is at a dead end, and it never shoots.
- A hit is a step where the learner fires and its view is on the target. The hit rate counts only the steps after the learner's reaction time.

Both bots move and aim through `jaxmotor.motor_step`. The played rounds do not change.

`mapgen.sim.micromaps` makes the micro-maps in memory. A micro-map is a small graph of areas in the shape of a corridor, a corner or three rooms in a row. The shape, the size and the seed name the map, for example `rooms-3-5`. A hash of the name puts one map in five in the hold-out set. Training never plays a hold-out map. An exam sets `holdout: True` in the configuration.

`Level0Config` holds every value of the stage:

| Field | Default | Meaning |
|---|---|---|
| `episode_seconds`, `dt` | 5.0, 0.1 | Episode length and step, in game seconds. |
| `map_sizes`, `map_seeds` | corridor and corner 4, 8, 16; rooms 2, 3; 4 seeds | The micro-maps. |
| `knob_ranges` | reaction time 0.15 to 0.6 s; aim spread 0.5 to 4 degrees; tracking lag 0.05 to 0.3 s; decision noise 0 to 0.2 s | The ranges of the knobs, sampled per episode. |
| `reward_weights` | `path_error` 0.01, `hit` 1.0 | Reward per step: minus the weight times the path error, plus the weight for a hit. |
| `stage` | `LEVEL0_STAGE` | The feature switches: no respawns, counterattacks, objectives or teammates. |

The policy sees its own knobs in `Observation.knobs`. Decision noise holds the policy's intent back by 0 to `decision_noise` seconds, with a new draw at each step. The applied intent never goes back to an older one. The stage removes the level-0 primitives (pie corner, peek, strafe and shoot) and nav-area moves from every intent, because it does not teach them.

## The level-0 exam

`mapgen.sim.level0exam.run(policy, benchmark=..., warm_start=..., inference_p99_ms=...)` runs the exam of the level-0 stage. Any policy with the environment's signature can sit it. The exam plays the hold-out micro-maps only, with the feature switches of the stage's training configuration. It plays four skill settings. Low, mid and high set every knob to the worst end, the middle and the best end of its training range. Mixed samples the whole range for each agent. Each setting gives the hit rate and the mean path error.

The stage passes when all of these are true:

- At every setting, the policy has a higher hit rate and a lower path error than the warm-start checkpoint.
- At every setting, the policy is at least as good as the frozen scripted benchmark on both measures.
- From low to mid to high, the hit rate never falls and the path error never rises.
- `inference_p99_ms`, from `mapgen sim infer-bench` on the checkpoint, is under 2 ms.

The results are deterministic JSON (`level0_exam`, with a schema version). `write` puts them in the run folder as `level0_exam.json`. `card_lines` gives the progress card lines, for example "aim: hits 62% of moving targets at human reaction times, was 31%".
