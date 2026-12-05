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
