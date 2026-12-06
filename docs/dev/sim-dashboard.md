# Training dashboard page

`mapgen sim dashboard RUN_DIR [--out FILE]` writes one HTML file from a training run folder. The default file is `RUN_DIR/dashboard.html`. The page needs no server, no script and no network. It opens as a plain file. Links to checkpoints and replays are relative to the page, so keep the page in the run folder or give `--out` a path from which the links still resolve.

## Run folder

Every part is optional, because a run is read while it is still going.

| Path | Content |
| --- | --- |
| `config.yaml` | The run configuration. The page shows it. `name` is the page title. `stage` is the stage when the metrics have none. |
| `metrics.jsonl` | One JSON object per line with a numeric `step`. `stage`, `rounds_per_minute` and `workers` are shown as the summary. Every other numeric field is drawn as a learning curve. |
| `checkpoints/` | One file or folder for each checkpoint. Each is listed with a link. |
| `exams/*.json` | One object per exam: `checkpoint`, `stage`, `summary` (text), `scores` (name to number) and `elo` (player to number). `mapgen.sim.elo` writes the file: it rates a checkpoint against the pool of frozen checkpoints and the scripted benchmark, which is fixed at 1000. |
| `replays/` | The `.mp4`, `.gif` and `.npz` files. Each is linked. A checkpoint `checkpoints/step-N.*` that has `replays/step-N.mp4` or `step-N.gif` shows a "replay video" link next to its name. |

The page is the same bytes for the same folder. All text from the folder is escaped. A malformed `metrics.jsonl` line or exam file is an error that names the file.

## Replay videos of the exam

`mapgen sim exam-replays RUN_DIR` draws each `replays/step-N.json` (the exam trajectories the trainer writes) as `replays/step-N.gif`. It shows the first four exam scenarios one after the other, top-down: the agent, its aim direction, the target, and the aim line while the agent is on the target (a hit). It uses the renderer of `mapgen sim render`. It reads only the run folder and writes only its `replays/` folder. The video is a GIF because Pillow writes the same bytes for the same trajectories; run the command again after new checkpoints, then write the page again.
