# Run the trainer unattended

For: the operator.

Start a training run with `trainer/run.sh RUN_DIR/config.yaml`. The script restarts the trainer after a crash. The trainer then continues from its last checkpoint.

## What the exit code of the trainer means

| Exit code | Meaning | What `run.sh` does |
| --- | --- | --- |
| 0 | The run finished, or it stopped on request. | Exits 0. |
| 2 | The config or an input is wrong. Running again fails the same way. | Exits 2. No restart. |
| 126, 127 | The command cannot run. Running again fails the same way. | Exits with that code. No restart. |
| 130, 143 | A signal (SIGINT, SIGTERM) stopped the trainer. | Treats it as a deliberate stop. Exits 0. No restart. |
| Any other | A crash, for example a GPU out-of-memory. | Restarts, unless a limit is reached. |

To stop a run, send SIGTERM to `run.sh`. It passes the signal to the trainer, and the trainer stops with a checkpoint. If the trainer then exits with a failure code, the script exits with that code. No new trainer starts after the signal, also not during the wait before a restart.

## Limits

When a limit is reached, the script prints a message and exits with the exit code of the trainer. Fix the cause, then run the script again to continue.

| Variable | Default | Meaning |
| --- | --- | --- |
| `MAPGEN_RESTART_LIMIT` | 3 | Most restarts inside the window. |
| `MAPGEN_RESTART_WINDOW` | 3600 | The window, in seconds. |
| `MAPGEN_RESTART_TOTAL` | 5 | Most restarts in one run of the script. It catches a crash that comes back more than a window after each restart. |
| `MAPGEN_RESTART_DELAY` | 10 | Seconds to wait before a restart. |

Each value must be a whole number. If one is not, the script prints an error and exits 2.
