# Benchmarking the simulator on JAX

For: developers of the simulator and the operator who runs the GPU half.

`mapgen sim bench` times the NumPy simulator and its JAX port on the same scenario. The code is `mapgen.sim.bench`, `mapgen.sim.workload` and `mapgen.sim.jaxcore`. The JAX port is a spike. The production simulator stays on NumPy until the result of the benchmark says otherwise.

## The scenario

Both backends play the same rounds on one simulator map. Attackers walk to the objective of the active stage by the quickest path and wait there. Defenders stand where they spawn. By default each side has 6 agents with rifles, and a round lasts 900 game seconds. Sight is the ray matrix of the map, with no ray refinement. Counterattacks and `bm2_respawn` are not ported, so a scenario refuses settings that turn them on. The JAX port includes movement, sight, the engagement model, captures, caches, stages and waves.

The JAX port uses 32-bit floats and its own random streams. It agrees with NumPy in distribution (objectives per round, seconds per objective), not byte for byte. The same seed gives the same bytes on the same backend and device. A round depends on the seed and its index only, not on the batch size.

## Commands

Run `mapgen sim bench MAP.simmap.json --backend numpy|jax`. The map needs a ray matrix. If it has none, pass `--bsp DIR/NAME.bsp` once. The command then computes the matrix and saves it next to the map file.

- `--rounds N` and `--batch-size B`: time N rounds (rounded up to whole batches) in batches of B.
- `--sweep-batch [SIZES]`: also time each batch size in a comma list, to find where the device stops getting faster.
- `--agents`, `--time-limit`, `--seed`: scenario settings.
- `--out FILE`: write the JSON to a file instead of stdout.

The JSON has the schema `sim_bench`. It holds `backend`, `device`, `threads`, `versions`, `batch_size`, `rounds`, `seconds`, `rounds_per_minute`, a `summary` to compare the backends, and `sweep` with one entry per batch size. The timings change from run to run. For JAX, the compile of each batch size happens before the timed batches.

## JAX on a GPU

The lock file holds the CPU wheel of JAX. On a machine with an NVIDIA GPU, install the CUDA wheel in a separate environment with `uv pip install "jax[cuda12]"`. Then run the same command. The `device` field of the report shows the GPU.
