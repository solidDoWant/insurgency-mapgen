# insurgency-mapgen for the operator

For: the operator. You know the cluster, the container images and the game setup.

The agents work in a Coder VM. They have no cluster access and no game. You do the work that needs the cluster, the game or the Steam account.

## Requests from the agents

An agent asks you for work with a GitHub issue that has the labels `needs-human` and `area:ops`. The issue says exactly what to run and what to give back. Examples:

- Compile a fixture VMF with the `compile` image, and add the BSP to `tests/fixtures/`.
- Compile the three compile-fault VMFs (`tests/fixtures/src/compile_clean.vmf`, `compile_leak.vmf` and `compile_fail.vmf`), and add their compile logs to `tests/fixtures/compile_faults/`. Never guess these logs. The request issue lists the commands and the expected result of each compile.
- Generate a nav mesh on the dedicated server, and add the NAV file to `tests/fixtures/`.
- Run bot rounds on the dedicated server, and attach the server logs.
- Take screenshots or run timedemos with the game client.
- Add a map to the corpus, or rebuild the corpus after a game update.

When you finish, comment on the issue with the result and close it.

Files from the game never go into the repository. This includes BSPs, NAV files, map scripts, materials and models. Only maps that this project wrote go into `tests/fixtures/`.

## The build service

The chart in `deploy/chart` deploys it. See [the chart page](build-service-chart.md).

To add a weapon or to change the theater of the simulator, see [the item tables page](items.md).

To run the engine check with a theater that you installed on the server, see [the engine check theater page](engine-check-theater.md). That page also tells you how to add measurements to the check.

The workers also ingest human traces from a bucket. See [the trace ingest page](trace-ingest.md).

Before a full calibration run, run the smoke test. See [the calibration smoke test page](calibration-smoke.md).

To run the trainer without watching it, see [the unattended trainer page](trainer-restarts.md).

To train level 1 and check its GPU memory, see [the level-1 training page](level1-training.md).

## The corpus

The corpus is the 13 official checkpoint maps. It is in `/workspace/corpus` on the persistent disk of the VM. The agents can only read it. Set `MAPGEN_CORPUS` to use another directory.

The simulator files of the corpus maps go in `/workspace/sim-cache`, outside the repository. Set `MAPGEN_SIM_CACHE` to use another directory.
### Region files for a GPU host without the game

The trainer plays regions of the stock maps. A host with no game files can play them from derived files. On the VM, write these files with this command:

```
mapgen sim export-regions --out /workspace/sim-regions
```

The mesh can also hold the material of each surface. The bullet penetration rule uses it. A brush face or a displacement has the game's default material, and a static prop has the material of its model. For this, add `--game-dir` with the game install, which is the folder that holds `insurgency/`. The corpus has no surface property files, so without `--game-dir` every surface is "unknown". A folder from an older version of the mesh file is refused, so write it again.

The command exports several maps at the same time, one process for each map. `--jobs N` sets how many. By default the count is the physical cores the container allows, with 6.5 GiB of free memory for each process (the biggest stock map peaked at 6.7 GB). On a GPU, the processes share at most 6 GiB of its memory, 2 GiB each, so a 4090 runs 3. A host with a 28 GB memory cap runs 3 processes, on a GPU or not: the free memory (about 26 GiB, less what the main process already holds) holds 3 processes of 6.5 GiB and not 4. If a map fails, the error names it, and the maps that finished still log their times. The files are the same for any `--jobs`. The command prints the seconds of each part of each map (read, check, write, hull links) to the error output. The command reads the corpus (`--corpus` names another one) and writes the simulator map files and the collision mesh of each stock map. The mesh holds the static props and, with a mark, the player clip brushes. Players stand on player clip, but sight goes through it. It also marks the displacements (the terrain surfaces). The simulator uses that mark to find where a player fits. The simulator refuses a folder from before that mark, so write the folder again. The command also writes `<map>.simhull.json`, the nav links that a player cannot pass. If that file is missing, the trainer builds it again, which takes a few minutes for each map. On a CPU, it builds several maps at the same time, one process for each physical core. On a GPU, it builds them one after the other in one process. It warns once for each map whose file is missing or stale. On a host with no GPU, the build on the CPU takes more than 7 minutes for one map. Add `--no-hull-links` to skip it: the command then writes no `.simhull.json` file, and the first training run on the GPU builds the files and keeps them in the folder. A stale file is one from an older version of the hull rule. If you made the folder with an older version, write it again. It writes no BSP, NAV, model or other game file. The command also checks that the mesh holds the floor under the nav areas of each map. If the check fails, the command writes all files, prints the reasons and exits with status 1. Do not train on that folder. Report the reasons on an issue. The checks and their limits are in [the developer docs](../dev/sim-trainer.md#region-export-check). Copy the whole folder to the GPU host. In the `config.yaml` of the training run, set `region_files` to the path of the folder on that host, and do not set `corpus`.

For each map the command also writes `<map>.simmap.simsrc.json`: hashes of the BSP, of the nav and of the code that builds a map. A training run, `mapgen sim play`, `mapgen sim bench` and `mapgen sim map3d` refuse a folder that other code wrote, or that has no such file. The error names the command that writes it again. For a look at an old folder, `sim play`, `sim bench` and `sim map3d` take `--allow-stale-export`. Training has no such option.

The same code gives slightly different files on two kinds of processor. On `embassy_coop`, built on an Intel and on an AMD server, all links and their times were the same. 16 of 1,079,383 mesh points were in another order, the corners of 2 areas differed by 0.00002 units, and 4 of 8.8 million sight pairs differed. So compare two exports byte for byte only if the same kind of processor built both. `built_on` in `<map>.simcheck.json` names it.

Do not commit or publish this folder. Its files come from game content.

To export a map that is not in the corpus (for example a community map), give the path of its BSP with `--map`:

```
mapgen sim export-regions --out /workspace/sim-regions --map /workspace/ops-logs/cs_assault/cs_assault.bsp
```

Put the map's NAV file (`cs_assault.nav`) and its map script (`cs_assault.txt`) in the same folder as the BSP. The files stay in that folder. The command copies none of them. The map's name is the BSP file name without `.bsp`, and the output files take that name. The models of the static props come from the `models/` folder of the corpus (`--corpus` names another corpus). Repeat `--map` to export more maps. With `--map` and without `--maps`, the command exports only the maps that you give with `--map`. A map name that you give two times stops the command before it writes a file. The export check and its exit status are the same as for a stock map.

The simulator keeps its compiled programs in `~/.cache/mapgen/jax`. Set `MAPGEN_JAX_CACHE` to use another directory. When you time the simulator, run it once before the timed run, or report the first run's compile time apart.

Each map has a directory with its BSP, its NAV file (when the game ships one), its map script and its overview. The `models/` directory holds the model of each static prop in the maps, and its physics model (`.phy`) when the game has one. The analyzers use the physics models to find the props that block sight. `MANIFEST.json` lists every file with its size and its SHA-256 digest, and the game build the files came from. contact_coop and verticality_coop ship no NAV file of their own. The game loads the NAV file of the base map (`contact.nav`, `verticality.nav`). The corpus holds that file under the coop name, and the `navs` object in the manifest says so.

To make sure that the corpus matches its manifest, run this command in the dev shell of the repository:

```
uv run mapgen corpus verify /workspace/corpus
```

The command lists each file that is missing or that has a different size or digest, and exits with status 1. Run it after you copy or change the corpus.

### Rebuild the corpus after a game update

`mapgen corpus import` builds the corpus from an Insurgency install. The install is the directory that holds `insurgency/`. The command needs these files in `insurgency/`:

- `steam.inf`, for the game build (`PatchVersion`).
- `insurgency_misc_dir.vpk`, for the map scripts and the overviews.
- `maps/`, for the BSP and NAV files.
- The models of the static props in the maps. The command finds each model as a loose file under `models/`, or in one of the `*_dir.vpk` files.

A checkpoint map is a map whose map script has a `checkpoint` block and whose BSP is in `maps/`. The command expects to find the 13 maps. It prints the maps that it imported.

Write the corpus to a new directory, then replace the old corpus with it. The command does not write into a git repository, because files from the game must not go into git.

```
uv run mapgen corpus import /path/to/insurgency-install /tmp/corpus-new
uv run mapgen corpus verify /tmp/corpus-new
```

Two imports of the same install write identical files, byte for byte. If a checkpoint map has no NAV file and no base-map NAV file, the command stops with an error and writes nothing. The command also stops and writes nothing if the install does not have the model of a static prop, or if a map names a model outside `models/`.

## Images

The `compile`, `client` and `builder` images are in `images/`. CI builds them and pushes them only to the private Harbor project `insurgency-mapgen`. Their READMEs are [`images/compile/README.md`](../../images/compile/README.md), [`images/client/README.md`](../../images/client/README.md) and [`images/builder/README.md`](../../images/builder/README.md). The `builder` tag follows the commit (`sha-` and 12 hex digits); the other two use `IMAGE_REVISION`.
