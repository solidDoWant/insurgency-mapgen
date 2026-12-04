# insurgency-mapgen for the owner

For: the owner. You know Insurgency, the cluster and the design doc.

The first result you can use is a report for each of the 13 official checkpoint maps. Each report shows plan views (top-down pictures of the map) and the metrics of the map. It also shows where the map falls in the range of the 13 maps for each metric.

## Make the reports

To make everything with one command, run `mapgen corpus run`. It uses 2 worker processes, so it is gentle on a shared machine (set `--jobs N` to change this), takes about 10 minutes with 2 jobs and writes to `build/corpus-run/`. Open `build/corpus-run/report/index.html`. It also prints the time spent in each analyzer.

The commands keep each analyzer result in a cache folder (`~/.cache/mapgen`, or the folder in `MAPGEN_CACHE_DIR`). A second run on the same files and the same code reads the results from the cache and takes seconds. A change to a game file, to the analyzer code or to the schema version makes the analyzer run again. Add `--no-cache` (or set `MAPGEN_NO_CACHE=1`) to read nothing from the cache and write nothing to it. You can delete the folder at any time.

The simulator keeps its compiled programs in a second cache folder (`~/.cache/mapgen/jax`). The first run on a map compiles the simulator, which takes several seconds. Later runs of the same code load the compiled programs from the folder. Set `MAPGEN_JAX_CACHE` to use another folder. If that variable is not set, the simulator uses the folder in JAX's own variable `JAX_COMPILATION_CACHE_DIR`, then `jax` in the analyzer cache folder. A change to the simulator code gives new programs, so the cache never plays an old program. You can delete the folder at any time.

To make one map at a time, run these commands from the repository. Use the same `--out` folder for all of them.

1. `mapgen analyze all <map>` for each map. It writes the metrics.
2. `mapgen corpus metrics`. It writes the range of each metric over the 13 maps.
3. `mapgen report <map>` for each map. It writes `build/report/<map>/report.html`.
4. `mapgen index`. It writes `build/report/index.html`.

Open `index.html` in a browser. It lists the 13 maps side by side and links to each report. Each report is one file with its pictures inside. You can copy it anywhere.

The reports do not yet cover everything. This page will also tell you:

- what each layer of a plan view shows: nav areas, objectives, spawn zones, routes, chokepoints, long sightlines and bot-log points;
- what each metric means for play, for example how long the attackers walk to an objective, or how exposed an approach is to the defenders.

The progress of the work is on the `pm: project status log` issue on GitHub. The checklist that decides when the first phase is done is [`docs/acceptance/phase-1.md`](../acceptance/phase-1.md).
