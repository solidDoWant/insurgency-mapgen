# insurgency-mapgen for the owner

For: the owner. You know Insurgency, the cluster and the design doc.

The first result you can use is a report for each of the 13 official checkpoint maps. Each report shows plan views (top-down pictures of the map) and the metrics of the map. It also shows where the map falls in the range of the 13 maps for each metric.

## Make the reports

Run these commands from the repository. Use the same `--out` folder for all of them.

1. `mapgen analyze all <map>` for each map. It writes the metrics.
2. `mapgen corpus metrics`. It writes the range of each metric over the 13 maps.
3. `mapgen report <map>` for each map. It writes `build/report/<map>/report.html`.
4. `mapgen index`. It writes `build/report/index.html`.

Open `index.html` in a browser. It lists the 13 maps side by side and links to each report. Each report is one file with its pictures inside. You can copy it anywhere.

The reports do not yet cover everything. This page will also tell you:

- what each layer of a plan view shows: nav areas, objectives, spawn zones, routes, chokepoints, long sightlines and bot-log points;
- what each metric means for play, for example how long the attackers walk to an objective, or how exposed an approach is to the defenders.

The progress of the work is on the `pm: project status log` issue on GitHub. The checklist that decides when the first phase is done is [`docs/acceptance/phase-1.md`](../acceptance/phase-1.md).
