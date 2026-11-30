# The map spec and its linter

For: developers who write or read map specs. You know YAML and the design in `docs/design/phase-2.md`.

A map spec is a YAML file that describes a checkpoint map. The design document `docs/design/phase-2.md` defines the format. `specs/examples/first.yaml` is a full example.

## Lint a spec

```
mapgen spec lint <spec.yaml>
```

The command prints one line for each finding on stderr and exits 1 when there is any. A finding has a code, the spec IDs it involves, and a message. Findings are sorted, so the same spec always gives the same output.

The code is in `src/mapgen/spec/`. `model.py` reads parsed YAML into frozen dataclasses. It never raises on a bad spec. It records findings and drops the elements it cannot read. `lint.py` checks the rest.

## Finding codes

| Group | Codes |
| --- | --- |
| Reader | `bad-yaml`, `not-a-mapping`, `not-a-list`, `unknown-key`, `bad-id`, `duplicate-id`, `bad-version`, `bad-kind`, `bad-size`, `missing-value`, `off-grid` |
| Structure | `unknown-reference`, `overlapping-areas`, `opening-not-on-shared-wall`, `opening-too-wide`, `opening-too-tall`, `cover-outside-area`, `ramp-without-height-change`, `ramp-too-steep` |
| Player fit | `room-too-low`, `door-too-small`, `window-too-small` |
| Objectives | `too-few-stages`, `missing-objective`, `missing-spawn`, `capture-zone-too-small`, `objective-outside-area`, `spawn-zone-outside-area` |
| Reachability | `unreachable-objective` |
| Spawns | `too-few-spawn-points`, `spawn-zone-too-small` |

Two areas touch when their inner boxes share a face. The shared wall is that face. An opening's offset is measured from the west end of a wall that faces east or west, and from the south end of a wall that faces north or south. Windows do not count as a way through for reachability.

The linter does not check the gap between cover boxes yet.
