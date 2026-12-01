# The map spec and its linter

For: developers who write or read map specs. You know YAML and the design in `docs/design/phase-2.md`.

A map spec is a YAML file that describes a checkpoint map. The design document `docs/design/phase-2.md` defines the format, with its review decisions at the end. `specs/examples/first.yaml` is a full example.

## Lint a spec

```
mapgen spec lint <spec.yaml>
```

The command prints a JSON document on stdout with `schema_version`, `finding_count` and `findings`. A finding has a `code`, the spec `ids` it involves, and a `message`. The command also prints one text line for each finding on stderr, drawn from that document. It exits 1 when there is a finding. The findings are sorted, so the same spec always gives the same bytes.

The code is in `src/mapgen/spec/`. `model.py` reads the spec with ruamel.yaml in safe mode, so a duplicate key is an error. Then pydantic checks the types and rejects unknown keys. `lint.py` checks the rules that need more than one element.

## Geometry rules

An area is an inner box. Walls, floors and ceilings are 16-unit slabs outside it. Two areas share a wall when their inner boxes are exactly 16 apart on x or y and overlap on the other two axes. The shared section is the part of the wall that both areas touch. An opening's `offset` starts at the west or south end of the shared section. The bottom of an opening is at the higher of the two floors.

An opening between two floor heights must have a ramp. Without a ramp, reachability does not use the opening. Windows never count for reachability.

Spawn points sit on a 48-unit grid. The grid starts 24 units in from the zone's `min` and fills x first, then y. A cell counts when the player hull (32 by 32 by 72, 1 unit above the floor) stays 8 units from the area's walls, its ceiling and all cover.

## Finding codes

| Group | Codes |
| --- | --- |
| Reader | `bad-yaml`, `unknown-key`, `bad-id`, `duplicate-id`, `missing-value`, `bad-value` |
| Structure | `off-grid`, `bad-size`, `unknown-reference`, `overlapping-areas`, `areas-too-close`, `sky-too-low`, `opening-not-on-shared-wall`, `opening-outside-shared-section`, `opening-too-tall`, `openings-overlap`, `window-without-sill`, `opening-needs-ramp`, `ramp-without-height-change`, `ramp-too-steep`, `ramp-too-long`, `cover-outside-area`, `cover-overlaps-cover`, `cover-blocks-path`, `bad-target-range` |
| Player fit | `room-too-low`, `door-too-small`, `window-too-small` |
| Objectives | `too-few-stages`, `missing-objective`, `missing-spawn`, `capture-zone-too-small`, `objective-outside-area`, `spawn-zone-outside-area` |
| Reachability | `unreachable-objective` |
| Spawns | `too-few-spawn-points`, `spawn-zone-too-small` |

`cover-blocks-path` means that a cover box overlaps a ramp or the 64-unit approach on either side of an opening.

## Build a spec

```
mapgen build <spec.yaml> --out DIR
```

The command runs the linter first. It stops with exit status 1 when there is any finding. Otherwise it writes two files into `DIR`:

- `mg_<name>_coop.vmf`: the geometry. The same spec gives the same bytes.
- `mg_<name>_coop.ids.json`: the spec-ID map. It lists the spec ID of each VMF solid, and the bounding box of each spec element.

Every brush is in the VMF visgroup that has the spec ID of the element that made it. Walls cut by an opening, above and below the gap, belong to the opening. A wall that two areas share is written once, under the area whose ID sorts first. The hull around the map belongs to the ID `map`. The code is in `src/mapgen/build/`: `layout.py` makes the pieces and `vmf.py` writes them with srctools. srctools does not write visgroups on world brushes, so `vmf.py` adds those lines to its output.
