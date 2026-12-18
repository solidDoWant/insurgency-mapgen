"""Writes docs/dev/metrics.md from the analyzer registry.

Run as `python -m mapgen.analyze.reference <path>`; scripts/docs/generate-reference.sh
does, and `make docs-check` fails when the committed page differs.
"""

import sys
from pathlib import Path

from mapgen.analyze import INPUT_FILES, Registry, approaches, climbs, registered
from mapgen.analyze import exposure as exposure_analyzer
from mapgen.analyze import objective_profile as profile
from mapgen.analyze.output import FLOAT_PLACES
from mapgen.model import exposure, navgraph, objectives, regions, sightlines, spawnsafety

_HEADER = """\
# Metric definitions

For: people who change the analyzers or read their JSON. You know Python and this repository.

This page is made from the code by `scripts/docs/generate-reference.sh`. Do not edit it by hand.

## The JSON document

Each analyzer reads one map from the corpus and writes one JSON file, `<out>/<map>/<analyzer>.json`. Run it with `mapgen analyze <analyzer> <map> [--out DIR]`, or run every analyzer with `mapgen analyze all <map>`. The default for `--out` is `build/analyze`.

An analyzer can use the results of other analyzers for the same map. The table below lists them as `<analyzer>` output. The framework runs each used analyzer first and writes its JSON to the output directory. It never reads JSON that is already there, so a result does not depend on what an earlier run left behind.

`--nav PATH` gives every analyzer that reads the nav the file `PATH` instead of `<corpus>/<map>/<map>.nav`. This also applies to the analyzers that it uses. Analyzers that do not read the nav do not change. Use a different `--out` for a replacement nav, because the output for the corpus nav is replaced otherwise.

The document has these keys, and no others:

| Key | Value |
| --- | --- |
| `schema` | `name`: the analyzer name. `version`: an integer. The version goes up when the results change form or meaning. |
| `map` | The corpus map name, for example `ministry_coop`. |
| `inputs` | What the analyzer read. First the files: `file` (the path in the corpus, or only the file name of a `--nav` replacement) and `sha256`. The sight analyzers (those that build the collision mesh) also list the physics model (`models/.../*.phy`) of each solid static prop this way, or `{"models": "none"}` when the corpus has no `models/` directory. Then the used analyzers, by name: `analyzer`, `version` (its schema version) and `sha256` (of its JSON file). |
| `results` | The analyzer's results. |

All coordinates are in Hammer units, in the world frame of the map's BSP.

The same inputs always give the same bytes. The keys are sorted, floats have at most {places} decimal places, lists have a fixed order, and there are no times or full paths.

## Corpus ranges

`mapgen corpus metrics [--analyzed DIR] [--out FILE]` reads the documents that `mapgen analyze all` wrote for every corpus map (default `build/analyze`) and writes `build/corpus/metrics.json` (schema `corpus-metrics`, version 1). Metrics are found in the documents, so a new analyzer appears without a change. Every number under `results` is one metric, named `<analyzer>.<path>`. Numbers in the objects of a `stages` list (each with a `stage` key) are per-stage metrics: they have scope `stage` and pool over all stages of all maps. Other lists are skipped.

Each metric has `count`, `min`, `q1`, `median`, `q3`, `max`, `min_at` and `max_at` (the map, and the stage for stage scope), and the sorted `values`. A map's percentile for a metric is the share of corpus values below it plus half the share equal to it (0 to 100); `mapgen.analyze.ranges.map_percentiles` gives it for one map.

## Analyzers

| Analyzer | Version | Reads | What it gives |
| --- | --- | --- | --- |
"""  # noqa: E501 (Markdown paragraphs are one line each)


def _travel_section() -> str:
    rows = [
        ("Sprint speed", f"{navgraph.SPRINT_SPEED:g} units/s", "Default speed in every area."),
        ("Walk speed", f"{navgraph.WALK_SPEED:g} units/s", "Areas with the walk or precise attribute."),
        ("Crouch speed", f"{navgraph.CROUCH_SPEED:g} units/s", "Areas with the crouch attribute."),
        ("Stairs factor", f"{navgraph.STAIRS_FACTOR:g}", "Multiplies the speed in areas with the stairs attribute."),
        ("Ladder speed", f"{navgraph.LADDER_SPEED:g} units/s", "Along the ladder."),
        (
            "Jump penalty",
            f"{navgraph.JUMP_PENALTY:g} s",
            "Added to an edge into a jump area, or into any area that is more than "
            f"{navgraph.STEP_HEIGHT:g} units higher (unless it has no-jump).",
        ),
        (
            "Jump height",
            f"{navgraph.JUMP_HEIGHT:g} units",
            "An edge that rises more than this is removed, so a high drop exists downward only.",
        ),
        (
            "Fall time",
            f"sqrt(2h / {navgraph.GRAVITY:g}) s",
            "Added to an edge that drops h units, more than the step height.",
        ),
    ]
    lines = [
        "\n## Nav graph travel costs\n\n",
        "The nav graph (`mapgen.model.navgraph`) has one node per nav area and one directed edge per connection, "
        "and two per ladder and top area. Each edge has `distance` (Hammer units, from the centre of one area "
        "through the middle of the shared edge to the centre of the next), `time` (seconds) and `kind` "
        "(`walk`, `jump`, `drop` or `ladder`). The time for each half of the edge uses the speed of the area "
        "that half lies in. These are estimates from Insurgency's movement values; they get checked against "
        "bot round timings.\n\n",
        "| Factor | Value | Used for |\n| --- | --- | --- |\n",
    ]
    lines += [f"| {name} | {value} | {use} |\n" for name, value, use in rows]
    return "".join(lines)


def _objectives_section() -> str:
    return (
        "\n## Objective graph\n\n"
        "The `objectives` analyzer (`mapgen.model.objectives`) lists the checkpoint stages in the order of the map "
        "script. Stage n has the n-th `controlpoint` of the script and the spawn zone name that `spawnzones` gives "
        "for n. Names match without regard to letter case.\n\n"
        "A spawn zone name refers to every `ins_spawnzone` with that name. The attacker zone is the union of the "
        "entities on the attacking team. The defender zone is the union of the others. Team 2 is Security and "
        "team 3 is Insurgents.\n\n"
        "The objective is a cache when an `obj_weapon_cache` names the control point. Its position comes from the "
        "cache, and `source` tells if the BSP or the map script placed it. Otherwise the objective is a capture "
        "zone. Its position is the control point, and its footprint is the bounds of the capture zone.\n\n"
        "A zone covers a nav area when the centre of the area, lifted "
        f"{objectives.BODY_HEIGHT:g} units, is inside the brushes of the zone. "
        "If no centre is inside, the areas whose outline overlaps the brushes at that height count instead. "
        "A spawn point or a cache is on the "
        f"area below it, at most {objectives.VERTICAL_TOLERANCE:g} units above or below the surface of the area. "
        "A cache is a solid prop, so the nav mesh has a hole below it. If no area is below a cache, the nearest "
        f"area at most {objectives.CACHE_REACH:g} units away from the cache is used.\n\n"
        "If a part of a stage does not resolve to nav areas, the stage lists the problem in `problems`. "
        "Control points, capture zones, caches, spawn zones and block zones that no stage uses are in `unused`.\n"
    )


def _profile_section() -> str:
    box = 2 * profile.CACHE_HALF_EXTENT
    return (
        "\n## Objective profile\n\n"
        "The `objective-profile` analyzer gives each stage of the `objectives` results these numbers. "
        "A stage whose objective did not resolve has only its `problems`.\n\n"
        "- **Footprint.** `area` is the horizontal area (x size times y size, in square units) of `mins` and "
        "`maxs`. For a capture zone these are the bounds of the zone brushes. A cache is a prop whose size is in "
        "a model file the corpus does not hold, so its bounds are a box of "
        f"{box:g} units on each side around the cache origin.\n"
        "- **Entrances.** The number of distinct directed nav connections from an area outside the region into an "
        "area inside it. For a capture zone the region is its nav areas. For a cache the region is the room around "
        f"it: every nav area within {profile.CACHE_ROOM_RADIUS:g} units of walking distance (the graph `distance`) "
        "from the areas the cache is on. `null` when the region has no nav area.\n"
        "- **Defender view.** The defender side is every nav area the defenders' spawn zone reaches in no more "
        "travel time than the attackers' spawn zone does. For each one, a sight line from "
        f"{spawnsafety.EYE_HEIGHT:g} units above the area centre to any sight target must cross no collision "
        "geometry (`mapgen.geometry.collision`). The sight targets are the objective point and the centres of the "
        f"objective's own nav areas, {profile.AREA_TARGET_HEIGHT:g} units above each (the {profile.MAX_AREA_TARGETS} "
        "nearest to the objective point, lower id first on a tie). The objective point is the control point for a "
        f"capture zone, and {profile.CACHE_TARGET_HEIGHT:g} units above the origin for a cache. The own-area targets "
        "keep the count right when the control point sits inside a solid prop. `nearest` and `farthest` use the "
        "shortest sight line of each seeing area. `positions` is the size of the "
        "defender side, `seeing` the number of those areas with a sight line, `areas` their ids, and `nearest` and "
        "`farthest` the shortest and longest sight line length. Displacements (terrain) and solid static props "
        "block these sight lines.\n\n"
        "The box size, the room radius and the eye and target heights are estimates, not game values.\n"
    )


def _approaches_section() -> str:
    return (
        "\n## Approaches and chokepoints\n\n"
        "The `approaches` analyzer first merges nav areas into regions (`mapgen.model.regions`). Two areas merge "
        "when they connect both ways and their shared border is wider than "
        f"{regions.MERGE_WIDTH:g} units. Open ground becomes one region. Doors, alleys and gaps stay as borders "
        "between regions. A region has the id of its smallest nav area.\n\n"
        "Stage 0 starts at the attacker spawn zone. Stage n starts at the objective of stage n-1 and at the "
        "attacker spawn zone of stage n. The goal is the objective of the stage.\n\n"
        "An approach is a path of regions from a start region to a goal region. A set of approaches is distinct "
        "when its paths share no region between their ends. `approach_count` is the largest such set (the most "
        "vertex-disjoint paths, found with a maximum flow). It also equals the fewest regions whose removal cuts "
        "the start from the goal. `approaches` lists one such set, each with its `regions`, `polyline` (region "
        "positions) and `length`.\n\n"
        "A chokepoint is a region or a connection between two regions that lies on at least "
        f"{approaches.CHOKE_SHARE:.0%} of the shortest walks from the start to the goal (by walking distance, "
        "ties kept). `share` is that fraction. `cut` is true when removing it leaves no path at all. Start and "
        "goal regions are not listed. The list is ordered by `share` (highest first), then by walking distance "
        "to the goal (nearest first), then by region ids. Both thresholds are in the JSON as `merge_width` and "
        "`choke_share`.\n"
    )


def _sightlines_section() -> str:
    return (
        "\n## Sightlines\n\n"
        "The `sightlines` analyzer puts one standing eye position (64 units above the nav surface) at the centre "
        f"of every nav area, and one per {sightlines.GRID_SPACING:g}-unit cell in areas wider or deeper than that "
        f"(`grid_spacing`). It casts rays between pairs of positions up to {sightlines.MAX_RANGE:g} units apart "
        "(`max_range`), once per pair. When a map has more pairs than the budget "
        f"({sightlines.MAX_SHORT_PAIRS:,} short and {sightlines.MAX_LONG_PAIRS:,} long pairs), it casts a random "
        "subset chosen with `seed`, and each cast pair counts for the pairs it stands for. The same seed and "
        "density give the same bytes.\n\n"
        "A position whose eye is inside solid geometry is skipped and counted; the output holds the count and its "
        "share (`samples.skipped_share`). Positions are never moved.\n\n"
        f"A long open lane is a visible pair at least {sightlines.LONG_LANE_LENGTH:g} units apart "
        "(`long_lane_length`) whose line, seen from above, crosses an `approaches` polyline. The value is a first "
        "setting from the corpus: the 90th percentile of visible lengths is about 2500 on `ministry_coop` and about "
        "3650 on `sinjar_coop`, which `max_range` caps. These figures came before displacements entered the "
        "collision mesh, so the owner reviews the value again. The output lists the 200 longest lanes and "
        "the total count.\n\n"
        "The sight metrics use world brushes, terrain (displacements) and solid static props. A static prop "
        "counts as the convex pieces of its physics model (the `.phy` file next to its `.mdl`), placed and turned "
        "like the prop. A prop whose model has no `.phy` file does not collide in the game, so rays pass through "
        "it. The physics model is a little larger than the visible model (about a quarter unit on each side), and "
        "some props, for example palm trees, collide only at the trunk. So sight past their leaves stays open.\n"
    )


def _exposure_section() -> str:
    return (
        "\n## Exposure and cover\n\n"
        "The `exposure` analyzer walks each `approaches` polyline in steps of "
        f"{exposure.STEP:g} units and checks each step against the defender positions of its stage.\n\n"
        "**Defender positions** are standing eye positions "
        f"({spawnsafety.EYE_HEIGHT:g} units above the area centre). They sit over every nav area within "
        f"{exposure_analyzer.DEFENDER_RADIUS:g} units of walking distance from the objective, and over every area on "
        "the defender spawn's route (the `routes` output) within "
        f"{exposure_analyzer.ROUTE_REACH:g} units of walking distance from the objective. At most "
        f"{exposure_analyzer.MAX_DEFENDERS} are kept, spread evenly over the area ids.\n\n"
        "**Exposed.** A step is exposed when a standing eye at the step is seen by at least one defender position. "
        "`exposed_share` is the exposed steps divided by all steps.\n\n"
        "**Cover.** For each step the analyzer tests the step and "
        f"{exposure.RING_DIRECTIONS} directions at {', '.join(f'{r:g}' for r in exposure.COVER_RADII)} units "
        f"(so within {exposure.COVER_DISTANCE:g} units). A spot counts when the walk from the step to it, "
        f"{exposure.KNEE_HEIGHT:g} units above the floor, is clear and its eye is not in solid geometry. A spot is "
        "full cover when a standing eye there is hidden from every defender position. It is crouch cover when a "
        f"standing eye is seen but a crouching eye ({exposure.CROUCH_EYE_HEIGHT:g} units) is hidden from all of "
        "them. A step has full cover if any spot gives it, otherwise crouch cover if any spot gives it. "
        "`covered_share` is the steps with either, divided by all steps.\n\n"
        "Cover is geometry in the collision mesh (`mapgen.geometry.collision`). It stops sight and bullets alike. "
        "Doors, breakable objects and glass are not in it. There is no material penetration model. Displacements "
        "are in it. Solid static props are in it as their physics models (see Sightlines). Spots take the "
        "height of the step, so cover on a slope is "
        "approximate.\n"
    )


def _climbs_section() -> str:
    return (
        "\n## Ladders and surfaces outside the nav\n\n"
        "The `doors` analyzer lists every `func_ladder` and `func_simpleladder` brush with its top, bottom and "
        "length. It also lists each brush with ladder contents in the world and in the solid brush entities, "
        f"with the class `{climbs.BRUSH_LADDER_CLASS}`. Such a brush has the next free id after the entity "
        "indices. If a ladder brush overlaps a ladder entity, the analyzer lists only the entity. "
        f"A ladder is joined by the nav when a nav ladder has its top or bottom within "
        f"{climbs.LADDER_MARGIN:g} "
        "units of the brush.\n\n"
        "It also lists flat, upward-facing tops in the collision mesh (brushes, and static props that have a "
        "physics model) that the nav does not cover. A top is listed when all of these are true:\n\n"
        f"- It is {climbs.MIN_HEIGHT:g} to {climbs.MAX_JUMP_HEIGHT:g} units above a nav area whose box is within "
        f"{climbs.ADJACENT_MARGIN:g} units of it in x and y. {climbs.MAX_JUMP_HEIGHT:g} is the highest ledge a jump "
        "clears (`docs/design/game-mechanics.md`). A nav area's height is the mean of its corners. The lowest "
        "such rise is reported, with that area's id.\n"
        f"- It is at least {climbs.HULL_WIDTH:g} by {climbs.HULL_WIDTH:g} units: both sides of its box are "
        f"{climbs.HULL_WIDTH:g} or more, and its area is at least {climbs.HULL_WIDTH**2:g}.\n"
        f"- The player hull height is free above it: {climbs.HULL_HEIGHT:g} units, the Source SDK standing hull. "
        f"Rays go straight up from the centre and from four points inset {climbs.HULL_WIDTH / 2:g} units from the "
        "box corners.\n"
        f"- No nav area covers its centre within {climbs.STEP_HEIGHT:g} units (a step) in height.\n\n"
        "Player clip brushes are not in the collision mesh, so a top that the game blocks with clip can be listed.\n"
    )


def render(registry: Registry) -> str:
    """The metrics page for every analyzer in registry."""
    lines = [_HEADER.replace("{places}", str(FLOAT_PLACES))]
    for analyzer in registry:
        reads = ", ".join(
            [f"`{INPUT_FILES[kind]('<map>')}`" for kind in analyzer.inputs]
            + [f"`{used}` output" for used in analyzer.uses]
        )
        lines.append(f"| `{analyzer.name}` | {analyzer.version} | {reads} | {analyzer.description} |\n")
    return (
        "".join(lines)
        + _travel_section()
        + _objectives_section()
        + _profile_section()
        + _approaches_section()
        + _sightlines_section()
        + _exposure_section()
        + _climbs_section()
    )


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: python -m mapgen.analyze.reference <path>", file=sys.stderr)
        return 2
    Path(argv[0]).write_text(render(registered()), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
