"""The defender spawn-stay measure, on telemetry and zones built in code."""

import json
from pathlib import Path

from mapgen.build import spawn_stay
from mapgen.build.telemetry import Sample
from mapgen.cli import main
from mapgen.model.bsp_entities import CheckpointEntity
from mapgen.model.mapscript import MapScript

BOX = ((0.0, 0.0, 0.0), (100.0, 100.0, 100.0))
INSIDE = (50.0, 50.0, 50.0)
OUTSIDE = (50.0, 100.5, 50.0)


def sample(uid: int, t: float, at: tuple[float, float, float], team: int = 3) -> Sample:
    return Sample(uid=uid, team=team, x=at[0], y=at[1], z=at[2], t=t)


def test_the_count_inside_the_zone_is_read_at_30_and_at_60_seconds() -> None:
    samples = [sample(1, 30.0, INSIDE), sample(2, 30.0, INSIDE), sample(3, 29.0, INSIDE)]
    samples += [sample(1, 60.0, INSIDE), sample(2, 59.0, OUTSIDE), sample(3, 58.0, OUTSIDE)]
    checks = spawn_stay.measure_round(samples, [BOX])["checks"]

    assert [(c["seconds"], c["bots_in_zone"]) for c in checks] == [(30.0, 3), (60.0, 1)]


def test_a_bot_just_outside_the_box_is_not_counted_and_one_on_the_face_is() -> None:
    outside = spawn_stay.measure_round([sample(1, 30.0, OUTSIDE)], [BOX])["checks"][0]
    face = spawn_stay.measure_round([sample(1, 30.0, (100.0, 50.0, 50.0))], [BOX])["checks"][0]

    assert outside["bots_in_zone"] == 0
    assert face["bots_in_zone"] == 1


def test_security_bots_and_later_samples_do_not_count() -> None:
    samples = [sample(1, 30.0, INSIDE, team=2), sample(2, 31.0, INSIDE)]
    check = spawn_stay.measure_round(samples, [BOX])["checks"][0]

    assert (check["bots_seen"], check["bots_in_zone"]) == (0, 0)


def test_the_map_summary_sums_the_rounds_and_the_output_is_byte_identical(tmp_path: Path) -> None:
    rounds = [[sample(1, 30.0, INSIDE), sample(2, 30.0, INSIDE)], [sample(1, 30.0, OUTSIDE)]]
    first = spawn_stay.measure_json(rounds, [BOX], 0)
    document = json.loads(first)

    assert document["schema_version"] == spawn_stay.SCHEMA_VERSION
    assert document["summary"][0] == {"seconds": 30.0, "bots_in_zone_total": 2, "bots_in_zone_mean": 1.0}
    assert first == spawn_stay.measure_json(rounds, [BOX], 0)


def test_the_command_refuses_a_missing_bsp(tmp_path: Path, capsys: object) -> None:
    log = tmp_path / "round.log"
    log.write_text("")
    assert main(["spawn-stay", str(tmp_path / "nope.bsp"), str(tmp_path / "nope.txt"), str(log)]) == 1


def test_the_defender_boxes_are_the_other_teams_zones_of_the_stages_name() -> None:
    def zone(
        name: str, team: int, box: tuple[tuple[float, float, float], tuple[float, float, float]]
    ) -> CheckpointEntity:
        return CheckpointEntity("ins_spawnzone", name, team, True, box[0], box)

    other = ((200.0, 0.0, 0.0), (300.0, 100.0, 100.0))
    entities = [zone("A", 3, BOX), zone("a", 2, other), zone("B", 3, other)]
    script = MapScript("m", "security", ("cp",), {0: "A"})

    assert spawn_stay.defender_boxes(entities, script, 0) == [BOX]
    assert spawn_stay.defender_boxes(entities, script, 1) == []
