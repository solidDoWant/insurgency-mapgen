"""The catch-all `sim` stage takes every simulator test file that no group names, so it may not grow."""

import re

from tests.ci import stage_closure as sc

# These files predate the rule and run in `sim`. The list only shrinks: a new file under tests/sim goes into a named
# SIM_*_TESTS group chosen for its measured time. A count cap let two pull requests each pass on their own base and
# break the base together; a fixed list fails the pull request that adds the file.
UNNAMED_SIM_FILES_ALLOWED = frozenset(
    {
        "tests/sim/test_alive_counts.py",
        "tests/sim/test_blast_hit_record.py",
        "tests/sim/test_calibrate_emd.py",
        "tests/sim/test_calibration_inputs.py",
        "tests/sim/test_collapse_alert.py",
        "tests/sim/test_compare.py",
        "tests/sim/test_compile_count.py",
        "tests/sim/test_concealment.py",
        "tests/sim/test_core.py",
        "tests/sim/test_degenerate_policies.py",
        "tests/sim/test_exam_bot_collision.py",
        "tests/sim/test_exposure_sight.py",
        "tests/sim/test_fire_rate.py",
        "tests/sim/test_first_exam_marks.py",
        "tests/sim/test_flash_effects.py",
        "tests/sim/test_ground.py",
        "tests/sim/test_grouped_nav_reads.py",
        "tests/sim/test_human_limits.py",
        "tests/sim/test_human_limits_run.py",
        "tests/sim/test_jax_health_reading.py",
        "tests/sim/test_kit_weight.py",
        "tests/sim/test_ladder_exam_share.py",
        "tests/sim/test_ladder_stage_widths.py",
        "tests/sim/test_launcher_flight.py",
        "tests/sim/test_level0_training_transfers.py",
        "tests/sim/test_level1_own_state.py",
        "tests/sim/test_level1areanet.py",
        "tests/sim/test_mechanics_inventory.py",
        "tests/sim/test_next_hops.py",
        "tests/sim/test_numpy_view_turn.py",
        "tests/sim/test_nvml.py",
        "tests/sim/test_observation_knowledge.py",
        "tests/sim/test_old_exam_names.py",
        "tests/sim/test_positionalexam_standing.py",
        "tests/sim/test_ranges.py",
        "tests/sim/test_recompiles.py",
        "tests/sim/test_region_floors.py",
        "tests/sim/test_scripted.py",
        "tests/sim/test_scripted_trigger.py",
        "tests/sim/test_stage_rank.py",
        "tests/sim/test_stage_samples.py",
        "tests/sim/test_theater_values.py",
        "tests/sim/test_urgency_exams.py",
        "tests/sim/test_urgency_reset_programs.py",
        "tests/sim/test_weapon_lowering.py",
    }
)


def _named_files() -> set[str]:
    text = (sc.ROOT / "Makefile").read_text()
    names = set(re.findall(r"^((?:SIM_\w+_TESTS)|UNIT_TESTS_IN_SPLIT_DIRS) (?::=|\+=)", text, re.MULTILINE))
    named: set[str] = set()
    for variable in names:
        if variable == "SIM_TESTS":
            continue
        named.update(entry for entry in sc.makefile_tests(variable) if entry.endswith(".py"))
    return named


def test_a_new_sim_test_file_is_named_in_a_group() -> None:
    named = _named_files()
    new_unnamed = sorted(
        path.relative_to(sc.ROOT).as_posix()
        for path in (sc.ROOT / "tests" / "sim").glob("test_*.py")
        if path.relative_to(sc.ROOT).as_posix() not in named
        and path.relative_to(sc.ROOT).as_posix() not in UNNAMED_SIM_FILES_ALLOWED
    )
    assert not new_unnamed, (
        f"These files under tests/sim are in no SIM_*_TESTS group, so they would all run in the `sim` stage: "
        f"{new_unnamed}. Add each to a SIM_*_TESTS group with room in the Makefile."
    )
