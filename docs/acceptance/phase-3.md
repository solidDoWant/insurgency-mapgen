# Phase 3 acceptance checklist: Tier 1, playable greybox

Approved by the owner on 2026-12-01 and frozen. Agents never add to it. The design is `docs/design/phase-3.md`.

Each automated scenario lists its tests on its `Tests:` line, as pytest node IDs (see `scripts/acceptance-scoreboard.py`). An empty `Tests:` line means the scenario is not passing yet. Scenarios that need the build service or an LLM pass only on the agents' VM (`make build-check`, `make generate-check`); CI shows them `not run`.

**(O)** marks scenarios the operator verifies on the cluster or in the game. They have no tests and are left out of the count.

**Briefs**

1. `mapgen brief new --seed N` writes a valid brief, the same brief for the same seed, and across seeds 1–100 covers 3, 4 and 5 stages, both objective types and both size classes.
   Tests: `tests/generate/test_brief.py::test_same_seed_gives_byte_identical_brief`, `tests/generate/test_brief.py::test_seeds_one_to_hundred_cover_every_value`, `tests/generate/test_brief.py::test_any_twelve_consecutive_seeds_cover_every_value`, `tests/generate/test_brief.py::test_brief_new_command_writes_the_brief`

**Solvers**

2. Given a spec with off-grid values, a short ramp, an opening wider than its shared wall, a small capture zone and spawn points inside walls, cover or a ramp, the solvers return a spec that lints clean and a change log naming each fix and its spec ID.
   Tests: `tests/generate/test_solvers.py::test_every_problem_is_fixed_and_logged` `tests/generate/test_solvers.py::test_changes_record_before_and_after` `tests/generate/test_solvers.py::test_spawn_in_cover_moves_the_zone_and_keeps_points`
3. The solvers never change a spec that already lints clean (they are idempotent), and the change log is empty.
   Tests: `tests/generate/test_solvers.py::test_clean_spec_is_unchanged` `tests/generate/test_solvers.py::test_solving_twice_equals_solving_once` `tests/generate/test_solvers.py::test_a_clean_spec_never_changes`

**Critics**

4. The critics turn a build's lint, compile, validation, objective-check, bot-round and telemetry results into findings ranked blocking first, each naming the spec IDs it concerns.
   Tests: `tests/critics/test_blocking.py::test_a_clean_revision_has_no_findings`, `tests/critics/test_blocking.py::test_findings_serialize_to_the_same_bytes`, `tests/critics/test_blocking.py::test_brief_stage_count_is_blocking_at_item_zero`, `tests/critics/test_blocking.py::test_brief_objective_kind_names_the_stage`, `tests/critics/test_blocking.py::test_footprint_at_the_limit_passes_and_one_unit_more_fails`, `tests/critics/test_blocking.py::test_lint_findings_are_blocking_at_item_one`, `tests/critics/test_blocking.py::test_compile_failures_carry_the_mapped_spec_ids`, `tests/critics/test_blocking.py::test_nav_and_map_load_failures_name_no_ids`, `tests/critics/test_blocking.py::test_validation_findings_are_blocking_at_item_three`, `tests/critics/test_blocking.py::test_failed_objective_check_names_stage_objective_and_both_spawns`, `tests/critics/test_blocking.py::test_objective_check_reports_spawns_that_did_not_move`, `tests/critics/test_blocking.py::test_no_kills_over_all_rounds_names_stage_one_spawns_and_objective`, `tests/critics/test_blocking.py::test_one_kill_in_total_is_enough`, `tests/critics/test_blocking.py::test_stuck_rate_at_the_limit_passes_and_over_it_fails`, `tests/critics/test_blocking.py::test_stuck_rate_names_areas_near_each_cluster`, `tests/critics/test_blocking.py::test_stuck_rate_without_a_cluster_names_every_area`, `tests/critics/test_blocking.py::test_later_stages_never_reached_are_not_blocking`, `tests/critics/test_blocking.py::test_missing_telemetry_is_said_not_guessed`, `tests/critics/test_blocking.py::test_findings_rank_blocking_first_then_gate_item_then_first_id`, `tests/critics/test_blocking.py::test_ranking_message_breaks_the_last_tie`, `tests/critics/test_blocking.py::test_the_list_is_capped_at_twenty_and_counts_what_it_drops`
5. Plan critics report metrics outside the corpus range as non-blocking findings with the metric, its value and the range.
   Tests: `tests/critics/test_plan.py::test_values_inside_the_range_give_no_findings`, `tests/critics/test_plan.py::test_values_on_the_limit_pass`, `tests/critics/test_plan.py::test_map_metric_outside_the_range_is_a_plan_finding`, `tests/critics/test_plan.py::test_stage_metric_names_its_stage_and_ids`, `tests/critics/test_plan.py::test_the_committed_ranges_are_used_by_default`, `tests/critics/test_plan.py::test_plan_findings_serialize_to_the_same_bytes`

**The loop (recorded LLM)**

6. `mapgen generate` with the recorded LLM runs Director, Builder, solvers, build and critics, and writes `generate/<map>/` with the brief, every prompt and response, every spec revision, every build summary, the findings and `run.json`.
   Tests: `tests/generate/test_loop.py::test_a_run_writes_the_brief_prompts_responses_specs_summaries_findings_and_run_json`, `tests/generate/test_loop.py::test_replaying_a_transcript_gives_byte_identical_records`, `tests/generate/test_loop.py::test_generate_command_replays_a_transcript`, `tests/generate/test_loop.py::test_an_existing_folder_is_an_error_unless_forced`, `tests/generate/test_loop.py::test_a_map_name_outside_a_to_z_digits_and_underscore_is_refused`, `tests/generate/test_loop.py::test_a_brief_with_an_unsafe_name_never_becomes_a_path`, `tests/generate/test_loop.py::test_the_layout_plan_needs_its_schema_and_safe_ids`
7. When a revision has blocking findings, the next prompt contains them with their spec IDs and the solvers' change log.
   Tests: `tests/generate/test_loop.py::test_findings_on_a_revision_reach_the_next_builder_prompt`, `tests/generate/test_loop.py::test_blocking_findings_with_their_ids_and_the_change_log_and_previous_spec_reach_the_next_builder_prompt`
8. When a Builder revision leaves every blocking finding's elements unchanged, the loop asks the Director for a new layout plan.
   Tests: `tests/generate/test_loop.py::test_an_unchanged_revision_skips_its_build_and_asks_the_director_then_the_builder`, `tests/generate/test_loop.py::test_a_replan_counts_as_one_revision`, `tests/generate/test_loop.py::test_a_revision_that_changes_a_blocked_element_does_not_replan`, `tests/generate/test_loop.py::test_a_revision_never_replans_when_no_blocking_finding_names_an_id`, `tests/generate/test_loop.py::test_a_revision_replans_only_when_every_blocked_element_is_unchanged`
9. The loop stops with `passed` when a revision clears every blocking gate, and with `failed` after `max_revisions` (default 3) revisions.
   Tests: `tests/generate/test_loop.py::test_a_clean_revision_stops_the_loop_with_passed`, `tests/generate/test_loop.py::test_the_loop_fails_after_max_revisions_builder_outputs`, `tests/generate/test_loop.py::test_the_default_is_three_revisions`, `tests/generate/test_loop.py::test_an_answer_without_one_valid_yaml_spec_is_a_blocking_unparseable_revision`, `tests/generate/test_loop.py::test_llm_build_service_and_gate_errors_end_with_error_and_use_no_revision`, `tests/generate/test_loop.py::test_an_unparseable_director_plan_ends_with_error`
10. No prompt or record contains game content: no corpus file bytes, BSP lumps or map scripts from the game.
    Tests: `tests/corpus/test_generate_records_corpus.py::test_no_prompt_or_record_holds_a_corpus_script_or_entity_line`

**Telemetry**

11. The round server loads MetaMod:Source, SourceMod and `mapgen_telemetry` (versions and checksums pinned in the repository), and the plugin compiles in CI.
    Tests: `tests/build/test_sourcemod_image.py::test_every_download_in_the_dockerfile_has_a_sha256_sum` `tests/build/test_sourcemod_image.py::test_dockerfile_checks_the_sums_before_it_unpacks_and_installs_the_plugin` `tests/build/test_sourcemod_image.py::test_the_plugin_logs_every_documented_line` `tests/build/test_sourcemod_image.py::test_the_plugin_compiles_with_spcomp` `tests/build/test_sourcemod_image.py::test_install_copies_the_addons_into_the_clone`
12. From a real round's log (fixture), the summary reports `stages_reached` and capture times per stage, and `telemetry.jsonl` holds bot positions every 5 seconds.
    Tests: `tests/build/test_telemetry.py::test_stages_reached_counts_the_objectives_completed_in_the_round` `tests/build/test_telemetry.py::test_one_round_with_two_game_rounds_lists_each_and_counts_the_first` `tests/build/test_telemetry.py::test_the_telemetry_file_has_rounded_whole_units_sorted_keys_and_lines_by_time_then_uid` `tests/build/test_telemetry_real_round.py::test_the_real_round_reads_without_skipped_lines` `tests/build/test_telemetry_real_round.py::test_the_real_round_starts_at_stage_zero_and_reached_no_stage` `tests/build/test_telemetry_real_round.py::test_the_real_round_has_position_samples_every_five_game_seconds` `tests/build/test_telemetry_real_round.py::test_the_real_round_gives_the_same_telemetry_file_bytes_twice
13. The bot-log ingest reads `telemetry.jsonl`, and plan views draw kills, deaths, stuck points and movement heat from it.
    Tests: `tests/report/test_telemetry_heat.py::test_telemetry_lines_give_positions_and_bad_lines_are_counted` `tests/report/test_telemetry_heat.py::test_heat_uses_64_unit_cells_and_is_normalized_to_the_busiest` `tests/report/test_telemetry_heat.py::test_heat_agrees_with_numpy_histogram2d_on_the_same_grid` `tests/report/test_telemetry_heat.py::test_log_with_telemetry_holds_heat_and_is_byte_identical` `tests/report/test_telemetry_heat.py::test_heat_changes_pixels_only_under_its_cell_and_scales_with_value` `tests/report/test_telemetry_heat.py::test_heat_plan_is_byte_identical_across_runs`

**Real runs (VM)**

14. `make generate-check` runs one real `mapgen generate` on a fixed brief with the real LLM and the build service, and the map passes the gate within `max_revisions`.
    Tests: `tests/generate/test_real_run.py::test_the_generated_map_passes_the_gate_within_the_revision_limit`
15. A real build of a generated map reports `stages_reached` ≥ 1 in at least one of three rounds, and its objective check passes every stage.
    Tests: `tests/generate/test_real_run.py::test_a_real_build_of_the_generated_map_reaches_a_stage_and_passes_the_objective_check`
16. `mapgen gate` runs consecutive briefs, keeps the streak (passing maps, reset on failure) in `gate/streak.json`, and reports each map's outcome and revisions.
    Tests: `tests/generate/test_gate.py::test_a_failure_resets_the_streak_and_a_later_pass_counts_again`, `tests/generate/test_gate.py::test_consecutive_seeds_pass_and_reach_the_target`, `tests/generate/test_gate.py::test_an_error_stops_the_gate_without_touching_the_streak_and_the_seed_reruns`, `tests/generate/test_gate.py::test_a_result_waits_for_every_lower_seed`, `tests/generate/test_gate.py::test_a_changed_recorded_value_starts_a_new_streak`, `tests/generate/test_gate.py::test_a_changed_builder_image_starts_a_new_streak`

**The gate**

17. **(O)** The operator runs `mapgen gate` until **20 generated maps in a row pass** with no human change to code, prompts or solvers during the streak, and reviews `gate/streak.json` and each map's `run.json`.
18. **(O)** The operator plays three of the 20 maps (one each of 3, 4 and 5 stages) in the game client: each loads in checkpoint mode, its objectives complete in order and its spawns move with the stages.
19. **(O)** The build service runs four builds at once (worker cap 4, deployed through an owner-approved infra-mk3 PR), and telemetry arrives from all of them.

**Records and costs**

20. `mapgen generate` reports per map the revisions used, the wall time and, where Claude Code reports it, the tokens used; `mapgen gate` totals them for the streak.
    Tests: `tests/generate/test_gate.py::test_consecutive_seeds_pass_and_reach_the_target`
