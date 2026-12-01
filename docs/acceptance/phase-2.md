# Phase 2 acceptance checklist: build

Approved for the owner by the operator (the owner delegated these decisions) and frozen. Agents never add to it. The design is `docs/design/phase-2.md`.

Each automated scenario lists its tests on its `Tests:` line, as pytest node IDs (see `scripts/acceptance-scoreboard.py`). An empty `Tests:` line means the scenario is not passing yet. Scenarios that need the build service pass only on the agents' VM (`make build-check`); CI shows them `not run`.

**(O)** marks scenarios the operator verifies on the cluster or in the game. They have no tests and are left out of the count.

**Spec and linter**

1. `mapgen spec lint` accepts `specs/examples/first.yaml` with no findings, and the spec reads into a model where every element keeps its spec ID.
   Tests: `tests/spec/test_lint.py::test_first_example_has_no_findings_and_keeps_spec_ids`, `tests/spec/test_lint.py::test_command_line_exit_status`
2. The linter reports, naming the spec IDs involved: unknown keys, duplicate or missing ids, off-grid values, overlapping areas, and openings on walls the two areas don't share.
   Tests: `tests/spec/test_lint.py::test_unknown_key_names_the_element`, `tests/spec/test_lint.py::test_duplicate_and_missing_ids`, `tests/spec/test_lint.py::test_grid_boundary`, `tests/spec/test_lint.py::test_areas_one_wall_apart`, `tests/spec/test_lint.py::test_opening_on_wall_not_shared`
3. The linter reports doors, windows and rooms too small for a player, and capture zones smaller than 128 × 128.
   Tests: `tests/spec/test_lint.py::test_small_door`, `tests/spec/test_lint.py::test_small_window_and_low_room`, `tests/spec/test_lint.py::test_capture_zone_size`
4. The linter reports a stage whose attacker or defender spawn can't reach its objective through openings, and names the stage and the areas.
   Tests: `tests/spec/test_lint.py::test_objective_reachable_only_through_windows_is_reported`, `tests/spec/test_lint.py::test_floor_change_needs_a_ramp_and_blocks_reachability_without_one`
5. The linter reports a stage with too few spawn points for its zone or below 8 attackers and 16 defenders.
   Tests: `tests/spec/test_lint.py::test_attacker_point_minimum`, `tests/spec/test_lint.py::test_spawn_zone_must_have_room_at_spacing`

**VMF and map script**

6. `mapgen build` writes a VMF and a map script for `first.yaml`, and a second run gives byte-identical files.
   Tests: `tests/build/test_vmf.py::test_build_is_byte_identical_across_runs`, `tests/build/test_script.py::test_script_is_byte_identical_across_builds_and_written_by_the_command`
7. Every brush in the VMF is in the visgroup of the spec ID that produced it, and every entity has a `mapgen_id` key; a test maps each spec element to its brushes and entities.
   Tests: `tests/build/test_vmf.py::test_every_brush_is_in_the_visgroup_of_the_spec_id_that_made_it`, `tests/build/test_vmf.py::test_ids_file_maps_every_solid_to_its_spec_id`, `tests/build/test_vmf.py::test_every_entity_has_a_mapgen_id_listed_in_the_ids_file`
8. The VMF is sealed by construction: a flood fill from every entity in the VMF never reaches outside the hull (no compile needed).
   Tests: `tests/build/test_vmf.py::test_every_area_is_sealed_inside_the_hull`
9. Openings appear as gaps of the spec's size in the shared wall, ramps join the two floor heights, and cover boxes are solid brushes, checked on the VMF's brush planes.
   Tests: `tests/build/test_vmf.py::test_openings_are_gaps_of_the_spec_size_in_the_shared_wall`, `tests/build/test_vmf.py::test_ramp_rises_from_the_lower_floor_to_the_higher_floor_through_the_opening`, `tests/build/test_vmf.py::test_cover_is_a_solid_box`
10. Each stage has spawn zones for both teams named and numbered as the map script expects, with spawn points on the grid and at least 8 units from every surface.
    Tests: `tests/build/test_vmf.py::test_each_stage_has_spawn_zones_for_both_teams_named_for_the_script`, `tests/build/test_vmf.py::test_spawn_points_sit_on_the_grid_inside_their_zone_and_clear_of_every_surface`, `tests/build/test_vmf.py::test_spawn_points_skip_cells_within_eight_units_of_cover_and_walls`
11. The map script the writer produces reads back through the Phase 1 map-script reader to the spec's stages, control points, spawn zones and caches.
    Tests: `tests/build/test_script.py::test_script_reads_back_to_the_specs_stages_and_caches`

**Compile and validate**

12. **(O)** The build service is deployed in namespace `insurgency-mapgen` (gateway and Temporal workers, Temporal namespace `insurgency-mapgen`) through an infra-mk3 pull request the owner approved, and the agents' VM can reach the gateway.
13. `mapgen remote-build specs/examples/first.yaml` returns a BSP, a nav mesh, the compile log, the server log and a summary, with no leak and no compile errors.
    Tests: `tests/build/test_remote_service.py::test_remote_build_of_the_first_example_returns_every_artifact`
14. A compile error or leak in a build comes back in the summary mapped to the spec IDs involved.
    Tests: `tests/build/test_compile_fault_ids.py::test_leaked_entity_is_traced_to_its_mapgen_id`, `tests/build/test_compile_fault_ids.py::test_failing_brush_is_traced_to_the_visgroup_it_is_in`
15. `mapgen validate` passes on the built `first` map: every stage resolves in the Phase 1 objective graph, spawn points sit in their zones with clearance, team numbers and control point links match, one viewpoint exists, and every limit is under 80%.
    Tests: `tests/build/test_first_build.py::test_validate_passes_on_the_built_first_map`
16. `mapgen validate` reports a planted fault (a spawn point inside a wall, a capture zone not linked to its control point) by spec ID.
    Tests: `tests/build/test_validate.py::test_planted_spawn_point_next_to_the_hull_wall_is_reported_by_spec_id`, `tests/build/test_validate.py::test_planted_spawn_point_outside_every_zone_is_reported`, `tests/build/test_validate.py::test_planted_capture_zone_with_a_wrong_link_is_reported_by_spec_id`
17. The nav mesh the build service generates connects every stage's spawns to its objective (the Phase 1 reachability check).
    Tests: `tests/build/test_first_build.py::test_generated_nav_connects_every_stage_spawn_to_its_objective`

**Play and report**

18. The build's bot round plays `first` in checkpoint mode for its full length: the summary shows kills and the stages reached.
    Tests: `tests/build/test_first_build.py::test_bot_round_plays_its_full_length_with_kills`
19. Over three bot rounds of `first`, the stuck rate (stuck events per bot-minute) is no worse than twice the median of shipped-nav corpus rounds measured by the same build service.
    Tests: `tests/build/test_gate.py::test_one_round_over_the_limit_passes_when_the_pooled_rate_is_under_it`, `tests/build/test_gate.py::test_pooled_rate_over_the_limit_fails`, `tests/build/test_gate.py::test_different_time_scales_are_refused`, `tests/build/test_first_build.py::test_first_stuck_rate_is_within_twice_the_shipped_nav_median`
20. `mapgen report` on the built `first` map writes the Phase 1 report, with plan views, every metric and the corpus range for each.
    Tests: `tests/report/test_built.py::test_built_report_command_checks_targets_and_places_findings`
21. Each `targets` metric that `first.yaml` declares falls inside the corpus range in the report.
    Tests: `tests/report/test_built.py::test_target_is_checked_against_the_authors_range`
22. A finding on a built map (an analyzer flag or a bot-log stuck cluster) is listed in the report with the spec IDs of the elements around it.
   Tests: `tests/report/test_built.py::test_findings_name_the_elements_around_them`, `tests/report/test_built.py::test_five_events_linked_at_128_units_make_a_cluster`

**End to end**

23. One command runs the whole loop for a spec (lint, build, remote build, validate, report) and writes everything into one folder, in under 30 minutes for `first`.
    Tests: `tests/build/test_first_build.py::test_one_command_runs_the_whole_loop_for_first_in_under_thirty_minutes`, `tests/build/test_loop.py::test_steps_after_a_failure_are_skipped_and_not_run`
24. **(O)** The operator plays `first` in the game client: the map loads in checkpoint mode, each objective captures or blows up in order, and spawns move with the stages.
    Tests: `tests/build/test_objective_check_build.py::test_every_objective_of_first_completes_in_order_and_moves_the_spawns`
25. **(O)** The operator reviews the build service's responses and logs and confirms they carry no game files.
26. A build whose game server crashes mid-round is retried by the `BuildMap` workflow and completes; a build with a compile error or a leak is not retried and returns the error.
    Tests: `tests/build/test_build_workflow.py::test_game_server_crash_mid_round_is_retried_and_completes`, `tests/build/test_build_workflow.py::test_compile_results_are_not_retried`, `tests/build/test_build_workflow.py::test_map_result_raised_as_non_retryable_error_is_not_retried_and_is_the_failure`, `tests/build/test_build_activities.py::test_compile_leak_raises_a_non_retryable_error_carrying_the_result`, `tests/build/test_build_activities.py::test_server_exit_mid_round_is_a_retryable_infrastructure_error`
